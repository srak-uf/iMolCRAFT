"""
The trainer settings that are checked beforehand have to stop the run before
the first MD starts, or at least be reported there, instead of after it or
never. What ran with a correct fit before the checks existed has to run still.
"""
import io
import os
import warnings
from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest
from openmm import app

from imolcraft.calculator.md import MDCalculator
from imolcraft.calculator.omm import OpenMMCalculator
from imolcraft.trainer import dmff_utils, loss
from imolcraft.trainer.base import (
    SumTrainer,
    _build_optimizer,
    _resolve_param_floors,
)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
#: C, H and N atoms plus two virtual sites, which carry no element
VS_PDB = os.path.join(DATA, "vs_supercell_bonds.pdb")
PDB = os.path.join(DATA, "supercell_bonds.pdb")


def _reference(path, nbins):
    """Write a reference curve of ``nbins`` bins and return its path."""
    np.savetxt(path, np.column_stack([np.arange(nbins), np.ones(nbins)]))
    return str(path)


def _rdf(gt, **settings):
    return {"elem1": "C", "elem2": "N", "rcut12_A": 8.0, "weight": 1.0,
            "gt": gt, **settings}


def _adf(gt, **settings):
    return {"elem1": "C", "elem2": "N", "elem3": "C", "rcut12_A": 2.0,
            "rcut23_A": 2.0, "weight": 1.0, "gt": gt, **settings}


# -- targets and validation blocks ---------------------------------------------


def test_scalar_targets_alone_need_no_structure():
    """Their keys and numbers are checked; no atom is asked for, so no file is read"""
    targets = {"density_gcm3": {"gt": 1.0, "weight": 1.0}}
    dmff_utils.check_property_blocks("no_such_file.pdb", targets, {})


def test_valid_blocks_pass_without_a_word(tmp_path):
    rdf = _reference(tmp_path / "rdf.txt", 800)
    adf = _reference(tmp_path / "adf.txt", 180)
    targets = {
        "density_gcm3": {"gt": 1.0, "weight": 1.0},
        "rdf": {"C-N": _rdf(rdf), "wide": _rdf(_reference(tmp_path / "w.txt", 400),
                                             dr_A=0.02)},
        "adf": {"C-N-C": _adf(adf)},
    }
    validation = {
        "rho": {"property": "density_gcm3", "gt": 1.0},
        "g": {"property": "rdf", "elem1": "C", "elem2": "H", "rcut12_A": 8.0,
              "gt": rdf},
        "d": {"property": "dself_cm2s", "select": "element C",
              "msd_type": "xy", "fit_range": [0.2, 0.8]},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dmff_utils.check_property_blocks(VS_PDB, targets, validation)
    # MDAnalysis has its own to say about the virtual sites of the structure
    assert not [
        str(w.message) for w in caught
        if "matches no atom" in str(w.message) or "Unknown keys" in str(w.message)
    ]


def test_a_missing_reference_is_refused_under_the_name_of_its_target():
    targets = {"rdf": {"C-N": _rdf("no_such_reference.txt")}}
    with pytest.raises(FileNotFoundError, match="target rdf: C-N: .*no_such_reference"):
        dmff_utils.check_property_blocks(VS_PDB, targets, {})


@pytest.mark.parametrize(
    "kind, block, nbins",
    [("rdf", _rdf, 800), ("adf", _adf, 180)],
)
def test_a_reference_of_another_length_is_refused(tmp_path, kind, block, nbins):
    """The loss would broadcast or fail on it, after the MD either way"""
    gt = _reference(tmp_path / "gt.txt", nbins - 1)
    with pytest.raises(ValueError, match=f"target {kind}: x: .*{nbins} bins"):
        dmff_utils.check_property_blocks(VS_PDB, {kind: {"x": block(gt)}}, {})


def test_the_reference_of_a_validated_distribution_is_checked_too(tmp_path):
    validation = {"g": {"property": "rdf", "elem1": "C", "elem2": "N",
                        "rcut12_A": 8.0, "gt": _reference(tmp_path / "g.txt", 5)}}
    with pytest.raises(ValueError, match="validation target g: .*800 bins"):
        dmff_utils.check_property_blocks(VS_PDB, {}, validation)


@pytest.mark.parametrize(
    "kind, block, nbins, key",
    [("rdf", _rdf, 800, "elem2"), ("adf", _adf, 180, "elem3")],
)
def test_an_element_the_structure_lacks_is_refused(tmp_path, kind, block, nbins, key):
    """An RDF of it is NaN in every frame and an ADF fails, after the MD"""
    gt = _reference(tmp_path / "gt.txt", nbins)
    targets = {kind: {"x": block(gt, **{key: "Li"})}}
    with pytest.raises(ValueError) as error:
        dmff_utils.check_property_blocks(VS_PDB, targets, {})
    assert f"target {kind}: x: {key} = 'Li' matches no atom" in str(error.value)
    # what the structure does hold, the virtual sites left out
    assert "elements are C, H, N." in str(error.value)


@pytest.mark.parametrize(
    "targets, validation, message",
    [
        ({"rdf": {"C-N": _rdf("unused.txt")}}, {}, "Missing {key} for target rdf: C-N"),
        ({"adf": {"x": _adf("unused.txt")}}, {}, "Missing {key} for target adf: x"),
        ({"density_gcm3": {"gt": 1.0, "weight": 1.0}}, {},
         "Missing {key} for target density_gcm3"),
        ({}, {"g": {"property": "adf", **_adf("unused.txt")}},
         "Missing {key} for validation target g"),
        ({}, {"d": {"property": "dself_cm2s", "select": "element C"}},
         "Missing {key} for validation target d"),
    ],
)
def test_a_block_without_a_key_its_property_takes_is_refused(
    targets, validation, message
):
    """
    A block handed to the trainer as a dict has not been through the parser,
    and every key of the tables the parser checks by is one the analysis
    reads after the MD.
    """
    from imolcraft.trainer.properties import (
        REQUIRED_TARGET_KEYS,
        REQUIRED_VALIDATION_KEYS,
    )

    (section,) = [s for s in (targets, validation) if s]
    (name, value), = section.items()
    if section is validation:
        block, required = value, REQUIRED_VALIDATION_KEYS[value["property"]]
    else:
        block = value if "gt" in value else next(iter(value.values()))
        required = REQUIRED_TARGET_KEYS[name]
    for key in required:
        kept = block.pop(key)
        with pytest.raises(KeyError, match=message.format(key=key)):
            dmff_utils.check_property_blocks(VS_PDB, targets, validation)
        block[key] = kept


@pytest.mark.parametrize(
    "targets, validation, message",
    [
        ({"density_gcm3": {"gt": 1.0, "weight": "BAD"}}, {},
         "target density_gcm3: weight = 'BAD' is not a number"),
        ({"density_gcm3": {"gt": None, "weight": 1.0}}, {},
         "target density_gcm3: gt = None is not a number"),
        ({"rdf": {"C-N": _rdf("unused.txt", weight="BAD")}}, {},
         "target rdf: C-N: weight = 'BAD' is not a number"),
        ({}, {"rho": {"property": "density_gcm3", "gt": "bad"}},
         "validation target rho: gt = 'bad' is not a number"),
    ],
)
def test_what_is_read_as_a_number_has_to_be_one(targets, validation, message):
    with pytest.raises(ValueError, match=message):
        dmff_utils.check_property_blocks(VS_PDB, targets, validation)


@pytest.mark.parametrize(
    "block, message",
    [
        ({"gt": 0.4, "weight": "nan"}, "weight = 'nan' is not a finite number"),
        ({"gt": 0.4, "weight": float("inf")}, "weight = inf is not a finite number"),
        ({"gt": float("nan"), "weight": 1.0}, "gt = nan is not a finite number"),
        ({"gt": 0, "weight": 1.0}, "gt = 0 cannot be a reference"),
    ],
)
def test_the_standard_loss_needs_finite_numbers(block, message):
    """Its value is NaN or Inf with any of them, and every step a random one"""
    targets = {"density_gcm3": block}
    with pytest.raises(ValueError, match=f"target density_gcm3: {message}"):
        dmff_utils.check_property_blocks("unused.pdb", targets, {})
    # what another loss function makes of them is its own business
    dmff_utils.check_property_blocks("unused.pdb", targets, {}, standard_loss=False)


def test_a_distribution_weight_has_to_be_finite_for_the_standard_loss(tmp_path):
    targets = {"rdf": {"C-N": _rdf(_reference(tmp_path / "rdf.txt", 800),
                                   weight=float("nan"))}}
    with pytest.raises(ValueError, match="target rdf: C-N: weight = nan is not"):
        dmff_utils.check_property_blocks(VS_PDB, targets, {})
    dmff_utils.check_property_blocks(VS_PDB, targets, {}, standard_loss=False)


def test_a_scalar_validation_reference_is_one_its_metric_can_use():
    """The relative metrics divide by it; a NaN only makes its own record NaN"""
    block = {"property": "density_gcm3", "gt": 0}
    with pytest.raises(ValueError, match="validation target rho: gt = 0 cannot be"):
        dmff_utils.check_property_blocks("unused.pdb", {}, {"rho": block})
    for block in (
        {"property": "density_gcm3", "gt": 0, "metric": "diff"},
        {"property": "density_gcm3", "gt": float("nan")},
    ):
        dmff_utils.check_property_blocks("unused.pdb", {}, {"rho": block})


# --- cutoffs and bin width, as the analysis computes with them


@pytest.mark.parametrize(
    "settings",
    [
        {"rcut12_A": "8.0"},
        {"dr_A": "0.01"},
        {"dr_A": 0},
        {"dr_A": -0.01},
        {"dr_A": 100.0},
        {"rcut12_A": 0},
        {"rcut12_A": -8.0, "dr_A": -0.01},
        {"rcut12_A": float("nan")},
        {"rcut12_A": float("inf")},
        {"rcut12_A": None},
    ],
)
def test_an_rdf_whose_bins_cannot_be_laid_out_is_refused(tmp_path, settings):
    gt = _reference(tmp_path / "gt.txt", 800)
    message = "x: rcut12_A = .* and dr_A = .* make no RDF"
    with pytest.raises(ValueError, match=f"target rdf: {message}"):
        dmff_utils.check_property_blocks(
            VS_PDB, {"rdf": {"x": _rdf(gt, **settings)}}, {}
        )
    block = {"property": "rdf", **_rdf(gt, **settings)}
    with pytest.raises(ValueError, match=f"validation target {message}"):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"x": block})


@pytest.mark.parametrize("key", ["rcut12_A", "rcut23_A"])
@pytest.mark.parametrize("value", ["2.0", None, 0, -1.0, float("nan")])
def test_an_adf_cutoff_that_is_no_distance_is_refused(tmp_path, key, value):
    """A string fails where it is converted, and nothing is closer than zero"""
    gt = _reference(tmp_path / "gt.txt", 180)
    message = f"x: {key} = .* is not a distance above zero"
    with pytest.raises(ValueError, match=f"target adf: {message}"):
        dmff_utils.check_property_blocks(
            VS_PDB, {"adf": {"x": _adf(gt, **{key: value})}}, {}
        )
    block = {"property": "adf", **_adf(gt, **{key: value})}
    with pytest.raises(ValueError, match=f"validation target {message}"):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"x": block})


def test_cutoffs_the_analysis_computes_with_are_accepted(tmp_path):
    """Integers, numpy numbers and an unbounded ADF cutoff all ran"""
    targets = {
        "rdf": {"x": _rdf(_reference(tmp_path / "rdf.txt", 8), rcut12_A=8, dr_A=1),
                "y": _rdf(_reference(tmp_path / "y.txt", 400),
                          rcut12_A=np.float64(8.0), dr_A=np.float32(0.02))},
        "adf": {"x": _adf(_reference(tmp_path / "adf.txt", 180), rcut12_A=2,
                          rcut23_A=float("inf"))},
    }
    dmff_utils.check_property_blocks(VS_PDB, targets, {})


# --- a reference that is not the path of a file


def _lines(nbins):
    return "".join(f"{i} 1.0\n" for i in range(nbins))


def test_a_reference_that_is_not_a_path_is_left_to_its_reader():
    """
    np.loadtxt takes an open file as well, which can be read once: reading
    it here would leave nothing for the read the run is waiting for.
    """
    target, validated = io.StringIO(_lines(800)), io.StringIO(_lines(800))
    dmff_utils.check_property_blocks(
        VS_PDB,
        {"rdf": {"C-N": _rdf(target)}},
        {"g": {"property": "rdf", "elem1": "C", "elem2": "N", "rcut12_A": 8.0,
               "gt": validated}},
    )
    # both are still there for get_target_gt and for the scoring
    gt = dmff_utils.get_target_gt({"rdf": {"C-N": _rdf(target)}})
    assert gt["rdf"]["C-N"]["gt"].shape == (800,)
    score, _ = dmff_utils._score_distribution(
        np.ones(800), {"gt": validated, "metric": "wrightfactor"}
    )
    assert score == pytest.approx(0.0)
    # a list of lines is not a path either, whatever its length
    dmff_utils.check_property_blocks(
        VS_PDB, {"rdf": {"C-N": _rdf(_lines(5).splitlines())}}, {}
    )


def test_another_loss_function_decides_what_a_reference_has_to_hold(tmp_path):
    """It gets the curve as it is read and may compare it on a grid of its own"""
    targets = {"rdf": {"C-N": _rdf(_reference(tmp_path / "coarse.txt", 80))}}
    with pytest.raises(ValueError, match="800 bins"):
        dmff_utils.check_property_blocks(VS_PDB, targets, {})
    dmff_utils.check_property_blocks(VS_PDB, targets, {}, standard_loss=False)
    # that it can be read is asked either way
    missing = {"rdf": {"C-N": _rdf("no_such_reference.txt")}}
    with pytest.raises(FileNotFoundError, match="target rdf: C-N"):
        dmff_utils.check_property_blocks(VS_PDB, missing, {}, standard_loss=False)


def test_an_rdf_target_without_its_element_is_reported_for_another_loss(tmp_path):
    """The standard loss is NaN with it; what another makes of a NaN curve is its own"""
    targets = {"rdf": {"x": _rdf(_reference(tmp_path / "gt.txt", 800), elem2="Li")}}
    with pytest.warns(UserWarning, match="target rdf: x: elem2 = 'Li' matches no atom"):
        dmff_utils.check_property_blocks(VS_PDB, targets, {}, standard_loss=False)


def test_a_number_written_as_a_string_is_one():
    """float() takes it, and that is how a reference and a weight are read"""
    dmff_utils.check_property_blocks(
        "unused.pdb",
        {"density_gcm3": {"gt": "0.4", "weight": "1.0"}},
        {"rho": {"property": "density_gcm3", "gt": "0.4"}},
    )


def test_a_name_the_loss_does_not_know_is_left_alone():
    """The loss skips it, so a run carrying one went through"""
    dmff_utils.check_property_blocks("unused.pdb", {"note": {}, "rdf": {}}, {})


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"fit_range": [0.5, 0.1]}, "validation target d: fit_range must satisfy"),
        ({"fit_range": 0.5}, "validation target d: "),
        ({"msd_type": "xyzz"}, "validation target d: msd_type must be one of"),
        ({"step": 0}, "validation target d: Step size is zero"),
        ({"step": "2"}, "validation target d: step is not an integer"),
        ({"start": 1.5}, "validation target d: start is not an integer"),
        ({"stop": "end"}, "validation target d: stop is not an integer"),
        ({"select": "elment C"}, "validation target d: select = 'elment C' is not"),
        ({"select": "element Li"},
         "validation target d: select = 'element Li' matches no atom"),
        # residues and masses do not move, whatever the keyword
        ({"select": "same residue as element Li"},
         "validation target d: select = 'same residue as element Li' matches"),
        ({"select": "element Li and prop mass > 1"},
         "validation target d: select = 'element Li and prop mass > 1' matches"),
        # nothing is around, or at the height of, atoms that are not there
        ({"select": "around 3.0 element Li"},
         "validation target d: select = 'around 3.0 element Li' matches"),
        ({"select": "same x as element Li"},
         "validation target d: select = 'same x as element Li' matches"),
    ],
)
def test_a_diffusion_block_that_cannot_be_evaluated_is_refused(setting, message):
    block = {"property": "dself_cm2s", "select": "element C", **setting}
    with pytest.raises(ValueError, match=message):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"d": block})


@pytest.mark.parametrize(
    "setting",
    [{"step": 2}, {"step": -1}, {"start": 10, "stop": None}, {"step": np.int64(3)}],
)
def test_frames_the_trajectory_may_hold_are_not_judged(setting):
    """How many frames there will be cannot be told before the MD"""
    block = {"property": "dself_cm2s", "select": "element C", **setting}
    dmff_utils.check_property_blocks(VS_PDB, {}, {"d": block})


@pytest.mark.parametrize(
    "select",
    [
        "element C and prop z > 1e6",
        "around 0.001 element N",
        "point 1e6 1e6 1e6 1.0",
    ],
)
def test_an_empty_selection_reading_the_coordinates_is_only_reported(select):
    """What it matches in the starting structure says nothing about a frame"""
    block = {"property": "dself_cm2s", "select": select}
    with pytest.warns(
        UserWarning,
        match="validation target d: .*matches no atom .* reads the coordinates",
    ):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"d": block})


def test_the_rdf_of_a_validation_block_without_its_element_is_only_reported(tmp_path):
    """
    It is NaN in every frame rather than an error, so the run went on with a
    correct fit and one NaN record; under an ADF the analysis fails.
    """
    rdf = {"property": "rdf", "elem1": "C", "elem2": "Li", "rcut12_A": 8.0,
           "gt": _reference(tmp_path / "rdf.txt", 800)}
    with pytest.warns(
        UserWarning, match="validation target g: elem2 = 'Li' matches no atom"
    ):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"g": rdf})

    adf = {"property": "adf", **_adf(_reference(tmp_path / "adf.txt", 180)),
           "elem3": "Li"}
    with pytest.raises(ValueError, match="validation target g: elem3 = 'Li'"):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"g": adf})


def test_a_metric_is_checked_where_it_is_read():
    """A block handed to the trainer as a dict has not been through the parser"""
    with pytest.raises(ValueError, match="Invalid metric nope for validation target"):
        dmff_utils.check_property_blocks(
            VS_PDB, {}, {"rho": {"property": "density_gcm3", "gt": 1.0,
                                 "metric": "nope"}}
        )
    # a scalar without a reference is not scored: its metric is never read,
    # and a run handing one over went through
    for metric in ("diff", "nope"):
        dmff_utils.check_property_blocks(
            VS_PDB, {}, {"rho": {"property": "density_gcm3", "metric": metric}}
        )
        # the parser goes on reading a file strictly
        with pytest.raises((KeyError, ValueError)):
            dmff_utils._check_validation(
                {"rho": {"property": "density_gcm3", "metric": metric}}
            )


# -- loss ------------------------------------------------------------------------


def _fake_weights(monkeypatch, nframes):
    """Uniform weights in place of the MBAR estimate."""
    monkeypatch.setattr(
        loss, "_mbar_weights",
        lambda *args: (jnp.ones(nframes) / nframes, jnp.zeros(nframes)),
    )


def _thermo_loss(target_gt, target_pred, **settings):
    return loss.loss_thermodynamicperturbation(
        {}, None, None, 1.2, "nvt", 300.0, None, target_gt, target_pred, **settings
    )[0]


def test_an_unknown_distribution_loss_is_refused(monkeypatch):
    """It used to count every distribution as zero"""
    _fake_weights(monkeypatch, 3)
    target_gt = {"rdf": {"a": {"gt": jnp.ones(4), "weight": 1.0}}}
    target_pred = {"rdf": {"a": jnp.full((3, 4), 2.0)}}
    with pytest.raises(ValueError) as error:
        _thermo_loss(target_gt, target_pred, losstype_distribfn="wrigthfactor")
    assert "Unknown losstype_distribfn: 'wrigthfactor'" in str(error.value)
    assert "['wrightfactor', 'jsdivergence']" in str(error.value)


def test_a_known_distribution_loss_gives_what_it_gave(monkeypatch):
    _fake_weights(monkeypatch, 3)
    gt = jnp.array([0.0, 1.0, 2.0, 1.0])
    frames = jnp.array(
        [[0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
    )
    target_gt = {"rdf": {"a": {"gt": gt, "weight": 2.0}}}
    for name, fn in (("wrightfactor", loss.wrightfactor),
                     ("jsdivergence", loss.jsdivergence)):
        value = _thermo_loss(target_gt, {"rdf": {"a": frames}}, losstype_distribfn=name)
        assert float(value) == pytest.approx(float(2.0 * fn(frames.mean(axis=0), gt)))


def test_the_distribution_loss_is_not_read_without_a_distribution(monkeypatch):
    """Scalar targets never looked at the name, so a wrong one still runs"""
    _fake_weights(monkeypatch, 3)
    target_gt = {"density_gcm3": {"gt": 2.0, "weight": 1.0}}
    target_pred = {"density_gcm3": jnp.array([1.0, 2.0, 3.0])}
    value = _thermo_loss(target_gt, target_pred, losstype_distribfn="wrigthfactor")
    assert float(value) == pytest.approx(0.0)


def test_the_settings_preset_on_the_standard_loss_can_be_read_beforehand():
    standard = loss.loss_thermodynamicperturbation
    assert loss.standard_loss_settings(standard) == {}
    typo = partial(standard, losstype_distribfn="x")
    assert loss.standard_loss_settings(typo) == {"losstype_distribfn": "x"}
    # wrapped once more, the name still shows, and the outer partial wins
    assert loss.standard_loss_settings(partial(typo, pressure=2.0)) == {
        "losstype_distribfn": "x", "pressure": 2.0,
    }
    assert loss.standard_loss_settings(
        partial(typo, losstype_distribfn="wrightfactor")
    ) == {"losstype_distribfn": "wrightfactor"}


def test_nothing_is_known_of_another_loss_function_until_it_is_called():
    standard = loss.loss_thermodynamicperturbation
    for loss_fn in (
        # somebody else's function means something of its own by the name
        partial(lambda *args, **kwargs: 0.0, losstype_distribfn="x"),
        # a lambda may call the standard loss with anything, or not at all
        lambda *args, **kwargs: standard(*args, **kwargs),
        None,
    ):
        assert loss.standard_loss_settings(loss_fn) is None


# -- names of parameters -------------------------------------------------------


def _tree():
    return {"NonbondedForce": {"sigma": jnp.ones(2), "epsilon": jnp.ones(2)},
            "PeriodicTorsionForce": {"proper_k": jnp.ones(3)}}


def test_a_floor_naming_no_parameter_is_reported():
    """It bounds nothing, and used to be dropped without a word"""
    with pytest.warns(UserWarning) as caught:
        floors = _resolve_param_floors(
            _tree(), {"NonbondedForce/sgima": 0.05, "NonbondedForce/epsilon": 0.0}
        )
    assert floors == {"NonbondedForce/epsilon": 0.0}
    assert len(caught) == 1
    assert "param_floors" in str(caught[0].message)
    assert (
        "'NonbondedForce/sgima' (did you mean 'NonbondedForce/sigma'?)"
        in str(caught[0].message)
    )


def test_the_default_floors_are_dropped_without_a_word():
    """They name what a Lennard-Jones force field has; another has none of it"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bonds = {"HarmonicBondForce": {"k": jnp.ones(2)}}
        assert _resolve_param_floors(bonds, None) == {}
        assert _resolve_param_floors(_tree(), {"NonbondedForce/sigma": 0.05}) == {
            "NonbondedForce/sigma": 0.05
        }
        assert _resolve_param_floors(_tree(), {}) == {}


def test_an_opt_fftype_naming_no_parameter_is_reported():
    """Nothing is optimized under it, and the run used to go on in silence"""
    with pytest.warns(UserWarning) as caught:
        _build_optimizer(
            _tree(), ["NonbondedForce/sigma", "PeriodicTorsionForce/proper_K"],
            "adam", [0.1, 0.1], [0.1, 0.1],
        )
    assert len(caught) == 1
    assert "opt_fftypes" in str(caught[0].message)
    assert (
        "'PeriodicTorsionForce/proper_K' (did you mean "
        "'PeriodicTorsionForce/proper_k'?)" in str(caught[0].message)
    )


def test_a_force_is_not_the_name_of_a_parameter():
    """DMFF labels the leaves, so a transform under ``NonbondedForce`` moves none"""
    with pytest.warns(UserWarning, match="opt_fftypes .*'NonbondedForce'"):
        _build_optimizer(_tree(), ["NonbondedForce"], "adam", [0.1], [0.1])


def test_known_opt_fftypes_build_an_optimizer_without_a_word():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _build_optimizer(
            _tree(), ["NonbondedForce/sigma", "PeriodicTorsionForce/proper_k"],
            "adam", [0.1, 0.1], [0.1, 0.1],
        )


# -- OpenMM calculator -----------------------------------------------------------


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"nonbondedmethod": "pme"}, "Invalid nonbonded method: pme"),
        ({"md_log": "fil"}, "md_log must be one of"),
    ],
)
def test_the_openmm_calculator_refuses_at_construction_what_its_run_refuses(
    setting, message
):
    with pytest.raises(ValueError, match=message):
        OpenMMCalculator("unused.pdb", **setting)
    with pytest.raises(ValueError, match=message):
        MDCalculator("unused.pdb", **setting)


def test_the_openmm_calculator_accepts_what_its_run_accepts():
    for setting in (
        {"nonbondedmethod": "LJPME"},
        # an OpenMM constant is a method too, for this software
        {"nonbondedmethod": app.PME},
        {"md_log": None},
        {"md_log": "FILE"},
    ):
        calculator = OpenMMCalculator("unused.pdb", **setting)
        # kept as given, which is what a checkpoint records
        assert calculator.to_dict().items() >= setting.items()


# -- the trainer: nothing of this waits for an MD --------------------------------


class _MDStarted(Exception):
    """Raised in place of the first MD."""


@pytest.fixture
def make_trainer(monkeypatch):
    """A ThermodynamicTrainer whose MD raises :class:`_MDStarted` instead of running."""
    pytest.importorskip("dmff")
    from imolcraft.trainer import ThermodynamicTrainer

    def make(**options):
        settings = {
            "ffxml_list": [os.path.join(DATA, "supercell_bonds_novsite.xml")],
            "nums_ffxml": [1],
            "pdbfile": PDB,
            "loss_fn": partial(
                loss.loss_thermodynamicperturbation, losstype_distribfn="wrightfactor"
            ),
            "sampling_params": {
                "init_structure": PDB, "ensemble": "nvt", "rcut_nm": 1.2,
                "temperature_K": 233.15, "relax_steps": 100, "prod_steps": 100,
                "nstxout": 20, "neff": 2, "nonbondedmethod": "LJPME",
            },
            "target_params": {"density_gcm3": {"weight": 1.0, "gt": 0.4}},
            "opt_fftypes": ["NonbondedForce/charge"],
            "label": "early",
        }
        settings.update(options)
        trainer = ThermodynamicTrainer(**settings)

        def run_md(idx, state_name):
            make.started.append(trainer.label)
            raise _MDStarted

        monkeypatch.setattr(trainer, "_run_md", run_md)
        return trainer

    #: labels of the trainers whose MD was asked for
    make.started = []
    return make


def test_valid_inputs_reach_the_md(make_trainer, tmp_path):
    rdf = {"C-N": _rdf(_reference(tmp_path / "rdf.txt", 800))}
    trainer = make_trainer(
        target_params={"density_gcm3": {"weight": 1.0, "gt": 0.4}, "rdf": rdf},
        validation_params={"d": {"property": "dself_cm2s", "select": "element C"}},
    )
    with pytest.raises(_MDStarted):
        trainer.setup()
    # nothing is kept from a setup whose MD failed, so that it can be run again
    assert trainer.target_gt == []
    with pytest.raises(_MDStarted):
        trainer.setup()


def test_a_device_openmm_does_not_know_is_refused_before_the_md(make_trainer):
    """Under GROMACS it reached OpenMM only after the MD, for the reweighting"""
    trainer = make_trainer(device="GPU")
    with pytest.raises(ValueError, match="device 'GPU' is not an OpenMM platform"):
        trainer.setup()


def test_a_missing_reference_is_refused_before_the_md(make_trainer):
    trainer = make_trainer(target_params={"rdf": {"C-N": _rdf("no_such.txt")}})
    with pytest.raises(FileNotFoundError, match="target rdf: C-N"):
        trainer.setup()


def test_a_scalar_reference_that_is_no_number_is_refused_before_the_md(make_trainer):
    trainer = make_trainer(target_params={"density_gcm3": {"weight": 1.0, "gt": None}})
    with pytest.raises(ValueError, match="target density_gcm3: gt = None is not"):
        trainer.setup()


def test_a_wrong_validation_block_is_refused_before_the_md(make_trainer):
    trainer = make_trainer(
        validation_params={"d": {"property": "dself_cm2s", "select": "element Li"}}
    )
    with pytest.raises(ValueError, match="validation target d: select = 'element Li'"):
        trainer.setup()


def test_an_unknown_distribution_loss_is_refused_before_the_md(make_trainer, tmp_path):
    typo = partial(
        loss.loss_thermodynamicperturbation, losstype_distribfn="wrigthfactor"
    )
    rdf = {"C-N": _rdf(_reference(tmp_path / "rdf.txt", 800))}
    trainer = make_trainer(loss_fn=typo, target_params={"rdf": rdf})
    with pytest.raises(ValueError, match="Unknown losstype_distribfn: 'wrigthfactor'"):
        trainer.setup()
    # with scalar targets alone the name is never read, and such a run worked
    trainer = make_trainer(loss_fn=typo, label="early_scalar")
    with pytest.raises(_MDStarted):
        trainer.setup()


def test_a_section_without_a_block_holds_no_distribution(make_trainer):
    """With nothing to compare the name is never read, and such a run worked"""
    typo = partial(
        loss.loss_thermodynamicperturbation, losstype_distribfn="wrigthfactor"
    )
    targets = {"density_gcm3": {"weight": 1.0, "gt": 0.4}, "rdf": {}, "adf": {}}
    trainer = make_trainer(loss_fn=typo, target_params=targets)
    with pytest.raises(_MDStarted):
        trainer.setup()


@pytest.mark.parametrize(
    "options",
    [
        # a scalar without a reference is not scored, so its metric is not read
        {"validation_params": {"rho": {"property": "density_gcm3", "metric": "diff"}}},
        {"validation_params": {"rho": {"property": "density_gcm3", "metric": "nope"}}},
        # the loss skips a name it does not know
        {"target_params": {"density_gcm3": {"weight": 1.0, "gt": 0.4}, "note": {}}},
        # float() takes a number written as a string
        {"target_params": {"density_gcm3": {"weight": "1.0", "gt": "0.4"}},
         "validation_params": {"rho": {"property": "density_gcm3", "gt": "0.4"}}},
    ],
)
def test_what_ran_before_the_checks_still_reaches_the_md(make_trainer, options):
    trainer = make_trainer(**options)
    with pytest.raises(_MDStarted):
        trainer.setup()


def test_a_validated_rdf_without_its_element_still_reaches_the_md(
    make_trainer, tmp_path
):
    """Its record is NaN, but the fit never read it"""
    rdf = {"property": "rdf", "elem1": "C", "elem2": "Li", "rcut12_A": 8.0,
           "gt": _reference(tmp_path / "rdf.txt", 800)}
    trainer = make_trainer(validation_params={"g": rdf})
    with pytest.warns(UserWarning, match="validation target g: elem2 = 'Li'"):
        with pytest.raises(_MDStarted):
            trainer.setup()


@pytest.mark.parametrize(
    "options, error",
    [
        ({"target_params": {"density_gcm3": {"weight": "BAD", "gt": 0.4}}}, ValueError),
        ({"target_params": {"density_gcm3": {"weight": "nan", "gt": 0.4}}}, ValueError),
        ({"target_params": {"adf": {"x": {"elem1": "C", "elem2": "N", "elem3": "C",
                                          "rcut12_A": 2.0, "weight": 1.0,
                                          "gt": "unused.txt"}}}}, KeyError),
        ({"validation_params": {"d": {"property": "dself_cm2s",
                                      "select": "element C", "step": 0}}}, ValueError),
    ],
)
def test_the_check_alone_refuses_what_setup_refuses(make_trainer, options, error):
    """A SumTrainer checks its second half with nothing but this, before any MD"""
    trainer = make_trainer(**options)
    with pytest.raises(error):
        trainer._check_inputs()
    with pytest.raises(error):
        trainer.setup()
    assert make_trainer.started == []


def test_a_loss_function_of_ones_own_gets_its_targets_unjudged(make_trainer, tmp_path):
    """
    What the standard loss cannot compute with, another may: a weight it never
    reads, a reference on a grid of its own. Such a run went through before.
    """
    targets = {
        "density_gcm3": {"weight": "nan", "gt": 0},
        "rdf": {"C-N": _rdf(_reference(tmp_path / "coarse.txt", 80))},
    }
    own = make_trainer(loss_fn=lambda *args, **kwargs: 0.0, target_params=targets)
    with pytest.raises(_MDStarted):
        own.setup()
    # the same targets under the standard loss, whose value would be NaN
    standard = make_trainer(target_params=targets, label="early_standard")
    with pytest.raises(ValueError, match="target density_gcm3: weight = 'nan'"):
        standard.setup()
    assert make_trainer.started == ["early"]


def test_a_reference_given_as_an_open_file_is_still_there_for_setup(make_trainer):
    """It can be read once, and that read is the one setup() makes after the MD"""
    stream = io.StringIO(_lines(800))
    trainer = make_trainer(target_params={"rdf": {"C-N": _rdf(stream)}})
    with pytest.raises(_MDStarted):
        trainer.setup()
    assert stream.tell() == 0


def test_a_sum_trainer_finds_a_mistake_in_its_second_half_before_any_md(make_trainer):
    """It used to surface when the second half was set up, after the MD of the first"""
    first = make_trainer(label="half1")
    second = make_trainer(
        label="half2", target_params={"density_gcm3": {"weight": "BAD", "gt": 0.4}}
    )
    joint = SumTrainer(first, second, opt_fftypes=["NonbondedForce/charge"])
    with pytest.raises(ValueError, match="target density_gcm3: weight = 'BAD'"):
        joint.setup()
    assert make_trainer.started == []

    # with both halves right, the first one samples
    second.target_params = [{"density_gcm3": {"weight": 1.0, "gt": 0.4}}]
    with pytest.raises(_MDStarted):
        joint.setup()
    assert make_trainer.started == ["half1"]


def test_a_trainer_rebuilt_from_a_checkpoint_is_not_checked_until_it_is_set_up(
    make_trainer,
):
    """
    from_checkpoint(setup=False) builds one to look at, on a machine without
    the device and in a directory without the references of the run.
    """
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = make_trainer(
        device="GPU",
        target_params={"rdf": {"C-N": _rdf("no_such.txt")}},
        loss_fn=partial(loss.loss_thermodynamicperturbation, losstype_distribfn="x"),
    )
    trainer.opt_state = None
    trainer.write_checkpoint(1)

    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_early.pkl", setup=False
    )
    assert restored.device == "GPU"
    assert restored.target_params == trainer.target_params
    # setting it up is what asks for them
    with pytest.raises(ValueError, match="device 'GPU' is not an OpenMM platform"):
        restored.setup()
    with pytest.raises(ValueError, match="device 'GPU' is not an OpenMM platform"):
        ThermodynamicTrainer.from_checkpoint("train_state_early.pkl")


def test_a_sum_trainer_checks_both_halves_before_it_sets_either_up():
    """A mistake in the second must not wait for the MD of the first"""
    calls = []

    class Half:
        def __init__(self, name, error=None):
            self.name, self.error = name, error

        def _check_inputs(self):
            calls.append(f"check {self.name}")
            if self.error:
                raise self.error

        def setup(self):
            calls.append(f"setup {self.name}")

    trainer = object.__new__(SumTrainer)
    trainer.trainer1, trainer.trainer2 = Half("1"), Half("2")
    trainer.opt_state = "restored"
    trainer.setup()
    assert calls == ["check 1", "check 2", "setup 1", "setup 2"]

    calls.clear()
    trainer.trainer2 = Half("2", ValueError("wrong"))
    with pytest.raises(ValueError, match="wrong"):
        trainer.setup()
    assert calls == ["check 1", "check 2"]
