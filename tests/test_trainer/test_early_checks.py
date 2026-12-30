"""
A wrong trainer setting has to stop the run before the first MD starts, or at
least be reported there, instead of after it or never.
"""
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


def test_scalar_targets_alone_are_not_looked_at():
    """Nothing of them can be judged without a trajectory, the structure included"""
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


def test_a_target_block_without_a_required_key_is_named():
    """A block handed to the trainer as a dict has not been through the parser"""
    block = _rdf("unused.txt")
    del block["rcut12_A"]
    with pytest.raises(KeyError, match="Missing rcut12_A for target rdf: C-N"):
        dmff_utils.check_property_blocks(VS_PDB, {"rdf": {"C-N": block}}, {})


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"fit_range": [0.5, 0.1]}, "validation target d: fit_range must satisfy"),
        ({"fit_range": 0.5}, "validation target d: "),
        ({"msd_type": "xyzz"}, "validation target d: msd_type must be one of"),
        ({"select": "elment C"}, "validation target d: select = 'elment C' is not"),
        ({"select": "element Li"},
         "validation target d: select = 'element Li' matches no atom"),
    ],
)
def test_a_diffusion_block_that_cannot_be_evaluated_is_refused(setting, message):
    block = {"property": "dself_cm2s", "select": "element C", **setting}
    with pytest.raises(ValueError, match=message):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"d": block})


def test_an_empty_selection_reading_the_coordinates_is_only_reported():
    """What it matches in the starting structure says nothing about a frame"""
    block = {"property": "dself_cm2s", "select": "element C and prop z > 1e6"}
    with pytest.warns(
        UserWarning,
        match="validation target d: .*matches no atom .* depends on the coordinates",
    ):
        dmff_utils.check_property_blocks(VS_PDB, {}, {"d": block})


def test_validation_blocks_are_passed_through_the_check_of_the_parser():
    """A block handed to the trainer as a dict has not been through the parser"""
    with pytest.raises(ValueError, match="Invalid metric nope for validation target"):
        dmff_utils.check_property_blocks(
            VS_PDB, {}, {"rho": {"property": "density_gcm3", "gt": 1.0,
                                 "metric": "nope"}}
        )
    # a metric without the reference it measures the distance to was ignored
    with pytest.raises(KeyError, match="Missing gt for validation target rho"):
        dmff_utils.check_property_blocks(
            VS_PDB, {}, {"rho": {"property": "density_gcm3", "metric": "diff"}}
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


def test_a_partial_presetting_an_unknown_distribution_loss_is_refused():
    typo = partial(loss.loss_thermodynamicperturbation, losstype_distribfn="x")
    with pytest.raises(ValueError, match="Unknown losstype_distribfn: 'x'"):
        loss.check_distribution_loss(typo)
    # wrapped once more, the name still shows
    with pytest.raises(ValueError, match="Unknown losstype_distribfn: 'x'"):
        loss.check_distribution_loss(partial(typo, pressure=2.0))


def test_what_cannot_be_read_off_a_loss_function_is_left_to_its_call():
    typo = partial(loss.loss_thermodynamicperturbation, losstype_distribfn="x")
    for loss_fn in (
        loss.loss_thermodynamicperturbation,
        partial(loss.loss_thermodynamicperturbation, losstype_distribfn="jsdivergence"),
        partial(loss.loss_thermodynamicperturbation, pressure=2.0),
        # the outer partial is the one that counts
        partial(typo, losstype_distribfn="wrightfactor"),
        # somebody else's function means something of its own by the name
        partial(lambda *args, **kwargs: 0.0, losstype_distribfn="x"),
        lambda *args, **kwargs: 0.0,
        None,
    ):
        loss.check_distribution_loss(loss_fn)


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
            raise _MDStarted

        monkeypatch.setattr(trainer, "_run_md", run_md)
        return trainer

    return make


def test_valid_inputs_reach_the_md(make_trainer, tmp_path):
    rdf = {"C-N": _rdf(_reference(tmp_path / "rdf.txt", 800))}
    trainer = make_trainer(
        target_params={"density_gcm3": {"weight": 1.0, "gt": 0.4}, "rdf": rdf},
        validation_params={"d": {"property": "dself_cm2s", "select": "element C"}},
    )
    with pytest.raises(_MDStarted):
        trainer.setup()
    # the references are kept only with the MD they go with, so that a setup
    # whose MD failed can be run again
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
    with pytest.raises(TypeError):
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


def test_a_rebuilt_trainer_is_not_checked_until_it_is_set_up(make_trainer):
    """from_checkpoint(setup=False) builds one to look at, wherever it runs"""
    make_trainer(
        device="GPU",
        target_params={"rdf": {"C-N": _rdf("no_such.txt")}},
        loss_fn=partial(loss.loss_thermodynamicperturbation, losstype_distribfn="x"),
    )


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
