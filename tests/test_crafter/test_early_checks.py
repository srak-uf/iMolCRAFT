"""
The settings of the Crafter are checked when the YAML file is read

A value its step can never work with used to surface after the QM
calculations of prep(): the charge settings once the geometries were
optimized, the force field and the structure in build(). It is refused now. A
setting that works, but probably not as it was meant, is read with a warning.
The changelog lists the kinds of file that ran before and are refused.
"""
import copy
import datetime
import itertools
import os
import shutil
import warnings

import networkx as nx
import pytest
import yaml
from ase import Atoms
from ase.io import read, write

from imolcraft.calculator.charge import ChargeCalculator, Psi4ChargeCalculator
from imolcraft.crafter import molinfo
from imolcraft.crafter.ffxml import resolve_ion_ffxml
from imolcraft.crafter.molinfo import Crafter

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

#: A complete file of each kind; the misplaced level of theory of the test
#: YAML is left out so that it reads without a warning.
CRYSTAL = {
    "geoopt": {"software": "psi4", "method": "wb97xd", "basis": "6-311+g(2d,p)"},
    "charge": {"type": "resp", "software": "psi4"},
    "forcefield": {
        "fftype": "gaff-2.11",
        "iontype": "amber/ions/ionsff99_tip3p.xml",
        "charge_scale_ion": 0.8,
    },
    "structure": {"type": "crystal", "cif": "LiBH4.cif", "repeat": [1, 1, 2]},
}
#: One methane to two waters; with the default pair, cell / density, the box
#: holds 27 and 54 of them
LIQUID = {
    **CRYSTAL,
    "structure": {
        "type": "liquid",
        "molecules": ["CH4.pdb", "H2O.pdb"],
        "nmols": [1, 2],
        "density_kgm3": 300,
        "cell_A": [20, 20, 20],
    },
}

#: Stands for a key taken out of the file
ABSENT = object()


def _write(tmp_path, base, edits=()):
    """
    The YAML file of ``base`` with ``(section, key, value)`` edits applied,
    next to the structure files it names

    A key of None replaces the whole section.
    """
    data = copy.deepcopy(base)
    for section, key, value in edits:
        if key is None:
            data[section] = value
        elif value is ABSENT:
            data[section].pop(key, None)
        else:
            data[section][key] = value
    os.makedirs(tmp_path, exist_ok=True)
    shutil.copy(os.path.join(DATA_DIR, "LiBH4.cif"), tmp_path / "LiBH4.cif")
    methane = Atoms("CH4", [(-1.397, 1.740, 0.0), (-1.041, 0.731, 0.0),
                            (-1.041, 2.244, 0.874), (-1.041, 2.244, -0.874),
                            (-2.467, 1.740, 0.0)])
    write(str(tmp_path / "CH4.pdb"), methane)
    water = Atoms("OH2", [(0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)])
    write(str(tmp_path / "H2O.pdb"), water)
    yml = tmp_path / "crafter.yml"
    yml.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(yml)


def _load(tmp_path, base, edits=()):
    """The Crafter of the edited file, which has to read without a warning"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return Crafter(_write(tmp_path, base, edits))


def _load_warned(tmp_path, base, edits, message):
    """The Crafter of the edited file, which has to read with this warning"""
    yml = _write(tmp_path, base, edits)
    with pytest.warns(UserWarning, match=message) as record:
        crafter = Crafter(yml)
    assert len(record) == 1, [str(warning.message) for warning in record]
    return crafter


def _edit_structure(**values):
    return [("structure", key, value) for key, value in values.items()]


def _box(crafter):
    """Pack the liquid: the numbers of methane and water, and the box lengths"""
    crafter._build_liquid_pdb()
    box = read("supercell.pdb")
    symbols = box.get_chemical_symbols()
    return (symbols.count("C"), symbols.count("O")), box.cell.lengths().tolist()


def _supercell_size(crafter):
    """Read the crystal and repeat it, as prep() and build() do"""
    crafter.from_crystal(crafter.structure["cif"])
    return crafter._build_crystal_pdb().topology.getNumAtoms()


# ----------------------------------------------------------------------
# what is refused: a value its step could never work with
# ----------------------------------------------------------------------
@pytest.mark.parametrize("edits, message", [
    # the charge settings were first read after the geometry optimizations
    ([("charge", "type", "am1-bcc")],
     r"charge.type is 'am1-bcc'; valid values are 'resp', 'am1bcc'"),
    # left out it is resp, but None was looked up as a type, and failed
    ([("charge", "type", None)], r"charge.type is None; valid values"),
    ([("charge", "type", "am1bcc")],
     r"charge.type is 'am1bcc' with charge.software 'psi4'"),
    # failed at the top of prep(), with "Unknown software"
    ([("geoopt", "software", "gaussian")],
     r"geoopt.software is 'gaussian'; valid values are 'g16', 'psi4'"),
    # the force field settings were first read in build()
    ([("forcefield", "fftype", "gaff2")],
     r"forcefield.fftype is 'gaff2'; valid values are 'gaff-1.4', .*'gaff-2.11'"),
    # GAFFilTemplateGenerator has no parameters for it, whatever its parent has
    ([("forcefield", "fftype", "gaff-2.2.20")], r"forcefield.fftype is 'gaff-2.2.20'"),
    ([("forcefield", "charge_scale_ion", "0.8x")],
     r"forcefield.charge_scale_ion is '0.8x'; it takes one number"),
    # NumPy stretched a list of one number over the charges of a cation
    ([("forcefield", "charge_scale_ion", [0.8])],
     r"forcefield.charge_scale_ion is \[0.8\]; it takes one number"),
    ([("forcefield", "charge_scale_neutral", [1.0])],
     r"forcefield.charge_scale_neutral is \[1.0\]"),
    # scaled the charges of every ion to zero
    ([("forcefield", "charge_scale_ion", False)], r"charge_scale_ion is False"),
    ([("forcefield", "charge_scale_neutral", True)], r"charge_scale_neutral is True"),
    ([("forcefield", "charge_scale_ion", float("inf"))], r"charge_scale_ion is inf"),
    ([("forcefield", "charge_scale_ion", float("nan"))], r"charge_scale_ion is nan"),
    # too large for a float: the check itself stopped on it, with OverflowError
    ([("forcefield", "charge_scale_ion", 10**310)], r"charge_scale_ion is 10+; it takes"),
    # prep() read no structure for it and build() built none
    ([("structure", "type", "cristal")],
     r"structure.type is 'cristal'; valid values are 'crystal', 'liquid'"),
    # not hashable
    ([("structure", "type", ["crystal"])], r"structure.type is \['crystal'\]"),
    ([("structure", "type", ABSENT)], r"structure.type is None"),
    ([("structure", None, None)], r"structure.type is None"),
    ([("structure", None, {})], r"structure.type is None"),
    ([("structure", "cif", 3)], r"structure.cif is 3; it takes the path"),
    ([("structure", "repeat", [2, 2])],
     r"structure.repeat is \[2, 2\]; it takes a positive integer or three of them"),
    # left out it is [1, 1, 1], but None is handed to ASE, which cannot repeat
    ([("structure", "repeat", None)], r"structure.repeat is None"),
    ([("structure", "repeat", [1, 1, 2.0])], r"structure.repeat is \[1, 1, 2.0\]"),
    ([("structure", "repeat", 2.0)], r"structure.repeat is 2.0"),
    ([("structure", "repeat", ["2", "2", "2"])], r"structure.repeat is \['2', '2', '2'\]"),
    ([("structure", "repeat", "2")], r"structure.repeat is '2'"),
    # an empty supercell
    ([("structure", "repeat", [1, 0, 1])], r"structure.repeat is \[1, 0, 1\]"),
    ([("structure", "repeat", 0)], r"structure.repeat is 0"),
    ([("structure", "repeat", [True, True, 2])], r"structure.repeat is \[True, True, 2\]"),
    ([("structure", "repeat", True)], r"structure.repeat is True"),
])
def test_a_value_that_cannot_work_is_refused(tmp_path, edits, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, CRYSTAL, edits)


@pytest.mark.parametrize("edits, message", [
    # pdb2packmol refuses the word, in build()
    (_edit_structure(fixed_property="volume"),
     r"structure.fixed_property is 'volume'; valid values are 'nmols', 'cell', 'density'"),
    (_edit_structure(priority_property="nmols"),
     r"structure.priority_property is 'nmols'; valid values are 'cell', 'density'"),
    (_edit_structure(priority_property=["cell"]), r"priority_property is \['cell'\]"),
    (_edit_structure(fixed_property=None), r"structure.fixed_property is None"),
    (_edit_structure(molecules="CH4.pdb"),
     r"structure.molecules is 'CH4.pdb'; it takes a list of PDB files"),
    # packed a box that holds no molecule
    (_edit_structure(molecules=[]), r"structure.molecules is \[\]"),
    (_edit_structure(molecules={}), r"structure.molecules is \{\}"),
    (_edit_structure(molecules=7), r"structure.molecules is 7"),
    # the path lookup answered with a TypeError
    (_edit_structure(molecules=[None, "H2O.pdb"]),
     r"structure.molecules\[0\] is None; it takes the path of a PDB file"),
    (_edit_structure(molecules=["CH4.pdb", 7]), r"structure.molecules\[1\] is 7"),
    # prep() reads one number per species
    (_edit_structure(nmols=[1]),
     r"structure.nmols is \[1\]; it takes one positive whole number for each "
     r"of the 2 structure.molecules"),
    (_edit_structure(nmols=12), r"structure.nmols is 12"),
    # a mapping is read by index, and has to answer every one
    (_edit_structure(nmols={0: 1}), r"structure.nmols is \{0: 1\}; it takes one positive"),
    (_edit_structure(nmols={"0": 1, "1": 2}), r"structure.nmols is \{'0': 1, '1': 2\}"),
    (_edit_structure(nmols={0: 1, 1: True}), r"structure.nmols is \{0: 1, 1: True\}"),
    (_edit_structure(nmols="12"), r"structure.nmols is '12'"),
    # int() would cut the fraction off
    (_edit_structure(nmols=[1, 2.5]), r"structure.nmols is \[1, 2.5\]"),
    (_edit_structure(nmols=[1, "two"]), r"structure.nmols is \[1, 'two'\]"),
    (_edit_structure(nmols=[1, "2.0"]), r"structure.nmols is \[1, '2.0'\]"),
    # packmol refuses a species it is to place no molecule of
    (_edit_structure(nmols=[0, 2]), r"structure.nmols is \[0, 2\]"),
    (_edit_structure(nmols=[1, -2]), r"structure.nmols is \[1, -2\]"),
    # "number True" in the input of packmol
    (_edit_structure(nmols=[True, 2]), r"structure.nmols is \[True, 2\]"),
    # with the numbers derived, the ratio is reduced with every entry
    (_edit_structure(nmols=[1, 2, "x"]), r"structure.nmols is \[1, 2, 'x'\]"),
    (_edit_structure(cell_A=[20, 20]),
     r"structure.cell_A is \[20, 20\]; it takes three positive box lengths in "
     r"angstrom, e.g. \[40, 40, 40\] \(the three angles of the cell, in degrees, "
     r"may follow them\)"),
    (_edit_structure(cell_A=20), r"structure.cell_A is 20"),
    # ASE reads three numbers or six, and packmol no matrix
    (_edit_structure(cell_A=[20, 20, 20, 90]), r"structure.cell_A is \[20, 20, 20, 90\]"),
    (_edit_structure(cell_A=[20] * 7), r"structure.cell_A is \[20, 20, 20, 20, 20, 20, 20\]"),
    (_edit_structure(cell_A=[[20, 0, 0], [0, 20, 0], [0, 0, 20]]), r"structure.cell_A is \[\[20"),
    (_edit_structure(cell_A={0: 20, 1: 20, 2: 20}), r"structure.cell_A is \{0: 20"),
    (_edit_structure(cell_A=[20, 20, 20, 90, 90, None]), r"cell_A is \[20, 20, 20, 90, 90, None\]"),
    # an angle of one degree
    (_edit_structure(cell_A=[20, 20, 20, 90, 90, True]), r"cell_A is \[20, 20, 20, 90, 90, True\]"),
    # too large for a float: the check itself stopped on these, with OverflowError
    (_edit_structure(cell_A=[20, 20, 10**310]), r"structure.cell_A is \[20, 20, 10+\]"),
    (_edit_structure(density_kgm3=10**310),
     r"structure.density_kgm3 is 10+; it takes a positive number"),
    (_edit_structure(cell_A=[20, 20, -20]), r"structure.cell_A is \[20, 20, -20\]"),
    (_edit_structure(cell_A=[20, 20, 0]), r"structure.cell_A is \[20, 20, 0\]"),
    (_edit_structure(cell_A=[20, 20, float("inf")]), r"structure.cell_A is \[20, 20, inf\]"),
    (_edit_structure(cell_A=[True, True, True]), r"structure.cell_A is \[True, True, True\]"),
    # the numbers are derived from the box, which cannot be text for that
    (_edit_structure(cell_A=["20", "20", "20"]), r"structure.cell_A is \['20', '20', '20'\]"),
    # written into the input of packmol, which cannot read it
    (_edit_structure(fixed_property="nmols", priority_property="cell",
                     cell_A=["a", "b", "c"]), r"structure.cell_A is \['a', 'b', 'c'\]"),
    (_edit_structure(fixed_property="nmols", priority_property="cell",
                     cell_A=[20, 20, "1e400"]), r"structure.cell_A is \[20, 20, '1e400'\]"),
    # YAML reads 1e3 without a dot as a string
    (_edit_structure(density_kgm3="1e3"),
     r"structure.density_kgm3 is '1e3'; it takes a positive number"),
    (_edit_structure(density_kgm3=0), r"structure.density_kgm3 is 0"),
    (_edit_structure(density_kgm3=float("inf")), r"structure.density_kgm3 is inf"),
    (_edit_structure(density_kgm3=float("nan")), r"structure.density_kgm3 is nan"),
    (_edit_structure(density_kgm3=True), r"structure.density_kgm3 is True"),
])
def test_a_value_of_a_liquid_that_cannot_work_is_refused(tmp_path, edits, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, LIQUID, edits)


@pytest.mark.parametrize("base, edits, message", [
    (CRYSTAL, [("structure", "cif", ABSENT)],
     r"Missing cif in the structure section \(type crystal\)"),
    (CRYSTAL, [("structure", "cif", None)], r"Missing cif"),
    (LIQUID, [("structure", "nmols", ABSENT)], r"Missing nmols"),
    (LIQUID, [("structure", "molecules", ABSENT)],
     r"Missing molecules in the structure section \(type liquid\)"),
    (LIQUID, [("structure", "nmols", None), ("structure", "molecules", None)],
     r"Missing molecules, nmols"),
])
def test_a_key_prep_needs_is_asked_for(tmp_path, base, edits, message):
    with pytest.raises(KeyError, match=message):
        _load(tmp_path, base, edits)


# ----------------------------------------------------------------------
# what is read with a warning, and what the steps then make of it
# ----------------------------------------------------------------------
ETHANE = Atoms("C2H6", positions=[
    [0.0, 0.0, 0.0], [1.54, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89],
    [-0.36, -0.51, -0.89], [1.90, -1.03, 0.0], [1.90, 0.51, 0.89], [1.90, 0.51, -0.89],
])


@pytest.fixture
def programs_run(monkeypatch):
    """The programs the charge calculators would start, in place of their runs"""
    ran = []

    def stand_in(program):
        def run(self):
            ran.append(program)
            self.mol2file = "none.mol2"
            return [0.0] * len(ETHANE)
        return run

    monkeypatch.setattr(ChargeCalculator, "_get_resp", stand_in("Gaussian"))
    monkeypatch.setattr(ChargeCalculator, "_get_am1bcc", stand_in("antechamber"))
    monkeypatch.setattr(Psi4ChargeCalculator, "_get_resp", stand_in("Psi4"))
    return ran


@pytest.mark.parametrize("charge_type, software, warned, program", [
    # any name but psi4 ran Gaussian for RESP without a word
    ("resp", "Psi4", True, "Gaussian"),
    ("resp", "gaussian", True, "Gaussian"),
    (ABSENT, "gaussian", True, "Gaussian"),
    ("resp", 3, True, "Gaussian"),
    # the default: left out or left empty
    ("resp", ABSENT, False, "Gaussian"),
    (ABSENT, None, False, "Gaussian"),
    ("resp", "g16", False, "Gaussian"),
    ("resp", "psi4", False, "Psi4"),
    # AM1-BCC is antechamber alone, whatever the software is called
    ("am1bcc", "gaussian", False, "antechamber"),
    ("am1bcc", 3, False, "antechamber"),
    ("am1bcc", "g16", False, "antechamber"),
    ("am1bcc", ABSENT, False, "antechamber"),
])
def test_the_warning_about_the_charge_program_says_what_is_run(
    tmp_path, programs_run, charge_type, software, warned, program
):
    edits = [("charge", "type", charge_type), ("charge", "software", software)]
    if warned:
        message = (
            rf"charge.software is {software!r}: Gaussian is run for the RESP fit, "
            r"as for every name but 'psi4'. The name of Gaussian is 'g16'"
        )
        crafter = _load_warned(tmp_path, CRYSTAL, edits, message)
    else:
        crafter = _load(tmp_path, CRYSTAL, edits)

    crafter.append_fromAtomsList([ETHANE.copy()], "E")
    crafter.mol_info["E"]["netcharge"] = 0
    crafter.get_partial_charges(**crafter.params_charge)
    assert programs_run == [program]


def test_am1bcc_cannot_be_run_from_psi4(tmp_path, programs_run):
    """What the refusal of the pair saves: the calculator of Psi4 fits RESP only"""
    with pytest.raises(ValueError, match="charge.type is 'am1bcc' with charge.software 'psi4'"):
        _load(tmp_path, CRYSTAL, [("charge", "type", "am1bcc")])

    crafter = Crafter()
    crafter.append_fromAtomsList([ETHANE.copy()], "E")
    crafter.mol_info["E"]["netcharge"] = 0
    with pytest.raises(ValueError, match="Supported types are: resp"):
        crafter.get_partial_charges(type="am1bcc", software="psi4")
    assert programs_run == []


@pytest.mark.parametrize("edits", [
    [("geoopt", "software", ABSENT)],
    # read like a key that is left out
    [("geoopt", "software", None)],
    # an empty mapping is a mapping
    [("geoopt", None, {})],
])
def test_a_geoopt_section_without_its_program_is_reported(tmp_path, edits):
    """prep() stops on it, at once; prep(do_opt=False) never reads it"""
    message = r"geoopt.software is not set: prep\(\) needs it, 'g16' or 'psi4'"
    crafter = _load_warned(tmp_path, CRYSTAL, edits, message)
    with pytest.raises(ValueError, match="Unknown software: None"):
        crafter.get_optstructure(**crafter.params_geoopt)


@pytest.mark.parametrize("edits", [
    [("forcefield", "fftype", ABSENT)],
    [("forcefield", "fftype", None)],
    [("forcefield", None, {})],
])
def test_a_force_field_section_without_fftype_is_reported(tmp_path, edits):
    """Only build() and get_ffxml() read it: prep() works without"""
    message = r"forcefield.fftype is not set: build\(\) and get_ffxml\(\) need it"
    crafter = _load_warned(tmp_path, CRYSTAL, edits, message)
    with pytest.raises((KeyError, AttributeError)):
        crafter._make_fftemplate_generator([])


@pytest.mark.parametrize("iontype", ["Madrit", 3, ".", "", "no/such/file.xml"])
def test_an_ion_force_field_that_is_not_found_is_reported(tmp_path, iontype):
    """It is read for a monatomic ion only, which the file does not tell of"""
    message = r"forcefield.iontype is .*: neither a bundled ion force field " \
              r"\(gmanr, madrid, wu-wick, smm; case is ignored\) nor an XML file"
    crafter = _load_warned(tmp_path, CRYSTAL, [("forcefield", "iontype", iontype)], message)
    assert crafter.params_ff["iontype"] == iontype


@pytest.mark.parametrize("iontype", [
    ABSENT, None, "Madrid", "WU-WICK", "amber/ions/ionsff99_tip3p.xml", "my_ions.xml",
])
def test_an_ion_force_field_that_is_found_is_read(tmp_path, iontype):
    """A name whatever its case, a file of openmmforcefields, a file given"""
    (tmp_path / "my_ions.xml").touch()
    crafter = _load(tmp_path, CRYSTAL, [("forcefield", "iontype", iontype)])
    assert os.path.isfile(resolve_ion_ffxml(crafter.params_ff.get("iontype"), "Li"))


@pytest.mark.parametrize("fixed, priority", [("cell", "cell"), ("density", "density")])
def test_a_pair_that_is_not_implemented_packs_the_numbers_as_they_stand(
    tmp_path, fixed, priority
):
    """It did so without a word, and without honouring the density"""
    message = (
        rf"structure.fixed_property '{fixed}' with structure.priority_property "
        rf"'{priority}' is not one of the pairs that are implemented \(nmols / "
        r"cell, nmols / density, cell / density, density / cell\): build\(\) "
        r"packs the numbers of nmols into cell_A as they stand"
    )
    edits = _edit_structure(fixed_property=fixed, priority_property=priority)
    crafter = _load_warned(tmp_path, LIQUID, edits, message)
    assert _box(crafter) == ((1, 2), [20.0, 20.0, 20.0])


def test_surplus_numbers_of_molecules_are_reported(tmp_path):
    """They stand for no species; the ratio is still reduced with them"""
    message = r"structure.nmols has 3 entries for the 2 structure.molecules"
    edits = _edit_structure(nmols=[2, 4, 3])
    crafter = _load_warned(tmp_path, LIQUID, edits, message)
    (methane, water), _ = _box(crafter)
    assert methane > 2 and water == 2 * methane


def test_surplus_entries_are_not_read_with_the_numbers_as_given(tmp_path):
    """nmols / cell packs the first two and never looks at the third"""
    message = r"structure.nmols has 3 entries"
    edits = _edit_structure(
        fixed_property="nmols", priority_property="cell", nmols=[3, 6, "x"]
    )
    crafter = _load_warned(tmp_path, LIQUID, edits, message)
    assert _box(crafter)[0] == (3, 6)


# ----------------------------------------------------------------------
# the keys build() reads for each pair of properties
# ----------------------------------------------------------------------
#: Every pair of words pdb2packmol takes, with the keys the table says it
#: reads: those of nmols / cell for a pair that is not implemented
PAIRS = [
    (fixed, priority, molinfo.LIQUID_PAIRS.get((fixed, priority), ("cell_A",)))
    for fixed, priority in itertools.product(
        molinfo.FIXED_PROPERTIES, molinfo.PRIORITY_PROPERTIES
    )
]


def _load_pair(tmp_path, fixed, priority, **values):
    """The liquid with this pair and nothing but ``values`` besides the species"""
    edits = _edit_structure(**{
        "fixed_property": fixed, "priority_property": priority,
        "cell_A": ABSENT, "density_kgm3": ABSENT, "nmols": [3, 6], **values,
    })
    yml = _write(tmp_path, LIQUID, edits)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crafter = Crafter(yml)
    return crafter, [str(warning.message) for warning in caught]


@pytest.mark.parametrize("fixed, priority, reads", PAIRS)
def test_build_packs_each_pair_from_the_keys_it_reads(tmp_path, fixed, priority, reads):
    """With the keys of the table, and not one more, packmol builds the box"""
    given = {"cell_A": [20, 20, 20], "density_kgm3": 300}
    crafter, caught = _load_pair(
        tmp_path, fixed, priority, **{key: given[key] for key in reads}
    )
    implemented = (fixed, priority) in molinfo.LIQUID_PAIRS
    assert [("not one of the pairs" in text) for text in caught] == [True] * (not implemented)

    (methane, water), lengths = _box(crafter)
    assert water == 2 * methane
    if "density_kgm3" not in reads or fixed == "nmols":
        # the numbers stand as given
        assert (methane, water) == (3, 6)
    else:
        assert methane > 3
    if fixed == "density" and implemented:
        # the box is rescaled to the density, 20 only to start from
        assert lengths[0] == lengths[1] == lengths[2] != 20.0
    elif "cell_A" in reads:
        assert lengths == [20.0, 20.0, 20.0]
    else:
        # a cubic box of 300 kg/m^3: 16.04 + 2 * 18.02 amu three times over
        assert lengths[0] == pytest.approx((3 * 52.07 * 1.66054 / 300 * 1e3) ** (1 / 3), rel=1e-3)


@pytest.mark.parametrize("fixed, priority, missing", [
    (fixed, priority, key) for fixed, priority, reads in PAIRS for key in reads
])
def test_build_needs_each_key_it_reads(tmp_path, fixed, priority, missing):
    """prep() works without it, so it is reported and build() left to fail"""
    reads = molinfo.LIQUID_PAIRS.get((fixed, priority), ("cell_A",))
    given = {"cell_A": [20, 20, 20], "density_kgm3": 300}
    crafter, caught = _load_pair(
        tmp_path, fixed, priority,
        **{key: given[key] for key in reads if key != missing}
    )
    expected = (
        f"Missing {missing} in the structure section: build() needs "
        f"{', '.join(reads)} for fixed_property '{fixed}' with "
        f"priority_property '{priority}'."
    )
    assert expected in caught
    with pytest.raises(TypeError):
        crafter._build_liquid_pdb()


@pytest.mark.parametrize("fixed, priority, unread", [
    ("nmols", "cell", {"cell_A": [20, 20, 20], "density_kgm3": "unread"}),
    ("nmols", "density", {"density_kgm3": 300, "cell_A": "unread"}),
    ("cell", "cell", {"cell_A": [20, 20, 20], "density_kgm3": ["unread"]}),
])
def test_a_key_the_pair_does_not_read_is_not_checked(tmp_path, fixed, priority, unread):
    """It held anything before, and the box was built"""
    crafter, _ = _load_pair(tmp_path, fixed, priority, **unread)
    assert _box(crafter)[0] == (3, 6)


def test_the_pair_left_out_is_the_default_of_build(tmp_path):
    crafter = _load(tmp_path, LIQUID)
    assert molinfo.DEFAULT_LIQUID_PAIR == ("cell", "density")
    (methane, water), lengths = _box(crafter)
    assert methane > 1 and water == 2 * methane and lengths == [20.0, 20.0, 20.0]


def test_an_unknown_word_is_what_pdb2packmol_refuses(tmp_path):
    """The words of the check are those of the packing, and no other"""
    from imolcraft.crafter.asemol import pdb2packmol

    _write(tmp_path, LIQUID)
    for fixed, priority, unknown in (
        ("volume", "cell", "fixed_property"), ("nmols", "nmols", "priority_property"),
    ):
        assert (fixed in molinfo.FIXED_PROPERTIES) == (unknown != "fixed_property")
        assert (priority in molinfo.PRIORITY_PROPERTIES) == (unknown != "priority_property")
        with pytest.raises(ValueError, match=f"Invalid {unknown}"):
            pdb2packmol(["CH4.pdb", "H2O.pdb"], fixed, priority, [3, 6], cell=[20, 20, 20])


# ----------------------------------------------------------------------
# what is read as it was, and what the steps make of it
# ----------------------------------------------------------------------
@pytest.mark.parametrize("base", [CRYSTAL, LIQUID])
def test_a_complete_file_is_read(tmp_path, base):
    assert _load(tmp_path, base).structure["type"] == base["structure"]["type"]


@pytest.mark.parametrize("repeat, atoms", [
    (ABSENT, 24),
    ([1, 1, 1], 24),
    ([1, 1, 2], 48),
    ([2, 2, 2], 192),
    # ASE repeats one integer along all three axes
    (2, 192),
    (1, 24),
])
def test_the_supercell_is_built_from_every_repeat_that_is_read(tmp_path, repeat, atoms):
    crafter = _load(tmp_path, CRYSTAL, [("structure", "repeat", repeat)])
    assert _supercell_size(crafter) == atoms


@pytest.mark.parametrize("nmols", [
    [3, 6],
    # int() reads these as prep() always did; build() stopped on them
    [3.0, 6.0],
    ["3", "6"],
    [3, "6"],
])
def test_the_numbers_of_molecules_are_read_as_int_reads_them(tmp_path, nmols):
    edits = _edit_structure(fixed_property="nmols", priority_property="cell", nmols=nmols)
    crafter = _load(tmp_path, LIQUID, edits)

    crafter.prep(do_opt=False, do_charge=False)
    assert [info["Nmols"] for info in crafter.mol_info.values()] == [3, 6]
    assert _box(crafter)[0] == (3, 6)


def test_the_ratio_is_read_as_int_reads_it(tmp_path):
    """The numbers are derived: math.gcd stopped on a ratio that was text"""
    plain = _box(_load(tmp_path, LIQUID))[0]
    assert _box(_load(tmp_path, LIQUID, _edit_structure(nmols=["1", 2.0])))[0] == plain


@pytest.mark.parametrize("cell", [
    ["20", "20.0", 20],
    ["20", "20", "20", "90", "90", "90"],
])
def test_a_box_written_in_quotes_is_packed(tmp_path, cell):
    """Where the box is only written into the input of packmol"""
    edits = _edit_structure(fixed_property="nmols", priority_property="cell", cell_A=cell)
    assert _box(_load(tmp_path, LIQUID, edits)) == ((1, 2), [20.0, 20.0, 20.0])


@pytest.mark.parametrize("pair, numbers", [
    # left out, the pair is cell / density: the numbers are derived for the cube
    ({}, (27, 54)),
    ({"fixed_property": "density", "priority_property": "cell"}, (27, 54)),
    ({"fixed_property": "nmols", "priority_property": "cell"}, (1, 2)),
])
@pytest.mark.parametrize("angles", [[90, 90, 90], ["90", "90.0", 90]])
def test_a_box_of_three_lengths_and_three_right_angles_is_packed(
    tmp_path, pair, numbers, angles
):
    """ASE, which sets the cell of the box, reads six numbers as lengths and
    angles, and an angle in quotes as its number, whatever the pair"""
    edits = _edit_structure(cell_A=[20, 20, 20, *angles], **pair)
    packed, lengths = _box(_load(tmp_path, LIQUID, edits))
    assert packed == numbers
    if pair.get("fixed_property") != "density":
        assert lengths == [20.0, 20.0, 20.0]
    assert read("supercell.pdb").cell.angles().tolist() == [90.0, 90.0, 90.0]


def test_a_box_with_other_angles_is_packed_as_the_rectangular_one(tmp_path):
    """The lengths go to packmol and the angles into the cell: as before, now said"""
    message = (
        r"structure.cell_A is \[20, 20, 20, 60, 60, 60\], with angles other than 90 "
        r"degrees: packmol packs the molecules into the rectangular box"
    )
    edits = _edit_structure(cell_A=[20, 20, 20, 60, 60, 60])
    crafter = _load_warned(tmp_path, LIQUID, edits, message)
    packed, lengths = _box(crafter)
    assert packed == (27, 54)
    assert lengths == pytest.approx([20.0, 20.0, 20.0])
    assert read("supercell.pdb").cell.angles() == pytest.approx([60.0, 60.0, 60.0])


@pytest.mark.parametrize("nmols", [
    {0: 3, 1: 6},
    {0: 3.0, 1: "6"},
    {0: 3, 1: 6, 2: 9, "note": "the rest is not read"},
])
@pytest.mark.parametrize("pair, numbers", [
    ({"fixed_property": "nmols", "priority_property": "cell"}, (3, 6)),
    # the ratio: math.gcd was handed the keys of the mapping
    ({}, (27, 54)),
])
def test_a_mapping_of_the_numbers_of_molecules_is_read_by_index(
    tmp_path, nmols, pair, numbers
):
    """As prep() reads it, and as the numbers as given were packed from it"""
    message = r"structure.nmols is a mapping, not a list: its entries 0 to 1 are read"
    crafter = _load_warned(tmp_path, LIQUID, _edit_structure(nmols=nmols, **pair), message)

    crafter.prep(do_opt=False, do_charge=False)
    assert [info["Nmols"] for info in crafter.mol_info.values()] == [3, 6]
    assert _box(crafter)[0] == numbers


@pytest.mark.parametrize("fixed, priority, numbers", [
    ("nmols", "cell", (3, 6)),
    ("nmols", "density", (3, 6)),
    ("cell", "density", (27, 54)),
])
def test_a_mapping_set_by_hand_is_read_by_index(tmp_path, fixed, priority, numbers):
    """build() took the keys of the mapping for the numbers of molecules"""
    _write(tmp_path, LIQUID)
    crafter = Crafter()
    crafter.structure = {
        "type": "liquid", "molecules": ["CH4.pdb", "H2O.pdb"], "nmols": {0: 3, 1: 6},
        "fixed_property": fixed, "priority_property": priority,
        "cell_A": [20, 20, 20], "density_kgm3": 300,
    }
    assert _box(crafter)[0] == numbers


def test_a_mapping_of_the_files_is_read_as_its_keys(tmp_path):
    """from_yaml walks molecules for the files, which a mapping answers with its keys"""
    message = r"structure.molecules is a dict, not a list: the files are read in the order"
    edits = _edit_structure(
        molecules={"CH4.pdb": None, "H2O.pdb": None},
        fixed_property="nmols", priority_property="cell",
    )
    crafter = _load_warned(tmp_path, LIQUID, edits, message)
    assert crafter.structure["molecules"] == ["CH4.pdb", "H2O.pdb"]
    assert _box(crafter)[0] == (1, 2)


@pytest.mark.parametrize("cif", [3, None, ["x"], "no_such.cif", "LiBH4.cif"])
def test_a_cif_left_in_a_liquid_is_not_looked_up(tmp_path, cif):
    """
    It was, whatever the type: a value that is no path stopped the reading
    with a TypeError, and with a file found the molecules were not looked up
    next to the YAML file
    """
    yml = _write(tmp_path / "input", LIQUID, _edit_structure(cif=cif))
    with pytest.warns(UserWarning, match=r"the structure section \(type liquid\): 'cif'"):
        crafter = Crafter(yml)
    assert crafter.structure["cif"] == cif
    assert crafter.structure["molecules"] == [
        os.path.join(str(tmp_path / "input"), name) for name in ("CH4.pdb", "H2O.pdb")
    ]


#: What a YAML file can hold in the place of a value
ODD_VALUES = [
    3, 2.5, "3", True, False, None, ABSENT, [], [3], [3, 3], [3] * 6, [3] * 7,
    [[20, 0, 0], [0, 20, 0], [0, 0, 20]], {0: 3, 1: 3}, {"a": 3}, 10**310, 0, -3,
    float("nan"), float("inf"), "1e400", "", datetime.date(2001, 1, 1), b"3", {"x"},
]


@pytest.mark.parametrize("base, section, key", [
    (CRYSTAL, "geoopt", "software"), (CRYSTAL, "charge", "type"),
    (CRYSTAL, "charge", "software"), (CRYSTAL, "forcefield", "fftype"),
    (CRYSTAL, "forcefield", "iontype"), (CRYSTAL, "forcefield", "charge_scale_ion"),
    (CRYSTAL, "forcefield", "charge_scale_neutral"), (CRYSTAL, "structure", "type"),
    (CRYSTAL, "structure", "cif"), (CRYSTAL, "structure", "repeat"),
    (LIQUID, "structure", "molecules"), (LIQUID, "structure", "nmols"),
    (LIQUID, "structure", "fixed_property"), (LIQUID, "structure", "priority_property"),
    (LIQUID, "structure", "cell_A"), (LIQUID, "structure", "density_kgm3"),
    (LIQUID, "structure", "cif"),
])
def test_a_value_is_read_or_refused_by_name(tmp_path, base, section, key):
    """
    Whatever stands in the place of a value, the file is read or refused with
    the key named. The check of a number stopped on an integer too large for
    a float with an OverflowError, and the lookup of a file on a value that
    is no path with a TypeError
    """
    for value in ODD_VALUES:
        yml = _write(tmp_path, base, [(section, key, value)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                Crafter(yml)
            except (ValueError, KeyError) as error:
                assert key in str(error), (value, error)
            except FileNotFoundError as error:
                # the name of a file, which is not there
                assert isinstance(value, (str, dict, set)), (value, error)


@pytest.mark.parametrize("base, edits", [
    # left out or left empty, each of these has a default
    (CRYSTAL, [("charge", "type", ABSENT)]),
    (CRYSTAL, [("forcefield", "charge_scale_ion", None)]),
    (CRYSTAL, [("forcefield", "charge_scale_ion", 1)]),
    # AM1-BCC runs on the path of g16
    (CRYSTAL, [("charge", "type", "am1bcc"), ("charge", "software", "g16")]),
    (CRYSTAL, [("charge", "type", "am1bcc"), ("charge", "software", ABSENT)]),
    # a section that is not a mapping is not looked into, as before
    (CRYSTAL, [("geoopt", None, None), ("charge", None, "disabled"),
               ("forcefield", None, None)]),
    (CRYSTAL, [("charge", None, {})]),
    (LIQUID, _edit_structure(density_kgm3=1304.5, cell_A=[40.0, 40, 40])),
])
def test_a_setting_that_works_is_read_without_a_word(tmp_path, base, edits):
    _load(tmp_path, base, edits)


def test_the_repository_files_are_read():
    """The checks must refuse none of the files the examples and the tests use"""
    root = os.path.join(DATA_DIR, "..", "..")
    files = [
        os.path.join(DATA_DIR, "craft_params.yml"),
        os.path.join(root, "examples", "crafter", "crystal", "craft_params.yml"),
        os.path.join(root, "examples", "crafter", "liquid", "crafter.yml"),
        os.path.join(root, "examples", "crafter", "pf6", "craft_params.yml"),
    ]
    for filename in files:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert Crafter(filename).structure["type"] in ("crystal", "liquid")
        # the test YAML has its level of theory in the wrong place; no other
        assert [str(w.message) for w in caught if "Unknown keys" not in str(w.message)] == []


def test_a_crafter_put_together_by_hand_is_not_checked(tmp_path):
    """Only from_yaml checks: the attributes are used as they are set"""
    _write(tmp_path, LIQUID)
    crafter = Crafter()
    crafter.params_ff = {"iontype": "Madrit"}
    crafter.structure = {
        "type": "liquid", "molecules": ["CH4.pdb", "H2O.pdb"], "nmols": [3, 6],
        "fixed_property": "cell", "priority_property": "cell", "cell_A": [20, 20, 20],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _box(crafter) == ((3, 6), [20.0, 20.0, 20.0])
    assert not [w for w in caught if "structure." in str(w.message)]


# ----------------------------------------------------------------------
# net charges
# ----------------------------------------------------------------------
def _graph(symbols, bonds=()):
    graph = nx.Graph()
    for index, symbol in enumerate(symbols):
        graph.add_node(index, element=symbol)
    graph.add_edges_from(bonds)
    return graph


@pytest.fixture
def one_li_two_bf4():
    """One Li+ leaves a charge the two BF4, of 41 electrons each, cannot share"""
    crafter = Crafter()
    crafter.append_fromAtomsList(
        [Atoms("Li", positions=[[0.0, 0.0, 0.0]])], "MOL_0", Nmols=1,
        networkX=[_graph(["Li"])],
    )
    bf4 = Atoms("BF4", positions=[
        [0.0, 0.0, 0.0], [0.81, 0.81, 0.81], [-0.81, -0.81, 0.81],
        [-0.81, 0.81, -0.81], [0.81, -0.81, -0.81],
    ])
    crafter.append_fromAtomsList(
        [bf4], "MOL_1", Nmols=2,
        networkX=[_graph("BFFFF", [(0, 1), (0, 2), (0, 3), (0, 4)])],
    )
    return crafter


def test_a_net_charge_that_cannot_be_worked_out_is_named(one_li_two_bf4):
    """It reached RDKit as None, which answered that nc must be an integer"""
    with pytest.raises(ValueError, match=r"The net charge of MOL_1 \(BF4\) could not"):
        one_li_two_bf4.get_rdkitmol()
    assert one_li_two_bf4.mol_info["MOL_0"]["netcharge"] == 1


def test_a_net_charge_set_by_hand_is_kept(one_li_two_bf4):
    """The way out the message names"""
    one_li_two_bf4.mol_info["MOL_0"]["netcharge"] = 1
    one_li_two_bf4.mol_info["MOL_1"]["netcharge"] = -1
    one_li_two_bf4.get_rdkitmol()
    mol = one_li_two_bf4.mol_info["MOL_1"]["rdkit"]["mol"]
    assert sum(atom.GetFormalCharge() for atom in mol.GetAtoms()) == -1
