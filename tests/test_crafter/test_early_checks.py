"""
A setting the Crafter cannot work with is refused when the YAML file is read

Each of these used to surface after the QM calculations of prep(): the charge
settings once the geometries were optimized, the force field and the structure
in build().
"""
import copy
import os
import warnings

import networkx as nx
import pytest
import yaml
from ase import Atoms

from imolcraft.crafter import molinfo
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
    "structure": {"type": "crystal", "cif": "structure.cif", "repeat": [1, 1, 2]},
}
LIQUID = {
    **CRYSTAL,
    "structure": {
        "type": "liquid",
        "molecules": ["Li.pdb", "BF4.pdb", "SL.pdb"],
        "nmols": [1, 1, 10],
        "density_kgm3": 1304,
        "cell_A": [40, 40, 40],
    },
}

#: Stands for a key taken out of the file
ABSENT = object()


def _load(tmp_path, base, edits=()):
    """A Crafter of ``base`` with ``(section, key, value)`` edits applied"""
    data = copy.deepcopy(base)
    for section, key, value in edits:
        if key is None:
            data[section] = value
        elif value is ABSENT:
            del data[section][key]
        else:
            data[section][key] = value
    for name in ("structure.cif", "Li.pdb", "BF4.pdb", "SL.pdb"):
        (tmp_path / name).touch()
    yml = tmp_path / "crafter.yml"
    yml.write_text(yaml.safe_dump(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return Crafter(str(yml))


@pytest.mark.parametrize("base", [CRYSTAL, LIQUID])
def test_a_complete_file_is_read(tmp_path, base):
    assert _load(tmp_path, base).structure["type"] == base["structure"]["type"]


@pytest.mark.parametrize("edits, message", [
    # the charge settings were first read after the geometry optimizations
    ([("charge", "type", "am1-bcc")],
     r"charge.type is 'am1-bcc'; valid values are 'resp', 'am1bcc'"),
    # anything but psi4 ran Gaussian without a word
    ([("charge", "software", "Psi4")],
     r"charge.software is 'Psi4'; valid values are 'g16', 'psi4'"),
    ([("charge", "type", "am1bcc")],
     r"charge.type is 'am1bcc' with charge.software 'psi4'"),
    ([("geoopt", "software", "gaussian")],
     r"geoopt.software is 'gaussian'; valid values are 'g16', 'psi4'"),
    # the force field settings were first read in build()
    ([("forcefield", "fftype", "gaff2")],
     r"forcefield.fftype is 'gaff2'; valid values are 'gaff-1.4', .*'gaff-2.11'"),
    # GAFFilTemplateGenerator has no parameters for it, whatever its parent has
    ([("forcefield", "fftype", "gaff-2.2.20")], r"forcefield.fftype is 'gaff-2.2.20'"),
    ([("forcefield", "iontype", "Madrit")],
     r"forcefield.iontype is 'Madrit': neither a bundled ion force field "
     r"\(gmanr, madrid, wu-wick, smm; case is ignored\) nor an XML file"),
    ([("forcefield", "iontype", 3)], r"forcefield.iontype is 3"),
    ([("forcefield", "charge_scale_ion", "0.8x")],
     r"forcefield.charge_scale_ion is '0.8x'; it takes a number"),
    ([("forcefield", "charge_scale_neutral", [1.0])],
     r"forcefield.charge_scale_neutral is \[1.0\]"),
    # prep() read no structure for it and build() built none
    ([("structure", "type", "cristal")],
     r"structure.type is 'cristal'; valid values are 'crystal', 'liquid'"),
    # not hashable
    ([("structure", "type", ["crystal"])], r"structure.type is \['crystal'\]"),
    ([("structure", "type", ABSENT)], r"structure.type is None"),
    ([("structure", None, None)], r"structure.type is None"),
    ([("structure", "repeat", [2, 2])],
     r"structure.repeat is \[2, 2\]; it takes three positive integers"),
    ([("structure", "repeat", 2)], r"structure.repeat is 2"),
    ([("structure", "repeat", [1, 1, 2.0])], r"structure.repeat is \[1, 1, 2.0\]"),
    ([("structure", "repeat", [1, 0, 1])], r"structure.repeat is \[1, 0, 1\]"),
])
def test_a_wrong_value_is_refused(tmp_path, edits, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, CRYSTAL, edits)


@pytest.mark.parametrize("edits, message", [
    # nmols is a ratio there and the density is not honoured, yet the numbers
    # were packed as they stood
    ([("structure", "fixed_property", "cell"), ("structure", "priority_property", "cell")],
     r"structure.fixed_property 'cell' with structure.priority_property 'cell' "
     r"is not implemented; the pairs are nmols / cell, nmols / density, "
     r"cell / density, density / cell. Left out, they are cell / density"),
    # the priority is left at its default, density
    ([("structure", "fixed_property", "density")],
     r"fixed_property 'density' with structure.priority_property 'density'"),
    ([("structure", "fixed_property", "volume")], r"fixed_property 'volume'"),
    ([("structure", "priority_property", ["cell"])], r"priority_property \['cell'\]"),
    ([("structure", "molecules", "Li.pdb")],
     r"structure.molecules is 'Li.pdb'; it takes a list of PDB files"),
    ([("structure", "molecules", [])], r"structure.molecules is \[\]"),
    ([("structure", "nmols", [1, 1])],
     r"structure.nmols is \[1, 1\]; it takes one positive integer for each of "
     r"the 3 structure.molecules"),
    # math.gcd and range refuse a float, in build()
    ([("structure", "nmols", [1, 1, 10.0])], r"structure.nmols is \[1, 1, 10.0\]"),
    # packmol refuses a species it is to place no molecule of
    ([("structure", "nmols", [1, 0, 10])], r"structure.nmols is \[1, 0, 10\]"),
    ([("structure", "nmols", 12)], r"structure.nmols is 12"),
    ([("structure", "cell_A", [40, 40])],
     r"structure.cell_A is \[40, 40\]; it takes three positive box lengths"),
    ([("structure", "cell_A", 40)], r"structure.cell_A is 40"),
    ([("structure", "cell_A", [40, 40, -40])], r"structure.cell_A is \[40, 40, -40\]"),
    # YAML reads 1e3 without a dot as a string
    ([("structure", "density_kgm3", "1e3")],
     r"structure.density_kgm3 is '1e3'; it takes a positive number"),
    ([("structure", "density_kgm3", 0)], r"structure.density_kgm3 is 0"),
])
def test_a_wrong_value_of_a_liquid_is_refused(tmp_path, edits, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, LIQUID, edits)


@pytest.mark.parametrize("base, edits, message", [
    (CRYSTAL, [("forcefield", "fftype", ABSENT)],
     r"Missing fftype in the forcefield section; valid values are gaff-1.4"),
    (CRYSTAL, [("structure", "cif", ABSENT)],
     r"Missing cif in the structure section: type crystal needs cif"),
    # the defaults, cell / density, need both
    (LIQUID, [("structure", "density_kgm3", ABSENT)],
     r"Missing density_kgm3 in the structure section: type liquid with "
     r"fixed_property cell and priority_property density needs molecules, "
     r"nmols, cell_A, density_kgm3"),
    (LIQUID, [("structure", "cell_A", ABSENT), ("structure", "nmols", None)],
     r"Missing nmols, cell_A in the structure section"),
    (LIQUID, [("structure", "fixed_property", "nmols"),
              ("structure", "density_kgm3", ABSENT)],
     r"Missing density_kgm3 in the structure section: type liquid with "
     r"fixed_property nmols and priority_property density needs molecules, "
     r"nmols, density_kgm3"),
    (LIQUID, [("structure", "molecules", ABSENT)], r"Missing molecules"),
])
def test_a_key_build_needs_is_asked_for(tmp_path, base, edits, message):
    with pytest.raises(KeyError, match=message):
        _load(tmp_path, base, edits)


@pytest.mark.parametrize("base, edits", [
    # left out or left empty, each of these has a default
    (CRYSTAL, [("geoopt", "software", ABSENT)]),
    (CRYSTAL, [("charge", "type", ABSENT), ("charge", "software", ABSENT)]),
    (CRYSTAL, [("charge", "software", None)]),
    (CRYSTAL, [("forcefield", "iontype", ABSENT)]),
    (CRYSTAL, [("forcefield", "charge_scale_ion", None)]),
    (CRYSTAL, [("structure", "repeat", ABSENT)]),
    # AM1-BCC runs on the path of g16
    (CRYSTAL, [("charge", "type", "am1bcc"), ("charge", "software", "g16")]),
    (CRYSTAL, [("charge", "type", "am1bcc"), ("charge", "software", ABSENT)]),
    # the names are matched whatever their case
    (CRYSTAL, [("forcefield", "iontype", "Madrid")]),
    (CRYSTAL, [("forcefield", "iontype", "WU-WICK")]),
    # a section that is not a mapping is not looked into, as before
    (CRYSTAL, [("geoopt", None, None), ("charge", None, "disabled"),
               ("forcefield", None, None)]),
    # each pair needs its own keys only, whatever the others hold
    (LIQUID, [("structure", "fixed_property", "nmols"),
              ("structure", "priority_property", "cell"),
              ("structure", "density_kgm3", ABSENT)]),
    (LIQUID, [("structure", "fixed_property", "nmols"),
              ("structure", "cell_A", "unused")]),
    (LIQUID, [("structure", "fixed_property", "density"),
              ("structure", "priority_property", "cell")]),
    (LIQUID, [("structure", "density_kgm3", 1304.5), ("structure", "cell_A", [40.0, 40, 40])]),
])
def test_a_value_that_works_is_read(tmp_path, base, edits):
    _load(tmp_path, base, edits)


def test_an_ion_force_field_in_the_working_directory_is_found(tmp_path):
    """A path is taken as it stands when it exists, as build() takes it"""
    (tmp_path / "my_ions.xml").touch()
    crafter = _load(tmp_path, CRYSTAL, [("forcefield", "iontype", "my_ions.xml")])
    assert crafter.params_ff["iontype"] == "my_ions.xml"


def test_the_pairs_are_those_pdb2packmol_implements():
    """The table must not name a pair the packing has no branch for"""
    import inspect

    from imolcraft.crafter.asemol import pdb2packmol

    source = inspect.getsource(pdb2packmol)
    for fixed, priority in molinfo.LIQUID_PAIRS:
        branch = f'fixed_property == "{fixed}" and priority_property == "{priority}"'
        assert branch in source
    assert source.count("fixed_property == ") == len(molinfo.LIQUID_PAIRS)
    assert molinfo.DEFAULT_LIQUID_PAIR in molinfo.LIQUID_PAIRS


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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert Crafter(filename).structure["type"] in ("crystal", "liquid")


def test_a_crafter_put_together_by_hand_is_not_checked():
    """Only from_yaml checks: the attributes may be set as before"""
    crafter = Crafter()
    crafter.structure = {"type": "liquid", "fixed_property": "cell",
                         "priority_property": "cell"}
    crafter.params_ff = {"iontype": "Madrit"}
    assert crafter.mol_info == {}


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
