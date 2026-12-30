"""The dihedral scans the Crafter runs for its molecules"""
import os

import networkx as nx
import numpy as np
import pytest
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

from imolcraft.calculator import DihedralCalculator
from imolcraft.calculator import dihedral as dihedral_module
from imolcraft.crafter.molinfo import Crafter

ETHANE_XML = os.path.join(os.path.dirname(__file__), "..", "data", "ethane.xml")

ETHYLAMMONIUM = "CC[NH3+]"
PROPIONATE = "CCC(=O)[O-]"
#: A quaternary nitrogen, which the Crafter takes for a cation of charge +1
CHOLINE_LIKE = "CC[N+](C)(C)C"


def _molecule(smiles):
    """The atoms RDKit embeds a molecule with, and the graph of its bonds"""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    atoms = Atoms(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
    )
    graph = nx.Graph()
    for atom in mol.GetAtoms():
        graph.add_node(atom.GetIdx(), element=atom.GetSymbol())
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    return atoms, graph


def _add(crafter, key, smiles, netcharge=None, graph=True):
    """Put a molecule into the Crafter, by default the way a structure file is read"""
    atoms, bonds = _molecule(smiles)
    crafter.append_fromAtomsList([atoms], key, networkX=[bonds] if graph else [])
    crafter.mol_info[key]["netcharge"] = netcharge
    return crafter


def _charge_and_multiplicity(comfile):
    """The line of a Gaussian input that precedes the coordinates"""
    with open(comfile) as f:
        lines = f.read().splitlines()
    first_atom = next(i for i, line in enumerate(lines) if line.startswith("C "))
    return lines[first_atom - 1].split()


# ----------------------------------------------------------------------
# the net charge of the QM scan
# ----------------------------------------------------------------------
@pytest.mark.parametrize("smiles, netcharge", [
    (ETHYLAMMONIUM, 1),
    (PROPIONATE, -1),
    ("CC", 0),
])
def test_get_dihedral_qm_scans_a_molecule_with_its_net_charge(smiles, netcharge):
    """An ion was scanned as the neutral molecule: the charge was not passed on"""
    crafter = _add(Crafter(), "M", smiles, netcharge)

    crafter.get_dihedral_qm(do_calc=False)

    calculator = crafter.mol_info["M"]["DihedCalc"]
    assert calculator.nc == netcharge
    assert len(calculator.scan_list) > 0
    for di in range(len(calculator.scan_list)):
        comfile = os.path.join("M", f"M_dihed_{di}.com")
        assert _charge_and_multiplicity(comfile) == [str(netcharge), "1"]


def test_get_dihedral_qm_keeps_the_calculator_it_made():
    """A second call scans with the same calculator, which holds the results"""
    crafter = _add(Crafter(), "M", "CC", 0)
    crafter.get_dihedral_qm(do_calc=False)
    calculator = crafter.mol_info["M"]["DihedCalc"]
    crafter.get_dihedral_qm(do_calc=False)
    assert crafter.mol_info["M"]["DihedCalc"] is calculator


@pytest.mark.parametrize("graph", [True, False])
def test_the_scan_of_one_molecule_leaves_the_others_alone(graph):
    """
    The charge of every molecule was guessed anew for the scan of one: an
    anion that was set to -1 became neutral, and one without a bond graph
    stopped the scan of its neighbour
    """
    crafter = _add(Crafter(), "A", PROPIONATE, netcharge=-1, graph=graph)
    _add(crafter, "B", "CC")
    _add(crafter, "C", ETHYLAMMONIUM, graph=graph)
    before = {key: dict(crafter.mol_info[key]) for key in ("A", "C")}

    crafter.get_dihedral_qm(keys=["B"], do_calc=False)

    for key in ("A", "C"):
        assert crafter.mol_info[key] == before[key]
    assert crafter.mol_info["A"]["netcharge"] == -1
    assert crafter.mol_info["C"]["netcharge"] is None
    assert crafter.mol_info["B"]["DihedCalc"].nc == 0


def test_a_net_charge_that_is_set_is_not_guessed_again():
    """The guess takes a lithium atom for Li+; the charge that was set says 0"""
    crafter = Crafter()
    crafter.append_fromAtomsList([Atoms("Li", positions=[[0.0, 0.0, 0.0]])], "Li")
    crafter.mol_info["Li"]["netcharge"] = 0

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["Li"]["netcharge"] == 0
    assert crafter.mol_info["Li"]["DihedCalc"].nc == 0


def test_a_net_charge_that_is_not_set_is_guessed_for_that_molecule():
    """From its own atoms: a quaternary nitrogen makes a cation"""
    crafter = _add(Crafter(), "N", CHOLINE_LIKE)

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["N"]["netcharge"] == 1
    assert crafter.mol_info["N"]["DihedCalc"].nc == 1
    assert _charge_and_multiplicity(os.path.join("N", "N_dihed_0.com")) == ["1", "1"]


@pytest.mark.parametrize("graph", [True, False])
def test_a_molecule_without_a_net_charge_is_taken_for_neutral(graph):
    """As it always was here, whether or not it came with a bond graph"""
    crafter = _add(Crafter(), "M", "CC", graph=graph)

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["M"]["netcharge"] == 0
    assert _charge_and_multiplicity(os.path.join("M", "M_dihed_0.com")) == ["0", "1"]


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("smiles", [
    PROPIONATE,
    # an even number of electrons, as a neutral molecule has
    "[O-]C(=O)CCC(=O)[O-]",
])
def test_an_ion_without_a_net_charge_is_refused(smiles, graph):
    """RDKit cannot read it as the neutral molecule, and said RingInfo"""
    crafter = _add(Crafter(), "M", smiles, graph=graph)

    message = (
        r"The net charge of M is not set, and RDKit cannot read the molecule "
        r"with the charge of 0.*set mol_info\['M'\]\['netcharge'\]"
    )
    with pytest.raises(ValueError, match=message):
        crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["M"]["DihedCalc"] is None
    assert crafter.mol_info["M"]["netcharge"] is None


def test_a_wrong_net_charge_that_is_set_is_not_taken_for_unset():
    """The error of RDKit is passed on: the charge is there to be corrected"""
    crafter = _add(Crafter(), "M", PROPIONATE, netcharge=0)
    with pytest.raises(RuntimeError):
        crafter.get_dihedral_qm(do_calc=False)


@pytest.mark.parametrize("graphs", [[], [nx.empty_graph(1)]])
@pytest.mark.parametrize("symbol, netcharge", [("Li", 1), ("Cl", -1), ("Mg", 2)])
def test_a_monatomic_ion_is_known_by_its_element(symbol, netcharge, graphs):
    """No bond graph is read for it: there may be none, or one without elements"""
    crafter = Crafter()
    crafter.append_fromAtomsList(
        [Atoms(symbol, positions=[[0.0, 0.0, 0.0]])], symbol, networkX=graphs
    )
    _add(crafter, "M", "CC", graph=False)

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info[symbol]["netcharge"] == netcharge
    assert crafter.mol_info[symbol]["DihedCalc"].nc == netcharge
    # it has no dihedral, and the scan of the others goes on
    assert crafter.mol_info[symbol]["DihedCalc"].scan_list == []
    assert len(crafter.mol_info["M"]["DihedCalc"].scan_list) == 1


def test_a_bond_graph_the_guess_cannot_read_leaves_the_molecule_neutral():
    """One put in by hand need not name its elements; the scan was not stopped"""
    atoms, bonds = _molecule(ETHYLAMMONIUM)
    bare = nx.Graph(bonds.edges)
    crafter = Crafter()
    crafter.append_fromAtomsList([atoms], "M", networkX=[bare])

    # RDKit cannot read the ion as a neutral molecule, which is said so
    with pytest.raises(ValueError, match="net charge of M is not set"):
        crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["M"]["netcharge"] is None


@pytest.mark.parametrize("graph", [
    None,
    nx.empty_graph(1),
    nx.relabel_nodes(nx.empty_graph(1), {0: 1}),
    "not a graph",
])
def test_an_atom_the_guess_does_not_know_is_scanned_as_before(graph):
    """Silver has an odd number of electrons and is in no table: neutral"""
    crafter = Crafter()
    crafter.append_fromAtomsList(
        [Atoms("Ag", positions=[[0.0, 0.0, 0.0]])],
        "Ag",
        networkX=[] if graph is None else [graph],
    )

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["Ag"]["netcharge"] is None
    assert crafter.mol_info["Ag"]["DihedCalc"].nc == 0
    assert crafter.mol_info["Ag"]["DihedCalc"].scan_list == []


def test_the_nodes_of_a_bond_graph_need_not_be_numbered_from_zero():
    """The quaternary nitrogen was looked for at the nodes 0 to n - 1"""
    atoms, bonds = _molecule(CHOLINE_LIKE)
    shifted = nx.relabel_nodes(bonds, {i: i + 1 for i in bonds.nodes})
    crafter = Crafter()
    crafter.append_fromAtomsList([atoms], "N", networkX=[shifted])

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["N"]["netcharge"] == 1
    assert crafter.mol_info["N"]["DihedCalc"].nc == 1


# ----------------------------------------------------------------------
# the force field scan
# ----------------------------------------------------------------------
def test_get_dihedral_ff_scans_with_the_force_field():
    """It passed do_ffscan an argument it does not take, and no force field"""
    crafter = _add(Crafter(), "M", "CC", 0)

    crafter.get_dihedral_ff(ETHANE_XML, angles=[-60.0, 0.0, 60.0], ini_geom="FF")

    scan = crafter.mol_info["M"]["DihedCalc"].ff_scan[0]
    energies = dict(zip(np.round(scan["angle_deg"]), scan["energy_kjmol"]))
    assert sorted(energies) == [-60.0, 0.0, 60.0]
    # eclipsed at 0, staggered at +-60; the energies are relative to the lowest
    assert energies[0.0] > 5.0
    assert energies[60.0] == pytest.approx(energies[-60.0], abs=0.1)
    assert min(energies.values()) == 0.0


def test_get_dihedral_ff_passes_its_arguments_on(monkeypatch):
    calls = []
    monkeypatch.setattr(
        DihedralCalculator, "do_ffscan",
        lambda self, *args, **kwargs: calls.append((self.label, args, kwargs)),
    )
    crafter = _add(Crafter(), "A", "CC", 0)
    _add(crafter, "B", "CCO", 0)

    crafter.get_dihedral_ff("merged.xml")
    crafter.get_dihedral_ff("b.xml", keys=["B"], angles="QM", ini_geom="FF")

    assert calls == [
        ("A", ("merged.xml",), {"angles": None, "ini_geom": "QM"}),
        ("B", ("merged.xml",), {"angles": None, "ini_geom": "QM"}),
        ("B", ("b.xml",), {"angles": "QM", "ini_geom": "FF"}),
    ]


@pytest.fixture
def scanned_angles(monkeypatch):
    """The angles every force field scan is asked for, in place of the scan"""
    asked = []

    def fake_scan(ffxml, angles, dihed_atidx, **kwargs):
        asked.append(list(angles))
        return (), (), ()

    monkeypatch.setattr(dihedral_module, "scan_ff_dihedral", fake_scan)
    return asked


#: What load_g16scan leaves for a log it cannot read, and what a calculator
#: starts with
UNREAD = {"angle_deg": None, "energy_kjmol": None, "atoms": None}
NOT_RUN = {"angle_deg": [], "energy_kjmol": [], "atoms": []}


@pytest.mark.parametrize("qm_scan", [UNREAD, NOT_RUN])
def test_get_dihedral_ff_says_that_the_qm_scan_is_missing(qm_scan):
    """ini_geom="QM", the default, walks the geometries of the QM scan"""
    crafter = _add(Crafter(), "M", "CC", 0)
    crafter.get_dihedral_qm(do_calc=False)
    crafter.mol_info["M"]["DihedCalc"].qm_scan[0] = dict(qm_scan)

    message = r'Dihedral 0 of M has no QM scan to take the geometries from.*ini_geom="FF"'
    with pytest.raises(ValueError, match=message):
        crafter.get_dihedral_ff(ETHANE_XML)


@pytest.mark.parametrize("qm_scan", [UNREAD, NOT_RUN])
def test_the_scan_from_the_molecule_needs_no_qm_scan(qm_scan, scanned_angles):
    """
    What the message above advises. After a log that could not be read it
    stopped on len(None)
    """
    crafter = _add(Crafter(), "M", "CC", 0)
    crafter.get_dihedral_qm(do_calc=False)
    crafter.mol_info["M"]["DihedCalc"].qm_scan[0] = dict(qm_scan)

    crafter.get_dihedral_ff(ETHANE_XML, ini_geom="FF")
    crafter.get_dihedral_ff(ETHANE_XML, angles=[60], ini_geom="FF")

    assert scanned_angles == [list(np.arange(-180, 181, 10)), [60]]


@pytest.mark.parametrize("qm_scan", [UNREAD, NOT_RUN])
def test_the_angles_of_a_qm_scan_that_is_missing_are_asked_for_in_words(
    qm_scan, scanned_angles
):
    """angles="QM" handed the scan no angle at all, or None"""
    crafter = _add(Crafter(), "M", "CC", 0)
    crafter.get_dihedral_qm(do_calc=False)
    crafter.mol_info["M"]["DihedCalc"].qm_scan[0] = dict(qm_scan)

    message = r"Dihedral 0 of M has no QM scan to take the angles from"
    with pytest.raises(ValueError, match=message):
        crafter.get_dihedral_ff(ETHANE_XML, angles="QM", ini_geom="FF")
    assert scanned_angles == []


def test_the_geometries_of_the_qm_scan_are_relaxed_at_their_own_angles(monkeypatch):
    """angles is read with ini_geom="FF" only, as the docstrings say"""
    asked = []

    def fake_scan(ffxml, angles, dihed_atidx, atoms_list=None, **kwargs):
        asked.append((list(angles), len(atoms_list)))
        return (), (), ()

    monkeypatch.setattr(dihedral_module, "scan_ff_dihedral", fake_scan)
    crafter = _add(Crafter(), "M", "CC", 0)
    crafter.get_dihedral_qm(do_calc=False)
    calculator = crafter.mol_info["M"]["DihedCalc"]
    calculator.qm_scan[0] = {
        "angle_deg": [-60.0, 60.0], "energy_kjmol": [0.0, 0.0],
        "atoms": [calculator.atoms, calculator.atoms],
    }

    crafter.get_dihedral_ff(ETHANE_XML, angles=[15])

    assert asked == [([-60.0, 60.0], 2)]
