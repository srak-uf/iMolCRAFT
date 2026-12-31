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


def _add(crafter, key, smiles, netcharge=None):
    """Put a molecule into the Crafter, by default the way a structure file is read"""
    atoms, bonds = _molecule(smiles)
    crafter.append_fromAtomsList([atoms], key, networkX=[bonds])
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


def test_a_molecule_without_a_net_charge_is_scanned_as_neutral_with_a_warning():
    crafter = _add(Crafter(), "M", "CC")

    with pytest.warns(UserWarning, match="net charge of M is not set"):
        crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["M"]["netcharge"] is None
    assert _charge_and_multiplicity(os.path.join("M", "M_dihed_0.com")) == ["0", "1"]


def test_a_calculator_of_another_net_charge_is_not_used_again():
    """Its scans are those of another molecule"""
    crafter = _add(Crafter(), "M", ETHYLAMMONIUM, 1)
    crafter.get_dihedral_qm(do_calc=False)
    old = crafter.mol_info["M"]["DihedCalc"]
    old.nc = 0

    crafter.get_dihedral_qm(do_calc=False)

    assert crafter.mol_info["M"]["DihedCalc"] is not old
    assert crafter.mol_info["M"]["DihedCalc"].nc == 1
    assert _charge_and_multiplicity(os.path.join("M", "M_dihed_0.com")) == ["1", "1"]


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
