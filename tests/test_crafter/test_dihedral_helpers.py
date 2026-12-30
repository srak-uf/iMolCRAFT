"""The dihedral scans the Crafter runs for its molecules"""
import os

import numpy as np
import pytest
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

from imolcraft.calculator import DihedralCalculator
from imolcraft.crafter.molinfo import Crafter

ETHANE_XML = os.path.join(os.path.dirname(__file__), "..", "data", "ethane.xml")


def _atoms(smiles):
    """A molecule with the 3D coordinates RDKit embeds it with"""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    return Atoms(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
    )


def _crafter(smiles, key, netcharge):
    crafter = Crafter()
    crafter.append_fromAtomsList([_atoms(smiles)], key)
    crafter.mol_info[key]["netcharge"] = netcharge
    return crafter


def _charge_and_multiplicity(comfile):
    """The line of a Gaussian input that precedes the coordinates"""
    with open(comfile) as f:
        lines = f.read().splitlines()
    first_atom = next(i for i, line in enumerate(lines) if line.startswith("C "))
    return lines[first_atom - 1].split()


@pytest.mark.parametrize("smiles, netcharge", [
    ("CC[NH3+]", 1),      # ethylammonium
    ("CCC(=O)[O-]", -1),  # propionate
    ("CC", 0),
])
def test_get_dihedral_qm_scans_a_molecule_with_its_net_charge(smiles, netcharge):
    """An ion was scanned as the neutral molecule: the charge was not passed on"""
    crafter = _crafter(smiles, "M", netcharge)

    crafter.get_dihedral_qm(do_calc=False)

    calculator = crafter.mol_info["M"]["DihedCalc"]
    assert calculator.nc == netcharge
    assert len(calculator.scan_list) > 0
    for di in range(len(calculator.scan_list)):
        comfile = os.path.join("M", f"M_dihed_{di}.com")
        assert _charge_and_multiplicity(comfile) == [str(netcharge), "1"]


def test_get_dihedral_qm_keeps_the_calculator_it_made():
    """A second call scans with the same calculator, which holds the results"""
    crafter = _crafter("CC", "M", 0)
    crafter.get_dihedral_qm(do_calc=False)
    calculator = crafter.mol_info["M"]["DihedCalc"]
    crafter.get_dihedral_qm(do_calc=False)
    assert crafter.mol_info["M"]["DihedCalc"] is calculator


def test_get_dihedral_qm_guesses_a_net_charge_that_is_not_set():
    """As the other steps do; ethane has an even number of electrons"""
    crafter = _crafter("CC", "M", None)
    crafter.get_dihedral_qm(do_calc=False)
    assert crafter.mol_info["M"]["DihedCalc"].nc == 0


def test_get_dihedral_ff_scans_with_the_force_field():
    """It passed do_ffscan an argument it does not take, and no force field"""
    crafter = _crafter("CC", "M", 0)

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
    crafter = _crafter("CC", "A", 0)
    crafter.append_fromAtomsList([_atoms("CCO")], "B")
    crafter.mol_info["B"]["netcharge"] = 0

    crafter.get_dihedral_ff("merged.xml")
    crafter.get_dihedral_ff("b.xml", keys=["B"], angles="QM", ini_geom="FF")

    assert calls == [
        ("A", ("merged.xml",), {"angles": None, "ini_geom": "QM"}),
        ("B", ("merged.xml",), {"angles": None, "ini_geom": "QM"}),
        ("B", ("b.xml",), {"angles": "QM", "ini_geom": "FF"}),
    ]


def test_get_dihedral_ff_says_that_the_qm_scan_is_missing():
    """ini_geom="QM", the default, walks the geometries of the QM scan"""
    crafter = _crafter("CC", "M", 0)
    with pytest.raises(ValueError, match=r"Dihedral 0 of M has no QM scan.*ini_geom=\"FF\""):
        crafter.get_dihedral_ff(ETHANE_XML)


def test_do_ffscan_says_that_the_qm_scan_could_not_be_read():
    """load_g16scan leaves None for the scan of a log it cannot read"""
    calculator = DihedralCalculator(_atoms("CC"), label="M")
    calculator.qm_scan[0] = {"angle_deg": None, "energy_kjmol": None, "atoms": None}
    with pytest.raises(ValueError, match="Dihedral 0 of M has no QM scan"):
        calculator.do_ffscan(ETHANE_XML)


def test_a_net_charge_that_is_not_known_stops_the_scan(monkeypatch):
    """Rather than a scan of the neutral molecule"""
    crafter = _crafter("CC", "M", None)
    monkeypatch.setattr(Crafter, "_assign_totalcharge", lambda self: None)
    with pytest.raises(ValueError, match="The net charge of M is not known"):
        crafter.get_dihedral_qm(do_calc=False)
    assert crafter.mol_info["M"]["DihedCalc"] is None
