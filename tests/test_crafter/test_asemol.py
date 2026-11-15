from imolcraft.crafter.asemol import (
    _unique_atom_names,
    ase_atoms_to_nx,
    asemol_wrapper,
    pdb2packmol
)
from imolcraft.io.mol2 import mol2_to_aseatoms
import os
import pytest
import numpy as np
import ase
import tempfile


@pytest.mark.parametrize(
    "mol2file, n_edge, n_node",
    [
        (os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "fsa_resp.mol2"), 8, 9),
        (os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "pf6_resp.mol2"), 6, 7)
    ]
)
def test_ase_atoms_to_nx(mol2file, n_edge, n_node):
    atoms = mol2_to_aseatoms(mol2file)
    g = ase_atoms_to_nx(atoms)
    assert g.number_of_edges() == n_edge
    assert g.number_of_nodes() == n_node


@pytest.mark.parametrize(
    "fixed_property, priority_property",
    [
        ("nmols", "cell"),
        ("nmols", "density"),
        ("density", "cell"),
        ("cell", "density")
    ]
)
def test_pdb2packmol(fixed_property, priority_property):
    atoms = ase.Atoms('CH4', [(-1.397, 1.740, 0.000),
                      (-1.041, 0.731, 0.000),
                      (-1.041, 2.244, 0.874),
                      (-1.041, 2.244, -0.874),
                      (-2.467, 1.740, 0.000)])
    ase.io.write("CH4.pdb", atoms)
    # Make outfile a tempfile with the .xyz extension
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmpfile:
        outfile = tmpfile.name
        pdb2packmol(
            ["CH4.pdb"],
            fixed_property=fixed_property,
            priority_property=priority_property,
            nmols=[6],
            cell=[10, 10, 10],
            density=500,
            outfile=outfile
        )
    os.remove("CH4.pdb")


def test_unique_atom_names_fit_the_pdb_column():
    """H10 + 10 would be five characters and shift the packmol input"""
    names = ["C1", "O2"] + ["H"] * 7 + ["H10"]
    symbols = ["C", "O"] + ["H"] * 8
    assert _unique_atom_names(names, symbols) == (
        ["C11", "O22"] + [f"H{j}" for j in range(3, 10)] + ["H10"]
    )


def test_pdb2packmol_takes_the_bonds_it_is_given(tmp_path, monkeypatch):
    """Bonds given per species are replicated as they are, not guessed"""
    monkeypatch.chdir(tmp_path)
    atoms = ase.Atoms('CH4', [(-1.397, 1.740, 0.000),
                      (-1.041, 0.731, 0.000),
                      (-1.041, 2.244, 0.874),
                      (-1.041, 2.244, -0.874),
                      (-2.467, 1.740, 0.000)])
    ase.io.write("CH4.pdb", atoms)
    bonds, _, _ = pdb2packmol(
        ["CH4.pdb"], fixed_property="nmols", priority_property="cell",
        nmols=[2], cell=[10, 10, 10], outfile="box.pdb", bonds=[[(0, 1), (0, 2)]],
    )
    assert bonds == [(0, 1), (0, 2), (5, 6), (5, 7)]


class TestAsemol_Wrapper:
    @pytest.fixture
    def init_asemol_wrapper(self):
        atoms = mol2_to_aseatoms(os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "fsa_resp.mol2"))
        atoms.cell = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
        atoms.pbc = True
        atoms = atoms.repeat((2, 2, 2))
        atoms = atoms[:-2]
        self.aw = asemol_wrapper(atoms)

    def test_get_ase_molecules(self, init_asemol_wrapper):
        molatoms, _ = self.aw.get_ase_molecules()
        assert len(molatoms) == 8
        assert len(molatoms[0]) == 9
        assert len(molatoms[-1]) == 7
        assert "residuenumbers" in molatoms[0].arrays

    def test_get_bonds(self, init_asemol_wrapper):
        bonds = self.aw.get_bonds()
        assert len(bonds) == 62

    def test_get_molecules(self, init_asemol_wrapper):
        molecules = self.aw.get_molecules()
        assert len(molecules) == 8
        assert molecules[0] == [i for i in range(len(molecules[0]))]

    def unwrap_molecules(self, init_asemol_wrapper):
        atoms_shift = self.aw.atoms.copy()
        for a in atoms_shift:
            a.position -= 2
        atoms_shift.wrap()
        self.aw.atoms = atoms_shift
        unwrap_atoms = self.aw.unwrap_molecules()
        # Check that part of unwrap_atoms.positions lies outside the cell
        assert np.any(unwrap_atoms.positions < 0)
        assert np.any(unwrap_atoms.positions > 10)
