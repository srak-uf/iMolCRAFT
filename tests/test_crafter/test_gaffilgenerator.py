from imolcraft.crafter.gaffil_generators import GAFFilTemplateGenerator
from imolcraft.crafter.ffxml import gafftemplate2xml
from imolcraft.io.mol2 import write_mol2
from imolcraft.io.rdkit import _il_assign
from openff.toolkit.topology import Molecule
from openff.units import Quantity, unit
from rdkit import Chem
import os
import pytest


@pytest.mark.parametrize(
    "smiles, resp_mol2",
    [
        (
            "[O]=[S](=[O])([F])[N-][S](=[O])(=[O])[F]",
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "fsa_resp.mol2"
            )
        ),
        (
            "[F][P-](F)(F)(F)(F)F",
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "pf6_resp.mol2"
            )
        )
    ])
def test_GAFF2assignment(smiles, resp_mol2):
    molecule = Molecule.from_smiles(smiles)
    rdkitmol = Chem.MolFromSmiles(smiles)
    metadata = _il_assign(rdkitmol, -1)
    for meta_key in metadata.keys():
        for meta_ind in metadata[meta_key]:
            molecule.atoms[meta_ind].metadata[meta_key] = True
    molecule.mol2file = resp_mol2
    if not os.path.isfile(molecule.mol2file):
        raise FileNotFoundError(f"{molecule.mol2file} not found!")
    gen = GAFFilTemplateGenerator([molecule],
                                  forcefield="gaff-2.11")
    _ = gafftemplate2xml([molecule], gen)


@pytest.mark.parametrize(
    "forcefield, nitrogen_type",
    [("gaff-1.81", "n"), ("gaff-2.11", "ns")],
)
def test_atom_types_follow_the_gaff_version(
    forcefield, nitrogen_type, tmp_path, monkeypatch
):
    """The N-H nitrogen of an amide has a type of its own only in GAFF2."""
    monkeypatch.chdir(tmp_path)
    molecule = Molecule.from_smiles("CC(=O)NC")
    molecule.generate_conformers(n_conformers=1)
    molecule.partial_charges = Quantity(
        [0.0] * molecule.n_atoms, unit.elementary_charge
    )
    write_mol2("nma.mol2", molecule)
    molecule.mol2file = "nma.mol2"

    gen = GAFFilTemplateGenerator([molecule], forcefield=forcefield)
    gen.generate_residue_template(molecule)

    types = [a.gaff_type for a in molecule.atoms if a.atomic_number == 7]
    assert types == [nitrogen_type]
