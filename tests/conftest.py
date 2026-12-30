import pytest


@pytest.fixture(autouse=True)
def own_working_directory(tmp_path, monkeypatch):
    """
    Run every test in a directory of its own.

    Crafter, the trainers and the QM drivers write into the working directory
    under fixed names (sn.cif, supercell_bonds.pdb, xmlfiles/, ...), so two
    tests sharing one could not run at the same time, and a run used to leave
    its files in the checkout.
    """
    monkeypatch.chdir(tmp_path)
