"""The packages re-export their submodules without importing them up front"""
import importlib
import os
import subprocess
import sys

import pytest

import imolcraft
import imolcraft.calculator
import imolcraft.trainer


def _loaded_after(statement, modules):
    """Which of ``modules`` a fresh interpreter has loaded after ``statement``"""
    code = f"{statement}\nimport sys\nprint([m for m in {modules!r} if m in sys.modules])"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        cwd=os.path.dirname(os.path.dirname(imolcraft.__file__)),
    )
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("statement, unwanted", [
    # reads pickles with numpy alone
    ("import imolcraft.trainer.selection", ["dmff", "jax", "openmm", "cclib", "torch"]),
    # only edits XML files on the crafter side
    ("import imolcraft.trainer.trainer", ["cclib", "torch", "openff.toolkit"]),
    ("from imolcraft.calculator import MDCalculator", ["cclib", "torch", "openff.toolkit"]),
    ("from imolcraft.io import read_mol2", ["parmed", "openff.toolkit"]),
])
def test_an_import_loads_only_what_it_needs(statement, unwanted):
    assert _loaded_after(statement, unwanted) == "[]"


@pytest.mark.parametrize("package", ["calculator", "crafter", "io", "trainer"])
def test_every_listed_name_can_be_imported(package):
    module = importlib.import_module(f"imolcraft.{package}")
    names = [n for n in dir(module) if not n.startswith("_")]
    assert names
    for name in names:
        assert getattr(module, name) is not None


def test_star_import_still_gives_the_public_names():
    namespace = {}
    exec("from imolcraft.trainer import *", namespace)
    assert namespace["ThermodynamicTrainer"] is imolcraft.trainer.ThermodynamicTrainer
    assert "select_epoch" in namespace


def test_a_name_missing_from_the_table_is_found_in_the_submodules():
    from imolcraft.trainer.dmff_utils import get_target_gt

    assert imolcraft.trainer.get_target_gt is get_target_gt


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        imolcraft.calculator.no_such_name
