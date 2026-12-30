"""The packages re-export their submodules without importing them up front"""
import importlib
import os
import subprocess
import sys
import typing

import pytest

import imolcraft
import imolcraft.calculator
import imolcraft.trainer


def _run(code):
    """
    Last line a fresh interpreter prints for ``code``

    JAX starts in 32 bit mode there: the packages imported above have set
    JAX_ENABLE_X64 in this process, and a child would inherit it.
    """
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        cwd=os.path.dirname(os.path.dirname(imolcraft.__file__)),
        env={**os.environ, "JAX_ENABLE_X64": "0"},
    )
    return (out.stdout.strip().splitlines() or [""])[-1]


def _loaded_after(statement, modules):
    """Which of ``modules`` a fresh interpreter has loaded after ``statement``"""
    return _run(
        f"{statement}\nimport sys\nprint([m for m in {modules!r} if m in sys.modules])"
    )


@pytest.mark.parametrize("statement, unwanted", [
    # reads pickles with numpy alone
    ("import imolcraft.trainer.selection", ["dmff", "jax", "openmm", "cclib", "torch"]),
    # prints a text file
    ("import imolcraft.config", ["dmff", "jax", "openmm", "numpy", "yaml"]),
    # only edits XML files on the crafter side
    ("import imolcraft.trainer.trainer", ["cclib", "torch", "openff.toolkit"]),
    ("from imolcraft.calculator import MDCalculator", ["cclib", "torch", "openff.toolkit"]),
    ("from imolcraft.io import read_mol2", ["parmed", "openff.toolkit"]),
    # looks programs up on PATH
    ("import imolcraft.external", ["dmff", "jax", "openmm", "numpy"]),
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


def test_star_import_of_crafter_gives_the_crafter_only():
    namespace = {}
    exec("from imolcraft.crafter import *", namespace)
    assert set(namespace) - {"__builtins__"} == {"Crafter"}


def test_star_import_of_molinfo_keeps_its_constants():
    namespace = {}
    exec("from imolcraft.crafter.molinfo import *", namespace)
    assert {"Crafter", "GEOOPT_DEFAULTS", "MOLINFO_KEYS"} <= set(namespace)


def test_a_patched_submodule_does_not_stick_to_the_package(monkeypatch):
    from imolcraft.calculator import distance

    original = distance.DistanceCalculator
    with monkeypatch.context() as patch:
        patch.setattr(distance, "DistanceCalculator", object())
        assert imolcraft.calculator.DistanceCalculator is not original
    assert imolcraft.calculator.DistanceCalculator is original


@pytest.mark.parametrize("before", ["", "import jax\n"])
@pytest.mark.parametrize("module", ["trainer.selection", "crafter.asemol"])
def test_jax_arrays_made_after_an_import_are_in_double_precision(module, before):
    code = f"{before}import imolcraft.{module}\nimport jax\nprint(jax.numpy.array(0.1).dtype)"
    assert _run(code) == "float64"


def test_an_import_keeps_the_precision_chosen_after_loading_dmff():
    code = (
        "import dmff, jax; jax.config.update('jax_enable_x64', False)\n"
        "import imolcraft.trainer.selection\nprint(jax.numpy.array(0.1).dtype)"
    )
    assert _run(code) == "float32"


def test_the_selection_alone_reads_a_checkpoint_in_double_precision(tmp_path):
    """Even with JAX back in 32 bit mode, which would round the losses"""
    path = tmp_path / "train_state_x.pkl"
    write = (
        "import jax, pickle; jax.config.update('jax_enable_x64', True); "
        f"pickle.dump({{'losses': [jax.numpy.array(0.1)], 'epochs': [0], "
        f"'validation_history': [{{'epoch': 0}}]}}, open({str(path)!r}, 'wb'))"
    )
    read = (
        "from imolcraft.trainer.selection import load_history; "
        "import jax; jax.config.update('jax_enable_x64', False); "
        f"print(load_history({str(path)!r})['losses'][0] == 0.1)"
    )
    assert _run(write) == "" and _run(read) == "True"


def test_a_name_missing_from_the_table_is_found_in_the_submodules():
    from imolcraft.trainer.dmff_utils import get_target_gt

    assert imolcraft.trainer.get_target_gt is get_target_gt


def test_the_annotations_can_be_resolved():
    from imolcraft.crafter.ffxml import gafftemplate2xml

    assert "mmm" in typing.get_type_hints(gafftemplate2xml)


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        imolcraft.calculator.no_such_name
