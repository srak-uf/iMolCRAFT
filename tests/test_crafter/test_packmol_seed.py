"""The seed of packmol: a liquid box that can be built a second time"""
import enum
import os
import random
import re
import warnings

import ase
import ase.io
import numpy as np
import pytest

from imolcraft.crafter.asemol import PACKMOL_SEED_MAX, pdb2packmol
from imolcraft.crafter.molinfo import Crafter

METHANE = ase.Atoms('CH4', [(-1.397, 1.740, 0.000),
                            (-1.041, 0.731, 0.000),
                            (-1.041, 2.244, 0.874),
                            (-1.041, 2.244, -0.874),
                            (-2.467, 1.740, 0.000)])

CRAFT_YAML = """\
geoopt:
  software: psi4
charge:
  type: resp
  software: psi4
forcefield:
  fftype: gaff-2.11
structure:
  type: liquid
  molecules: [CH4.pdb]
  nmols: [6]
  cell_A: [12, 12, 12]
  fixed_property: nmols
  priority_property: cell
"""


def _pack(outfile, **kwargs):
    """Six methane molecules in a 12 A box; returns the box as written"""
    ase.io.write("CH4.pdb", METHANE)
    pdb2packmol(
        ["CH4.pdb"], fixed_property="nmols", priority_property="cell",
        nmols=[6], cell=[12, 12, 12], outfile=outfile, **kwargs,
    )
    with open(outfile, "rb") as f:
        return f.read()


def _printed_seed(capsys):
    """The seed pdb2packmol said it used, and the one packmol said it got"""
    out = capsys.readouterr().out
    ours = re.findall(r"^packmol seed: (-?\d+) ", out, flags=re.M)
    packmols = re.findall(r"Seed for random number generator:\s+(-?\d+)", out)
    assert len(ours) == 1 and len(packmols) == 1
    assert ours == packmols
    return int(ours[0])


def test_the_same_seed_gives_the_same_box(capsys):
    first = _pack("first.pdb", seed=7)
    assert _printed_seed(capsys) == 7
    assert _pack("second.pdb", seed=7) == first
    assert _printed_seed(capsys) == 7
    other = _pack("other.pdb", seed=8)
    assert _printed_seed(capsys) == 8
    assert other != first
    # not the same molecules in another order either: each column sorted by
    # itself is the same for any order of the same atoms
    assert not np.allclose(
        np.sort(ase.io.read("first.pdb").positions, axis=0),
        np.sort(ase.io.read("other.pdb").positions, axis=0),
    )


def test_a_box_built_without_a_seed_is_rebuilt_from_the_seed_it_printed(capsys):
    box = _pack("box.pdb")
    seed = _printed_seed(capsys)
    assert 1 <= seed <= 10000
    assert _pack("again.pdb", seed=seed) == box


def test_without_a_seed_one_is_drawn_as_before(capsys):
    """One number from 1 to 10000 out of the random module, nothing more"""
    random.seed(2024)
    expected = random.randint(1, 10000)
    after = random.random()
    random.seed(2024)
    _pack("box.pdb")
    assert _printed_seed(capsys) == expected
    assert random.random() == after


class _Replay(int, enum.Enum):
    """An integer that does not print as its number"""
    SEED = 11


@pytest.mark.parametrize("seed", [0, PACKMOL_SEED_MAX, np.int64(3), _Replay.SEED])
def test_the_ends_of_the_range_are_seeds_packmol_takes(capsys, seed):
    box = _pack("box.pdb", seed=seed)
    assert _printed_seed(capsys) == int(seed)
    assert _pack("again.pdb", seed=seed) == box
    assert _printed_seed(capsys) == int(seed)
    assert len(ase.io.read("box.pdb")) == 30


@pytest.mark.parametrize(
    "seed",
    [-1, -2, PACKMOL_SEED_MAX + 1, 1.0, 1.5, "7", True, [1],
     np.bool_(True), np.timedelta64(3, "D")],
)
def test_a_seed_packmol_would_not_repeat_is_refused_before_it_runs(seed):
    """-1 is packmol's seed from the clock; the others stop it or are no number"""
    with pytest.raises(ValueError, match="packmol seed.*integer from 0 to 2147483647"):
        _pack("box.pdb", seed=seed)
    assert not os.path.exists("pack_tmp.inp")
    assert not os.path.exists("box.pdb")


def _crafter(tmp_path, extra=""):
    ase.io.write(str(tmp_path / "CH4.pdb"), METHANE)
    (tmp_path / "craft_params.yml").write_text(CRAFT_YAML + extra)
    return Crafter(str(tmp_path / "craft_params.yml"))


def test_the_seed_of_the_yaml_file_reaches_packmol(tmp_path, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        crafter = _crafter(tmp_path, "  seed: 11\n")
    crafter._build_liquid_pdb()
    assert _printed_seed(capsys) == 11
    with open("supercell.pdb", "rb") as f:
        first = f.read()
    crafter._build_liquid_pdb()
    with open("supercell.pdb", "rb") as f:
        assert f.read() == first
    assert first == _pack("direct.pdb", seed=11)


def test_a_second_build_starts_from_the_cell_of_the_yaml_file(tmp_path, capsys):
    """density / cell rescales the cell; the rescaled one must not be the next input"""
    ase.io.write(str(tmp_path / "CH4.pdb"), METHANE)
    (tmp_path / "craft_params.yml").write_text(
        CRAFT_YAML.replace("fixed_property: nmols", "fixed_property: density")
        + "  density_kgm3: 300\n  seed: 11\n"
    )
    crafter = Crafter(str(tmp_path / "craft_params.yml"))
    crafter._build_liquid_pdb()
    assert _printed_seed(capsys) == 11
    assert crafter.structure["cell_A"] == [12, 12, 12]
    with open("supercell.pdb", "rb") as f:
        first = f.read()
    crafter._build_liquid_pdb()
    with open("supercell.pdb", "rb") as f:
        assert f.read() == first
    # the cell really was rescaled, so the case is the one that used to drift
    assert ase.io.read("supercell.pdb").cell.lengths()[0] != pytest.approx(12)


@pytest.mark.parametrize("extra", ["", "  seed:\n"])
def test_a_yaml_file_without_a_seed_draws_one_for_every_box(tmp_path, capsys, extra):
    crafter = _crafter(tmp_path, extra)
    random.seed(1)
    crafter._build_liquid_pdb()
    first = _printed_seed(capsys)
    crafter._build_liquid_pdb()
    second = _printed_seed(capsys)
    random.seed(1)
    assert [first, second] == [random.randint(1, 10000), random.randint(1, 10000)]
    assert first != second


@pytest.mark.parametrize("value", ["-1", "2147483648", "1.5", "'7'", "true"])
def test_a_wrong_seed_in_the_yaml_file_is_refused_when_it_is_loaded(tmp_path, value):
    with pytest.raises(ValueError, match=f"packmol seed is {value.replace('true', 'True')}"):
        _crafter(tmp_path, f"  seed: {value}\n")


def test_a_seed_is_not_a_key_of_a_crystal(tmp_path):
    """Nothing reads it there, so it is reported like any other unread key"""
    (tmp_path / "structure.cif").touch()
    (tmp_path / "craft_params.yml").write_text(
        CRAFT_YAML[:CRAFT_YAML.index("structure:")]
        + "structure:\n  type: crystal\n  cif: structure.cif\n  seed: -1\n"
    )
    with pytest.warns(UserWarning, match=r"the structure section \(type crystal\).*'seed'"):
        Crafter(str(tmp_path / "craft_params.yml"))
