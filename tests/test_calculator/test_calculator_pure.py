"""Regression tests for parts needing no external program (g16 / psi4 / antechamber)"""
import copy
import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from rdkit import Chem

from imolcraft.calculator.dihedral import (
    _wrap_deg,
    get_rotatable_dihedral,
    load_g16scan,
    rotate_dihedral,
)
from imolcraft.calculator.distance import change_distance
from imolcraft.calculator import psi4geoopt
from imolcraft.calculator.psi4geoopt import Psi4GeoOptimizer

TESTS = os.path.join(os.path.dirname(__file__), "..")

ETHANE = Atoms(
    "CH3CH3",
    positions=[
        [-2.79452060, 1.06849313, 0.0],
        [-2.43786617, 0.05968313, 0.0],
        [-2.43784776, 1.57289132, -0.87365150],
        [-3.86452060, 1.06850632, 0.0],
        [-2.28117838, 1.79444941, 1.25740497],
        [-2.63623472, 2.80382250, 1.25642745],
        [-2.63944749, 1.29118098, 2.13105486],
        [-1.21118019, 1.79274272, 1.25838372],
    ],
)


@pytest.mark.parametrize(
    "angle, expected",
    [(0, 0), (180, -180), (181, -179), (-180, -180), (360, 0), (-190, 170),
     (-181, 179)],
)
def test_wrap_deg(angle, expected):
    assert _wrap_deg(angle) == pytest.approx(expected)


@pytest.mark.parametrize(
    "smiles, n_dihedrals",
    [("C", 0), ("CC", 1), ("CCCC", 3), ("CCO", 2), ("CC(=O)OC", 3)],
)
def test_get_rotatable_dihedral(smiles, n_dihedrals):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    dihedrals, elements = get_rotatable_dihedral(mol)
    assert len(dihedrals) == n_dihedrals
    assert len(elements) == len(dihedrals)
    for dihedral, elems in zip(dihedrals, elements):
        assert len(dihedral) == 4
        assert len(set(dihedral)) == 4  # the four atoms are all different
        assert elems == [mol.GetAtomWithIdx(i).GetSymbol() for i in dihedral]


@pytest.mark.parametrize("target", [-180.0, -90.0, 0.0, 37.5, 120.0])
def test_rotate_dihedral_reaches_target(target):
    dihedral = [1, 0, 4, 5]
    rotated = rotate_dihedral(ETHANE.copy(), dihedral, target)
    assert rotated.get_chemical_symbols() == ETHANE.get_chemical_symbols()
    assert _wrap_deg(rotated.get_dihedral(*dihedral)) == pytest.approx(
        _wrap_deg(target), abs=1e-6
    )


def test_rotate_dihedral_keeps_bond_lengths():
    """Bond lengths do not change under a dihedral rotation"""
    before = ETHANE.get_all_distances()
    rotated = rotate_dihedral(ETHANE.copy(), [1, 0, 4, 5], 90.0)
    # A rigid rotation about the axis preserves C-C and the intra-methyl distances
    assert rotated.get_distance(0, 4) == pytest.approx(before[0, 4], abs=1e-9)
    assert rotated.get_distance(0, 1) == pytest.approx(before[0, 1], abs=1e-9)
    assert rotated.get_distance(4, 5) == pytest.approx(before[4, 5], abs=1e-9)


@pytest.mark.parametrize("pair", [[0, 4], [0, 1], [4, 7]])
@pytest.mark.parametrize("target", [0.9, 6.0])
def test_change_distance_reaches_target(pair, target):
    moved = change_distance(ETHANE.copy(), pair, target)
    assert moved.get_distance(*pair) == pytest.approx(target, abs=1e-9)
    assert moved.get_chemical_symbols() == ETHANE.get_chemical_symbols()


def test_change_distance_translates_only_one_fragment():
    """The fragment on the other side of the cut bond does not move"""
    moved = change_distance(ETHANE.copy(), [0, 4], 3.0)
    # The methyl on the atom 0 side (0,1,2,3) stays put
    assert np.allclose(moved.positions[:4], ETHANE.positions[:4])
    # The methyl on the atom 4 side (4..7) moves rigidly
    shift = moved.positions[4] - ETHANE.positions[4]
    assert np.allclose(moved.positions[4:] - ETHANE.positions[4:], shift)


def test_load_g16scan(tmp_path):
    log = tmp_path / "scan.log"
    log.write_bytes(open(os.path.join(TESTS, "data", "test_dihed_0.log"), "rb").read())

    angle, energy, atoms_list = load_g16scan(str(log))
    assert len(angle) == len(energy) == len(atoms_list)
    assert np.all(np.diff(angle) > 0)          # sorted in ascending order
    assert energy.min() == pytest.approx(0.0)  # shifted so the minimum is 0
    assert np.all(energy >= 0)
    for a in atoms_list:
        assert len(a) == len(atoms_list[0])


@pytest.mark.parametrize(
    "atoms, task",
    [(ETHANE, "optimize("), (Atoms("Li", positions=[[0, 0, 0]]), "energy(")],
)
def test_psi4_input_generation(atoms, task, tmp_path):
    """Polyatomics get a geometry optimization, monatomics a single point"""
    out = tmp_path / "in.psi4in"
    Psi4GeoOptimizer(
        atoms, "wb97x-d", "6-31g", charge=-1, multiplicity=1, label="x"
    ).generate_input(str(out))

    text = out.read_text()
    assert task in text
    assert "basis 6-31g" in text
    assert "-1 1" in text                      # charge multiplicity
    assert text.count("molecule {") == 1
    assert len([ln for ln in text.splitlines() if "\t" in ln]) == len(atoms)


def test_am1bcc_declares_pdb_input_format(tmp_path, monkeypatch):
    """The input is written as PDB, so antechamber is told -fi pdb as well"""
    from imolcraft.calculator import charge as charge_module

    calc = charge_module.ChargeCalculator(
        ETHANE, "am1bcc", 0, "t", directory=str(tmp_path)
    )

    captured = {}

    def fake_run_shell(cmd):
        captured["cmd"] = cmd
        # Write a minimal mol2 instead of running antechamber
        out = cmd.split("-o ")[1].split()[0]
        with open(out, "w") as f:
            f.write("@<TRIPOS>ATOM\n")
            for i in range(len(ETHANE)):
                f.write(f"{i+1} C 0.0 0.0 0.0 C 1 MOL -0.125\n")
        return ""

    monkeypatch.setattr(charge_module, "run_shell", fake_run_shell)
    calc.get_partialcharges()

    assert " -fi pdb " in captured["cmd"]
    assert "gout" not in captured["cmd"]
    assert " -c bcc " in captured["cmd"]
    assert calc.partial_charges == [-0.125] * len(ETHANE)
    assert os.path.basename(calc.mol2file) == "t_am1bcc.mol2"


def _succinonitrile():
    """Real-atom-only structure matching a force field with virtual sites"""
    from ase import Atoms
    from openmm.app import PDBFile
    from openmm.unit import angstrom as omm_angstrom

    pdb = PDBFile(os.path.join(TESTS, "data", "vs_supercell_bonds.pdb"))
    coords = pdb.getPositions().value_in_unit(omm_angstrom)
    real = [
        (a.element.symbol, coords[i])
        for i, a in enumerate(pdb.topology.atoms())
        if a.element is not None
    ]
    return Atoms(
        symbols=[s for s, _ in real],
        positions=[[c.x, c.y, c.z] for _, c in real],
    )


@pytest.mark.parametrize("ffxml", ["vsite_average2.xml", "vsite_average3.xml"])
def test_scan_ff_dihedral_with_virtual_sites(ffxml, tmp_path, monkeypatch):
    """A vsite force field scans without a particle count mismatch"""
    pytest.importorskip("openmm")
    from imolcraft.calculator.dihedral import scan_ff_dihedral

    monkeypatch.chdir(tmp_path)
    atoms = _succinonitrile()
    angles = np.array([-60.0, 0.0, 60.0])

    scanned, energies, geometries = scan_ff_dihedral(
        os.path.join(TESTS, "data", ffxml),
        angles.copy(),
        [0, 2, 3, 4],
        geoopt_atoms=atoms,
    )

    assert np.array_equal(np.asarray(scanned), angles)
    assert min(energies) == pytest.approx(0.0)
    # Virtual sites do not remain in the resulting structure
    for geometry in geometries:
        assert len(geometry) == len(atoms)
        assert all(geometry.get_chemical_symbols())


def test_scan_ff_dihedral_requires_a_geometry_source():
    from imolcraft.calculator.dihedral import scan_ff_dihedral

    with pytest.raises(ValueError, match="Please provide one of them"):
        scan_ff_dihedral("unused.xml", [0.0], [0, 1, 2, 3])


def test_scan_ff_dihedral_checks_angle_count():
    from imolcraft.calculator.dihedral import scan_ff_dihedral

    with pytest.raises(ValueError, match="must be the same: 2 != 1"):
        scan_ff_dihedral(
            "unused.xml", [0.0, 10.0], [0, 1, 2, 3], atoms_list=[ETHANE]
        )


@pytest.mark.parametrize("ffxml", ["vsite_average2.xml", "vsite_average3.xml"])
def test_scan_ff_distance_with_virtual_sites(ffxml, tmp_path, monkeypatch):
    """Even with virtual sites, only real-atom coordinates go to the next point"""
    pytest.importorskip("openmm")
    from imolcraft.calculator.distance import scan_ff_distance

    monkeypatch.chdir(tmp_path)
    atoms = _succinonitrile()
    targets = [1.5, 1.6, 1.7]

    scanned, energies, geometries = scan_ff_distance(
        os.path.join(TESTS, "data", ffxml), list(targets), [2, 3], atoms=atoms
    )

    assert list(scanned) == targets
    assert len(energies) == len(targets)
    # Virtual sites do not remain in the resulting structure
    for geometry in geometries:
        assert len(geometry) == len(atoms)
        assert all(geometry.get_chemical_symbols())


def test_psi4_charge_calculator_accepts_directory_none(tmp_path, monkeypatch):
    """directory=None points at the current directory, as in the base class"""
    from imolcraft.calculator import Psi4ChargeCalculator

    monkeypatch.chdir(tmp_path)
    calc = Psi4ChargeCalculator(ETHANE, "resp", 0, "t")

    assert calc.directory == str(tmp_path)
    assert (tmp_path / "t.sdf").exists()
    assert calc.molecule.n_atoms == len(ETHANE)


def test_psi4_charge_calculator_creates_missing_directory(tmp_path):
    from imolcraft.calculator import Psi4ChargeCalculator

    target = tmp_path / "deep" / "nested"
    calc = Psi4ChargeCalculator(ETHANE, "resp", 0, "t", directory=str(target))

    assert calc.directory == str(target)
    assert (target / "t.sdf").exists()


def test_charge_calculator_does_not_mutate_module_defaults(tmp_path):
    """Passing custom params does not change the module-level defaults"""
    from imolcraft.calculator import charge as charge_module

    before = copy.deepcopy(charge_module.resp_params)
    calc = charge_module.ChargeCalculator(
        ETHANE, "resp", 0, "A", directory=str(tmp_path), params={"method": "b3lyp"}
    )

    assert calc.params["method"] == "b3lyp"
    assert charge_module.resp_params == before
    # The defaults that were not overridden are kept
    assert calc.params["basis"] == before["basis"]


def test_charge_calculator_params_are_deep_copies(tmp_path):
    """Rewriting a nested list does not leak into the others"""
    from imolcraft.calculator import charge as charge_module

    before = copy.deepcopy(charge_module.resp_params)
    a = charge_module.ChargeCalculator(
        ETHANE, "resp", 0, "A", directory=str(tmp_path)
    )
    b = charge_module.ChargeCalculator(
        ETHANE, "resp", 0, "B", directory=str(tmp_path)
    )

    a.params["ioplist"].append("6/50=1")
    a.params["basis"] = "sto-3g"

    assert b.params == before
    assert charge_module.resp_params == before


def _dihedral_calculator(tmp_path):
    from imolcraft.calculator import DihedralCalculator

    return DihedralCalculator(ETHANE, "t", directory=str(tmp_path))


@pytest.mark.parametrize("dihed_idx", [0, "0", [0]])
def test_do_ffscan_normalises_a_bare_index(dihed_idx, tmp_path, monkeypatch):
    """Both an int and a str are treated as a single scan"""
    from imolcraft.calculator import dihedral as dihedral_module

    calc = _dihedral_calculator(tmp_path)
    calls = []

    def fake_scan(ffxml, angles, dihed_atidx, **kwargs):
        calls.append(dihed_atidx)
        return (), (), ()

    monkeypatch.setattr(dihedral_module, "scan_ff_dihedral", fake_scan)
    calc.do_ffscan("unused.xml", dihed_idx=dihed_idx, ini_geom="FF")

    assert calls == [calc.scan_list[0]]


@pytest.mark.parametrize("angles", ["QM", None])
def test_do_ffscan_takes_the_angles_of_each_dihedral(angles, tmp_path, monkeypatch):
    """A QM scan starts at the angle of the input geometry, so the grids differ"""
    from imolcraft.calculator import DihedralCalculator
    from imolcraft.calculator import dihedral as dihedral_module

    calc = DihedralCalculator(molecule("CH3CH2OH"), "t", directory=str(tmp_path))
    grids = [[-10.0, 0.0, 10.0], [-14.0, -4.0, 6.0]]
    for scan, grid in zip(calc.qm_scan, grids, strict=True):
        scan["angle_deg"] = grid
    calls = []

    def fake_scan(ffxml, angles, dihed_atidx, **kwargs):
        calls.append(angles)
        return (), (), ()

    monkeypatch.setattr(dihedral_module, "scan_ff_dihedral", fake_scan)
    calc.do_ffscan("unused.xml", angles=angles, ini_geom="FF")

    assert calls == grids


def test_resolve_angles_uses_the_default_grid(tmp_path):
    calc = _dihedral_calculator(tmp_path)
    angles = calc._resolve_angles(0, None)
    assert list(angles) == list(np.arange(-180, 181, 10))


def test_resolve_angles_accepts_a_sequence(tmp_path):
    calc = _dihedral_calculator(tmp_path)
    angles = calc._resolve_angles(0, [-30, 0, 30])
    assert isinstance(angles, np.ndarray)
    assert list(angles) == [-30, 0, 30]


def test_resolve_angles_accepts_qm(tmp_path):
    calc = _dihedral_calculator(tmp_path)
    calc.qm_scan[0]["angle_deg"] = [-10.0, 0.0, 10.0]
    assert calc._resolve_angles(0, "QM") == [-10.0, 0.0, 10.0]


@pytest.mark.parametrize("angles", ["FF", "qm", ""])
def test_resolve_angles_rejects_other_strings(angles, tmp_path):
    """A string other than "QM" must not flow through as an angle list"""
    calc = _dihedral_calculator(tmp_path)
    with pytest.raises(ValueError, match='angles must be "QM"'):
        calc._resolve_angles(0, angles)


def test_pick_outer_atom_rejects_a_terminal_atom():
    """A dihedral is undefined without a neighbor other than the partner"""
    from imolcraft.calculator.dihedral import _pick_outer_atom

    # With implicit hydrogens, each carbon's only explicit neighbor is the partner
    mol = Chem.MolFromSmiles("CC")
    with pytest.raises(ValueError, match="has no other neighbour"):
        _pick_outer_atom(mol.GetAtomWithIdx(0), 0, 1)


@pytest.mark.parametrize(
    "smiles",
    ["CC", "CCC", "CCCC", "CCO", "CC(C)(C)C", "c1ccccc1CC", "CC(=O)OC",
     "CCCCCCCC", "C1CCCCC1CC", "FC(F)(F)CC", "N#CCC#N",
     "O=S(=O)(F)NS(=O)(=O)F"],
)
@pytest.mark.parametrize("add_hs", [True, False])
def test_get_rotatable_dihedral_never_yields_none(smiles, add_hs):
    """The rotatable-bond SMARTS forces degree >= 2 at both ends, so never None"""
    mol = Chem.MolFromSmiles(smiles)
    if add_hs:
        mol = Chem.AddHs(mol)

    dihedrals, elements = get_rotatable_dihedral(mol)
    for dihedral, elems in zip(dihedrals, elements):
        assert all(isinstance(i, int) for i in dihedral)
        assert len(set(dihedral)) == 4
        assert all(isinstance(e, str) and e for e in elems)


@pytest.mark.parametrize("allocated, threads", [(1, 1), (6, 4), (8, 8)])
def test_psi4_runs_on_the_allocated_cores_only(monkeypatch, allocated, threads):
    """A job pinned to a few cores of a large machine must not use them all"""
    monkeypatch.setattr(psi4geoopt.multiprocessing, "cpu_count", lambda: 64)
    monkeypatch.setattr(
        psi4geoopt.os, "sched_getaffinity", lambda pid: set(range(allocated)),
        raising=False,
    )
    assert Psi4GeoOptimizer(ETHANE.copy(), "hf", "6-31g").threads == threads


def test_psi4_uses_every_core_where_affinity_is_unknown(monkeypatch):
    monkeypatch.setattr(psi4geoopt.multiprocessing, "cpu_count", lambda: 11)
    monkeypatch.delattr(psi4geoopt.os, "sched_getaffinity", raising=False)
    assert Psi4GeoOptimizer(ETHANE.copy(), "hf", "6-31g").threads == 8


def _fake_program(directory, name, body):
    """An executable shell script called ``name`` in ``directory``"""
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    """The only directory on PATH, to be filled with fake programs"""
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", str(directory))
    return directory


def _distance_calculator(tmp_path):
    from imolcraft.calculator import DistanceCalculator

    return DistanceCalculator(
        ETHANE, 0, label="t", scan_idx=[[0, 1]], scan_ranges=[[1.06, 1.07]],
        directory=str(tmp_path),
    )


def _resp_calculator(tmp_path):
    from imolcraft.calculator import ChargeCalculator

    return ChargeCalculator(ETHANE, "resp", 0, "t", directory=str(tmp_path))


#: Each driver of Gaussian, as a function of tmp_path starting its QM run.
G16_RUNS = {
    "dihedral": lambda tmp_path: _dihedral_calculator(tmp_path).do_qmscan(),
    "distance": lambda tmp_path: _distance_calculator(tmp_path).do_qmscan(),
    "resp": lambda tmp_path: _resp_calculator(tmp_path).get_partialcharges(),
}


@pytest.mark.parametrize("run", G16_RUNS.values(), ids=G16_RUNS.keys())
def test_a_failed_gaussian_run_stops_the_qm_driver(run, tmp_path, bin_dir):
    """It used to go on and trip over the unfinished log, or return None for a scan"""
    _fake_program(bin_dir, "g16", 'echo " Error termination"; exit 1')
    with pytest.raises(RuntimeError, match=r"g16 failed with exit code 1: g16 < .*\.com"):
        run(tmp_path)


@pytest.mark.parametrize("run", G16_RUNS.values(), ids=G16_RUNS.keys())
def test_a_missing_gaussian_is_reported_before_the_run(run, tmp_path, bin_dir):
    with pytest.raises(FileNotFoundError, match="g16 not found on PATH"):
        run(tmp_path)


def test_resp_retries_antechamber_until_it_writes_the_mol2(tmp_path, bin_dir):
    """A failed attempt is not an error as long as a later one succeeds"""
    _fake_program(bin_dir, "g16", "exit 0")
    # fails twice, then writes the mol2 named after -o; shell builtins only,
    # since nothing else is on PATH
    _fake_program(bin_dir, "antechamber", f"""
for attempt in 1 2; do
    if [ ! -e "{tmp_path}/failed_$attempt" ]; then
        : > "{tmp_path}/failed_$attempt"
        exit 1
    fi
done
while [ "$1" != "-o" ]; do shift; done
printf '@<TRIPOS>ATOM\\n1 C 0.0 0.0 0.0 C 1 MOL -0.5\\n' > "$2"
""")
    calc = _resp_calculator(tmp_path)
    calc.get_partialcharges()

    assert calc.partial_charges == [-0.5]
    assert (tmp_path / "failed_2").exists()


def test_a_missing_psi4_is_reported_before_the_run(tmp_path, bin_dir):
    optimizer = Psi4GeoOptimizer(
        ETHANE, "hf", "sto-3g", charge=0, multiplicity=1, label=str(tmp_path / "x")
    )
    with pytest.raises(FileNotFoundError, match="psi4 not found on PATH"):
        optimizer.calculate(ETHANE)


def test_a_failed_psi4_run_is_reported_with_its_exit_code(tmp_path, bin_dir):
    _fake_program(bin_dir, "psi4", "exit 2")
    optimizer = Psi4GeoOptimizer(
        ETHANE, "hf", "sto-3g", charge=0, multiplicity=1, label=str(tmp_path / "x")
    )
    with pytest.raises(RuntimeError, match="psi4 failed with exit code 2"):
        optimizer.calculate(ETHANE)


def test_resp_does_not_take_the_mol2_of_an_earlier_run_for_a_failed_one(
    tmp_path, bin_dir
):
    """
    The retry loop stops at the first mol2 it finds, so one left by an earlier
    run of the same label would end it with the charges of that run
    """
    _fake_program(bin_dir, "g16", "exit 0")
    _fake_program(bin_dir, "antechamber", f': > "{tmp_path}/started"; exit 1')
    stale = tmp_path / "t_resp.mol2"
    stale.write_text("@<TRIPOS>ATOM\n1 C 0.0 0.0 0.0 C 1 MOL 9.9\n")

    with pytest.raises(ValueError, match="Antechamber failed to generate the mol2"):
        _resp_calculator(tmp_path).get_partialcharges()
    assert (tmp_path / "started").exists()
    assert not stale.exists()


def test_a_finished_dihedral_scan_is_not_run_again(tmp_path, monkeypatch):
    """A second pass over the scans reads the log the first one left"""
    scan_log = os.path.join(TESTS, "data", "test_dihed_0.log")
    directory = tmp_path / "bin"
    directory.mkdir()
    _fake_program(
        directory, "g16", f'echo run >> "{tmp_path}/runs"; cat "{scan_log}"'
    )
    monkeypatch.setenv("PATH", str(directory), prepend=os.pathsep)
    work = tmp_path / "work"
    work.mkdir()

    first = _dihedral_calculator(work)
    first.do_qmscan(dihed_idx=[0])
    # a new calculator, as when the script is started again
    second = _dihedral_calculator(work)
    second.do_qmscan(dihed_idx=[0], reuse=True)

    assert (tmp_path / "runs").read_text().splitlines() == ["run"]
    assert len(second.qm_scan[0]["angle_deg"]) > 1
    assert np.array_equal(
        second.qm_scan[0]["energy_kjmol"], first.qm_scan[0]["energy_kjmol"]
    )

    # nothing is reused unless asked for
    second.do_qmscan(dihed_idx=[0])
    assert (tmp_path / "runs").read_text().splitlines() == ["run", "run"]


def test_load_g16scan_leaves_the_log_as_gaussian_wrote_it(tmp_path):
    """
    The version banner is adjusted for cclib in memory: a log rewritten on
    disk would no longer be the one its record vouches for
    """
    log = tmp_path / "scan.log"
    text = open(os.path.join(TESTS, "data", "test_dihed_0.log")).read()
    # the banner as an Apple build prints it, which is the one that needs joining
    assert "Apple_M1-G16RevC.02 " in text
    log.write_text(text.replace("Apple_M1-G16RevC.02 ", "Apple M1-G16RevC.02 ", 1))
    before = log.read_bytes()

    angle, energy, atoms_list = load_g16scan(str(log))

    assert len(angle) == len(energy) == len(atoms_list) > 1
    assert log.read_bytes() == before


def test_a_finished_distance_scan_is_not_run_again(tmp_path, monkeypatch):
    """Each point starts from the result of the one before, read from its log"""
    scan_log = os.path.join(TESTS, "data", "test_dihed_0.log")
    directory = tmp_path / "bin"
    directory.mkdir()
    _fake_program(
        directory, "g16", f'echo run >> "{tmp_path}/runs"; cat "{scan_log}"'
    )
    monkeypatch.setenv("PATH", str(directory), prepend=os.pathsep)
    work = tmp_path / "work"
    work.mkdir()

    first = _distance_calculator(work)
    first.do_qmscan()
    second = _distance_calculator(work)
    second.do_qmscan(reuse=True)

    # two scan points, each run once
    assert (tmp_path / "runs").read_text().splitlines() == ["run", "run"]
    assert second.qm_scan[0]["distance_A"] == first.qm_scan[0]["distance_A"]
    assert second.qm_scan[0]["energy_kjmol"] == first.qm_scan[0]["energy_kjmol"]
