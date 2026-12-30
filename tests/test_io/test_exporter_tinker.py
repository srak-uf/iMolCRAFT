"""
Tests of the Tinker export (``exporter(..., fmt="tinker")``) of an AMOEBA box:
the parameter, xyz and key files, checked by reading them back with OpenMM's
TinkerFiles and comparing every energy term with the ForceField XML.
"""
import os

import pytest
from openmm import Context, Platform, VerletIntegrator, app, unit

from imolcraft.crafter.amoeba import TINKER_RUN_SETTINGS, _smooth_grid, read_tinker_xyz
from imolcraft.io._exporter import exporter

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PDB = os.path.join(DATA, "amoeba_electrolyte.pdb")  # 1 FSI, 3 EC, 1 Li in a 30 A box
FFXML = os.path.join(DATA, "amoeba_electrolyte.xml")

pytestmark = pytest.mark.skipif(
    not hasattr(app, "TinkerFiles"), reason="needs openmm.app.TinkerFiles (OpenMM >= 8.2)"
)


def _energies(system, positions):
    """Potential energy of every force of ``system``, in kcal/mol."""
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)
    context = Context(system, VerletIntegrator(0.001), Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    energies = {}
    for i, force in enumerate(system.getForces()):
        energy = context.getState(getEnergy=True, groups={i}).getPotentialEnergy()
        name = force.getName()
        energies[name] = energies.get(name, 0.0) + energy.value_in_unit(unit.kilocalorie_per_mole)
    return energies


def _key(path):
    """The settings of a key file: keyword -> rest of the line."""
    settings = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            keyword, _, value = line.partition(" ")
            settings[keyword] = value.strip()
    return settings


@pytest.fixture
def exported(tmp_path):
    exporter(PDB, None, str(tmp_path / "box"), fmt="tinker", ffxml=FFXML)
    return tmp_path


def test_tinker_files_reproduce_the_force_field(exported):
    """TinkerFiles reading the exported .prm/.xyz builds the System of the XML (PME, mutual)."""
    pdb = app.PDBFile(PDB)
    box = pdb.topology.getPeriodicBoxVectors()
    tinker = app.TinkerFiles(str(exported / "box.xyz"), str(exported / "box.prm"),
                             periodicBoxVectors=box)
    settings = dict(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                    polarization="mutual", mutualInducedTargetEpsilon=1e-6,
                    ewaldErrorTolerance=1e-5)
    reference = _energies(app.ForceField(FFXML).createSystem(pdb.topology, **settings),
                          tinker.positions)
    written = _energies(tinker.createSystem(**settings), tinker.positions)
    # in-plane angles included: Tinker finds them from the out-of-plane bends
    assert "AmoebaInPlaneAngleForce" in written
    assert set(written) == set(reference)
    for name, energy in reference.items():
        assert written[name] == pytest.approx(energy, abs=1e-8), name


def test_tinker_xyz_holds_types_and_bonds(exported):
    pdb = app.PDBFile(PDB)
    atoms = read_tinker_xyz(str(exported / "box.xyz"))
    assert len(atoms) == pdb.topology.getNumAtoms()
    # no box line: the box is in the key file
    assert open(exported / "box.xyz").read().splitlines()[1].split()[1] == "O"
    assert sum(len(a["bonded"]) for a in atoms) == 2 * pdb.topology.getNumBonds()
    by_residue = {}
    for atom, residue in zip(atoms, (a.residue.name for a in pdb.topology.atoms())):
        by_residue.setdefault(residue, set()).add(atom["type"])
    assert by_residue == {"FSI": {"401", "402", "403", "404"},
                          "EC": {"501", "502", "503", "504", "505"}, "LI": {"351"}}
    assert atoms[-1]["symbol"] == "Li" and atoms[-1]["bonded"] == []


def test_tinker_prm_is_self_contained(exported):
    text = open(exported / "box.prm").read()
    assert not any(line.startswith("parameters") for line in text.splitlines())
    # the units are folded into the constants
    assert "torsionunit             1.0" in text
    # Tinker's default stretch-bend unit (1/radian) is the one the constants
    # are written for; an explicit "strbndunit 1.0" made the term 57 times larger
    assert not any(line.startswith("strbndunit") for line in text.splitlines())
    assert "mpole-14-scale          0.4" in text
    assert 'atom     351     92    Li  "LI Li"    3      6.941   0' in text


def test_in_plane_angles_are_written_as_anglep(exported):
    """
    Tinker9 takes an ``angle`` line as a plain angle, so the in-plane angles
    at the carbonyl carbon of EC (class 503) go back to ``anglep``, as in the
    Poltype2 key, and the others stay ``angle``.
    """
    lines = [line.split() for line in open(exported / "box.prm")]
    kinds = {tuple(f[1:4]): f[0] for f in lines if f and f[0] in ("angle", "anglep")}
    assert kinds[("502", "503", "504")] == "anglep"
    assert kinds[("502", "503", "502")] == "anglep"
    assert kinds[("501", "502", "503")] == "angle"
    assert {k for (_, centre, _), k in kinds.items() if centre != "503"} == {"angle"}


def test_tinker_key_layout(exported):
    key = _key(exported / "box.key")
    assert key["parameters"] == "box.prm"
    assert [key[k] for k in ("x-axis", "y-axis", "z-axis")] == ["30.0000"] * 3
    assert [key[k] for k in ("alpha", "beta", "gamma")] == ["90.0000"] * 3
    # 1.2 points per Angstrom: 36 for 30 A
    assert key["pme-grid"] == "36 36 36"
    assert key["ewald-cutoff"] == key["vdw-cutoff"] == "9.0"
    assert "ewald" in key and "vdw-correction" in key
    assert key["polar-eps"] == "1e-05" and key["barostat"] == "montecarlo"


def test_tinker_key_settings_replace_defaults(tmp_path):
    exporter(PDB, None, str(tmp_path / "box"), fmt="tinker", ffxml=FFXML,
             settings={"cutoff": 12.0, "tau-temperature": 0.5})
    key = _key(tmp_path / "box.key")
    assert key["ewald-cutoff"] == "12.0" and key["tau-temperature"] == "0.5"
    assert key["thermostat"] == TINKER_RUN_SETTINGS["thermostat"]


@pytest.mark.parametrize("kwargs, match", [
    (dict(settings={"cutof": 9.0}), "Unknown run settings"),
    (dict(settings={"cutoff": 15.0}), "not shorter than half the box"),
])
def test_tinker_export_refuses(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        exporter(PDB, None, str(tmp_path / "box"), fmt="tinker", ffxml=FFXML, **kwargs)


def test_tinker_export_needs_the_force_field_xml(tmp_path):
    with pytest.raises(ValueError, match="needs ffxml="):
        exporter(PDB, None, str(tmp_path / "box"), fmt="tinker")


def test_ffxml_is_only_for_tinker(tmp_path):
    with pytest.raises(ValueError, match="only used with fmt='tinker'"):
        exporter(PDB, None, str(tmp_path / "box"), fmt="gmx", ffxml=FFXML)


def test_tinker_export_needs_a_box(tmp_path):
    pdb = app.PDBFile(PDB)
    pdb.topology.setPeriodicBoxVectors(None)
    nobox = tmp_path / "nobox.pdb"
    with open(nobox, "w") as f:
        app.PDBFile.writeFile(pdb.topology, pdb.positions, f)
    with pytest.raises(ValueError, match="has no box"):
        exporter(str(nobox), None, str(tmp_path / "box"), fmt="tinker", ffxml=FFXML)


@pytest.mark.parametrize("n, grid", [(36, 36), (59, 60), (37, 40), (49, 50), (97, 100)])
def test_smooth_grid(n, grid):
    assert _smooth_grid(n) == grid
