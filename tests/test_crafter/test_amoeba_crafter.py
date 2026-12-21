"""
Tests of the AMOEBA liquids of the Crafter: ions taken out of a Tinker
parameter file, the molecule PDB written from a Tinker xyz, and the
``fftype: amoeba`` YAML that packs Poltype2 molecules into a box.

The ion parameters are made up and written into the test's own copy of the
hand-written AMOEBA settings; no Tinker or Poltype2 parameter file is used.
"""
import os
import shutil

import pytest
import yaml
from openmm import (
    AmoebaMultipoleForce,
    Context,
    Platform,
    Vec3,
    VerletIntegrator,
    XmlSerializer,
    app,
    unit,
)

from imolcraft.crafter import Crafter
from imolcraft.crafter.amoeba import (
    extract_tinker_ion,
    merge_amoeba_xml,
    read_tinker_xyz,
    tinker2pdb,
    tinker2xml,
)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
HEADER = os.path.join(DATA, "amoeba_bio18_settings.prm")
FSA_KEY = os.path.join(DATA, "fsa_amoeba.key")
FSA_XYZ = os.path.join(DATA, "fsa_amoeba.xyz")
EC_KEY = os.path.join(DATA, "ec_amoeba.key")
EC_XYZ = os.path.join(DATA, "ec_amoeba.xyz")

pytestmark = pytest.mark.skipif(
    not hasattr(app, "TinkerFiles"), reason="needs openmm.app.TinkerFiles (OpenMM >= 8.2)"
)

#: Made-up ions in the layout of amoebabio18: a cation with a self pair term,
#: a second one with a pair term to a class of some other molecule, two
#: types sharing a symbol, a reference whose quotation spans two lines and a
#: term the converter does not translate (which must not matter for an ion).
_IONS = """
Reference text: A. Author, "A made-up
paper", J. Test. 1, 1 (2026)

atom        351   92    X+    "Test Cation X+"               3     6.941    0
atom        352   93    Y+    "Test Cation Y+"              11    22.990    0
atom        353   94    Z+    "Test Cation Z+ one"          19    39.098    0
atom        354   95    Z+    "Test Cation Z+ two"          37    85.468    0
atom        401   60    C     "Some Carbon"                  6    12.011    4

vdw          60               3.8000     0.1000
vdw          92               2.1000     0.0500
vdw          93               2.9000     0.2500
vdw          94               3.6000     0.3400
vdw          95               3.9000     0.3800

vdwpr        92   92          2.2000     0.0600
vdwpr        60   93          3.3000     0.2000

ureybrad     60   60   60     1.0000     1.0000

multipole   351    0    0               1.00000
                                        0.00000    0.00000    0.00000
                                        0.00000
                                        0.00000    0.00000
                                        0.00000    0.00000    0.00000
multipole   352    0    0               1.00000
                                        0.00000    0.00000    0.00000
                                        0.00000
                                        0.00000    0.00000
                                        0.00000    0.00000    0.00000

polarize    351          0.0300     0.3900
polarize    352          0.1200     0.3900
"""


@pytest.fixture
def ions_prm(tmp_path):
    """A complete parameter file: the settings plus the made-up ions."""
    path = tmp_path / "test_ions.prm"
    path.write_text(open(HEADER).read() + _IONS)
    return str(path)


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


# -- extract_tinker_ion ---------------------------------------------------------


def test_extract_ion_by_symbol(ions_prm, tmp_path):
    key, xyz = extract_tinker_ion(ions_prm, "X+", str(tmp_path / "x.key"), str(tmp_path / "x.xyz"))
    text = open(key).read()
    assert "parameters" not in text  # self-contained: the settings are copied
    assert "torsionunit 0.5" in text
    assert 'atom 351 92 X+ "Test Cation X+" 3 6.941 0' in text
    assert "vdw 92 2.1000 0.0500" in text
    assert "vdwpr 92 92 2.2000 0.0600" in text
    assert "polarize 351 0.0300 0.3900" in text
    assert text.count("multipole") == 1
    # nothing of the other atoms comes along
    assert "352" not in text and "ureybrad" not in text and "vdw 60" not in text
    atoms = read_tinker_xyz(xyz)
    assert [(a["type"], a["position"], a["bonded"]) for a in atoms] == [("351", (0.0, 0.0, 0.0), [])]


def test_extract_ion_by_type_drops_foreign_pair_terms(ions_prm, tmp_path, capsys):
    key, _ = extract_tinker_ion(ions_prm, 352, str(tmp_path / "y.key"), str(tmp_path / "y.xyz"))
    text = open(key).read()
    assert "Y+" in text and "vdw 93 2.9000 0.2500" in text
    assert "vdwpr" not in text
    assert "vdwpr 60 93" in capsys.readouterr().out


@pytest.mark.parametrize("atom, match", [
    ("Z+", r"2 atom types with the symbol 'Z\+' \(353, 354\)"),
    ("W+", r"0 atom types with the symbol 'W\+'"),
    ("999", "has no atom type 999"),
    ("353", "no multipole, polarize parameters for atom type 353"),
])
def test_extract_ion_refuses(ions_prm, tmp_path, atom, match):
    with pytest.raises(ValueError, match=match):
        extract_tinker_ion(ions_prm, atom, str(tmp_path / "z.key"), str(tmp_path / "z.xyz"))


def test_extracted_ion_reproduces_tinkerfiles(ions_prm, tmp_path):
    """
    Two X+ cations taken out and converted, merged with EC, and compared with
    TinkerFiles reading the settings, the EC key and the cation lines at
    once (PME, mutual).
    """
    key, xyz = extract_tinker_ion(ions_prm, "X+", str(tmp_path / "x.key"), str(tmp_path / "x.xyz"))
    ion_xml = tinker2xml(key, xyz, str(tmp_path / "x.xml"), resname="X")
    ec_xml = tinker2xml(EC_KEY, EC_XYZ, str(tmp_path / "ec.xml"), resname="EC", header=HEADER)
    merged = merge_amoeba_xml([ec_xml, ion_xml], str(tmp_path / "all.xml"))

    atoms = read_tinker_xyz(EC_XYZ)
    lines = [
        f"{a['index']} {a['symbol']} {a['position'][0]} {a['position'][1]} "
        f"{a['position'][2]} {a['type']} " + " ".join(map(str, a["bonded"]))
        for a in atoms
    ]
    n = len(atoms)
    lines += [f"{n + 1} X+ 3.5 0.5 0.0 351", f"{n + 2} X+ -0.5 3.8 1.0 351"]
    box_xyz = tmp_path / "box.xyz"
    box_xyz.write_text(f"{n + 2} box\n" + "\n".join(lines) + "\n")

    # one file, as TinkerFiles needs; the settings the ion key repeats are the same
    ec_lines = "".join(line for line in open(EC_KEY) if not line.startswith("parameters"))
    combined = tmp_path / "combined.key"
    combined.write_text(open(HEADER).read() + ec_lines + "\n" + open(key).read())

    box = [Vec3(3, 0, 0), Vec3(0, 3, 0), Vec3(0, 0, 3)] * unit.nanometer
    settings = dict(nonbondedMethod=app.PME, nonbondedCutoff=1.2 * unit.nanometer,
                    polarization="mutual", mutualInducedTargetEpsilon=1e-6,
                    ewaldErrorTolerance=1e-5)
    tinker = app.TinkerFiles(str(box_xyz), str(combined), periodicBoxVectors=box)
    reference = _energies(tinker.createSystem(**settings), tinker.positions)
    converted = _energies(app.ForceField(merged).createSystem(tinker.topology, **settings),
                          tinker.positions)
    for name, energy in reference.items():
        assert converted[name] == pytest.approx(energy, abs=1e-8), name


# -- tinker2pdb -------------------------------------------------------------------


def test_tinker2pdb_matches_the_template(tmp_path):
    pdbfile = tinker2pdb(EC_KEY, EC_XYZ, str(tmp_path / "ec.pdb"), resname="EC", header=HEADER)
    pdb = app.PDBFile(pdbfile)
    atoms = read_tinker_xyz(EC_XYZ)
    assert [r.name for r in pdb.topology.residues()] == ["EC"]
    assert [a.name for a in pdb.topology.atoms()][:3] == ["C1", "O2", "C3"]
    assert sorted(a.element.symbol for a in pdb.topology.atoms()) == sorted(["C"] * 3 + ["O"] * 3 + ["H"] * 4)
    assert pdb.topology.getNumBonds() == sum(len(a["bonded"]) for a in atoms) // 2
    first = pdb.positions[0].value_in_unit(unit.angstrom)
    assert tuple(first) == pytest.approx(atoms[0]["position"], abs=1e-3)
    # the template of the XML written from the same files is found
    xml = tinker2xml(EC_KEY, EC_XYZ, str(tmp_path / "ec.xml"), resname="EC", header=HEADER)
    app.ForceField(xml).createSystem(pdb.topology, polarization="direct")


# -- the Crafter ----------------------------------------------------------------------


def _write_yaml(tmp_path, molecules, **structure):
    """An fftype: amoeba YAML next to copies of the Poltype2 files."""
    for name in (FSA_KEY, FSA_XYZ, EC_KEY, EC_XYZ, HEADER):
        shutil.copy(name, tmp_path)
    data = {
        "forcefield": {"fftype": "amoeba", "header": os.path.basename(HEADER)},
        "structure": {"type": "liquid", "molecules": molecules, **structure},
    }
    path = tmp_path / "crafter.yml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


_MOLECULES = [
    {"prm": "test_ions.prm", "atom": "X+", "resname": "X"},
    {"key": "fsa_amoeba.key", "xyz": "fsa_amoeba.xyz", "resname": "FSI"},
    {"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz"},
]


@pytest.mark.skipif(shutil.which("packmol") is None, reason="needs packmol")
def test_crafter_builds_an_amoeba_liquid(ions_prm, tmp_path, monkeypatch):
    ymlfile = _write_yaml(tmp_path, _MOLECULES, nmols=[2, 2, 6], cell_A=[30.0, 30.0, 30.0],
                          fixed_property="nmols", priority_property="cell")
    workdir = tmp_path / "run"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    craft = Crafter(ymlfile)  # paths are relative to the YAML, not to the cwd
    assert craft.is_amoeba
    assert craft.params_geoopt is None and craft.params_charge is None
    assert [m["resname"] for m in craft.structure["molecules"]] == ["X", "FSI", "M3"]
    craft.prep()  # nothing to compute, but harmless
    craft.build()

    for name in ("amoeba.xml", "supercell.pdb", "supercell_bonds.pdb", "system.xml",
                 "MOL_0/MOL_0.key", "MOL_0/MOL_0.xyz"):
        assert (workdir / name).is_file(), name
    for i in range(3):
        assert (workdir / f"MOL_{i}" / f"MOL_{i}.xml").is_file()
        assert (workdir / f"MOL_{i}" / f"MOL_{i}.pdb").is_file()

    topology = app.PDBFile("supercell_bonds.pdb").topology
    assert [r.name for r in topology.residues()] == ["X"] * 2 + ["FSI"] * 2 + ["M3"] * 6
    assert topology.getNumAtoms() == 2 + 2 * 9 + 6 * 10

    system = XmlSerializer.deserialize(open("system.xml").read())
    multipoles = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
    charges = {
        r.name: round(sum(multipoles.getMultipoleParameters(a.index)[0].value_in_unit(
            unit.elementary_charge) for a in r.atoms()), 6)
        for r in topology.residues()
    }
    assert charges == {"X": 1.0, "FSI": -1.0, "M3": 0.0}

    # the box samples with the merged force field
    rebuilt = app.ForceField("amoeba.xml").createSystem(
        topology, nonbondedMethod=app.PME, polarization="direct"
    )
    assert rebuilt.getNumParticles() == system.getNumParticles()


def test_get_ffxml_writes_the_merged_force_field(ions_prm, tmp_path, monkeypatch):
    ymlfile = _write_yaml(tmp_path, _MOLECULES, nmols=[1, 1, 1])
    monkeypatch.chdir(tmp_path)
    craft = Crafter(ymlfile)
    craft.get_ffxml()
    text = open("amoeba.xml").read()
    for resname in ("X", "FSI", "M3"):
        assert f'<Residue name="{resname}"' in text


@pytest.mark.parametrize("molecules, structure, error, match", [
    (["ec.pdb"], {}, ValueError, r"molecules\[0\] is 'ec.pdb'"),
    ([{"key": "ec_amoeba.key"}], {}, ValueError, r"needs either key and xyz"),
    ([{"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz", "charge": 0}], {}, ValueError,
     r"needs either key and xyz"),
    ([{"key": "missing.key", "xyz": "ec_amoeba.xyz"}], {}, FileNotFoundError, "missing.key"),
    ([{"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz", "resname": "A"},
      {"key": "fsa_amoeba.key", "xyz": "fsa_amoeba.xyz", "resname": "A"}], {}, ValueError,
     "share a resname"),
    ([{"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz"}], {"type": "crystal"},
     ValueError, "needs structure.cif"),
    ([{"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz"}], {"type": "glass"},
     NotImplementedError, "liquids and crystals"),
])
def test_amoeba_yaml_is_checked(tmp_path, molecules, structure, error, match):
    ymlfile = _write_yaml(tmp_path, molecules)
    if structure:
        data = yaml.safe_load(open(ymlfile))
        data["structure"].update(structure)
        open(ymlfile, "w").write(yaml.safe_dump(data))
    with pytest.raises(error, match=match):
        Crafter(ymlfile)


# -- crystals --------------------------------------------------------------------------

#: Residue names of the 40-atom electrolyte box and the made-up ion standing in
#: for its Li+ (same element, so the CIF molecule matches it).
_BOX_PDB = os.path.join(DATA, "amoeba_electrolyte.pdb")


def _write_cif(path):
    """The electrolyte box (Li+, FSI-, three EC in a 3 nm cell) as a CIF file."""
    from ase.io import read, write

    atoms = read(_BOX_PDB)
    atoms.pbc = True
    write(str(path), atoms, format="cif")
    return atoms


def _crystal_yaml(tmp_path, molecules, repeat):
    _write_cif(tmp_path / "box.cif")
    ymlfile = _write_yaml(tmp_path, molecules)
    data = yaml.safe_load(open(ymlfile))
    data["structure"] = {"type": "crystal", "cif": "box.cif", "repeat": repeat,
                         "molecules": molecules}
    open(ymlfile, "w").write(yaml.safe_dump(data))
    return ymlfile


def test_crafter_builds_an_amoeba_crystal(ions_prm, tmp_path, monkeypatch):
    """
    The molecules of a CIF are matched to the Poltype2 results and ions by
    their elements and bonds, whatever the order of the entries; the
    supercell gets the residue names of the entries and an AMOEBA System.
    """
    molecules = [_MOLECULES[2], _MOLECULES[0], _MOLECULES[1]]      # EC, ion, FSI
    ymlfile = _crystal_yaml(tmp_path, molecules, repeat=[1, 1, 2])
    workdir = tmp_path / "run"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    craft = Crafter(ymlfile)
    craft.build()

    topology = app.PDBFile("supercell_bonds.pdb").topology
    counts = {}
    for residue in topology.residues():
        counts[residue.name] = counts.get(residue.name, 0) + 1
    assert counts == {"FSI": 2, "M1": 6, "X": 2}
    assert topology.getNumAtoms() == 80
    assert topology.getUnitCellDimensions()[2].value_in_unit(unit.nanometer) == pytest.approx(6.0, abs=1e-3)

    system = XmlSerializer.deserialize(open("system.xml").read())
    multipoles = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
    charges = {
        r.name: round(sum(multipoles.getMultipoleParameters(a.index)[0].value_in_unit(
            unit.elementary_charge) for a in r.atoms()), 6)
        for r in topology.residues()
    }
    assert charges == {"FSI": -1.0, "M1": 0.0, "X": 1.0}

    # the molecules keep the geometry of the CIF: the energy of every
    # intramolecular term is twice that of the original box
    crystal = _energies(system, app.PDBFile("supercell_bonds.pdb").positions)
    box = app.PDBFile(_BOX_PDB)
    original = _energies(
        app.ForceField(os.path.join(DATA, "amoeba_electrolyte.xml")).createSystem(
            box.topology, nonbondedMethod=app.PME, polarization="direct"
        ),
        box.positions,
    )
    for name in ("AmoebaBondForce", "AmoebaAngleForce", "AmoebaInPlaneAngleForce",
                 "AmoebaStretchBendForce", "AmoebaOutOfPlaneBendForce", "PeriodicTorsionForce"):
        assert crystal[name] == pytest.approx(2 * original[name], rel=1e-6, abs=1e-6), name


def test_crystal_molecule_without_an_entry_is_refused(ions_prm, tmp_path, monkeypatch):
    ymlfile = _crystal_yaml(tmp_path, [_MOLECULES[0], _MOLECULES[1]], repeat=[1, 1, 1])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"matches 0 entries"):
        Crafter(ymlfile).build()


def test_tinker_entries_need_fftype_amoeba(tmp_path):
    ymlfile = _write_yaml(tmp_path, [{"key": "ec_amoeba.key", "xyz": "ec_amoeba.xyz"}])
    data = yaml.safe_load(open(ymlfile))
    data["forcefield"] = {"fftype": "gaff-2.11"}
    data["geoopt"], data["charge"] = {}, {}
    open(ymlfile, "w").write(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="need forcefield.fftype: amoeba"):
        Crafter(ymlfile)
