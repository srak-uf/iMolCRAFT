"""
AMOEBA valence and van der Waals terms in DMFF, checked against OpenMM.

OpenMM (Reference platform) is the reference everywhere: the same force field
and coordinates are evaluated by both and every term has to agree.
"""

import re
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest
from dmff import Hamiltonian

from imolcraft.trainer.amoeba import AmoebaHamiltonian, compare_with_openmm
from imolcraft.trainer.amoeba import _tables, vdw
from imolcraft.trainer.amoeba.compare import OpenMMReference, build_pairs, dmff_energies
from imolcraft.trainer.amoeba.generators import SYSTEM_KWARG

DATA = Path(__file__).parent.parent / "data"
#: FSI-, Li+ and three ethylene carbonates (40 atoms) in a 3 nm cell.
ELECTROLYTE_XML = str(DATA / "amoeba_electrolyte.xml")
ELECTROLYTE_PDB = str(DATA / "amoeba_electrolyte.pdb")

#: Agreement asked of every term, kJ/mol.
TOL = 1e-6

# Two ethene molecules with a made-up force field. Not a real parametrisation:
# it is written to reach what the electrolyte box does not have, namely
# pi-torsions, explicit van der Waals pairs, wildcard and duplicate
# out-of-plane entries, a second and third ideal angle, entries written in
# the reverse class order, stretch-bends with k1 != k2, and a hydrogen class
# with reduction 0 (no reduction).
ETHENE_XML = """<ForceField>
  <AtomTypes>
    <Type name="1" class="1" element="C" mass="12.011" />
    <Type name="2" class="2" element="H" mass="1.008" />
    <Type name="3" class="3" element="H" mass="1.008" />
  </AtomTypes>
  <Residues>
    <Residue name="ETH">
      <Atom name="C1" type="1" />
      <Atom name="C2" type="1" />
      <Atom name="H1" type="2" />
      <Atom name="H2" type="2" />
      <Atom name="H3" type="3" />
      <Atom name="H4" type="3" />
      <Bond atomName1="C1" atomName2="C2" />
      <Bond atomName1="C1" atomName2="H1" />
      <Bond atomName1="C1" atomName2="H2" />
      <Bond atomName1="C2" atomName2="H3" />
      <Bond atomName1="C2" atomName2="H4" />
    </Residue>
  </Residues>
  <AmoebaBondForce bond-cubic="-25.5" bond-quartic="379.3125">
    <Bond class1="1" class2="1" length="0.1337" k="250000.0" />
    <Bond class1="2" class2="1" length="0.1085" k="150000.0" />
    <Bond class1="1" class2="3" length="0.1090" k="140000.0" />
  </AmoebaBondForce>
  <AmoebaAngleForce angle-cubic="-0.014" angle-quartic="0.000056" angle-pentic="-0.0000007" angle-sextic="0.000000022">
    <Angle class1="2" class2="1" class3="2" k="0.045" angle1="117.0" />
    <Angle class1="1" class2="1" class3="2" k="0.060" angle1="120.0" angle2="121.5" />
    <Angle class1="3" class2="1" class3="3" k="0.047" angle1="116.5" />
    <Angle class1="3" class2="1" class3="1" k="0.058" angle1="119.0" angle2="122.0" angle3="123.0" />
  </AmoebaAngleForce>
  <AmoebaOutOfPlaneBendForce type="ALLINGER" opbend-cubic="-0.014" opbend-quartic="0.000056" opbend-pentic="-0.0000007" opbend-sextic="0.000000022">
    <Angle class1="3" class2="1" class3="1" class4="3" k="0.020" />
    <Angle class1="3" class2="1" class3="3" class4="1" k="0.020" />
    <Angle class1="2" class2="1" class3="" class4="" k="0.015" />
    <Angle class1="1" class2="1" class3="" class4="" k="0.030" />
  </AmoebaOutOfPlaneBendForce>
  <AmoebaStretchBendForce stretchBendUnit="1.0">
    <StretchBend class1="2" class2="1" class3="2" k1="12.0" k2="12.0" />
    <StretchBend class1="1" class2="1" class3="2" k1="9.0" k2="15.0" />
    <StretchBend class1="3" class2="1" class3="3" k1="11.0" k2="11.0" />
    <StretchBend class1="3" class2="1" class3="1" k1="14.0" k2="8.0" />
  </AmoebaStretchBendForce>
  <AmoebaPiTorsionForce piTorsionUnit="1.0">
    <PiTorsion class1="1" class2="1" k="28.0" />
  </AmoebaPiTorsionForce>
  <PeriodicTorsionForce>
    <Proper class1="2" class2="1" class3="1" class4="3" k1="0.0" phase1="0.0" periodicity1="1" k2="11.0" phase2="3.141592653589793" periodicity2="2" k3="0.0" phase3="0.0" periodicity3="3" />
  </PeriodicTorsionForce>
  <AmoebaVdwForce type="BUFFERED-14-7" radiusrule="CUBIC-MEAN" radiustype="R-MIN" radiussize="DIAMETER" epsilonrule="HHG" vdw-13-scale="0.0" vdw-14-scale="1.0" vdw-15-scale="1.0">
    <Vdw class="1" sigma="0.382" epsilon="0.42" reduction="0.0" />
    <Vdw class="2" sigma="0.298" epsilon="0.10" reduction="0.91" />
    <Vdw class="3" sigma="0.290" epsilon="0.12" reduction="0.0" />
    <Pair class1="1" class2="2" sigma="0.350" epsilon="0.20" />
    <Pair class1="3" class2="2" sigma="0.300" epsilon="0.09" />
  </AmoebaVdwForce>
</ForceField>
"""

# The second molecule sits across the cell boundary, 0.36 nm from the first
# through the periodic image, so a 0.45 nm cutoff has pairs inside the taper.
ETHENE_PDB = """CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
HETATM    1  C1  ETH A   1      -0.665   0.000   0.000  1.00  0.00           C
HETATM    2  C2  ETH A   1       0.665   0.000   0.000  1.00  0.00           C
HETATM    3  H1  ETH A   1      -1.230   0.920   0.000  1.00  0.00           H
HETATM    4  H2  ETH A   1      -1.230  -0.920   0.000  1.00  0.00           H
HETATM    5  H3  ETH A   1       1.230   0.920   0.000  1.00  0.00           H
HETATM    6  H4  ETH A   1       1.230  -0.920   0.000  1.00  0.00           H
HETATM    7  C1  ETH A   2       0.100   0.400 -16.400  1.00  0.00           C
HETATM    8  C2  ETH A   2       0.900   1.460 -16.300  1.00  0.00           C
HETATM    9  H1  ETH A   2      -0.980   0.470 -16.450  1.00  0.00           H
HETATM   10  H2  ETH A   2       0.530  -0.590 -16.480  1.00  0.00           H
HETATM   11  H3  ETH A   2       0.470   2.450 -16.220  1.00  0.00           H
HETATM   12  H4  ETH A   2       1.980   1.390 -16.250  1.00  0.00           H
CONECT    1    2    3    4
CONECT    2    1    5    6
CONECT    3    1
CONECT    4    1
CONECT    5    2
CONECT    6    2
CONECT    7    8    9   10
CONECT    8    7   11   12
CONECT    9    7
CONECT   10    7
CONECT   11    8
CONECT   12    8
END
"""

ETHENE_CUTOFF = 0.45


#: The same force field with nothing but the van der Waals section. OpenMM
#: prepares it instantly, where the out-of-plane and in-plane expressions cost
#: seconds per Context.
VDW_ONLY_XML = re.sub(
    r"  <(AmoebaBond|AmoebaAngle|AmoebaOutOfPlaneBend|AmoebaStretchBend|AmoebaPiTorsion|PeriodicTorsion)Force.*?</\1Force>\n",
    "", ETHENE_XML, flags=re.S,
)


@pytest.fixture(scope="module")
def ethene(tmp_path_factory):
    """Paths of the made-up ethene force field and its two-molecule box."""
    folder = tmp_path_factory.mktemp("ethene")
    (folder / "ethene.xml").write_text(ETHENE_XML)
    (folder / "ethene.pdb").write_text(ETHENE_PDB)
    return str(folder / "ethene.xml"), str(folder / "ethene.pdb")


def _vdw_only(tmp_path, xml=VDW_ONLY_XML):
    (tmp_path / "vdw.xml").write_text(xml)
    (tmp_path / "ethene.pdb").write_text(ETHENE_PDB)
    return str(tmp_path / "vdw.xml"), str(tmp_path / "ethene.pdb")


def _rattled(pdb_path, amplitude=0.01, seed=0):
    """
    Coordinates of a PDB file (nm) with every atom moved by up to
    ``amplitude``. Planar groups stop being planar, which the out-of-plane,
    in-plane and pi-torsion terms need: at the planar geometry they are zero
    or blind to a wrong projection.
    """
    positions = np.array(app.PDBFile(pdb_path).positions.value_in_unit(unit.nanometer))
    return positions + np.random.default_rng(seed).uniform(-amplitude, amplitude, positions.shape)


class _Box:
    """A force field on a box: OpenMM and DMFF energies of its terms."""

    def __init__(self, xml, pdb, periodic, cutoff=0.9):
        self.pdb_path = pdb
        self.pdb = app.PDBFile(pdb)
        self.topology = self.pdb.topology
        self.ham = AmoebaHamiltonian(xml)
        self.periodic = periodic
        self.method = app.PME if periodic else app.NoCutoff
        self.cutoff = cutoff
        self.box = (
            np.array(self.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
            if periodic else np.eye(3) * 1000.0
        )
        self.system = self._system()
        self.reference = OpenMMReference(self.system)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # the multipoles are not computed yet
            self.potential = self.ham.createPotential(
                self.topology, nonbondedMethod=self.method,
                nonbondedCutoff=cutoff * unit.nanometer, **{SYSTEM_KWARG: self.system},
            )

    def _system(self):
        return self.ham.createSystem(
            self.topology, nonbondedMethod=self.method, nonbondedCutoff=self.cutoff * unit.nanometer
        )

    def as_built(self):
        return np.array(self.pdb.positions.value_in_unit(unit.nanometer))

    def pairs(self, positions):
        cutoff = self.cutoff + 0.05 if self.periodic else None
        return build_pairs(positions, self.box, cutoff, self.potential.meta["cov_map"])

    def openmm(self, positions):
        """OpenMM energies of the present parameters of the Hamiltonian (through the XML)."""
        self.reference.update(self._system())
        return self.reference.energies(positions, self.box if self.periodic else None)

    def dmff(self, positions, params=None):
        return dmff_energies(self.ham, self.potential, positions, self.box, self.pairs(positions), params)

    def total(self, positions):
        """DMFF energy of all computed terms as a function of the parameters."""
        box, pairs, positions = jnp.array(self.box), jnp.array(self.pairs(positions)), jnp.array(positions)
        efunc = self.potential.getPotentialFunc()
        return lambda params: efunc(positions, box, pairs, params)


@pytest.fixture(scope="module")
def electrolyte_boxes():
    """The electrolyte box without and with a cutoff, by ``periodic``."""
    return {periodic: _Box(ELECTROLYTE_XML, ELECTROLYTE_PDB, periodic) for periodic in (False, True)}


@pytest.fixture(scope="module")
def ethene_boxes(ethene):
    """The ethene box without and with a cutoff, by ``periodic``."""
    xml, pdb = ethene
    return {False: _Box(xml, pdb, False), True: _Box(xml, pdb, True, cutoff=ETHENE_CUTOFF)}


@pytest.fixture
def restore_parameters(electrolyte_boxes, ethene_boxes):
    """Put the parameters of the shared Hamiltonians back after a test changed them."""
    boxes = [*electrolyte_boxes.values(), *ethene_boxes.values()]
    saved = [box.ham.paramset.parameters for box in boxes]
    yield
    for box, parameters in zip(boxes, saved):
        box.ham.paramset.parameters = parameters


def _assert_terms_agree(reference, computed, expected):
    assert set(expected) <= set(computed)
    for name in computed:
        assert computed[name] == pytest.approx(reference[name], abs=TOL), name


ELECTROLYTE_TERMS = (
    "AmoebaBondForce", "AmoebaAngleForce", "AmoebaInPlaneAngleForce", "AmoebaStretchBendForce",
    "AmoebaOutOfPlaneBendForce", "PeriodicTorsionForce", "AmoebaVdwForce",
)
ETHENE_TERMS = ELECTROLYTE_TERMS + ("AmoebaPiTorsionForce",)


# ---------------------------------------------------------------------------
# Energies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("periodic", [False, True], ids=["nocutoff", "pme"])
@pytest.mark.parametrize("rattle", [False, True], ids=["as_built", "rattled"])
def test_electrolyte_terms_match_openmm(electrolyte_boxes, periodic, rattle):
    """Every valence term and the van der Waals energy of a real Poltype2 box."""
    box = electrolyte_boxes[periodic]
    positions = _rattled(ELECTROLYTE_PDB) if rattle else box.as_built()
    reference = box.openmm(positions)
    computed = box.dmff(positions)
    _assert_terms_agree(reference, computed, ELECTROLYTE_TERMS)
    # The comparison is not vacuous: the terms are there and not small.
    assert abs(reference["AmoebaAngleForce"]) > 1.0
    assert abs(reference["AmoebaVdwForce"]) > 1.0
    if rattle:
        assert reference["AmoebaOutOfPlaneBendForce"] > 0.1
        assert reference["AmoebaInPlaneAngleForce"] > 0.1
    # The electrostatics are part of the OpenMM System but not of DMFF yet.
    assert "AmoebaMultipoleForce" in reference and "AmoebaMultipoleForce" not in computed


@pytest.mark.parametrize("periodic", [False, True], ids=["nocutoff", "pme"])
def test_ethene_terms_match_openmm(ethene_boxes, periodic):
    """The made-up force field: pi-torsion, pairs, wildcards, angle2, no-reduction H."""
    box = ethene_boxes[periodic]
    positions = _rattled(box.pdb_path, amplitude=0.015)
    reference = box.openmm(positions)
    computed = box.dmff(positions)
    _assert_terms_agree(reference, computed, ETHENE_TERMS)
    assert reference["AmoebaPiTorsionForce"] > 0.01
    assert reference["AmoebaOutOfPlaneBendForce"] > 0.01
    assert abs(reference["AmoebaStretchBendForce"]) > 0.01
    assert abs(reference["AmoebaVdwForce"]) > 0.01


def test_periodic_image_and_taper_are_used(ethene_boxes):
    """
    The two molecules only touch through the cell boundary, inside the taper
    of the cutoff: without periodic images the van der Waals energy differs.
    """
    positions = _rattled(ethene_boxes[True].pdb_path, amplitude=0.015)
    periodic = ethene_boxes[True].openmm(positions)["AmoebaVdwForce"]
    isolated = ethene_boxes[False].openmm(positions)["AmoebaVdwForce"]
    assert abs(periodic - isolated) > 0.1


def test_dispersion_correction_can_be_switched_off(tmp_path):
    xml, pdb = _vdw_only(tmp_path)
    energies = {}
    for flag in (True, False):
        (row,) = compare_with_openmm(
            xml, pdb, nonbondedCutoff=ETHENE_CUTOFF, useDispersionCorrection=flag, verbose=False
        )
        assert row["name"] == "AmoebaVdwForce"
        assert row["diff"] == pytest.approx(0.0, abs=TOL)
        energies[flag] = row["openmm"]
    assert abs(energies[True] - energies[False]) > 1e-4


@pytest.mark.parametrize("sigma_rule", vdw.SIGMA_RULES)
@pytest.mark.parametrize("epsilon_rule", vdw.EPSILON_RULES)
def test_combining_rules_match_openmm(tmp_path, sigma_rule, epsilon_rule):
    xml, pdb = _vdw_only(
        tmp_path,
        VDW_ONLY_XML.replace('radiusrule="CUBIC-MEAN"', f'radiusrule="{sigma_rule}"')
        .replace('epsilonrule="HHG"', f'epsilonrule="{epsilon_rule}"'),
    )
    (row,) = compare_with_openmm(xml, pdb, nonbondedCutoff=ETHENE_CUTOFF, verbose=False)
    assert abs(row["openmm"]) > 0.01
    assert row["diff"] == pytest.approx(0.0, abs=TOL)


def _two_xh_molecules(h1, x1, x2, h2):
    """
    Two X-H molecules on a line (x coordinates in nm) as an OpenMM System and
    as the arrays of ``vdw.pair_energy``. Atoms: X1, H1, X2, H2; the site of a
    hydrogen lies at 90% of the bond from its X. Cutoff 0.9 nm, no long-range
    correction.
    """
    positions = np.array([[x1, 2.0, 2.0], [h1, 2.0, 2.0], [x2, 2.0, 2.0], [h2, 2.0, 2.0]]) + [1.0, 0.0, 0.0]
    system = mm.System()
    for _ in range(4):
        system.addParticle(1.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    force = mm.AmoebaVdwForce()
    force.setNonbondedMethod(mm.AmoebaVdwForce.CutoffPeriodic)
    force.setCutoff(0.9)
    force.setUseDispersionCorrection(False)
    force.setSigmaCombiningRule("CUBIC-MEAN")
    force.setEpsilonCombiningRule("HHG")
    type_x, type_h = force.addParticleType(0.19, 5.0), force.addParticleType(0.15, 10.0)
    for parent, kind, reduction in ((0, type_x, 0.0), (0, type_h, 0.9), (2, type_x, 0.0), (2, type_h, 0.9)):
        force.addParticle(parent, kind, reduction)
    for atom, excluded in enumerate(((0, 1), (0, 1), (2, 3), (2, 3))):
        force.setParticleExclusions(atom, excluded)
    system.addForce(force)

    sig, eps = vdw.type_pair_tables(jnp.array([0.19, 0.15]), jnp.array([5.0, 10.0]), "CUBIC-MEAN", "HHG")
    pairs = jnp.array([[0, 1, 1], [0, 2, 0], [0, 3, 0], [1, 2, 0], [1, 3, 0], [2, 3, 1]])

    def dmff():
        return float(vdw.pair_energy(
            jnp.array(positions), jnp.eye(3) * 4.0, pairs, jnp.array([0, 1, 0, 1]),
            jnp.array([0, 0, 2, 2]), jnp.array([0.0, 0.9, 0.0, 0.9]), sig, eps, cutoff=0.9,
        ))

    return system, positions, dmff


def test_cutoff_acts_on_the_sites_not_on_the_atoms():
    """
    The van der Waals cutoff is applied to the distance of the interaction
    sites, as OpenMM's CUDA/OpenCL code and Tinker do. OpenMM's Reference
    platform lists pairs by the distance of the *atoms* instead and lets the
    taper polynomial run past the cutoff, so for hydrogens right at the
    cutoff it gives a slightly different energy (about 1e-3 kJ/mol in a
    4400-atom liquid box). This test pins the choice and the size of the
    difference.
    """
    bond = 0.11
    # H...H atoms inside the cutoff (0.895 nm), sites outside (0.917 nm): no interaction.
    system, positions, dmff = _two_xh_molecules(h1=0.0, x1=-bond, x2=0.895 + bond, h2=0.895)
    reference = OpenMMReference(system).energies(positions)["AmoebaVdwForce"]
    assert dmff() == 0.0
    assert reference == pytest.approx(9.66e-4, rel=1e-2)       # the taper beyond the cutoff

    # H...H atoms outside the cutoff (0.915 nm), sites inside (0.893 nm): the pair counts.
    system, positions, dmff = _two_xh_molecules(h1=0.0, x1=bond, x2=0.915 - bond, h2=0.915)
    reference = OpenMMReference(system).energies(positions)["AmoebaVdwForce"]
    with_pair, without_pair = dmff(), reference
    assert with_pair == pytest.approx(-0.292367362, abs=1e-8)
    assert with_pair - without_pair == pytest.approx(-5.5e-5, rel=2e-2)


def test_compare_with_openmm_reports_every_force(capsys):
    rows = compare_with_openmm(ELECTROLYTE_XML, ELECTROLYTE_PDB, nonbondedMethod=app.NoCutoff)
    by_name = {r["name"]: r for r in rows}
    assert set(by_name) == set(ELECTROLYTE_TERMS) | {"AmoebaMultipoleForce"}
    assert by_name["AmoebaMultipoleForce"]["dmff"] is None
    assert all(abs(r["diff"]) < TOL for r in rows if r["dmff"] is not None)
    printed = capsys.readouterr().out
    assert "not computed" in printed and "sum of the computed terms" in printed


# ---------------------------------------------------------------------------
# Parameters: gradients and the way back to OpenMM
# ---------------------------------------------------------------------------

def _set(params, field, name, index, value):
    out = {f: dict(d) for f, d in params.items()}
    out[field][name] = jnp.array(np.asarray(params[field][name])).at[index].set(value)
    return out


def test_gradients_match_openmm_finite_differences(ethene_boxes, restore_parameters):
    """
    d(energy)/d(parameter) from JAX against a finite difference *of OpenMM*:
    the parameter is changed in the Hamiltonian, written to XML and read by
    OpenMM. This checks the derivative and, with it, that every term is
    attached to the XML entry OpenMM takes its value from.
    """
    box = ethene_boxes[True]
    positions = _rattled(box.pdb_path, amplitude=0.015)
    original = box.ham.paramset.parameters
    gradient = jax.jit(jax.grad(box.total(positions)))(original)
    checked = nonzero = 0
    for field in original:
        for name in original[field]:
            values = np.asarray(original[field][name])
            for index in np.ndindex(values.shape):
                if field == "AmoebaVdwForce" and name == "reduction" and values[index] == 0.0:
                    continue   # 0 is the flag "no reduction", not a point on a smooth scale
                step = 1e-6 * max(abs(values[index]), 0.1)
                energies = []
                for sign in (1.0, -1.0):
                    box.ham.paramset.parameters = _set(original, field, name, index, values[index] + sign * step)
                    reference = box.openmm(positions)
                    energies.append(sum(reference[t] for t in ETHENE_TERMS))
                finite = (energies[0] - energies[1]) / (2.0 * step)
                auto = float(gradient[field][name][index])
                assert auto == pytest.approx(finite, rel=1e-5, abs=1e-5), (field, name, index)
                checked += 1
                nonzero += abs(auto) > 1e-3
    assert checked > 45 and nonzero > 30


@pytest.mark.parametrize("case", ["electrolyte", "ethene"])
def test_changed_parameters_round_trip_through_xml(electrolyte_boxes, ethene_boxes, restore_parameters, case):
    """
    Change every parameter, write the XML, read it with OpenMM: the OpenMM
    energies equal the DMFF energies with the changed parameters.
    """
    box = electrolyte_boxes[True] if case == "electrolyte" else ethene_boxes[True]
    positions = _rattled(box.pdb_path)
    before = box.dmff(positions)
    rng = np.random.default_rng(1)
    changed = {
        field: {
            name: jnp.array(np.asarray(v) * rng.uniform(0.97, 1.03, np.shape(v)))
            for name, v in entries.items()
        }
        for field, entries in box.ham.paramset.parameters.items()
    }
    box.ham.paramset.parameters = changed
    reference = box.openmm(positions)            # OpenMM reads the rewritten XML
    computed = box.dmff(positions, changed)      # same potential, new parameters
    _assert_terms_agree(reference, computed, ELECTROLYTE_TERMS)
    assert abs(computed["AmoebaVdwForce"] - before["AmoebaVdwForce"]) > 1e-3
    assert abs(computed["AmoebaBondForce"] - before["AmoebaBondForce"]) > 1e-3


def test_rendered_xml_gives_the_same_openmm_system():
    """Writing the XML back out through DMFF loses nothing, multipoles included."""
    topology = app.PDBFile(ELECTROLYTE_PDB).topology
    original = app.ForceField(ELECTROLYTE_XML).createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
    )
    rendered = AmoebaHamiltonian(ELECTROLYTE_XML).createSystem(topology)
    assert mm.XmlSerializer.serialize(rendered) == mm.XmlSerializer.serialize(original)


def test_potential_is_jit_and_vmap_compatible(ethene_boxes):
    """The Trainer evaluates the potential with jit and over frames with vmap."""
    box = ethene_boxes[True]
    frames = np.stack([_rattled(box.pdb_path, seed=s) for s in (0, 1)])
    pair_lists = [box.pairs(f) for f in frames]
    longest = max(len(p) for p in pair_lists) + 3
    n = frames.shape[1]
    padded = np.full((2, longest, 3), n, dtype=int)     # DMFF pads with the atom count
    for k, p in enumerate(pair_lists):
        padded[k, :len(p)] = p
    efunc = box.potential.getPotentialFunc()
    params = box.ham.paramset.parameters
    energies = jax.jit(jax.vmap(lambda pos, prs: efunc(pos, jnp.array(box.box), prs, params)))(
        jnp.array(frames), jnp.array(padded)
    )
    for k in range(2):
        reference = box.openmm(frames[k])
        assert float(energies[k]) == pytest.approx(sum(reference[t] for t in ETHENE_TERMS), abs=TOL)


def test_reference_context_follows_changed_parameters(tmp_path):
    """OpenMMReference.update gives the energies of a freshly built Context."""
    xml, pdb = _vdw_only(tmp_path)
    topology = app.PDBFile(pdb).topology
    positions = _rattled(pdb)
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=ETHENE_CUTOFF * unit.nanometer)
    ham = AmoebaHamiltonian(xml)
    reference = OpenMMReference(ham.createSystem(topology, **kwargs))
    first = reference.energies(positions)["AmoebaVdwForce"]
    prm = ham.paramset.parameters["AmoebaVdwForce"]
    prm["epsilon"] = prm["epsilon"] * 1.2
    prm["pair_sigma"] = prm["pair_sigma"] * 1.05
    changed = ham.createSystem(topology, **kwargs)
    reference.update(changed)
    updated = reference.energies(positions)["AmoebaVdwForce"]
    assert abs(updated - first) > 1e-3
    assert updated == pytest.approx(OpenMMReference(changed).energies(positions)["AmoebaVdwForce"], abs=1e-9)


# ---------------------------------------------------------------------------
# Safety checks
# ---------------------------------------------------------------------------

def test_system_from_other_parameters_is_refused(ethene):
    xml, pdb = ethene
    topology = app.PDBFile(pdb).topology
    ham = AmoebaHamiltonian(xml)
    system = ham.createSystem(topology)
    ham.paramset.parameters["AmoebaBondForce"]["length"] = (
        ham.paramset.parameters["AmoebaBondForce"]["length"] * 1.01
    )
    with pytest.raises(_tables.AmoebaTermError, match="Bond length"):
        ham.createPotential(topology, **{SYSTEM_KWARG: system})


def test_plain_dmff_hamiltonian_asks_for_the_system(ethene):
    xml, pdb = ethene
    with pytest.raises(ValueError, match="AmoebaHamiltonian"):
        Hamiltonian(xml).createPotential(app.PDBFile(pdb).topology)


def test_periodicity_has_to_agree(tmp_path):
    xml, pdb = _vdw_only(tmp_path)
    topology = app.PDBFile(pdb).topology
    ham = AmoebaHamiltonian(xml)
    system = ham.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=ETHENE_CUTOFF * unit.nanometer)
    with pytest.raises(ValueError, match="periodic"):
        ham.createPotential(topology, nonbondedMethod=app.NoCutoff, **{SYSTEM_KWARG: system})


def test_missing_multipoles_are_announced():
    """Until the electrostatics exist, the potential says that it is incomplete."""
    topology = app.PDBFile(ELECTROLYTE_PDB).topology
    with pytest.warns(UserWarning, match="AmoebaMultipoleForce"):
        AmoebaHamiltonian(ELECTROLYTE_XML).createPotential(topology)


def test_unsupported_amoeba_force_is_refused(tmp_path):
    """A force DMFF does not compute stops the setup instead of being left out."""
    xml = tmp_path / "ethene.xml"
    xml.write_text(ETHENE_XML.replace(
        "<PeriodicTorsionForce>",
        '<AmoebaUreyBradleyForce>\n'
        '    <UreyBradley class1="2" class2="1" class3="2" k="1000.0" d="0.185" />\n'
        '  </AmoebaUreyBradleyForce>\n  <PeriodicTorsionForce>',
    ))
    (tmp_path / "ethene.pdb").write_text(ETHENE_PDB)
    topology = app.PDBFile(str(tmp_path / "ethene.pdb")).topology
    with pytest.raises(NotImplementedError, match="HarmonicBondForce"):
        AmoebaHamiltonian(str(xml)).createPotential(topology)


@pytest.mark.parametrize("old, new, message", [
    ('type="ALLINGER"', 'type="W-D-C"', "ALLINGER"),
    ('type="BUFFERED-14-7"', 'type="LENNARD-JONES"', "BUFFERED-14-7"),
])
def test_other_functional_forms_are_refused(tmp_path, old, new, message):
    xml = tmp_path / "ethene.xml"
    xml.write_text(ETHENE_XML.replace(old, new))
    with pytest.raises(NotImplementedError, match=message):
        AmoebaHamiltonian(str(xml))


def test_conflicting_pair_entries_are_refused(tmp_path):
    xml, pdb = _vdw_only(tmp_path, VDW_ONLY_XML.replace(
        '<Pair class1="3" class2="2" sigma="0.300" epsilon="0.09" />',
        '<Pair class1="3" class2="2" sigma="0.300" epsilon="0.09" />\n'
        '    <Pair class1="2" class2="3" sigma="0.310" epsilon="0.09" />',
    ))
    with pytest.raises(_tables.AmoebaTermError, match="different values"):
        AmoebaHamiltonian(xml).createPotential(app.PDBFile(pdb).topology)


# ---------------------------------------------------------------------------
# Parameter tables
# ---------------------------------------------------------------------------

def test_lookup_rules():
    keys = [("1", "2"), ("2", "1"), ("3", "1")]
    assert _tables.first_match(keys, ("2", "1")) == 0          # first in file order, either direction
    assert _tables.first_match(keys, ("1", "3")) == 2
    assert _tables.first_match(keys, ("3", "3")) is None

    keys = [("1", "2", "3"), ("3", "2", "1"), ("1", "2", "3")]
    assert _tables.dict_match(keys, ("1", "2", "3")) == (2, False)   # a later duplicate replaces
    assert _tables.dict_match(keys, ("3", "2", "1")) == (1, False)   # forward order before reversed
    assert _tables.dict_match([("1", "2", "3")], ("3", "2", "1")) == (0, True)
    assert _tables.dict_match(keys, ("1", "1", "1")) == (None, False)

    # (bond atom, centre, other, other); the term lists (other, centre, other, bond atom)
    keys = [("3", "1", "1", "3"), ("2", "1", "", "")]
    assert _tables.opbend_match(keys, ("3", "1", "1", "3")) == 0
    assert _tables.opbend_match(keys, ("1", "1", "3", "3")) == 0
    assert _tables.opbend_match(keys, ("9", "1", "8", "2")) == 1     # wildcards
    assert _tables.opbend_match(keys, ("3", "1", "3", "3")) is None

    assert _tables.class_match([("1",), ("2",), ("1",)], "1") == 2
    assert _tables.class_match([("1",)], "5") is None


def test_duplicate_entries_follow_the_first(ethene):
    """
    Poltype2 writes an out-of-plane bend twice, with the last two classes in
    either order. The second entry is the same parameter: it is never used on
    its own and is written back with the value of the first.
    """
    xml, _ = ethene
    ham = AmoebaHamiltonian(xml)
    table = ham.generators["AmoebaOutOfPlaneBendForce"].table
    assert list(table.rep) == [0, 0, 2, 3]
    k = np.array(ham.paramset.parameters["AmoebaOutOfPlaneBendForce"]["k"])
    k[0], k[1] = 0.025, 0.999       # the duplicate's own value is ignored
    ham.paramset.parameters["AmoebaOutOfPlaneBendForce"]["k"] = jnp.array(k)
    ham.generators["AmoebaOutOfPlaneBendForce"].overwrite(ham.paramset)
    nodes = ham.ffinfo["Forces"]["AmoebaOutOfPlaneBendForce"]["node"]
    assert [float(n["attrib"]["k"]) for n in nodes[:2]] == [0.025, 0.025]
    assert nodes[2]["attrib"]["class3"] == ""       # other attributes are kept


def test_missing_ideal_angles_are_masked(ethene):
    xml, _ = ethene
    ham = AmoebaHamiltonian(xml)
    mask = np.asarray(ham.paramset.mask["AmoebaAngleForce"]["angle"])
    assert mask.tolist() == [[1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1]]
    angle = np.asarray(ham.paramset.parameters["AmoebaAngleForce"]["angle"])
    assert angle[3].tolist() == [119.0, 122.0, 123.0]


def test_build_pairs_minimum_image():
    box = np.eye(3) * 2.0
    positions = np.array([[0.05, 0.0, 0.0], [1.95, 0.0, 0.0], [1.0, 1.0, 1.0]])
    cov_map = np.zeros((3, 3), dtype=int)
    cov_map[0, 1] = cov_map[1, 0] = 1
    assert build_pairs(positions, box, 0.3, cov_map).tolist() == [[0, 1, 1]]
    assert len(build_pairs(positions, box, None, cov_map)) == 3
    with pytest.raises(ValueError, match="half the smallest cell width"):
        build_pairs(positions, box, 1.2, cov_map)
