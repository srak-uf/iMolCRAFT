"""
What the trainers need to fit an AMOEBA force field.

* :func:`is_amoeba_xml` tells an AMOEBA force field from a fixed-charge one.
* :func:`create_replica_potential` builds the DMFF potential of one sampled
  state with the settings of its MD (cutoff, polarization, long-range
  correction and the PME mesh of the OpenMM platform).
* :class:`AmoebaSampleState` gives the MBAR estimator the energies of the
  sampled frames, from OpenMM with the settings of the MD.
* :class:`MolecularCharges` keeps the charge of every molecule fixed while
  the atomic charges (``AmoebaMultipoleForce/c0``) are optimized.
"""

import xml.etree.ElementTree as ET

import jax.numpy as jnp
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from dmff.mbar import OpenMMSampleState, SampleState

from .compare import PAIR_MARGIN
from .generators import SYSTEM_KWARG, pme_parameters

#: Lower bounds of AMOEBA parameters (nm, kJ/mol, nm^3), in the form of
#: :data:`imolcraft.trainer.base.DEFAULT_PARAM_FLOORS`.
AMOEBA_PARAM_FLOORS = {
    "AmoebaVdwForce/sigma": 1e-3,
    "AmoebaVdwForce/epsilon": 0.0,
    "AmoebaVdwForce/pair_sigma": 1e-3,
    "AmoebaVdwForce/pair_epsilon": 0.0,
    "AmoebaMultipoleForce/polarizability": 0.0,
    "AmoebaMultipoleForce/thole": 0.0,
}


def is_amoeba_xml(ffxml):
    """Whether a ForceField XML file has AMOEBA sections."""
    root = ET.parse(ffxml).getroot()
    return any(child.tag.startswith("Amoeba") for child in root)


def pair_cutoff(cutoff_nm):
    """
    Cutoff of the neighbour list of an AMOEBA potential (nm): the cutoff of
    the interactions plus a margin, because the van der Waals cutoff acts on
    the interaction sites of the hydrogens, which lie off the atoms.
    """
    return cutoff_nm + PAIR_MARGIN


def create_replica_potential(hamiltonian, topology, nonbondedMethod, cutoff_nm, dispersion_correction,
                             polarization="mutual", platform="Reference", properties=None):
    """
    DMFF potential of an AMOEBA force field for one sampled state.

    The OpenMM System the term lists are read from is built with the settings
    of the MD, and with a cutoff the potential uses the Ewald coefficient and
    PME mesh that the OpenMM ``platform`` of the MD chooses for this cell (a
    GPU platform rounds the mesh up), so that the DMFF energies follow the
    ones of the sampled trajectory frame by frame.
    """
    kwargs = dict(nonbondedMethod=nonbondedMethod, nonbondedCutoff=cutoff_nm * unit.nanometer)
    system = hamiltonian.createSystem(
        topology, useDispersionCorrection=dispersion_correction, polarization=polarization, **kwargs
    )
    options = {SYSTEM_KWARG: system}
    multipoles = [f for f in system.getForces() if isinstance(f, mm.AmoebaMultipoleForce)]
    if multipoles and multipoles[0].getNonbondedMethod() == mm.AmoebaMultipoleForce.PME:
        options["pme_parameters"] = pme_parameters(system, multipoles[0], platform, properties)
    return hamiltonian.createPotential(topology, **kwargs, **options)


class AmoebaSampleState(OpenMMSampleState):
    """
    Sampled state of the MBAR estimator for an AMOEBA force field.

    ``dmff.mbar.OpenMMSampleState`` sets the long-range correction of a
    ``NonbondedForce`` only, so for AMOEBA the correction of the van der Waals
    energy would always be on, and it cannot pass the polarization settings.
    This state builds the System as the MD does and computes the energies of
    the frames with OpenMM (``calc_energy_frame`` is the parent's).

    Parameters
    ----------
    name : str
        Name of the state.
    ffxml : str
        AMOEBA ForceField XML the trajectory was sampled with.
    pdbfile : str
        Structure with the topology (and the cell the PME mesh is chosen for).
    temperature, pressure : float
        K and bar; the pressure enters the PV term of an NPT ensemble.
    nonbondedMethod, nonbondedCutoff
        As for ``ForceField.createSystem``.
    useDispersionCorrection : bool
        Long-range correction of the van der Waals energy.
    polarization : str
        ``"mutual"``, ``"direct"`` or ``"extrapolated"``.
    mutualInducedTargetEpsilon : float
        Convergence of the induced dipoles.
    platform : str
        OpenMM platform name.
    properties : dict, optional
        Platform properties.
    """

    def __init__(self, name, ffxml, pdbfile, temperature=300.0, pressure=0.0,
                 nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                 useDispersionCorrection=False, polarization="mutual",
                 mutualInducedTargetEpsilon=1e-5, platform="CPU", properties=None):
        SampleState.__init__(self, temperature, name)
        self._pressure = pressure
        topology = app.PDBFile(pdbfile).topology
        system = app.ForceField(ffxml).createSystem(
            topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff,
            constraints=None, rigidWater=False, polarization=polarization,
            mutualInducedTargetEpsilon=mutualInducedTargetEpsilon,
            useDispersionCorrection=useDispersionCorrection,
        )
        for force in system.getForces():
            if isinstance(force, mm.AmoebaVdwForce):
                force.setUseDispersionCorrection(useDispersionCorrection)
        self.ctx = mm.Context(
            system, mm.VerletIntegrator(0.001 * unit.picosecond),
            mm.Platform.getPlatformByName(platform), dict(properties or {}),
        )


class MolecularCharges:
    """
    Keeps the charge of every molecule at its initial value while the atomic
    charges are optimized.

    The charges are parameters of the ``<Multipole>`` entries, so the charge
    of a molecule is ``A @ c0``, with ``A[m, e]`` the number of atoms of
    molecule ``m`` that use entry ``e``. After every optimizer step the change
    of ``c0`` is projected onto the changes that leave ``A @ c0`` alone (the
    smallest correction in the least-squares sense). One row is kept per kind
    of molecule.

    Parameters
    ----------
    topology : openmm.app.Topology
        Molecules are the residues.
    entry_of_atom : array of int
        ``<Multipole>`` entry of every atom (``AmoebaMultipoleGenerator.entry_of_atom``).
    c0 : array
        Charges of the entries the constraint keeps.
    """

    def __init__(self, topology, entry_of_atom, c0):
        entry_of_atom = np.asarray(entry_of_atom)
        rows = {}
        for residue in topology.residues():
            counts = np.bincount(entry_of_atom[[a.index for a in residue.atoms()]], minlength=len(c0))
            rows.setdefault(counts.tobytes(), (residue.name, counts))
        self.names = [name for name, _ in rows.values()]
        self.matrix = np.array([counts for _, counts in rows.values()], dtype=float)
        self.target = self.matrix @ np.asarray(c0, dtype=float)
        self._correction = self.matrix.T @ np.linalg.pinv(self.matrix @ self.matrix.T)

    def charges(self, c0):
        """Charge of every kind of molecule, ``{residue name: charge}``."""
        return dict(zip(self.names, self.matrix @ np.asarray(c0, dtype=float)))

    def apply(self, ffparams):
        """``ffparams`` with ``AmoebaMultipoleForce/c0`` brought back onto the molecular charges."""
        c0 = ffparams["AmoebaMultipoleForce"]["c0"]
        drift = self.matrix @ np.asarray(c0, dtype=float) - self.target
        if np.max(np.abs(drift)) < 1e-12:
            return ffparams
        fixed = dict(ffparams)
        fixed["AmoebaMultipoleForce"] = dict(ffparams["AmoebaMultipoleForce"])
        fixed["AmoebaMultipoleForce"]["c0"] = c0 - jnp.asarray(self._correction @ drift)
        return fixed
