"""
A DMFF Hamiltonian for AMOEBA force fields.
"""

import os
import tempfile

import openmm as mm
import openmm.app as app
import openmm.unit as unit
from dmff import Hamiltonian

from . import generators  # noqa: F401  (registers the AMOEBA generators with DMFF)
from .generators import SYSTEM_KWARG

#: OpenMM forces whose energy the DMFF potential reproduces, by force name.
SUPPORTED_FORCES = (
    "AmoebaBondForce",
    "AmoebaAngleForce",
    "AmoebaInPlaneAngleForce",
    "AmoebaStretchBendForce",
    "AmoebaOutOfPlaneBendForce",
    "AmoebaPiTorsionForce",
    "PeriodicTorsionForce",
    "AmoebaVdwForce",
    "AmoebaMultipoleForce",
)

#: Keywords of ``createPotential`` that are handed to ``ForceField.createSystem``
#: when the OpenMM System is built there.
_SYSTEM_OPTIONS = (
    "useDispersionCorrection", "vdwCutoff", "polarization", "ewaldErrorTolerance",
    "mutualInducedTargetEpsilon", "mutualInducedMaxIterations",
)

_COUNTERS = (
    "getNumBonds", "getNumAngles", "getNumTorsions", "getNumParticles", "getNumMultipoles",
    "getNumTorsionTorsions", "getNumStretchBends", "getNumOutOfPlaneBends", "getNumPiTorsions",
)


def _number_of_terms(force):
    """Number of terms of an OpenMM force, or None if it cannot be told."""
    for counter in _COUNTERS:
        if hasattr(force, counter):
            return getattr(force, counter)()
    return None


def unsupported_forces(system):
    """
    Names of the forces of a System that the DMFF potential cannot compute
    (Urey-Bradley, torsion-torsion, implicit solvent ...). Forces without
    terms and the centre-of-mass motion remover are ignored.
    """
    unknown = []
    for force in system.getForces():
        name = force.getName()
        if name in SUPPORTED_FORCES or isinstance(force, mm.CMMotionRemover):
            continue
        if _number_of_terms(force) == 0:
            continue
        unknown.append(name)
    return unknown


class AmoebaHamiltonian(Hamiltonian):
    """
    DMFF Hamiltonian of an AMOEBA ForceField XML (the ``amoeba.xml`` that
    :func:`imolcraft.crafter.amoeba.tinker2xml` or the Crafter writes).

    Used like ``dmff.Hamiltonian``. The difference is that
    :meth:`createPotential` builds the OpenMM System the AMOEBA generators
    read their term lists from, so the caller does not have to.

    Examples
    --------
    >>> ham = AmoebaHamiltonian("amoeba.xml")
    >>> potential = ham.createPotential(pdb.topology, nonbondedMethod=app.PME,
    ...                                 nonbondedCutoff=0.9 * unit.nanometer)
    >>> efunc = potential.getPotentialFunc()
    >>> energy = efunc(positions, box, pairs, ham.paramset.parameters)
    """

    def createSystem(self, topology, nonbondedMethod=app.NoCutoff,
                     nonbondedCutoff=1.0 * unit.nanometer, **kwargs):
        """
        OpenMM System of the force field *with its present parameters*.

        The parameters of the Hamiltonian are written to a temporary XML and
        read by ``openmm.app.ForceField``, so the System also reflects
        parameters changed after the XML was loaded. ``kwargs`` go to
        ``ForceField.createSystem`` (``polarization``, ``vdwCutoff``,
        ``useDispersionCorrection``, ``ewaldErrorTolerance`` ...). Constraints
        are off unless asked for, because an energy function for arbitrary
        frames needs every bond and angle term.
        """
        kwargs.setdefault("constraints", None)
        kwargs.setdefault("rigidWater", False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "amoeba.xml")
            self.renderXML(path)
            forcefield = app.ForceField(path)
        return forcefield.createSystem(
            topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff, **kwargs
        )

    def createPotential(self, topdata, nonbondedMethod=app.NoCutoff,
                        nonbondedCutoff=1.0 * unit.nanometer, **kwargs):
        """
        DMFF potential of the AMOEBA force field. The sum of its terms is the
        potential energy of the OpenMM System.

        Parameters
        ----------
        topdata : openmm.app.Topology
        nonbondedMethod, nonbondedCutoff
            As for ``dmff.Hamiltonian.createPotential``.
        amoeba_system : openmm.System, optional
            System to read the term lists from. Built with
            :meth:`createSystem` if not given; one given here has to come
            from the same parameters and topology.
        useDispersionCorrection : bool, optional
            Long-range correction of the van der Waals energy (default True).
        polarization, ewaldErrorTolerance, vdwCutoff : optional
            Settings of ``ForceField.createSystem`` (``polarization`` is
            ``"mutual"`` by default, or ``"direct"``). Only used when the
            System is built here.
        pme_parameters, polarization_tolerance, polarization_max_iterations
            See :class:`~imolcraft.trainer.amoeba.generators.AmoebaMultipoleGenerator`.
        **kwargs
            Passed on to the generators.

        Raises
        ------
        NotImplementedError
            If the System holds a force with terms that DMFF cannot compute.
        """
        if not isinstance(topdata, app.Topology):
            raise TypeError("AmoebaHamiltonian.createPotential needs an openmm.app.Topology.")
        system = kwargs.get(SYSTEM_KWARG)
        if system is None:
            options = {key: kwargs[key] for key in _SYSTEM_OPTIONS if key in kwargs}
            options.setdefault("useDispersionCorrection", True)
            system = self.createSystem(
                topdata, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff, **options
            )
            kwargs[SYSTEM_KWARG] = system
        unknown = unsupported_forces(system)
        if unknown:
            raise NotImplementedError(
                "The OpenMM System has terms that the DMFF potential cannot compute: "
                + ", ".join(unknown)
            )
        return super().createPotential(
            topdata, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff, **kwargs
        )
