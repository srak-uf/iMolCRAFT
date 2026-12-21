"""
The AMOEBA energy for DMFF.

Importing this package registers DMFF generators for the sections of an
AMOEBA ForceField XML: the valence terms, the van der Waals term and the
electrostatics with polarization. Together with DMFF's own torsion term they
give the potential energy of the OpenMM System as a JAX function that can be
differentiated with respect to the force-field parameters. Use
:class:`AmoebaHamiltonian` in place of ``dmff.Hamiltonian`` and
:func:`compare_with_openmm` to check the energies against OpenMM.
"""

from .compare import compare_with_openmm
from .hamiltonian import AmoebaHamiltonian

__all__ = ["AmoebaHamiltonian", "compare_with_openmm"]
