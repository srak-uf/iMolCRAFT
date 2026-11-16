"""
AMOEBA energy terms for DMFF.

Importing this package registers DMFF generators for the valence and van der
Waals sections of an AMOEBA ForceField XML (the electrostatics and the
polarization are not implemented yet). Use :class:`AmoebaHamiltonian` in place
of ``dmff.Hamiltonian`` and :func:`compare_with_openmm` to check the energies
against OpenMM.
"""

from .compare import compare_with_openmm
from .hamiltonian import AmoebaHamiltonian

__all__ = ["AmoebaHamiltonian", "compare_with_openmm"]
