"""
Compare the DMFF energies of an AMOEBA force field with OpenMM, term by term.

    python -m imolcraft.trainer.amoeba.compare amoeba.xml box.pdb [--cutoff 0.9]

OpenMM is the reference: the same force field and coordinates are evaluated
by OpenMM (every force in a Context of its own) and by the DMFF potential,
and the two are listed side by side.

Expect agreement to 1e-6 kJ/mol or better, with two exceptions.

* OpenMM stops the iteration of the induced dipoles early
  (``mutualInducedTargetEpsilon``, 1e-5 by default), so its
  ``AmoebaMultipoleForce`` energy is not fully converged: about 1e-4 kJ/mol
  per 40 atoms. ``--epsilon 1e-10`` removes the difference.
* On the Reference platform the van der Waals energy of a dense box differs
  by about 1e-3 kJ/mol per 4400 atoms, because that platform applies the
  cutoff to the atoms and DMFF, like the CUDA and OpenCL platforms, to the
  interaction sites of the hydrogens (see :mod:`imolcraft.trainer.amoeba.vdw`).
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from .hamiltonian import AmoebaHamiltonian
from .generators import SYSTEM_KWARG

#: Margin (nm) added to the cutoff of the pair list: the van der Waals cutoff
#: acts on the reduced sites of the hydrogens, which lie up to about 0.01 nm
#: from the atom.
PAIR_MARGIN = 0.05


def build_pairs(positions, box, cutoff, cov_map):
    """
    DMFF pair list ``[i, j, bonds between i and j]`` of one frame.

    A plain O(n^2) search, meant for checks and not for production. With
    ``cutoff=None`` all pairs are returned (no periodic images). Otherwise
    the pairs within ``cutoff`` by the minimum-image convention, which needs
    the cell to be at least twice as wide as the cutoff in every direction.
    """
    positions = np.asarray(positions, dtype=float)
    cov_map = np.asarray(cov_map)
    n = len(positions)
    if cutoff is None:
        i, j = np.triu_indices(n, k=1)
        return np.stack([i, j, cov_map[i, j]], axis=1).astype(int)
    box = np.asarray(box, dtype=float)
    widths = abs(np.linalg.det(box)) / np.array(
        [np.linalg.norm(np.cross(box[(a + 1) % 3], box[(a + 2) % 3])) for a in range(3)]
    )
    if cutoff > 0.5 * widths.min():
        raise ValueError(
            f"The pair cutoff {cutoff:.3f} nm is more than half the smallest cell width "
            f"{widths.min():.3f} nm; the minimum-image pair search is not valid."
        )
    inv = np.linalg.inv(box)
    rows = []
    for start in range(0, n, 256):
        block = np.arange(start, min(start + 256, n))
        ds = (positions[block, None, :] - positions[None, :, :]) @ inv
        dr = (ds - np.floor(ds + 0.5)) @ box
        near = np.sum(dr * dr, axis=-1) < cutoff * cutoff
        a, b = np.nonzero(near)
        a = block[a]
        keep = a < b
        rows.append(np.stack([a[keep], b[keep]], axis=1))
    ij = np.concatenate(rows) if rows else np.zeros((0, 2), dtype=int)
    return np.concatenate([ij, cov_map[ij[:, 0], ij[:, 1]][:, None]], axis=1).astype(int)


def _copy_force(force):
    """
    Copy of an OpenMM force.

    The XML serializer of OpenMM 8.5 does not store ``useDispersionCorrection``
    of an ``AmoebaVdwForce`` (a deserialized force always has it on), so that
    setting is carried over by hand.
    """
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force))
    if isinstance(force, mm.AmoebaVdwForce):
        copy.setUseDispersionCorrection(force.getUseDispersionCorrection())
    return copy


#: Forces whose parameters can be changed inside an existing Context, with the
#: method counting their terms. For these the Context is worth keeping: it is
#: the preparation of their expressions that takes the time.
_UPDATABLE = (
    (mm.CustomBondForce, "getNumBonds", "getBondParameters", "setBondParameters"),
    (mm.CustomAngleForce, "getNumAngles", "getAngleParameters", "setAngleParameters"),
    (mm.CustomCompoundBondForce, "getNumBonds", "getBondParameters", "setBondParameters"),
    (mm.PeriodicTorsionForce, "getNumTorsions", "getTorsionParameters", "setTorsionParameters"),
)


class OpenMMReference:
    """
    Energies of the forces of a System, each force in an OpenMM Context of
    its own.

    Creating a Context takes seconds for an AMOEBA System even with a few
    atoms (OpenMM differentiates the in-plane and out-of-plane expressions
    symbolically), so the Contexts are kept. A System of the same molecules
    with other parameter values is loaded with :meth:`update`.

    Parameters
    ----------
    system : openmm.System
        Not modified; its forces are copied.
    platform : str
        OpenMM platform name.
    skip : sequence of str
        Names of forces to leave out (for example ``"AmoebaMultipoleForce"``,
        which is slow on the Reference platform for a large box).
    properties : dict, optional
        Platform properties, for example ``{"Precision": "double"}`` on CUDA.
    """

    def __init__(self, system, platform="Reference", skip=(), properties=None):
        if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
            raise NotImplementedError("Systems with virtual sites are not supported.")
        self.platform = mm.Platform.getPlatformByName(platform)
        self.properties = dict(properties or {})
        self.skip = tuple(skip)
        self._bare = mm.XmlSerializer.serialize(_without_forces(system))
        self._entries = [self._entry(force) for force in self._forces(system)]

    def _forces(self, system):
        return [
            f for f in system.getForces()
            if not isinstance(f, mm.CMMotionRemover) and f.getName() not in self.skip
        ]

    def _entry(self, force):
        """``[name, force inside the Context, Context]`` of one force."""
        system = mm.XmlSerializer.deserialize(self._bare)
        system.addForce(_copy_force(force))
        context = mm.Context(system, mm.VerletIntegrator(0.001), self.platform, self.properties)
        return [force.getName(), system.getForce(0), context]

    def pme_parameters(self):
        """
        Ewald coefficient (1/nm) and mesh ``(alpha, nx, ny, nz)`` that this
        platform uses for the ``AmoebaMultipoleForce``, or None if the force
        is absent, skipped or not periodic. A GPU platform may round the mesh
        up to a size its FFT likes, so the values can differ from those of
        the Reference platform.
        """
        for _, force, context in self._entries:
            if isinstance(force, mm.AmoebaMultipoleForce) and force.getNonbondedMethod() == force.PME:
                alpha, nx, ny, nz = force.getPMEParametersInContext(context)
                return float(alpha), int(nx), int(ny), int(nz)
        return None

    def update(self, system):
        """
        Take over the parameter values of ``system``, which has to have the
        same forces in the same order (a System built from the same topology
        after a parameter change).
        """
        forces = self._forces(system)
        if [f.getName() for f in forces] != [entry[0] for entry in self._entries]:
            raise ValueError("The System has other forces than the one this reference was made from.")
        for index, new in enumerate(forces):
            _, old, context = self._entries[index]
            if not _load_parameters(old, new, context):
                self._entries[index] = self._entry(new)

    def energies(self, positions, box=None):
        """
        Energy of every force in kJ/mol as ``{force name: energy}``. Forces
        sharing a name are added up. ``box`` (nm, rows are the cell vectors)
        replaces the cell of the System.
        """
        positions = np.asarray(positions, dtype=float)
        energies = {}
        for name, _, context in self._entries:
            if box is not None:
                context.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in np.asarray(box, dtype=float)])
            context.setPositions(positions)
            energy = context.getState(getEnergy=True).getPotentialEnergy()
            energies[name] = energies.get(name, 0.0) + energy.value_in_unit(unit.kilojoule_per_mole)
        return energies


def _without_forces(system):
    bare = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for index in reversed(range(bare.getNumForces())):
        bare.removeForce(index)
    return bare


def _load_parameters(old, new, context):
    """
    Put the parameters of force ``new`` into force ``old`` of ``context``.
    Returns False if that is not possible, in which case the Context has to
    be made again: the number of terms changed (OpenMM leaves out terms with
    a zero force constant), or the force cannot be updated in place (the
    type parameters of an ``AmoebaVdwForce`` do not reach an existing
    Context).
    """
    for cls, count, get, put in _UPDATABLE:
        if isinstance(old, cls):
            if getattr(old, count)() != getattr(new, count)():
                return False
            for i in range(getattr(old, count)()):
                getattr(old, put)(i, *getattr(new, get)(i))
            old.updateParametersInContext(context)
            return True
    return mm.XmlSerializer.serialize(_copy_force(old)) == mm.XmlSerializer.serialize(_copy_force(new)) and (
        not isinstance(old, mm.AmoebaVdwForce)
        or old.getUseDispersionCorrection() == new.getUseDispersionCorrection()
    )


def openmm_energies(system, positions, box=None, platform="Reference", skip=(), properties=None):
    """
    Energy of every force of ``system`` in kJ/mol, as ``{force name: energy}``.

    One-off form of :class:`OpenMMReference`.
    """
    return OpenMMReference(system, platform, skip, properties).energies(positions, box)


def dmff_energies(hamiltonian, potential, positions, box, pairs, params=None):
    """
    Energy of every term of the DMFF potential in kJ/mol, by the name of the
    OpenMM force it reproduces.

    The functions are compiled with ``jax.jit`` and kept on their generator,
    so a second call with a pair list of the same length is fast.
    """
    params = hamiltonian.paramset.parameters if params is None else params
    positions, box, pairs = jnp.array(positions), jnp.array(box), jnp.array(pairs)
    energies = {}
    for name, generator in hamiltonian.generators.items():
        components = getattr(generator, "components", None)
        if components is None:
            components = {name: potential.dmff_potentials[name]}
        compiled = generator.__dict__.setdefault("_compiled_components", {})
        for force_name, function in components.items():
            if compiled.get(force_name, (None, None))[0] is not function:
                compiled[force_name] = (function, jax.jit(function))
            energies[force_name] = float(compiled[force_name][1](positions, box, pairs, params))
    return energies


def compare_with_openmm(ffxml, pdb, nonbondedMethod=app.PME, nonbondedCutoff=0.9,
                        positions=None, box=None, platform="Reference", platform_properties=None,
                        useDispersionCorrection=True, skip=(), verbose=True, **system_kwargs):
    """
    Evaluate an AMOEBA force field with OpenMM and with DMFF.

    Parameters
    ----------
    ffxml : str or list of str
        AMOEBA ForceField XML file(s).
    pdb : str or openmm.app.PDBFile
        Topology, and coordinates and cell unless given separately.
    nonbondedMethod : openmm.app.PME or openmm.app.NoCutoff
    nonbondedCutoff : float
        Cutoff in nm (ignored without a cutoff).
    positions : (n, 3) array, optional
        Coordinates in nm replacing those of the PDB file.
    box : (3, 3) array, optional
        Cell vectors in nm (rows) replacing those of the PDB file.
    platform : str
        OpenMM platform. ``"Reference"`` is exact but slow for large boxes.
    platform_properties : dict, optional
        Properties of the platform, for example ``{"Precision": "double"}``
        on CUDA (whose default is single precision). DMFF is given the PME
        mesh this platform uses, which a GPU platform may have rounded up.
    useDispersionCorrection : bool
        Long-range correction of the van der Waals energy.
    skip : sequence of str
        Names of OpenMM forces not to evaluate, for example
        ``("AmoebaMultipoleForce",)``.
    verbose : bool
        Print the table.
    **system_kwargs
        Further arguments of ``ForceField.createSystem``: ``polarization``
        (``"mutual"`` or ``"direct"``), ``ewaldErrorTolerance``,
        ``mutualInducedTargetEpsilon``, ``mutualInducedMaxIterations`` ...
        OpenMM stops the iteration of the induced dipoles at
        ``mutualInducedTargetEpsilon`` (1e-5 by default), which leaves its
        energy about 1e-4 kJ/mol per 40 atoms away from the converged one
        that DMFF computes; ask for 1e-10 to compare the two closely.

    Returns
    -------
    list of dict
        One row per OpenMM force: ``name``, ``openmm``, ``dmff`` (None if DMFF
        does not compute the force) and ``diff`` (DMFF - OpenMM), in kJ/mol.
    """
    if isinstance(pdb, str):
        pdb = app.PDBFile(pdb)
    xmls = [ffxml] if isinstance(ffxml, str) else list(ffxml)
    hamiltonian = AmoebaHamiltonian(*xmls)
    periodic = nonbondedMethod != app.NoCutoff
    cutoff = nonbondedCutoff * unit.nanometer

    if positions is None:
        positions = pdb.positions.value_in_unit(unit.nanometer)
    positions = np.asarray(positions, dtype=float)
    if box is None and periodic:
        vectors = pdb.topology.getPeriodicBoxVectors()
        if vectors is None:
            raise ValueError("A periodic comparison needs a cell: the PDB file has none and box= is not given.")
        box = vectors.value_in_unit(unit.nanometer)
    box = np.eye(3) * 1000.0 if box is None else np.asarray(box, dtype=float)

    system = hamiltonian.createSystem(
        pdb.topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=cutoff,
        useDispersionCorrection=useDispersionCorrection, **system_kwargs,
    )
    openmm_reference = OpenMMReference(system, platform, skip, platform_properties)
    reference = openmm_reference.energies(positions, box if periodic else None)
    options = {SYSTEM_KWARG: system}
    if openmm_reference.pme_parameters() is not None:
        options["pme_parameters"] = openmm_reference.pme_parameters()
    potential = hamiltonian.createPotential(
        pdb.topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=cutoff, **options
    )
    pairs = build_pairs(
        positions, box, nonbondedCutoff + PAIR_MARGIN if periodic else None, potential.meta["cov_map"]
    )
    computed = dmff_energies(hamiltonian, potential, positions, box, pairs)

    rows = []
    for name, energy in reference.items():
        value = computed.get(name)
        rows.append({
            "name": name, "openmm": energy, "dmff": value,
            "diff": None if value is None else value - energy,
        })
    if verbose:
        print(format_table(rows))
    return rows


def format_table(rows):
    """Table of the rows of :func:`compare_with_openmm`, energies in kJ/mol."""
    lines = [f"{'term':28s} {'OpenMM':>16s} {'DMFF':>16s} {'DMFF - OpenMM':>14s}"]
    done = [r for r in rows if r["dmff"] is not None]
    for r in rows:
        if r["dmff"] is None:
            lines.append(f"{r['name']:28s} {r['openmm']:16.6f} {'not computed':>16s}")
        else:
            lines.append(f"{r['name']:28s} {r['openmm']:16.6f} {r['dmff']:16.6f} {r['diff']:14.2e}")
    if done:
        total_o = sum(r["openmm"] for r in done)
        total_d = sum(r["dmff"] for r in done)
        lines.append(f"{'sum of the computed terms':28s} {total_o:16.6f} {total_d:16.6f} {total_d - total_o:14.2e}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ffxml", help="AMOEBA ForceField XML")
    parser.add_argument("pdb", help="PDB file with the coordinates (and the cell)")
    parser.add_argument("--cutoff", type=float, default=0.9, help="cutoff in nm (default 0.9)")
    parser.add_argument("--nocutoff", action="store_true", help="no cutoff, no periodic boundary conditions")
    parser.add_argument("--platform", default="Reference", help="OpenMM platform (default Reference)")
    parser.add_argument("--precision", default=None, choices=["single", "mixed", "double"],
                        help="precision of a GPU platform (OpenMM's default: single)")
    parser.add_argument("--no-dispersion-correction", action="store_true")
    parser.add_argument("--skip", nargs="*", default=[], metavar="FORCE",
                        help="OpenMM forces not to evaluate, e.g. AmoebaMultipoleForce")
    parser.add_argument("--polarization", default=None, choices=["mutual", "direct"],
                        help="polarization of the AmoebaMultipoleForce (OpenMM's default: mutual)")
    parser.add_argument("--epsilon", type=float, default=None,
                        help="convergence of OpenMM's induced dipoles (mutualInducedTargetEpsilon)")
    args = parser.parse_args(argv)
    extra = {}
    if args.polarization is not None:
        extra["polarization"] = args.polarization
    if args.epsilon is not None:
        extra.update(mutualInducedTargetEpsilon=args.epsilon, mutualInducedMaxIterations=1000)
    compare_with_openmm(
        args.ffxml, args.pdb,
        nonbondedMethod=app.NoCutoff if args.nocutoff else app.PME,
        nonbondedCutoff=args.cutoff, platform=args.platform,
        platform_properties={"Precision": args.precision} if args.precision else None,
        useDispersionCorrection=not args.no_dispersion_correction, skip=args.skip,
        **extra,
    )


if __name__ == "__main__":
    main()
