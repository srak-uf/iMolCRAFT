"""
DMFF generators for the valence and van der Waals sections of an AMOEBA
ForceField XML.

One generator per XML section. Importing this module registers them with
DMFF, so that ``dmff.Hamiltonian("amoeba.xml")`` reads the sections and
exposes their parameters, and ``createPotential`` returns their energies as
differentiable JAX functions.

Which atoms a term acts on is not worked out here. It is read from an OpenMM
System built from the same force field and topology (passed to
``createPotential`` as ``amoeba_system=``, which
:class:`~imolcraft.trainer.amoeba.AmoebaHamiltonian` does by itself): the
bonds, angles, in-plane angles, stretch-bends, out-of-plane bends and
pi-torsions, the heavy atom of every hydrogen and the excluded pairs. For
every term the entry of the XML is looked up from the atom classes and its
values are compared with the ones OpenMM assigned; a difference stops with
:class:`~imolcraft.trainer.amoeba._tables.AmoebaTermError`.

The electrostatics (``AmoebaMultipoleForce``: permanent multipoles and
polarization) take the local frame of every atom, the polarization groups
and the Ewald settings from the System in the same way.

``PeriodicTorsionForce`` is handled by DMFF's own generator.
"""

import re

import jax.numpy as jnp
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from dmff.api.hamiltonian import _DMFFGenerators

from . import multipole, pme, valence, vdw
from ._tables import (
    AmoebaTermError,
    ParamTable,
    angle_table,
    bond_table,
    check,
    class_match,
    close,
    dict_match,
    first_match,
    ideal_angle_index,
    opbend_match,
)

#: Keyword of ``createPotential`` that carries the OpenMM System.
SYSTEM_KWARG = "amoeba_system"

_PERIODIC_METHODS = (app.PME, app.Ewald, app.CutoffPeriodic, app.LJPME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _system(kwargs, name):
    system = kwargs.get(SYSTEM_KWARG)
    if system is None:
        raise ValueError(
            f"{name}: the AMOEBA terms take their term lists from an OpenMM System. "
            "Create the potential with imolcraft.trainer.amoeba.AmoebaHamiltonian, or "
            f"pass {SYSTEM_KWARG}=<openmm.System built from the same force field and topology>."
        )
    return system


def _find_force(system, name, cls):
    """The force called ``name`` in the System, or None."""
    found = [f for f in system.getForces() if isinstance(f, cls) and f.getName() == name]
    if len(found) > 1:
        raise AmoebaTermError(f"The OpenMM System holds {len(found)} forces named {name}.")
    return found[0] if found else None


def _value(x):
    return x.value_in_unit_system(unit.md_unit_system) if unit.is_quantity(x) else float(x)


def _custom_terms(force):
    """``(particles, {parameter name: value})`` of every term of a Custom*Force."""
    if force is None:
        return []
    if isinstance(force, mm.CustomAngleForce):
        names = [force.getPerAngleParameterName(i) for i in range(force.getNumPerAngleParameters())]
        raw = [force.getAngleParameters(i) for i in range(force.getNumAngles())]
        return [(tuple(t[:3]), dict(zip(names, t[3]))) for t in raw]
    names = [force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())]
    raw = [force.getBondParameters(i) for i in range(force.getNumBonds())]
    if isinstance(force, mm.CustomBondForce):
        return [(tuple(t[:2]), dict(zip(names, t[2]))) for t in raw]
    return [(tuple(t[0]), dict(zip(names, t[1]))) for t in raw]


def _check_polynomial(force, variable, coeffs, what):
    """
    Stop unless the energy expression of ``force`` is a polynomial in
    ``variable`` with the coefficients of the XML (cubic, quartic, ...).
    """
    if force is None:
        return
    expression = force.getEnergyFunction()
    number = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
    for power, coeff in enumerate(coeffs, start=3):
        found = re.search(number + r"\*" + variable + r"\^" + str(power) + r"\b", expression)
        if found is None or not close(float(found.group(1)), coeff):
            raise AmoebaTermError(
                f"{what}: the energy expression of the OpenMM force ({expression.split(';')[0]}) "
                f"does not have the coefficient {coeff!r} of {variable}^{power} that the XML gives. "
                "This OpenMM version may build the term differently from the one this module follows (8.5)."
            )


class _Topology:
    """What the generators need to know about the atoms."""

    def __init__(self, topdata, system):
        atoms = list(topdata.atoms())
        if system.getNumParticles() != len(atoms):
            raise AmoebaTermError(
                f"The OpenMM System has {system.getNumParticles()} particles but the "
                f"topology has {len(atoms)} atoms."
            )
        self.classes = [a.meta["class"] for a in atoms]
        self.is_hydrogen = [a.element == "H" for a in atoms]
        self.bonded = [set() for _ in atoms]
        for bond in topdata.bonds():
            self.bonded[bond.atom1.index].add(bond.atom2.index)
            self.bonded[bond.atom2.index].add(bond.atom1.index)

    def key(self, particles):
        return tuple(self.classes[p] for p in particles)

    def hydrogens_outside(self, centre, particles):
        """Hydrogens bonded to ``centre`` that are not among ``particles``."""
        return sum(1 for a in self.bonded[centre] if a not in particles and self.is_hydrogen[a])


def _missing(what, topology, particles):
    return AmoebaTermError(
        f"{what}: no entry in the ForceField XML for atoms {tuple(int(p) for p in particles)} "
        f"with classes {topology.key(particles)}, although the OpenMM System has this term."
    )


def _columns(rows, n):
    """Lists of equal-length tuples -> ``n`` index arrays (empty ones included)."""
    array = np.array(rows, dtype=int).reshape(-1, n)
    return [jnp.array(array[:, i]) for i in range(n)]


class _AmoebaGenerator:
    """Shared plumbing of the generators."""

    name = None

    def __init__(self, ffinfo, paramset):
        self.ffinfo = ffinfo
        paramset.addField(self.name)
        #: Energy functions by the name of the OpenMM force they reproduce.
        self.components = {}

    def getName(self):
        return self.name

    def _add(self, paramset, table, attr, name=None, values=None, mask=None):
        values = table.values[attr] if values is None else values
        mask = table.mask if mask is None else mask
        paramset.addParameter(jnp.array(values), name or attr, field=self.name, mask=jnp.array(mask))

    def _current(self, paramset, name, table, attr=None):
        """Present value of a parameter: from the ParamSet if there is one."""
        if paramset is not None and name in paramset.parameters.get(self.name, {}):
            return np.asarray(paramset[self.name][name])
        return table.values[attr or name]

    def _finish(self, kwargs):
        components = dict(self.components)
        has_aux = bool(kwargs.get("has_aux", False))

        def potential_fn(positions, box, pairs, params, aux=None):
            energy = sum(f(positions, box, pairs, params) for f in components.values())
            return (energy, aux) if has_aux else energy

        self._jaxPotential = potential_fn
        return potential_fn

    def getJaxPotential(self):
        return self._jaxPotential


# ---------------------------------------------------------------------------
# Bonds
# ---------------------------------------------------------------------------

class AmoebaBondGenerator(_AmoebaGenerator):
    """``<AmoebaBondForce>``: ``k (d^2 + cubic d^3 + quartic d^4)``.

    Parameters: ``length`` (nm) and ``k`` (kJ/mol/nm^2), one per ``<Bond>``.
    """

    name = "AmoebaBondForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        self.table = bond_table(ffinfo)
        meta = self.table.meta
        self.coeffs = (float(meta["bond-cubic"]), float(meta["bond-quartic"]))
        self._add(paramset, self.table, "length")
        self._add(paramset, self.table, "k")

    def overwrite(self, paramset):
        for attr in ("length", "k"):
            self.table.write(self.ffinfo, attr, paramset[self.name][attr])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaBondForce", mm.CustomBondForce)
        _check_polynomial(force, "d", self.coeffs, self.name)
        length = self._current(paramset, "length", self.table)
        k = self._current(paramset, "k", self.table)
        rows = []
        for particles, values in _custom_terms(force):
            node = first_match(self.table.keys, topology.key(particles))
            if node is None:
                raise _missing("Bond", topology, particles)
            node = self.table.rep[node]
            check("Bond length", particles, length[node], values["r0"])
            check("Bond force constant", particles, k[node], values["k"])
            rows.append((*particles, node))
        p1, p2, node = _columns(rows, 3)
        name, coeffs = self.name, self.coeffs

        def energy(positions, box, pairs, params):
            prm = params[name]
            return valence.bond_energy(positions, p1, p2, prm["length"][node], prm["k"][node], coeffs)

        self.components = {"AmoebaBondForce": energy}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# Angles (plain and in-plane)
# ---------------------------------------------------------------------------

def _assign_angles(system, topology, table, angle, k):
    """
    Entry and ideal-angle index of every angle term of the System.

    Returns ``(plain, in_plane, by_triple)``: rows ``(p1, p2, p3, node, n)``
    and ``(p1, p2, p3, p4, node, n)``, and the ``(node, n)`` of each atom
    triple for the stretch-bend, which shares the ideal angle.
    """
    plain = _find_force(system, "AmoebaAngleForce", mm.CustomAngleForce)
    in_plane = _find_force(system, "AmoebaInPlaneAngleForce", mm.CustomCompoundBondForce)
    rows = ([], [])
    by_triple = {}
    for which, force in enumerate((plain, in_plane)):
        for particles, values in _custom_terms(force):
            triple = particles[:3]
            node, _ = dict_match(table.keys, topology.key(triple))
            if node is None:
                raise _missing("Angle", topology, particles)
            node = table.rep[node]
            n = ideal_angle_index(
                table, node, topology.hydrogens_outside(triple[1], particles), values["theta0"], particles
            )
            check("Angle force constant", particles, k[node], values["k"])
            check("Ideal angle", particles, angle[node, n], values["theta0"])
            rows[which].append((*particles, node, n))
            by_triple[triple] = (node, n)
    return plain, in_plane, rows[0], rows[1], by_triple


class AmoebaAngleGenerator(_AmoebaGenerator):
    """``<AmoebaAngleForce>``: sextic polynomial in the angle deviation.

    Covers OpenMM's ``AmoebaAngleForce`` and ``AmoebaInPlaneAngleForce`` (the
    angles at a trigonal centre, measured after projecting the centre onto
    the plane of its neighbours).

    Parameters: ``k`` (kJ/mol/degree^2), one per ``<Angle>``, and ``angle``
    (degrees) of shape ``(n, 3)`` holding ``angle1``, ``angle2`` and
    ``angle3``. Columns an entry does not have are masked and never used.
    """

    name = "AmoebaAngleForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        self.table = angle_table(ffinfo)
        meta = self.table.meta
        self.coeffs = tuple(float(meta[f"angle-{p}"]) for p in ("cubic", "quartic", "pentic", "sextic"))
        self._add(paramset, self.table, "k")
        self._add(paramset, self.table, "angle",
                  mask=self.table.mask[:, None] * self.table.has_angle)

    def overwrite(self, paramset):
        self.table.write(self.ffinfo, "k", paramset[self.name]["k"])
        angle = np.asarray(paramset[self.name]["angle"])
        for n in range(3):
            self.table.write(self.ffinfo, f"angle{n + 1}", angle[:, n])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        angle = self._current(paramset, "angle", self.table)
        k = self._current(paramset, "k", self.table)
        plain, in_plane, rows, rows_ip, _ = _assign_angles(system, topology, self.table, angle, k)
        _check_polynomial(plain, "d", self.coeffs, self.name)
        _check_polynomial(in_plane, "d", self.coeffs, self.name)
        a1, a2, a3, node, n = _columns(rows, 5)
        b1, b2, b3, b4, node_ip, n_ip = _columns(rows_ip, 6)
        name, coeffs = self.name, self.coeffs

        def energy(positions, box, pairs, params):
            prm = params[name]
            return valence.angle_energy(positions, a1, a2, a3, prm["angle"][node, n], prm["k"][node], coeffs)

        def energy_in_plane(positions, box, pairs, params):
            prm = params[name]
            return valence.in_plane_angle_energy(
                positions, b1, b2, b3, b4, prm["angle"][node_ip, n_ip], prm["k"][node_ip], coeffs
            )

        self.components = {"AmoebaAngleForce": energy, "AmoebaInPlaneAngleForce": energy_in_plane}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# Stretch-bend
# ---------------------------------------------------------------------------

class AmoebaStretchBendGenerator(_AmoebaGenerator):
    """``<AmoebaStretchBendForce>``: ``(k1 dr12 + k2 dr23) dtheta``.

    Parameters: ``k1`` and ``k2`` (kJ/mol/nm/degree, before the section's
    ``stretchBendUnit``), one per ``<StretchBend>``. The ideal bond lengths
    and the ideal angle are those of the bond and angle sections, so the term
    follows ``AmoebaBondForce/length`` and ``AmoebaAngleForce/angle``.
    """

    name = "AmoebaStretchBendForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        # Entries with the classes in the same order and the same values are
        # duplicates. An entry in the reverse order has k1 and k2 swapped and
        # is kept as a parameter of its own.
        self.table = ParamTable(
            ffinfo, self.name, "StretchBend", ("class1", "class2", "class3"), ("k1", "k2"),
            canonical=lambda key: key,
        )
        self.bonds = bond_table(ffinfo)
        self.angles = angle_table(ffinfo)
        self.unit = float(self.table.meta.get("stretchBendUnit", 1.0))
        self._add(paramset, self.table, "k1")
        self._add(paramset, self.table, "k2")

    def overwrite(self, paramset):
        for attr in ("k1", "k2"):
            self.table.write(self.ffinfo, attr, paramset[self.name][attr])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaStretchBendForce", mm.CustomCompoundBondForce)
        k1 = self._current(paramset, "k1", self.table)
        k2 = self._current(paramset, "k2", self.table)

        def other(field, name, table):
            if paramset is not None and field in paramset.parameters:
                return np.asarray(paramset[field][name])
            return table.values[name]

        length = other("AmoebaBondForce", "length", self.bonds)
        angle = other("AmoebaAngleForce", "angle", self.angles)
        _, _, _, _, by_triple = _assign_angles(
            system, topology, self.angles, angle, other("AmoebaAngleForce", "k", self.angles)
        )
        rows = []
        for particles, values in _custom_terms(force):
            classes = topology.key(particles)
            node, swapped = dict_match(self.table.keys, classes)
            if node is None:
                raise _missing("StretchBend", topology, particles)
            node = self.table.rep[node]
            # Entry (c1, c2, c3) gives k1 to the bond c1-c2. A term found
            # through the reversed entry takes its k1 from that entry's k2.
            first, second = (k2, k1) if swapped else (k1, k2)
            check("Stretch-bend k1", particles, first[node] * self.unit, values["k1"])
            check("Stretch-bend k2", particles, second[node] * self.unit, values["k2"])

            b12 = first_match(self.bonds.keys, classes[:2])
            b23 = first_match(self.bonds.keys, classes[1:])
            if b12 is None or b23 is None:
                raise _missing("Bond of a stretch-bend", topology, particles)
            b12, b23 = self.bonds.rep[b12], self.bonds.rep[b23]
            check("Stretch-bend bond length", particles, length[b12], values["r12"])
            check("Stretch-bend bond length", particles, length[b23], values["r23"])

            theta0 = np.degrees(values["theta0"])
            if particles in by_triple or particles[::-1] in by_triple:
                an, n = by_triple.get(particles) or by_triple[particles[::-1]]
            else:
                # The angle itself has no term (zero force constant).
                an, _ = dict_match(self.angles.keys, classes)
                if an is None:
                    raise _missing("Angle of a stretch-bend", topology, particles)
                an = self.angles.rep[an]
                n = ideal_angle_index(
                    self.angles, an, topology.hydrogens_outside(particles[1], particles), theta0, particles
                )
            check("Stretch-bend ideal angle", particles, angle[an, n], theta0)
            rows.append((*particles, node, int(swapped), b12, b23, an, n))
        p1, p2, p3, node, swapped, b12, b23, an, n = _columns(rows, 9)
        name, factor = self.name, self.unit

        def energy(positions, box, pairs, params):
            prm = params[name]
            first = jnp.where(swapped == 1, prm["k2"][node], prm["k1"][node]) * factor
            second = jnp.where(swapped == 1, prm["k1"][node], prm["k2"][node]) * factor
            length = params["AmoebaBondForce"]["length"]
            theta0 = params["AmoebaAngleForce"]["angle"][an, n]
            return valence.stretch_bend_energy(
                positions, p1, p2, p3, length[b12], length[b23], theta0, first, second
            )

        self.components = {"AmoebaStretchBendForce": energy}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# Out-of-plane bend
# ---------------------------------------------------------------------------

class AmoebaOutOfPlaneBendGenerator(_AmoebaGenerator):
    """``<AmoebaOutOfPlaneBendForce>`` (Allinger): sextic polynomial in the
    angle between a bond of a trigonal centre and the plane of the other two
    neighbours and the bond's far atom.

    Parameter: ``k`` (kJ/mol/degree^2), one per ``<Angle>``.
    """

    name = "AmoebaOutOfPlaneBendForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        self.table = ParamTable(
            ffinfo, self.name, "Angle", ("class1", "class2", "class3", "class4"), ("k",),
            canonical=lambda key: (key[0], key[1], *sorted(key[2:])),
        )
        meta = self.table.meta
        if meta.get("type", "ALLINGER").upper() != "ALLINGER":
            raise NotImplementedError(
                f"AmoebaOutOfPlaneBendForce type {meta['type']!r}: only ALLINGER is supported."
            )
        self.coeffs = tuple(float(meta[f"opbend-{p}"]) for p in ("cubic", "quartic", "pentic", "sextic"))
        self._add(paramset, self.table, "k")

    def overwrite(self, paramset):
        self.table.write(self.ffinfo, "k", paramset[self.name]["k"])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaOutOfPlaneBendForce", mm.CustomCompoundBondForce)
        _check_polynomial(force, "theta", self.coeffs, self.name)
        k = self._current(paramset, "k", self.table)
        rows = []
        for particles, values in _custom_terms(force):
            node = opbend_match(self.table.keys, topology.key(particles))
            if node is None:
                raise _missing("Out-of-plane bend", topology, particles)
            node = self.table.rep[node]
            check("Out-of-plane bend force constant", particles, k[node], values["k"])
            rows.append((*particles, node))
        p1, p2, p3, p4, node = _columns(rows, 5)
        name, coeffs = self.name, self.coeffs

        def energy(positions, box, pairs, params):
            return valence.out_of_plane_bend_energy(positions, p1, p2, p3, p4, params[name]["k"][node], coeffs)

        self.components = {"AmoebaOutOfPlaneBendForce": energy}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# Pi-torsion
# ---------------------------------------------------------------------------

class AmoebaPiTorsionGenerator(_AmoebaGenerator):
    """``<AmoebaPiTorsionForce>``: ``2 k sin(phi)^2`` about a bond between two
    trigonal atoms.

    Parameter: ``k`` (kJ/mol, before the section's ``piTorsionUnit``), one
    per ``<PiTorsion>``.
    """

    name = "AmoebaPiTorsionForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        self.table = ParamTable(
            ffinfo, self.name, "PiTorsion", ("class1", "class2"), ("k",),
            canonical=lambda key: tuple(sorted(key)),
        )
        self.unit = float(self.table.meta.get("piTorsionUnit", 1.0))
        self._add(paramset, self.table, "k")

    def overwrite(self, paramset):
        self.table.write(self.ffinfo, "k", paramset[self.name]["k"])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaPiTorsionForce", mm.CustomCompoundBondForce)
        k = self._current(paramset, "k", self.table)
        rows = []
        for particles, values in _custom_terms(force):
            node = first_match(self.table.keys, topology.key(particles[2:4]))
            if node is None:
                raise _missing("Pi-torsion", topology, particles)
            node = self.table.rep[node]
            check("Pi-torsion force constant", particles, k[node] * self.unit, values["k"])
            rows.append((*particles, node))
        p1, p2, p3, p4, p5, p6, node = _columns(rows, 7)
        name, factor = self.name, self.unit

        def energy(positions, box, pairs, params):
            return valence.pi_torsion_energy(
                positions, p1, p2, p3, p4, p5, p6, params[name]["k"][node] * factor
            )

        self.components = {"AmoebaPiTorsionForce": energy}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# van der Waals
# ---------------------------------------------------------------------------

class AmoebaVdwGenerator(_AmoebaGenerator):
    """``<AmoebaVdwForce>``: buffered 14-7 with hydrogen reduction.

    Parameters, one per ``<Vdw>``: ``sigma`` (the R-min size as written in
    the XML, nm), ``epsilon`` (kJ/mol) and ``reduction``. With ``<Pair>``
    entries also ``pair_sigma`` (R-min distance of the pair, nm) and
    ``pair_epsilon``, one per ``<Pair>``.

    With a cutoff the energy is tapered over the last 10% of the cutoff and,
    if the OpenMM force uses it, the long-range correction is added. The
    cutoff, the periodicity and the correction are those of the
    ``AmoebaVdwForce`` of the OpenMM System. See
    :func:`imolcraft.trainer.amoeba.vdw.pair_energy` for what the pair list
    has to contain.
    """

    name = "AmoebaVdwForce"

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        self.table = ParamTable(
            ffinfo, self.name, "Vdw", ("class",), ("sigma", "epsilon", "reduction"),
            canonical=lambda key: key,
        )
        self.pairs = ParamTable(
            ffinfo, self.name, "Pair", ("class1", "class2"), ("sigma", "epsilon"),
            canonical=lambda key: tuple(sorted(key)),
        )
        meta = self.table.meta
        if meta.get("type", "BUFFERED-14-7").upper() != "BUFFERED-14-7":
            raise NotImplementedError(f"AmoebaVdwForce type {meta['type']!r}: only BUFFERED-14-7 is supported.")
        self.sigma_rule = meta["radiusrule"].upper()
        self.epsilon_rule = meta["epsilonrule"].upper()
        if self.sigma_rule not in vdw.SIGMA_RULES:
            raise NotImplementedError(f"AmoebaVdwForce radiusrule {meta['radiusrule']!r} is not supported.")
        if self.epsilon_rule not in vdw.EPSILON_RULES:
            raise NotImplementedError(f"AmoebaVdwForce epsilonrule {meta['epsilonrule']!r} is not supported.")
        # OpenMM stores the size of a type as a radius.
        self.sigma_scale = 1.0
        if meta.get("radiustype") == "SIGMA":
            self.sigma_scale = 1.122462048309372
        if meta.get("radiussize") == "DIAMETER":
            self.sigma_scale = 0.5
        self.exclude_13 = float(meta.get("vdw-13-scale", 0.0)) == 0.0
        for attr in ("sigma", "epsilon", "reduction"):
            self._add(paramset, self.table, attr)
        if len(self.pairs):
            self._add(paramset, self.pairs, "sigma", name="pair_sigma")
            self._add(paramset, self.pairs, "epsilon", name="pair_epsilon")

    def overwrite(self, paramset):
        for attr in ("sigma", "epsilon", "reduction"):
            self.table.write(self.ffinfo, attr, paramset[self.name][attr])
        if len(self.pairs):
            self.pairs.write(self.ffinfo, "sigma", paramset[self.name]["pair_sigma"])
            self.pairs.write(self.ffinfo, "epsilon", paramset[self.name]["pair_epsilon"])

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaVdwForce", mm.AmoebaVdwForce)
        if force is None:
            self.components = {}
            return self._finish(kwargs)
        if force.getPotentialFunction() != mm.AmoebaVdwForce.Buffered147:
            raise NotImplementedError("AmoebaVdwForce: only the buffered 14-7 potential is supported.")
        if not force.getUseParticleTypes():
            raise NotImplementedError("AmoebaVdwForce without particle types is not supported.")

        sigma = self._current(paramset, "sigma", self.table)
        epsilon = self._current(paramset, "epsilon", self.table)
        reduction = self._current(paramset, "reduction", self.table)

        # Atoms: entry, heavy atom of a hydrogen, excluded pairs.
        node_of_atom, parent = [], []
        for i in range(force.getNumParticles()):
            parent_i, _, _, reduction_i, alchemical, type_i, scale = force.getParticleParameters(i)
            if alchemical or scale != 1.0:
                raise NotImplementedError("AmoebaVdwForce: alchemical or scaled particles are not supported.")
            node = class_match(self.table.keys, topology.classes[i])
            if node is None:
                raise _missing("Vdw", topology, (i,))
            node = self.table.rep[node]
            sigma_t, epsilon_t = (_value(x) for x in force.getParticleTypeParameters(type_i))
            check("Vdw sigma", (i,), sigma[node] * self.sigma_scale, sigma_t)
            check("Vdw epsilon", (i,), epsilon[node], epsilon_t)
            check("Vdw reduction", (i,), reduction[node], reduction_i)
            expected = {i} | topology.bonded[i]
            if self.exclude_13:
                expected = expected.union(*(topology.bonded[j] for j in topology.bonded[i]))
            if set(force.getParticleExclusions(i)) != expected:
                raise AmoebaTermError(
                    f"AmoebaVdwForce: the excluded atoms of atom {i} in the OpenMM System are not "
                    f"its 1-2{' and 1-3' if self.exclude_13 else ''} neighbours."
                )
            node_of_atom.append(node)
            parent.append(parent_i)

        # Types of the system: the entries that some atom uses.
        used = sorted(set(node_of_atom))
        position = {node: t for t, node in enumerate(used)}
        atom_type = jnp.array([position[node] for node in node_of_atom])
        counts = jnp.array(np.bincount(np.asarray(atom_type), minlength=len(used)), dtype=float)

        # Explicit pair values, in the order of the XML.
        if force.getNumTypePairs() != len(self.pairs):
            raise AmoebaTermError(
                f"AmoebaVdwForce: the OpenMM System has {force.getNumTypePairs()} type pairs "
                f"but the XML has {len(self.pairs)} <Pair> entries."
            )
        pair_sigma = self._current(paramset, "pair_sigma", self.pairs, "sigma")
        pair_epsilon = self._current(paramset, "pair_epsilon", self.pairs, "epsilon")
        pair_rows, seen = [], {}
        for index, key in enumerate(self.pairs.keys):
            _, _, sigma_p, epsilon_p = force.getTypePairParameters(index)
            check("Vdw pair sigma", key, pair_sigma[index], _value(sigma_p))
            check("Vdw pair epsilon", key, pair_epsilon[index], _value(epsilon_p))
            nodes = [class_match(self.table.keys, c) for c in key]
            if None in nodes:
                raise AmoebaTermError(f"AmoebaVdwForce: <Pair> of classes {key} names a class without <Vdw>.")
            nodes = tuple(sorted(self.table.rep[n] for n in nodes))
            entry = self.pairs.rep[index]
            if seen.setdefault(nodes, entry) != entry:
                raise AmoebaTermError(
                    f"AmoebaVdwForce: two <Pair> entries for classes {key} have different values."
                )
            if entry == index and all(n in position for n in nodes):
                pair_rows.append((position[nodes[0]], position[nodes[1]], index))
        pair_t1, pair_t2, pair_entry = _columns(pair_rows, 3)

        periodic = force.getNonbondedMethod() == mm.AmoebaVdwForce.CutoffPeriodic
        if periodic != (nonbondedMethod in _PERIODIC_METHODS):
            raise ValueError(
                "AmoebaVdwForce: the OpenMM System and createPotential disagree on whether "
                f"the system is periodic (nonbondedMethod={nonbondedMethod})."
            )
        cutoff = _value(force.getCutoffDistance()) if periodic else None
        correction = periodic and force.getUseDispersionCorrection()

        name, scale, exclude_13 = self.name, self.sigma_scale, self.exclude_13
        sigma_rule, epsilon_rule = self.sigma_rule, self.epsilon_rule
        used = jnp.array(used, dtype=int)
        node_of_atom = jnp.array(node_of_atom, dtype=int)
        parent = jnp.array(parent, dtype=int)
        has_pairs = len(pair_rows) > 0

        def tables(prm):
            if has_pairs:
                return vdw.type_pair_tables(
                    prm["sigma"][used] * scale, prm["epsilon"][used], sigma_rule, epsilon_rule,
                    pair_t1, pair_t2, prm["pair_sigma"][pair_entry], prm["pair_epsilon"][pair_entry],
                )
            return vdw.type_pair_tables(prm["sigma"][used] * scale, prm["epsilon"][used], sigma_rule, epsilon_rule)

        def energy(positions, box, pairs, params):
            prm = params[name]
            sig, eps = tables(prm)
            total = vdw.pair_energy(
                positions, box, pairs, atom_type, parent, prm["reduction"][node_of_atom],
                sig, eps, cutoff=cutoff, exclude_13=exclude_13,
            )
            if correction:
                total = total + vdw.long_range_coefficient(sig, eps, counts, cutoff) / jnp.abs(jnp.linalg.det(box))
            return total

        #: Cutoff of the vdW sites (nm) or None; the pair list needs a margin on top.
        self.cutoff = cutoff
        self.components = {"AmoebaVdwForce": energy}
        return self._finish(kwargs)


# ---------------------------------------------------------------------------
# Multipoles and polarization
# ---------------------------------------------------------------------------

def _axis_type(kz, kx, ky):
    """Axis type OpenMM reads from the signs of the ``kz``, ``kx``, ``ky`` of an entry."""
    kind = mm.AmoebaMultipoleForce.ZThenX
    if kz == 0:
        kind = mm.AmoebaMultipoleForce.NoAxisType
    if kz != 0 and kx == 0:
        kind = mm.AmoebaMultipoleForce.ZOnly
    if kz < 0 or kx < 0:
        kind = mm.AmoebaMultipoleForce.Bisector
    if kx < 0 and ky < 0:
        kind = mm.AmoebaMultipoleForce.ZBisect
    if kz < 0 and kx < 0 and ky < 0:
        kind = mm.AmoebaMultipoleForce.ThreeFold
    return kind


def _traceless(quadrupole):
    """
    Quadrupoles ``(n, 6)`` in the order ``q11 q21 q22 q31 q32 q33`` with the
    trace removed. Works on numpy and JAX arrays.
    """
    trace = (quadrupole[:, 0] + quadrupole[:, 2] + quadrupole[:, 5]) / 3.0
    xp = jnp if isinstance(quadrupole, jnp.ndarray) else np
    return quadrupole - trace[:, None] * xp.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])


def _shells(bonded, depth):
    """Atoms at 1, 2, ... ``depth`` bonds from every atom."""
    shells = []
    for start in range(len(bonded)):
        seen, frontier, rings = {start}, {start}, []
        for _ in range(depth):
            frontier = set().union(*(bonded[a] for a in frontier)) - seen
            seen |= frontier
            rings.append(frontier)
        shells.append(rings)
    return shells


def pme_parameters(system, force, platform="Reference", properties=None):
    """
    Ewald coefficient (1/nm) and mesh size ``(alpha, nx, ny, nz)`` of an
    ``AmoebaMultipoleForce``.

    The ones set on the force if there are any; otherwise the ones the OpenMM
    ``platform`` derives from the error tolerance and the cell of the System.
    A GPU platform may round the mesh up to another size than the Reference
    platform: pass the values of the platform that produces the trajectory to
    ``createPotential`` (``pme_parameters=``), or set them on the force, to
    get the same energies.
    """
    alpha, nx, ny, nz = force.getPMEParameters()
    if alpha != 0.0:
        return float(alpha), int(nx), int(ny), int(nz)
    bare = mm.System()
    for index in range(system.getNumParticles()):
        bare.addParticle(system.getParticleMass(index))
    bare.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force))
    bare.addForce(copy)
    context = mm.Context(
        bare, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), dict(properties or {})
    )
    alpha, nx, ny, nz = copy.getPMEParametersInContext(context)
    return float(alpha), int(nx), int(ny), int(nz)


class AmoebaMultipoleGenerator(_AmoebaGenerator):
    """``<AmoebaMultipoleForce>``: permanent atomic multipoles and induced dipoles.

    Parameters, one per ``<Multipole>``: ``c0`` (charge, e), ``dipole``
    (``d1 d2 d3``, e nm) and ``quadrupole`` (``q11 q21 q22 q31 q32 q33``,
    e nm^2), in the local frame of the atom; one per ``<Polarize>``:
    ``polarizability`` (nm^3) and ``thole``.

    A quadrupole is used with its trace removed, and written back that way:
    OpenMM refuses quadrupoles that are not traceless, so the three diagonal
    values are two free parameters. Charges are used as they are: nothing
    keeps the charge of a molecule fixed when they are changed.

    Mutual and direct polarization are supported, extrapolated polarization
    is not. The polarization type, the cutoff and the Ewald coefficient and
    mesh are those of the ``AmoebaMultipoleForce`` of the OpenMM System (see
    :func:`pme_parameters`); with the same settings the energy equals
    OpenMM's to rounding. ``createPotential`` takes three keywords:
    ``pme_parameters`` (``(alpha, nx, ny, nz)``), ``polarization_tolerance``
    (relative residual of the induced dipoles, default 1e-8) and
    ``polarization_max_iterations`` (default 200).
    """

    name = "AmoebaMultipoleForce"
    _DIPOLE = ("d1", "d2", "d3")
    _QUADRUPOLE = ("q11", "q21", "q22", "q31", "q32", "q33")

    def __init__(self, ffinfo, paramset):
        super().__init__(ffinfo, paramset)
        nodes = ffinfo["Forces"][self.name]["node"]
        if any("type" not in node["attrib"] for node in nodes if node["name"] in ("Multipole", "Polarize")):
            raise NotImplementedError("AmoebaMultipoleForce entries given by class instead of type are not supported.")
        self.table = ParamTable(
            ffinfo, self.name, "Multipole", ("type", "kz", "kx", "ky"),
            ("c0",) + self._DIPOLE + self._QUADRUPOLE,
            canonical=lambda key: key, key_defaults={"kz": "0", "kx": "0", "ky": "0"},
        )
        self.polarize = ParamTable(
            ffinfo, self.name, "Polarize", ("type",), ("polarizability", "thole"),
            canonical=lambda key: key,
        )
        values = self.table.values
        values["dipole"] = np.stack([values[a] for a in self._DIPOLE], axis=1).reshape(-1, 3)
        values["quadrupole"] = np.stack([values[a] for a in self._QUADRUPOLE], axis=1).reshape(-1, 6)
        self._add(paramset, self.table, "c0")
        self._add(paramset, self.table, "dipole", mask=np.repeat(self.table.mask[:, None], 3, axis=1))
        self._add(paramset, self.table, "quadrupole", mask=np.repeat(self.table.mask[:, None], 6, axis=1))
        self._add(paramset, self.polarize, "polarizability")
        self._add(paramset, self.polarize, "thole")

    def overwrite(self, paramset):
        prm = paramset[self.name]
        self.table.write(self.ffinfo, "c0", prm["c0"])
        for column, attr in enumerate(self._DIPOLE):
            self.table.write(self.ffinfo, attr, np.asarray(prm["dipole"])[:, column])
        quadrupole = np.array(prm["quadrupole"], dtype=float)
        # Remove the trace, but leave values alone that are traceless already:
        # subtracting a trace of rounding size would only change last digits.
        trace = quadrupole[:, 0] + quadrupole[:, 2] + quadrupole[:, 5]
        rows = np.abs(trace) > 1e-14
        quadrupole[rows] = _traceless(quadrupole[rows])
        for column, attr in enumerate(self._QUADRUPOLE):
            self.table.write(self.ffinfo, attr, quadrupole[:, column])
        for attr in ("polarizability", "thole"):
            self.polarize.write(self.ffinfo, attr, prm[attr])

    def _multipole_entry(self, atom, types, axis, axes, charge, dipole, quadrupole, c0, dip, quad):
        """
        Entry OpenMM gave to an atom: the first one of the atom's type whose
        axis type, axis atom types and values are the ones in the System.
        """
        target = [types[a] if a >= 0 else 0 for a in axes]
        trace = (quadrupole[0] + quadrupole[4] + quadrupole[8]) / 3.0
        reference = [value - (trace if index in (0, 4, 8) else 0.0) for index, value in enumerate(quadrupole)]
        for node, key in enumerate(self.table.keys):
            kind, kz, kx, ky = (int(k) for k in key)
            if kind != types[atom] or _axis_type(kz, kx, ky) != axis:
                continue
            if [abs(kz), abs(kx), abs(ky)] != target:
                continue
            node = self.table.rep[node]
            q = quad[node]
            matrix = [q[0], q[1], q[3], q[1], q[2], q[4], q[3], q[4], q[5]]
            if (close(c0[node], charge) and all(close(a, b) for a, b in zip(dip[node], dipole))
                    and all(close(a, b) for a, b in zip(matrix, reference))):
                return node
        raise AmoebaTermError(
            f"Multipole of atom {atom} (type {types[atom]}): no <Multipole> entry of the ForceField "
            "XML has the axis atoms and the values that the OpenMM System holds."
        )

    def createPotential(self, topdata, nonbondedMethod, nonbondedCutoff, paramset=None, **kwargs):
        system = _system(kwargs, self.name)
        topology = _Topology(topdata, system)
        force = _find_force(system, "AmoebaMultipoleForce", mm.AmoebaMultipoleForce)
        if force is None:
            self.components = {}
            return self._finish(kwargs)
        MP = mm.AmoebaMultipoleForce
        kinds = {MP.Mutual: "mutual", MP.Direct: "direct"}
        if force.getPolarizationType() not in kinds:
            raise NotImplementedError(
                "AmoebaMultipoleForce: only mutual and direct polarization are supported "
                "(the System uses extrapolated polarization)."
            )
        polarization = kinds[force.getPolarizationType()]

        types = [int(atom.meta["type"]) for atom in topdata.atoms()]
        c0 = self._current(paramset, "c0", self.table)
        dip = self._current(paramset, "dipole", self.table)
        quad = _traceless(np.asarray(self._current(paramset, "quadrupole", self.table), dtype=float))
        alpha_p = self._current(paramset, "polarizability", self.polarize)
        thole = self._current(paramset, "thole", self.polarize)
        polarize_of_type = {int(key[0]): self.polarize.rep[i] for i, key in enumerate(self.polarize.keys)}

        shells = _shells(topology.bonded, 4)
        maps = (MP.Covalent12, MP.Covalent13, MP.Covalent14, MP.Covalent15)
        mp_node, pol_node, frames, group = [], [], [], []
        for atom in range(force.getNumMultipoles()):
            charge, dipole, quadrupole, axis, z, x, y, thole_a, damping_a, polarity_a = (
                force.getMultipoleParameters(atom)
            )
            node = self._multipole_entry(
                atom, types, axis, (z, x, y), _value(charge),
                [_value(v) for v in dipole] if not unit.is_quantity(dipole) else list(_value(dipole)),
                [_value(v) for v in quadrupole] if not unit.is_quantity(quadrupole) else list(_value(quadrupole)),
                c0, dip, quad,
            )
            if types[atom] not in polarize_of_type:
                raise _missing("Polarize", topology, (atom,))
            pnode = polarize_of_type[types[atom]]
            check("Polarizability", (atom,), alpha_p[pnode], _value(polarity_a))
            check("Thole", (atom,), thole[pnode], thole_a)
            expected = 0.0 if thole[pnode] == 0.0 else alpha_p[pnode] ** (1.0 / 6.0)
            check("Thole damping factor", (atom,), expected, damping_a)
            for ring, which in zip(shells[atom], maps):
                if set(force.getCovalentMap(atom, which)) != ring:
                    raise AmoebaTermError(
                        f"AmoebaMultipoleForce: the covalent neighbours of atom {atom} in the "
                        "OpenMM System are not the ones of the topology."
                    )
            mp_node.append(node)
            pol_node.append(pnode)
            frames.append((axis, z, x, y))
            group.append(min([atom] + list(force.getCovalentMap(atom, MP.PolarizationCovalent11))))

        periodic = force.getNonbondedMethod() == MP.PME
        if periodic != (nonbondedMethod in _PERIODIC_METHODS):
            raise ValueError(
                "AmoebaMultipoleForce: the OpenMM System and createPotential disagree on whether "
                f"the system is periodic (nonbondedMethod={nonbondedMethod})."
            )
        settings = {
            "cutoff": _value(force.getCutoffDistance()) if periodic else None,
            "polarization": polarization,
            "tolerance": float(kwargs.get("polarization_tolerance", 1e-8)),
            "max_iterations": int(kwargs.get("polarization_max_iterations", 200)),
        }
        if periodic:
            alpha, nx, ny, nz = kwargs.get("pme_parameters") or pme_parameters(system, force)
            settings.update(
                alpha=float(alpha), grid=(int(nx), int(ny), int(nz)),
                moduli=tuple(jnp.array(pme.bspline_moduli(int(k))) for k in (nx, ny, nz)),
            )
        #: Cutoff, polarization type and Ewald settings the energy is computed with.
        self.settings = settings

        name = self.name
        mp_node, pol_node = jnp.array(mp_node, dtype=int), jnp.array(pol_node, dtype=int)
        frames = tuple(jnp.array(column, dtype=int) for column in np.array(frames, dtype=int).reshape(-1, 4).T)
        group = jnp.array(group, dtype=int)
        symmetric = jnp.array([[0, 1, 3], [1, 2, 4], [3, 4, 5]])     # q11 q21 q22 q31 q32 q33 -> 3x3

        def parts(positions, box, pairs, params):
            """``(permanent, polarization)`` energy in kJ/mol."""
            prm = params[name]
            return multipole.energy(
                positions, box, pairs, prm["c0"][mp_node], prm["dipole"][mp_node],
                _traceless(prm["quadrupole"])[mp_node][:, symmetric],
                prm["polarizability"][pol_node], prm["thole"][pol_node], frames, group, settings,
            )

        def energy(positions, box, pairs, params):
            permanent, polarization = parts(positions, box, pairs, params)
            return permanent + polarization

        self.energy_parts = parts
        #: Index of the ``<Multipole>`` entry of every atom (used to keep the
        #: charge of each molecule fixed when the charges are optimized).
        self.entry_of_atom = np.asarray(mp_node)
        self.components = {"AmoebaMultipoleForce": energy}
        return self._finish(kwargs)


GENERATORS = (
    AmoebaBondGenerator,
    AmoebaAngleGenerator,
    AmoebaStretchBendGenerator,
    AmoebaOutOfPlaneBendGenerator,
    AmoebaPiTorsionGenerator,
    AmoebaVdwGenerator,
    AmoebaMultipoleGenerator,
)

for _generator in GENERATORS:
    _DMFFGenerators[_generator.name] = _generator
