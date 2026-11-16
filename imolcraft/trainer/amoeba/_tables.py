"""
Parameter tables of the AMOEBA sections of a ForceField XML.

A table holds the entries of one tag (``<Bond>``, ``<Angle>``, ``<Vdw>`` ...)
of one force section in file order, and knows which entry OpenMM gives to a
term with given atom classes. The rules below are the ones of
``openmm.app.internal.amoebaforces`` (OpenMM 8.5); they are only used to find
*which entry* a term of the OpenMM System belongs to. Every value found this
way is compared with the value OpenMM put into the System (:func:`check`), so
a rule that drifts away from OpenMM stops with an error instead of silently
optimising the wrong parameter.
"""

import numpy as np

#: Relative tolerance of the comparison of an XML value with the value OpenMM
#: assigned. Both come from the same decimal string, so they agree to rounding.
RTOL = 1e-9


class AmoebaTermError(ValueError):
    """A term of the OpenMM System does not match the ForceField XML."""


def close(a, b):
    """Whether two parameter values are the same number up to rounding."""
    return abs(a - b) <= RTOL * max(1.0, abs(a), abs(b))


def check(what, particles, xml_value, openmm_value):
    """Stop if the XML entry found for a term is not the one OpenMM used."""
    if not close(float(xml_value), float(openmm_value)):
        raise AmoebaTermError(
            f"{what} of atoms {tuple(int(p) for p in particles)}: the ForceField XML "
            f"gives {float(xml_value)!r} but the OpenMM System holds "
            f"{float(openmm_value)!r}. The OpenMM System has to be built from the "
            "same parameters as the DMFF Hamiltonian."
        )


class ParamTable:
    """
    Entries of one tag of one force section.

    Parameters
    ----------
    ffinfo : dict
        Parsed force field of a DMFF Hamiltonian.
    force : str
        Section name, for example ``"AmoebaBondForce"``.
    tag : str
        Tag of the entries, for example ``"Bond"``.
    key_attrs : tuple of str
        Attributes holding the atom classes.
    value_attrs : tuple of str
        Attributes holding numbers every entry has.
    canonical : callable, optional
        Maps a key to a form that is the same for all keys naming the same
        parameter (for example a sorted pair for a bond). Entries with the
        same canonical key *and* the same values are one parameter written
        twice: the later ones follow the first (see :attr:`rep`).
    key_defaults : dict, optional
        Value of a key attribute an entry leaves out.

    Attributes
    ----------
    node_index : list of int
        Position of each entry in ``ffinfo["Forces"][force]["node"]``.
    keys : list of tuple of str
        Atom classes of each entry.
    values : dict of str -> numpy.ndarray
        Numbers of each entry, as written in the XML.
    mask : numpy.ndarray
        1.0 for a trainable entry, 0.0 for an entry with ``mask="true"``.
    rep : numpy.ndarray of int
        Entry that represents each entry: itself, or the first entry with the
        same canonical key and values.
    """

    def __init__(self, ffinfo, force, tag, key_attrs, value_attrs, canonical=None, key_defaults=None):
        self.force, self.tag = force, tag
        key_defaults = key_defaults or {}
        self.key_attrs, self.value_attrs = tuple(key_attrs), tuple(value_attrs)
        section = ffinfo["Forces"].get(force)
        nodes = section["node"] if section is not None else []
        self.meta = section["meta"] if section is not None else {}
        self.node_index = [i for i, node in enumerate(nodes) if node["name"] == tag]
        self.attribs = [nodes[i]["attrib"] for i in self.node_index]
        self.keys = [
            tuple(a[k] if k in a else key_defaults[k] for k in self.key_attrs) for a in self.attribs
        ]
        self.values = {
            v: np.array([float(a[v]) for a in self.attribs], dtype=float)
            for v in self.value_attrs
        }
        self.mask = np.array(
            [0.0 if a.get("mask", "").upper() == "TRUE" else 1.0 for a in self.attribs]
        )
        self.rep = np.arange(len(self.keys))
        if canonical is not None:
            first = {}
            for i, key in enumerate(self.keys):
                j = first.setdefault(canonical(key), i)
                if j != i and self._same_values(i, j):
                    self.rep[i] = j

    def __len__(self):
        return len(self.keys)

    def _same_values(self, i, j):
        if set(self.attribs[i]) != set(self.attribs[j]):
            return False
        return all(
            self.attribs[i][a] == self.attribs[j][a]
            or _is_same_number(self.attribs[i][a], self.attribs[j][a])
            for a in self.attribs[i]
            if a not in self.key_attrs
        )

    def write(self, ffinfo, attr, values):
        """
        Write ``values`` (one per entry) back into ``ffinfo`` as attribute
        ``attr``. An entry that follows another one (:attr:`rep`) gets the
        value of the entry it follows, so duplicates stay duplicates.
        """
        nodes = ffinfo["Forces"][self.force]["node"]
        values = np.asarray(values, dtype=float)
        for i, node_i in enumerate(self.node_index):
            if attr in nodes[node_i]["attrib"]:
                nodes[node_i]["attrib"][attr] = repr(float(values[self.rep[i]]))


def _is_same_number(a, b):
    try:
        return close(float(a), float(b))
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Which entry a term gets. One function per rule of OpenMM.
# ---------------------------------------------------------------------------

def first_match(keys, classes):
    """
    First entry whose classes equal ``classes`` or its reverse.

    Rule of ``<Bond>`` and ``<PiTorsion>`` (a list searched in file order).
    Returns the entry index or None.
    """
    classes = tuple(classes)
    for i, key in enumerate(keys):
        if key == classes or key == classes[::-1]:
            return i
    return None


def dict_match(keys, classes):
    """
    Last entry with exactly ``classes``, else last entry with the reverse.

    Rule of ``<Angle>`` and ``<StretchBend>`` (a dict keyed by the classes,
    so a later duplicate replaces an earlier one, and the forward order is
    looked up before the reversed one). Returns ``(index, reversed)`` or
    ``(None, False)``.
    """
    classes = tuple(classes)
    found = {key: i for i, key in enumerate(keys)}
    if classes in found:
        return found[classes], False
    if classes[::-1] in found:
        return found[classes[::-1]], True
    return None, False


def opbend_match(keys, classes):
    """
    First ``<AmoebaOutOfPlaneBendForce><Angle>`` entry matching a term.

    ``classes`` are the classes of the four particles of the OpenMM term:
    particle 2 is the central atom and particle 4 the atom of the bending
    bond. An entry is ``(bond atom, central atom, other, other)`` with ``""``
    as a wildcard for the two others.
    """
    at1, at2, at3, at4 = classes
    for i, (p1, p2, p3, p4) in enumerate(keys):
        others = {at1 if p3 == "" else p3, at3 if p4 == "" else p4}
        if at2 == p2 and at4 == p1 and {at1, at3} == others:
            return i
    return None


def class_match(keys, atom_class):
    """Last ``<Vdw>`` entry of a class (a dict keyed by the class), or None."""
    found = {key[0]: i for i, key in enumerate(keys)}
    return found.get(atom_class)


# ---------------------------------------------------------------------------
# Tables shared by several generators. Built from ffinfo alone, so that every
# generator numbers the entries in the same way.
# ---------------------------------------------------------------------------

def bond_table(ffinfo):
    return ParamTable(
        ffinfo, "AmoebaBondForce", "Bond", ("class1", "class2"), ("length", "k"),
        canonical=lambda key: tuple(sorted(key)),
    )


def angle_table(ffinfo):
    """
    ``<Angle>`` entries. ``values["angle"]`` has shape ``(n, 3)``: ``angle1``
    and, where present, ``angle2`` and ``angle3`` (the ideal angle when 1 or
    2 hydrogens are attached to the central atom besides the angle's own
    atoms). Missing ones repeat ``angle1`` and are flagged in ``has_angle``.
    """
    table = ParamTable(
        ffinfo, "AmoebaAngleForce", "Angle", ("class1", "class2", "class3"), ("k", "angle1"),
        canonical=lambda key: min(key, key[::-1]),
    )
    angles = np.repeat(table.values["angle1"][:, None], 3, axis=1)
    has = np.zeros((len(table), 3), dtype=bool)
    has[:, 0] = True
    for i, attrib in enumerate(table.attribs):
        for n in (1, 2):
            if f"angle{n + 1}" in attrib:
                angles[i, n] = float(attrib[f"angle{n + 1}"])
                has[i, n] = True
    table.values["angle"] = angles.reshape(len(table), 3)
    table.has_angle = has
    return table


def ideal_angle_index(table, node, n_hydrogen, theta0_deg, particles):
    """
    Which of ``angle1..3`` of an ``<Angle>`` entry OpenMM used for a term.

    OpenMM takes ``angle{n+1}`` for ``n`` hydrogens on the central atom
    outside the angle. That choice is tried first; the others are accepted
    only if their value is the one OpenMM assigned (OpenMM gives all in-plane
    angles of one class triple the ideal angle of the first of them).
    """
    order = [n_hydrogen] + [n for n in range(3) if n != n_hydrogen]
    for n in order:
        if n < 3 and table.has_angle[node, n] and close(table.values["angle"][node, n], theta0_deg):
            return n
    raise AmoebaTermError(
        f"Ideal angle of atoms {tuple(int(p) for p in particles)}: the OpenMM System "
        f"holds {theta0_deg!r} degrees, which is none of the angles "
        f"{[float(a) for a, h in zip(table.values['angle'][node], table.has_angle[node]) if h]} "
        f"of <Angle {dict(zip(table.key_attrs, table.keys[node]))}>."
    )
