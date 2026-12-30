"""
AMOEBA force fields from Poltype2 / Tinker parameter files.

Poltype2 writes the parameters of a molecule as a Tinker ``.key`` file whose
first line, ``parameters <file>``, points at a header ``.prm`` holding the
global settings of the force field (the anharmonic constants, the vdW
combining rules, the multipole scale factors, ...). Together with the Tinker
``.xyz`` file of the molecule that is everything OpenMM needs, and
:func:`tinker2xml` rewrites it as an OpenMM ForceField XML file, so an AMOEBA
molecule goes through ``app.ForceField(ffxml)`` exactly like a GAFF one.
The files of the molecules of a system are joined with
:func:`merge_amoeba_xml`, since OpenMM cannot load several of them at once,
and :func:`xml2tinker` writes a whole box back as Tinker files for
production runs with Tinker-HP / Tinker9.

The unit conversions are the ones ``openmm.app.TinkerFiles`` applies before
handing the values to the AMOEBA force builders, which the XML parsers of
``openmm.app.ForceField`` share, so a System built from the XML reproduces the
one ``TinkerFiles`` builds from the Tinker files themselves.

Only the terms Poltype2 produces for small molecules are translated. A
keyword for an energy term that is not handled here raises
``NotImplementedError`` rather than being dropped, while lines that carry no
parameters (the literature references Poltype2 writes into the key file, the
settings of the Tinker programs) are skipped the way Tinker itself skips them.
"""
import math
import os
import shlex
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence

from openmm import Vec3, unit
from openmm.app import ForceField, NoCutoff, PDBFile, Topology
from openmm.app.element import Element

__all__ = [
    "extract_tinker_ion",
    "merge_amoeba_xml",
    "read_tinker_parameters",
    "read_tinker_xyz",
    "tinker2pdb",
    "tinker2xml",
    "xml2tinker",
]

#: kcal/mol -> kJ/mol
KCAL2KJ = 4.184
#: Bohr radius in nanometre, for the dipoles and quadrupoles
BOHR_NM = 0.052917720859
DEG2RAD = math.pi / 180.0

#: Global settings of the force field and the value Tinker assumes when a
#: parameter file leaves one out. Later files override earlier ones, so a key
#: file can change a value of its header.
DEFAULT_SCALARS = {
    "bond-cubic": "0.0",
    "bond-quartic": "0.0",
    "angle-cubic": "0.0",
    "angle-quartic": "0.0",
    "angle-pentic": "0.0",
    "angle-sextic": "0.0",
    "opbendtype": "W-D-C",
    "opbend-cubic": "0.0",
    "opbend-quartic": "0.0",
    "opbend-pentic": "0.0",
    "opbend-sextic": "0.0",
    "torsionunit": "1.0",
    "pitorsunit": "1.0",
    # Tinker's default is 1/radian: the stretch-bend constants are per degree
    "strbndunit": "0.017453292519943295",
    "vdwtype": "BUFFERED-14-7",
    "radiusrule": "CUBIC-MEAN",
    "radiustype": "R-MIN",
    "radiussize": "DIAMETER",
    "epsilonrule": "HHG",
    "vdw-12-scale": "0.0",
    "vdw-13-scale": "0.0",
    "vdw-14-scale": "1.0",
    "vdw-15-scale": "1.0",
    "mpole-12-scale": "0.0",
    "mpole-13-scale": "0.0",
    "mpole-14-scale": "1.0",
    "mpole-15-scale": "1.0",
    "polar-12-scale": "0.0",
    "polar-13-scale": "0.0",
    "polar-14-scale": "1.0",
    "polar-15-scale": "1.0",
    "polar-12-intra": "0.0",
    "polar-13-intra": "0.0",
    "polar-14-intra": "0.5",
    "polar-15-intra": "1.0",
    "direct-11-scale": "0.0",
    "direct-12-scale": "1.0",
    "direct-13-scale": "1.0",
    "direct-14-scale": "1.0",
    "mutual-11-scale": "1.0",
    "mutual-12-scale": "1.0",
    "mutual-13-scale": "1.0",
    "mutual-14-scale": "1.0",
}

#: Scale factors OpenMM's AmoebaMultipoleForce hard-codes. The XML cannot
#: carry other values, so a parameter set that asks for them is refused.
OPENMM_MULTIPOLE_SCALES = {
    "mpole-12-scale": 0.0,
    "mpole-13-scale": 0.0,
    "mpole-14-scale": 0.4,
    "mpole-15-scale": 0.8,
    "polar-12-scale": 0.0,
    "polar-13-scale": 0.0,
    "polar-14-scale": 1.0,
    "polar-15-scale": 1.0,
    "polar-14-intra": 0.5,
    "direct-11-scale": 0.0,
    "direct-12-scale": 1.0,
    "direct-13-scale": 1.0,
    "direct-14-scale": 1.0,
    "mutual-11-scale": 1.0,
    "mutual-12-scale": 1.0,
    "mutual-13-scale": 1.0,
    "mutual-14-scale": 1.0,
}

#: Parameter keywords read into lists of fields, and the list each one goes
#: to. ``anglep`` joins ``angle`` because OpenMM tells in-plane angles apart
#: by the out-of-plane bend terms, not by the keyword.
_TERM_KEYWORDS = {
    "bond": "bond",
    "angle": "angle",
    "anglep": "angle",
    "strbnd": "strbnd",
    "opbend": "opbend",
    "torsion": "torsion",
    "pitors": "pitors",
    "vdw": "vdw",
    "vdwpr": "vdwpr",
    "vdwpair": "vdwpr",
    "polarize": "polarize",
    "chgpen": "chgpen",
}

#: Energy terms Tinker knows but this converter does not translate yet.
UNSUPPORTED_KEYWORDS = {
    "tortors", "strtors", "angtors", "ureybrad", "improper", "imptors",
    "charge", "dipole", "quadpole", "chgtrn", "chgflx", "exchpol",
    "repulsion", "dispersion", "bond3", "bond4", "bond5",
    "angle3", "angle4", "angle5",
}


def _tokenize(path: str) -> List[List[str]]:
    """Split a Tinker parameter file into the fields of its non-empty lines."""
    lines = []
    with open(path, "r") as f:
        for raw in f:
            text = raw.strip()
            # the description of an ``atom`` line is quoted and may hold a '#'
            if not text.lower().startswith("atom"):
                text = text.split("#", 1)[0].strip()
            if text:
                try:
                    lines.append(shlex.split(text))
                except ValueError:
                    # reference text whose quotation spans lines; Tinker
                    # skips it, and so do the readers here
                    lines.append(text.split())
    return lines


def _parameters_files(keyfile: str, header: Optional[str]) -> List[str]:
    """
    The header files a key file builds on, in the order Tinker reads them.

    ``header`` replaces whatever the key file names. Otherwise each
    ``parameters`` line is followed: the path as written, with ``.prm``
    appended if that is how the file exists, and failing both the file of the
    same name next to the key file, since Poltype2 writes the absolute path of
    the machine it ran on.
    """
    if header is not None:
        return [header]

    found = []
    keydir = os.path.dirname(os.path.abspath(keyfile))
    for fields in _tokenize(keyfile):
        if fields[0].lower() != "parameters" or len(fields) < 2:
            continue
        written = fields[1]
        candidates = [written, written + ".prm"]
        candidates += [os.path.join(keydir, os.path.basename(c)) for c in candidates]
        for candidate in candidates:
            if os.path.isfile(candidate):
                found.append(candidate)
                break
        else:
            raise FileNotFoundError(
                f"{keyfile} reads its header from {written}, which was not "
                f"found, nor {os.path.basename(written)} next to the key file. "
                "Copy the header from the Poltype2 installation (it lives in "
                "ParameterFiles/) or pass it as header=."
            )
    return found


def read_tinker_parameters(paths: Sequence[str]) -> Dict:
    """
    Read Tinker parameter files (``.prm`` / ``.key``) in order.

    Parameters
    ----------
    paths : sequence of str
        Files to read, the header first. Scalar settings of a later file
        override those of an earlier one; parameter lines accumulate.

    Returns
    -------
    dict
        ``scalars`` (setting -> value as written), ``atom`` (type ->
        ``{"class", "symbol", "atomic_number", "mass"}``), ``multipole`` (one
        ``[head, dipole, q11, q21 q22, q31 q32 q33]`` block per entry) and one
        list of field lists per keyword of ``_TERM_KEYWORDS``.

    Raises
    ------
    NotImplementedError
        For an energy term the converter does not translate, including
        charge penetration (AMOEBA+), which OpenMM does not implement.
    ValueError
        For multipole scale factors other than the ones OpenMM hard-codes.
    """
    params = {"scalars": dict(DEFAULT_SCALARS), "atom": {}, "multipole": []}
    for name in set(_TERM_KEYWORDS.values()):
        params[name] = []

    for path in paths:
        lines = _tokenize(path)
        i = 0
        while i < len(lines):
            fields = lines[i]
            keyword = fields[0].lower()
            if keyword in params["scalars"] and len(fields) > 1:
                params["scalars"][keyword] = fields[1]
            elif keyword == "atom":
                # atom <type> <class> <symbol> "<description>" <Z> <mass> <valence>
                # the symbol is a label ("Li+", "CT"); the element is the Z
                params["atom"][fields[1]] = {
                    "class": fields[2],
                    "symbol": fields[3],
                    "atomic_number": int(fields[5]),
                    "mass": fields[6],
                }
            elif keyword in _TERM_KEYWORDS:
                params[_TERM_KEYWORDS[keyword]].append(fields[1:])
            elif keyword == "multipole":
                # the charge line is followed by the dipole and three
                # lines of the lower triangle of the quadrupole
                params["multipole"].append([fields[1:]] + lines[i + 1:i + 5])
                i += 4
            elif keyword in UNSUPPORTED_KEYWORDS:
                raise NotImplementedError(
                    f"{path}: the Tinker keyword '{fields[0]}' is not "
                    "translated to OpenMM XML yet."
                )
            i += 1

    for fields in params["chgpen"]:
        if any(float(x) != 0.0 for x in fields[1:]):
            raise NotImplementedError(
                f"Charge penetration (chgpen {' '.join(fields)}) is an "
                "AMOEBA+ term that OpenMM does not implement."
            )
    for name, value in OPENMM_MULTIPOLE_SCALES.items():
        if abs(float(params["scalars"][name]) - value) > 1e-12:
            raise ValueError(
                f"{name} is {params['scalars'][name]}, but OpenMM fixes it "
                f"at {value} for AMOEBA."
            )
    return params


def read_tinker_xyz(path: str) -> List[Dict]:
    """
    Atoms of a Tinker ``.xyz`` file.

    Returns
    -------
    list of dict
        One entry per atom with its 1-based ``index``, ``symbol``, the
        ``position`` (x, y, z in Angstrom), atom ``type`` (a string) and the
        indices of the atoms it is ``bonded`` to.
    """
    with open(path, "r") as f:
        natoms = int(f.readline().split()[0])
        rows = [line.split() for line in f if line.strip()]
    # an optional second line holds the box: six numbers and nothing else,
    # where an atom line has its element symbol in the second field
    if rows and len(rows[0]) == 6 and _is_number(rows[0][1]):
        rows = rows[1:]
    return [
        {
            "index": int(row[0]),
            "symbol": row[1],
            "position": tuple(float(x) for x in row[2:5]),
            "type": row[5],
            "bonded": [int(b) for b in row[6:]],
        }
        for row in rows[:natoms]
    ]


def _element_symbol(atomic_number: int) -> str:
    return Element.getByAtomicNumber(atomic_number).symbol


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _fmt(value: float) -> str:
    return repr(float(value))


def _add_terms(root, params):
    """Write the bonded force elements."""
    s = params["scalars"]

    bonds = ET.SubElement(root, "AmoebaBondForce", {
        "bond-cubic": _fmt(float(s["bond-cubic"]) * 10),
        "bond-quartic": _fmt(float(s["bond-quartic"]) * 100),
    })
    for c1, c2, k, r0 in params["bond"]:
        ET.SubElement(bonds, "Bond", {
            "class1": c1, "class2": c2,
            "length": _fmt(float(r0) * 0.1),
            "k": _fmt(float(k) * KCAL2KJ * 100),
        })

    angles = ET.SubElement(root, "AmoebaAngleForce", {
        name: s[name]
        for name in ("angle-cubic", "angle-quartic", "angle-pentic", "angle-sextic")
    })
    for c1, c2, c3, k, *theta in params["angle"]:
        attrib = {
            "class1": c1, "class2": c2, "class3": c3,
            "k": _fmt(float(k) * KCAL2KJ * DEG2RAD**2),
        }
        # several ideal angles, chosen by the number of attached hydrogens
        for n, theta0 in enumerate(theta, 1):
            attrib[f"angle{n}"] = theta0
        ET.SubElement(angles, "Angle", attrib)

    # OpenMM refuses angle and stretch-bend terms without this element, even
    # when it holds no out-of-plane bend at all
    opbends = ET.SubElement(root, "AmoebaOutOfPlaneBendForce", {
        "type": s["opbendtype"],
        **{name: s[name] for name in
           ("opbend-cubic", "opbend-quartic", "opbend-pentic", "opbend-sextic")},
    })
    for c1, c2, c3, c4, k in params["opbend"]:
        ET.SubElement(opbends, "Angle", {
            "class1": c1, "class2": c2,
            "class3": "" if c3 == "0" else c3,
            "class4": "" if c4 == "0" else c4,
            "k": _fmt(float(k) * KCAL2KJ * DEG2RAD**2),
        })

    stretchbends = ET.SubElement(root, "AmoebaStretchBendForce", stretchBendUnit="1.0")
    strbnd_scale = 10 * KCAL2KJ * float(s["strbndunit"])
    for c1, c2, c3, k1, k2 in params["strbnd"]:
        ET.SubElement(stretchbends, "StretchBend", {
            "class1": c1, "class2": c2, "class3": c3,
            "k1": _fmt(float(k1) * strbnd_scale),
            "k2": _fmt(float(k2) * strbnd_scale),
        })

    # Poltype2 lists every torsion in both directions; one is enough, since
    # OpenMM matches a proper torsion either way round
    torsions = ET.SubElement(root, "PeriodicTorsionForce")
    torsion_scale = float(s["torsionunit"]) * KCAL2KJ
    seen = set()
    for fields in params["torsion"]:
        classes = tuple(fields[:4])
        if classes in seen or classes[::-1] in seen:
            continue
        seen.add(classes)
        attrib = {f"class{n}": c for n, c in enumerate(classes, 1)}
        terms = fields[4:]
        for n in range(len(terms) // 3):
            amplitude, phase, periodicity = terms[3 * n:3 * n + 3]
            attrib[f"k{n + 1}"] = _fmt(float(amplitude) * torsion_scale)
            attrib[f"phase{n + 1}"] = _fmt(float(phase) * DEG2RAD)
            attrib[f"periodicity{n + 1}"] = periodicity
        ET.SubElement(torsions, "Proper", attrib)

    if params["pitors"]:
        pitorsions = ET.SubElement(root, "AmoebaPiTorsionForce", piTorsionUnit="1.0")
        for c1, c2, k in params["pitors"]:
            ET.SubElement(pitorsions, "PiTorsion", {
                "class1": c1, "class2": c2,
                "k": _fmt(float(k) * float(s["pitorsunit"]) * KCAL2KJ),
            })


def _add_nonbonded(root, params):
    """Write the vdW and the multipole / polarization elements."""
    s = params["scalars"]

    vdw = ET.SubElement(root, "AmoebaVdwForce", {
        name: s[name]
        for name in ("radiusrule", "radiustype", "radiussize", "epsilonrule",
                     "vdw-13-scale", "vdw-14-scale", "vdw-15-scale")
    })
    vdw.set("type", s["vdwtype"])
    for fields in params["vdw"]:
        cls, radius, epsilon = fields[:3]
        ET.SubElement(vdw, "Vdw", {
            "class": cls,
            "sigma": _fmt(float(radius) * 0.1),
            "epsilon": _fmt(float(epsilon) * KCAL2KJ),
            "reduction": fields[3] if len(fields) > 3 else "0.0",
        })
    for c1, c2, radius, epsilon in params["vdwpr"]:
        ET.SubElement(vdw, "Pair", {
            "class1": c1, "class2": c2,
            "sigma": _fmt(float(radius) * 0.1),
            "epsilon": _fmt(float(epsilon) * KCAL2KJ),
        })

    multipoles = ET.SubElement(root, "AmoebaMultipoleForce")
    quadrupole_scale = BOHR_NM**2 / 3.0
    for head, dipole, q1, q2, q3 in params["multipole"]:
        atom_type, axes, charge = head[0], head[1:-1], head[-1]
        attrib = {"type": atom_type}
        # a negative axis type marks a bisector frame
        for name, axis in zip(("kz", "kx", "ky"), axes):
            attrib[name] = axis
        attrib["c0"] = charge
        for n, d in enumerate(dipole[:3], 1):
            attrib[f"d{n}"] = _fmt(float(d) * BOHR_NM)
        lower = (q1[0], q2[0], q2[1], q3[0], q3[1], q3[2])
        for name, q in zip(("q11", "q21", "q22", "q31", "q32", "q33"), lower):
            attrib[name] = _fmt(float(q) * quadrupole_scale)
        ET.SubElement(multipoles, "Multipole", attrib)

    for atom_type, alpha, thole, *group in params["polarize"]:
        if len(group) > 6:
            raise ValueError(
                f"Atom type {atom_type} has {len(group)} polarization-group "
                "partners, but the OpenMM XML holds at most 6."
            )
        attrib = {
            "type": atom_type,
            "polarizability": _fmt(float(alpha) * 1e-3),
            "thole": thole,
        }
        for n, partner in enumerate(group, 1):
            attrib[f"pgrp{n}"] = partner
        ET.SubElement(multipoles, "Polarize", attrib)


def tinker2xml(
        keyfile: str,
        xyzfile: str,
        outxml: str,
        resname: str = "MOL",
        header: Optional[str] = None,
        ) -> str:
    """
    Write an OpenMM ForceField XML file from a Poltype2 result.

    Parameters
    ----------
    keyfile : str
        Tinker key file written by Poltype2 (``final.key``).
    xyzfile : str
        Tinker xyz file of the same molecule (``final.xyz``). It supplies the
        residue template: the atoms, their types and the bonds.
    outxml : str
        Name of the XML file to write.
    resname : str, optional
        Name of the residue template. Default ``"MOL"``. OpenMM matches
        templates by elements and bonds, so the name is only a label, but
        the XML files loaded into one force field must not share it.
    header : str, optional
        Header parameter file to use instead of the one named on the
        ``parameters`` line of ``keyfile``.

    Returns
    -------
    str
        ``outxml``.
    """
    params = read_tinker_parameters(_parameters_files(keyfile, header) + [keyfile])
    atoms = read_tinker_xyz(xyzfile)

    root = ET.Element("ForceField")

    atom_types = ET.SubElement(root, "AtomTypes")
    for atom_type in sorted({atom["type"] for atom in atoms}, key=int):
        if atom_type not in params["atom"]:
            raise ValueError(f"Atom type {atom_type} of {xyzfile} is not defined in {keyfile}.")
        info = params["atom"][atom_type]
        ET.SubElement(atom_types, "Type", {
            "name": atom_type,
            "class": info["class"],
            "element": _element_symbol(info["atomic_number"]),
            "mass": info["mass"],
        })

    residue = ET.SubElement(ET.SubElement(root, "Residues"), "Residue", name=resname)
    names = _atom_names(atoms, params)
    for atom in atoms:
        ET.SubElement(residue, "Atom", name=names[atom["index"]], type=atom["type"])
    for atom in atoms:
        for other in atom["bonded"]:
            if other > atom["index"]:
                ET.SubElement(residue, "Bond", atomName1=names[atom["index"]],
                              atomName2=names[other])

    _add_terms(root, params)
    _add_nonbonded(root, params)

    ET.indent(root)
    ET.ElementTree(root).write(outxml)
    return outxml


def _atom_names(atoms: List[Dict], params: Dict) -> Dict[int, str]:
    """Unique atom names (element + index), shared by the XML and the PDB."""
    return {
        atom["index"]:
            _element_symbol(params["atom"][atom["type"]]["atomic_number"]) + str(atom["index"])
        for atom in atoms
    }


def tinker2pdb(
        keyfile: str,
        xyzfile: str,
        outpdb: str,
        resname: str = "MOL",
        header: Optional[str] = None,
        ) -> str:
    """
    Write a Tinker ``.xyz`` molecule as a PDB file with CONECT records.

    The atoms carry the names :func:`tinker2xml` gives them (element and
    index, unique within the molecule, which OpenMM's PDB reader needs) and
    the element of their atom type, and the bonds are the ones of the xyz
    file, so the PDB matches the residue template of the XML written from
    the same files.

    Parameters
    ----------
    keyfile, xyzfile, resname, header
        As for :func:`tinker2xml`; the key file supplies the elements.
    outpdb : str
        Name of the PDB file to write.

    Returns
    -------
    str
        ``outpdb``.
    """
    params = read_tinker_parameters(_parameters_files(keyfile, header) + [keyfile])
    atoms = read_tinker_xyz(xyzfile)
    names = _atom_names(atoms, params)

    topology = Topology()
    residue = topology.addResidue(resname, topology.addChain())
    added = {}
    for atom in atoms:
        if atom["type"] not in params["atom"]:
            raise ValueError(f"Atom type {atom['type']} of {xyzfile} is not defined in {keyfile}.")
        element = Element.getByAtomicNumber(params["atom"][atom["type"]]["atomic_number"])
        added[atom["index"]] = topology.addAtom(names[atom["index"]], element, residue)
    for atom in atoms:
        for other in atom["bonded"]:
            if other > atom["index"]:
                topology.addBond(added[atom["index"]], added[other])

    positions = [Vec3(*atom["position"]) for atom in atoms] * unit.angstrom
    with open(outpdb, "w") as f:
        PDBFile.writeFile(topology, positions, f)
    return outpdb


#: Attributes of a :func:`tinker2xml` file that hold an atom type number,
#: per element. Class numbers are held by the ``class*`` attributes of any
#: element (``_CLASS_ATTRIBUTES``).
_TYPE_ATTRIBUTES = {
    "Type": ("name",),
    "Atom": ("type",),
    "Multipole": ("type", "kz", "kx", "ky"),
    "Polarize": ("type",) + tuple(f"pgrp{n}" for n in range(1, 7)),
}
_CLASS_ATTRIBUTES = ("class", "class1", "class2", "class3", "class4")


def _shift(number: str, offset: int) -> str:
    """Shift a type/class number away from zero, keeping 0, "" and the sign."""
    if number in ("", "0"):
        return number
    value = int(number)
    return str(value + offset if value > 0 else value - offset)


def _renumber(root, offset: int) -> None:
    """Shift every atom type and class number of a tinker2xml file."""
    for element in root.iter():
        for name in _TYPE_ATTRIBUTES.get(element.tag, ()) + _CLASS_ATTRIBUTES:
            if name in element.attrib:
                element.set(name, _shift(element.get(name), offset))


def merge_amoeba_xml(ffxml_list: Sequence[str], outxml: str) -> str:
    """
    Merge AMOEBA force field XML files into one.

    OpenMM 8.5 cannot load several AMOEBA XML files into one ``ForceField``:
    the second ``<AmoebaAngleForce>`` (or ``<AmoebaOutOfPlaneBendForce>``)
    makes it compare scale factors it never stored and raise an
    ``AttributeError``. The molecules of a system are therefore gathered into
    a single file, one element per force.

    Poltype2 numbers the atom types of every molecule from 401 (unless told
    otherwise by ``atmidx``), and OpenMM requires AMOEBA types to be
    integers, so no prefix can tell the molecules apart. A file whose type
    or class numbers clash with those of the files before it is therefore
    renumbered: all its numbers move up by the same multiple of 100, past
    the largest number taken so far, so 401 becomes 501, 601, ... The first
    file and the files that do not clash keep their numbers, and every shift
    is printed.

    Parameters
    ----------
    ffxml_list : sequence of str
        XML files written by :func:`tinker2xml`, each with its own residue
        name.
    outxml : str
        Name of the merged XML file.

    Returns
    -------
    str
        ``outxml``.

    Raises
    ------
    ValueError
        If two files share a residue name or give the same force different
        global settings.
    """
    merged = ET.Element("ForceField")
    sections = {}
    used_types, used_classes, residues = set(), set(), set()

    for ffxml in ffxml_list:
        root = ET.parse(ffxml).getroot()
        types = {int(t.get("name")) for t in root.iter("Type")}
        classes = {int(t.get("class")) for t in root.iter("Type")}
        if types & used_types or classes & used_classes:
            top = max(used_types | used_classes)
            offset = (top // 100 + 1) * 100 - min(types | classes) // 100 * 100
            _renumber(root, offset)
            print(
                f"merge_amoeba_xml: the atom types of {ffxml} clash with "
                f"earlier files and move up by {offset} "
                f"({min(types)} -> {min(types) + offset})"
            )
            types = {t + offset for t in types}
            classes = {c + offset for c in classes}
        used_types |= types
        used_classes |= classes

        for section in root:
            target = sections.get(section.tag)
            if target is None:
                target = ET.SubElement(merged, section.tag, dict(section.attrib))
                sections[section.tag] = target
            elif target.attrib != section.attrib:
                raise ValueError(
                    f"<{section.tag}> of {ffxml} has the settings "
                    f"{dict(section.attrib)}, the one merged so far "
                    f"{dict(target.attrib)}."
                )
            for child in section:
                if section.tag == "Residues":
                    if child.get("name") in residues:
                        raise ValueError(
                            f"The residue {child.get('name')} of {ffxml} is "
                            "already defined. Give each molecule its own resname."
                        )
                    residues.add(child.get("name"))
                target.append(child)

    ET.indent(merged)
    ET.ElementTree(merged).write(outxml)
    return outxml


def _ion_lines(prmfile: str, atom: str) -> List[str]:
    """
    The setting lines of ``prmfile`` and the parameter lines of one atom type.

    The atom is named by its type number or by the symbol of its ``atom``
    line. Only the terms a lone atom needs are taken: ``atom``, ``vdw`` (by
    class), ``multipole`` and ``polarize`` (by type) and the ``vdwpr`` lines
    of the class with itself. Pair terms with other classes of ``prmfile``
    are dropped, since those classes are not in the system.
    """
    lines = _tokenize(prmfile)
    atoms = {fields[1]: fields for fields in lines
             if fields[0].lower() == "atom" and len(fields) >= 8}
    if atom.isdigit():
        if atom not in atoms:
            raise ValueError(f"{prmfile} has no atom type {atom}.")
        atom_type = atom
    else:
        matches = [t for t, fields in atoms.items() if fields[3] == atom]
        if len(matches) != 1:
            raise ValueError(
                f"{prmfile} has {len(matches)} atom types with the symbol {atom!r}"
                f"{' (' + ', '.join(matches) + ')' if matches else ''}; "
                "name the atom by its type number instead."
            )
        atom_type = matches[0]
    fields = atoms[atom_type]
    atom_class = fields[2]

    out = [f"# {fields[3]} (atom type {atom_type}) taken from {os.path.abspath(prmfile)}"]
    out += [" ".join(f) for f in lines
            if f[0].lower() in DEFAULT_SCALARS and len(f) > 1]
    out.append(f'atom {atom_type} {atom_class} {fields[3]} "{fields[4]}" '
               f"{' '.join(fields[5:8])}")
    found = set()
    dropped = []
    i = 0
    while i < len(lines):
        f = lines[i]
        keyword = f[0].lower()
        if keyword == "vdw" and f[1] == atom_class:
            out.append(" ".join(f))
            found.add("vdw")
        elif keyword in ("vdwpr", "vdwpair") and atom_class in f[1:3]:
            if f[1] == f[2]:
                out.append(" ".join(f))
            else:
                dropped.append(" ".join(f))
        elif keyword == "polarize" and f[1] == atom_type:
            out.append(" ".join(f))
            found.add("polarize")
        elif keyword == "multipole":
            if f[1] == atom_type:
                out += [" ".join(f)] + [" ".join(m) for m in lines[i + 1:i + 5]]
                found.add("multipole")
            i += 4
        i += 1
    missing = sorted({"vdw", "multipole", "polarize"} - found)
    if missing:
        raise ValueError(
            f"{prmfile} has no {', '.join(missing)} parameters for atom type "
            f"{atom_type} ({fields[3]})."
        )
    if dropped:
        print(f"extract_tinker_ion: dropped the pair terms of class {atom_class} "
              f"with other classes of {prmfile}: {'; '.join(dropped)}")
    return out


def extract_tinker_ion(prmfile: str, atom: str, outkey: str, outxyz: str):
    """
    Take a monatomic ion out of a Tinker parameter file such as amoebabio18.

    Writes a key file that holds the settings of ``prmfile`` and the
    parameters of the ion, so it needs no header, and a one-atom xyz file.
    Both go to :func:`tinker2xml` / :func:`tinker2pdb` like a Poltype2
    result.

    Parameters
    ----------
    prmfile : str
        Complete Tinker parameter file (``amoebabio18.prm``), not a header.
    atom : str or int
        Atom type number (``351``) or the symbol of its ``atom`` line
        (``"Li+"``). A symbol shared by several types is refused.
    outkey, outxyz : str
        Files to write.

    Returns
    -------
    tuple of str
        ``(outkey, outxyz)``.
    """
    lines = _ion_lines(prmfile, str(atom))
    atom_line = next(line for line in lines if line.startswith("atom "))
    atom_type, symbol = atom_line.split()[1], atom_line.split()[3]
    with open(outkey, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(outxyz, "w") as f:
        f.write(f"     1  {symbol}\n     1  {symbol}  0.000000  0.000000  0.000000  {atom_type}\n")
    return outkey, outxyz


# -- OpenMM XML -> Tinker ---------------------------------------------------------

#: Grid points of the PME mesh per Angstrom of box edge, Tinker's own choice
#: when a key file sets no ``pme-grid``.
PME_GRID_DENSITY = 1.2

#: Run settings of the key file written by :func:`xml2tinker`, after the NPT
#: key of the group's Tinker-HP / Tinker9 (GPU) course. The number of steps,
#: the time step, the ensemble, the temperature and the pressure are given to
#: ``dynamic9`` on the command line, not here.
TINKER_RUN_SETTINGS = {
    "integrator": "respa",
    "thermostat": "bussi",
    "barostat": "montecarlo",
    "tau-temperature": 0.1,
    "tau-pressure": 1.0,
    "polar-alg": 1,
    "polar-eps": 1.0e-5,
    "polar-iter": 100000,
    "polar-predict": "aspc",
    "cutoff": 9.0,
    "pme-order": 5,
    "cuda-device": 0,
}

#: Force elements of a tinker2xml file that xml2tinker writes back.
_XML_SECTIONS = {
    "AtomTypes", "Residues", "AmoebaBondForce", "AmoebaAngleForce",
    "AmoebaOutOfPlaneBendForce", "AmoebaStretchBendForce",
    "PeriodicTorsionForce", "AmoebaPiTorsionForce", "AmoebaVdwForce",
    "AmoebaMultipoleForce",
}


def _num(value: float) -> str:
    """A number for a Tinker file: 12 significant digits, so 1.4421 stays 1.4421."""
    return f"{float(value):.12g}"


def _blank0(value: Optional[str]) -> str:
    """Class 0 is Tinker's wildcard, written as an empty attribute in the XML."""
    return value if value else "0"


def _smooth_grid(n: int) -> int:
    """The smallest number >= n whose only prime factors are 2, 3 and 5 (FFT friendly)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _tinker_parameters(root, angle_kinds: Optional[Dict] = None) -> List[str]:
    """
    The lines of a self-contained Tinker parameter file from a tinker2xml XML.

    ``angle_kinds`` maps the class triple of an angle (centre in the middle)
    to the kinds OpenMM gave it in the system, ``"angle"`` and / or
    ``"anglep"`` (in-plane). tinker2xml reads ``anglep`` into the angles of
    the XML, since OpenMM finds the in-plane angles itself, but Tinker9 takes
    an ``angle`` line as a plain angle, so the in-plane ones are written as
    ``anglep`` again. Angles not in the system are written as ``angle``.

    Every conversion of :func:`tinker2xml` is undone. The torsion, pi-torsion
    and stretch-bend units of the original files are already folded into the
    XML constants, so the torsion and pi-torsion units are written as 1.0.
    The stretch-bend unit is left out: Tinker's default, 1/radian, is the
    one the constants are written for.
    """
    unknown = sorted({child.tag for child in root} - _XML_SECTIONS)
    if unknown:
        raise NotImplementedError(
            f"The force field holds {', '.join(unknown)}, which xml2tinker "
            "does not write to Tinker files yet."
        )

    def section(tag):
        found = root.find(tag)
        return found if found is not None else ET.Element(tag)

    bonds = section("AmoebaBondForce")
    angles = section("AmoebaAngleForce")
    opbends = section("AmoebaOutOfPlaneBendForce")
    vdw = section("AmoebaVdwForce")

    out = [
        "# Tinker parameters written by imolcraft (xml2tinker) from an OpenMM",
        "# AMOEBA force field. Self-contained: no header file is needed.",
        "",
        "forcefield              AMOEBA",
        f"bond-cubic              {_num(float(bonds.get('bond-cubic', 0)) / 10)}",
        f"bond-quartic            {_num(float(bonds.get('bond-quartic', 0)) / 100)}",
    ]
    for name in ("angle-cubic", "angle-quartic", "angle-pentic", "angle-sextic"):
        out.append(f"{name:<24}{angles.get(name, '0.0')}")
    out.append(f"{'opbendtype':<24}{opbends.get('type', 'W-D-C')}")
    for name in ("opbend-cubic", "opbend-quartic", "opbend-pentic", "opbend-sextic"):
        out.append(f"{name:<24}{opbends.get(name, '0.0')}")
    out += [
        f"{'torsionunit':<24}1.0",
        f"{'pitorsunit':<24}1.0",
        f"{'vdwtype':<24}{vdw.get('type', 'BUFFERED-14-7')}",
    ]
    for name in ("radiusrule", "radiustype", "radiussize", "epsilonrule"):
        out.append(f"{name:<24}{vdw.get(name, DEFAULT_SCALARS[name])}")
    out += [f"{'dielectric':<24}1.0", f"{'polarization':<24}MUTUAL",
            f"{'vdw-12-scale':<24}0.0"]
    for name in ("vdw-13-scale", "vdw-14-scale", "vdw-15-scale"):
        out.append(f"{name:<24}{vdw.get(name, DEFAULT_SCALARS[name])}")
    # the multipole scale factors OpenMM hard-codes, so the XML has none
    out += [f"{name:<24}{value}" for name, value in OPENMM_MULTIPOLE_SCALES.items()]

    # atom lines: the valence is the number of bonds of the type in its template
    valence, owner = {}, {}
    for residue in section("Residues"):
        names = {a.get("name"): a.get("type") for a in residue.iter("Atom")}
        counts = dict.fromkeys(names, 0)
        for bond in residue.iter("Bond"):
            counts[bond.get("atomName1")] += 1
            counts[bond.get("atomName2")] += 1
        for name, atom_type in names.items():
            valence.setdefault(atom_type, counts[name])
            owner.setdefault(atom_type, residue.get("name"))
    out += ["", "# atom types"]
    for t in section("AtomTypes"):
        name, element = t.get("name"), t.get("element")
        atomic_number = Element.getBySymbol(element).atomic_number
        out.append(
            f'atom {name:>7} {t.get("class"):>6}    {element:<3} "{owner.get(name, "")} {element}"'
            f"  {atomic_number:>3} {t.get('mass'):>10} {valence.get(name, 0):>3}"
        )

    out += ["", "# van der Waals"]
    for v in vdw.iter("Vdw"):
        line = (f"vdw {v.get('class'):>9}   {_num(float(v.get('sigma')) * 10):>12}"
                f" {_num(float(v.get('epsilon')) / KCAL2KJ):>14}")
        if float(v.get("reduction", 0)) != 0.0:
            line += f" {_num(v.get('reduction')):>8}"
        out.append(line)
    for p in vdw.iter("Pair"):
        out.append(f"vdwpr {p.get('class1'):>7} {p.get('class2'):>6}"
                   f"   {_num(float(p.get('sigma')) * 10):>12}"
                   f" {_num(float(p.get('epsilon')) / KCAL2KJ):>14}")

    out += ["", "# bond stretching"]
    for b in bonds.iter("Bond"):
        out.append(f"bond {b.get('class1'):>8} {b.get('class2'):>6}"
                   f"   {_num(float(b.get('k')) / (KCAL2KJ * 100)):>12}"
                   f" {_num(float(b.get('length')) * 10):>12}")

    out += ["", "# angle bending (anglep: in-plane angles at trigonal centres)"]
    angle_scale = KCAL2KJ * DEG2RAD**2
    kinds = angle_kinds or {}
    for a in angles.iter("Angle"):
        classes = (a.get("class1"), a.get("class2"), a.get("class3"))
        found = kinds.get(classes, set()) | kinds.get(classes[::-1], set())
        ideal = [a.get(f"angle{n}") for n in range(1, 4) if a.get(f"angle{n}") is not None]
        values = (f"   {_num(float(a.get('k')) / angle_scale):>12}   "
                  + "  ".join(_num(theta) for theta in ideal))
        for keyword in sorted(found or {"angle"}):
            out.append(f"{keyword:<6} {classes[0]:>6} {classes[1]:>6} {classes[2]:>6}" + values)

    out += ["", "# stretch-bend"]
    strbnd_scale = 10 * KCAL2KJ * DEG2RAD
    for s in section("AmoebaStretchBendForce").iter("StretchBend"):
        out.append(f"strbnd {s.get('class1'):>6} {s.get('class2'):>6} {s.get('class3'):>6}"
                   f"   {_num(float(s.get('k1')) / strbnd_scale):>12}"
                   f" {_num(float(s.get('k2')) / strbnd_scale):>12}")

    out += ["", "# out-of-plane bending"]
    for o in opbends.iter("Angle"):
        out.append(f"opbend {o.get('class1'):>6} {o.get('class2'):>6}"
                   f" {_blank0(o.get('class3')):>6} {_blank0(o.get('class4')):>6}"
                   f"   {_num(float(o.get('k')) / angle_scale):>12}")

    out += ["", "# torsions"]
    for p in section("PeriodicTorsionForce").iter("Proper"):
        terms = []
        n = 1
        while p.get(f"k{n}") is not None:
            terms.append(f"{_num(float(p.get(f'k{n}')) / KCAL2KJ)} "
                         f"{_num(float(p.get(f'phase{n}')) / DEG2RAD)} {p.get(f'periodicity{n}')}")
            n += 1
        out.append(f"torsion {p.get('class1'):>5} {p.get('class2'):>6} {p.get('class3'):>6}"
                   f" {p.get('class4'):>6}   " + "   ".join(terms))

    pitors = list(section("AmoebaPiTorsionForce").iter("PiTorsion"))
    if pitors:
        out += ["", "# pi-orbital torsions"]
        for p in pitors:
            out.append(f"pitors {p.get('class1'):>6} {p.get('class2'):>6}"
                       f"   {_num(float(p.get('k')) / KCAL2KJ):>12}")

    multipoles = section("AmoebaMultipoleForce")
    out += ["", "# atomic multipoles"]
    quadrupole_scale = BOHR_NM**2 / 3.0
    for m in multipoles.iter("Multipole"):
        axes = [m.get(name) for name in ("kz", "kx", "ky") if m.get(name) is not None]
        dipole = [_num(float(m.get(f"d{n}")) / BOHR_NM) for n in (1, 2, 3)]
        q = {name: _num(float(m.get(name)) / quadrupole_scale)
             for name in ("q11", "q21", "q22", "q31", "q32", "q33")}
        pad = " " * 40
        out += [
            f"multipole {m.get('type'):>5} " + " ".join(f"{a:>5}" for a in axes)
            + f"   {_num(m.get('c0')):>12}",
            pad + " ".join(f"{d:>12}" for d in dipole),
            pad + f"{q['q11']:>12}",
            pad + f"{q['q21']:>12} {q['q22']:>12}",
            pad + f"{q['q31']:>12} {q['q32']:>12} {q['q33']:>12}",
        ]

    out += ["", "# dipole polarizability"]
    for p in multipoles.iter("Polarize"):
        group = [p.get(f"pgrp{n}") for n in range(1, 7) if p.get(f"pgrp{n}")]
        out.append(f"polarize {p.get('type'):>5}   {_num(float(p.get('polarizability')) * 1e3):>10}"
                   f" {_num(p.get('thole')):>8}   " + " ".join(f"{g:>5}" for g in group))
    return out


def _atom_types(forcefield, topology) -> List[str]:
    """The atom type of every atom of ``topology``, from the residue templates."""
    # the matching of ForceField.createSystem; OpenMM has no public call
    # that also returns which template atom each atom is
    bonded = forcefield._buildBondedToAtomList(topology)
    types = []
    for residue in topology.residues():
        template, matches = forcefield._getResidueTemplateMatches(residue, bonded)
        if matches is None:
            raise ValueError(
                f"No residue template of the force field matches residue "
                f"{residue.index + 1} ({residue.name}); check the bonds (CONECT) of the PDB."
            )
        types += [template.atoms[m].type for m in matches]
    return types


def _angle_kinds(forcefield, topology, types, ffxml) -> Dict:
    """
    Class triples of the angles of the system and whether OpenMM made each a
    plain (``"angle"``) or an in-plane (``"anglep"``) angle.
    """
    classes = {t.get("name"): t.get("class") for t in ET.parse(ffxml).getroot().iter("Type")}
    atom_class = [classes[t] for t in types]
    # NoCutoff and direct: only the bonded terms are needed, and no box check
    system = forcefield.createSystem(topology, nonbondedMethod=NoCutoff,
                                     polarization="direct")
    kinds = {}
    for force in system.getForces():
        if force.getName() == "AmoebaAngleForce":
            triples = [force.getAngleParameters(i)[:3] for i in range(force.getNumAngles())]
            keyword = "angle"
        elif force.getName() == "AmoebaInPlaneAngleForce":
            triples = [force.getBondParameters(i)[0][:3] for i in range(force.getNumBonds())]
            keyword = "anglep"
        else:
            continue
        for i, j, k in triples:
            kinds.setdefault((atom_class[i], atom_class[j], atom_class[k]), set()).add(keyword)
    return kinds


def xml2tinker(
        pdb: str,
        ffxml: str,
        filename: str,
        settings: Optional[Dict] = None,
        ) -> List[str]:
    """
    Write a box with an AMOEBA force field as Tinker files for Tinker-HP / Tinker9.

    The inverse of :func:`tinker2xml` for a whole system, in the layout of a
    hand-made Tinker run:

    * ``<filename>.prm`` -- the force field: the global settings and the
      parameters of every molecule, self-contained (no header file).
    * ``<filename>.xyz`` -- the atoms with their Tinker atom types and bonds.
      It has no box line; the box is in the key file.
    * ``<filename>.key`` -- ``parameters <filename>.prm``, the box and the
      run settings (:data:`TINKER_RUN_SETTINGS`, changed by ``settings``).
      The PME grid follows the box (1.2 points per Angstrom, rounded up to a
      number with prime factors 2, 3 and 5).

    The number of steps, the time step, the ensemble, the temperature and
    the pressure are arguments of ``dynamic9``, e.g.
    ``dynamic9 box.xyz -k box.key 1000000 1.0 1.0 4 298.15 1.0``.

    Parameters
    ----------
    pdb : str
        PDB file of the box with CONECT records and a CRYST1 box, such as
        the ``supercell_bonds.pdb`` of the Crafter.
    ffxml : str
        AMOEBA ForceField XML of the box, written by :func:`tinker2xml` /
        :func:`merge_amoeba_xml` (the ``amoeba.xml`` of the Crafter).
    filename : str
        Path of the output files without the extension.
    settings : dict, optional
        Replacements for :data:`TINKER_RUN_SETTINGS`, e.g.
        ``{"cutoff": 10.0, "tau-temperature": 0.5}``.

    Returns
    -------
    list of str
        The ``.prm``, ``.xyz`` and ``.key`` files.

    Raises
    ------
    ValueError
        If the PDB has no box, a residue matches no template, or the cutoff
        is not shorter than half the box.
    """
    run = dict(TINKER_RUN_SETTINGS)
    run.update(settings or {})
    unknown = sorted(set(run) - set(TINKER_RUN_SETTINGS))
    if unknown:
        raise ValueError(f"Unknown run settings {unknown}; known are {sorted(TINKER_RUN_SETTINGS)}.")

    structure = PDBFile(pdb)
    topology = structure.topology
    vectors = topology.getPeriodicBoxVectors()
    if vectors is None:
        raise ValueError(f"{pdb} has no box (CRYST1 record); Tinker's PME needs one.")
    a, b, c = (v.value_in_unit(unit.angstrom) for v in vectors)
    lengths = [math.sqrt(sum(x * x for x in v)) for v in (a, b, c)]

    def angle(u, v):
        return math.degrees(math.acos(sum(x * y for x, y in zip(u, v))
                                      / math.sqrt(sum(x * x for x in u) * sum(y * y for y in v))))

    alpha, beta, gamma = angle(b, c), angle(a, c), angle(a, b)
    # the shortest distance between opposite faces of the cell
    volume = abs(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                 + a[2] * (b[0] * c[1] - b[1] * c[0]))
    widths = [volume / math.sqrt(sum(x * x for x in _cross(u, v))) for u, v in ((b, c), (a, c), (a, b))]
    cutoff = float(run["cutoff"])
    if cutoff >= min(widths) / 2:
        raise ValueError(
            f"The cutoff {cutoff} A is not shorter than half the box "
            f"({min(widths) / 2:.3f} A); make the box larger or the cutoff shorter."
        )

    forcefield = ForceField(ffxml)
    types = _atom_types(forcefield, topology)
    angle_kinds = _angle_kinds(forcefield, topology, types, ffxml)

    root = ET.parse(ffxml).getroot()
    prm, xyz, key = f"{filename}.prm", f"{filename}.xyz", f"{filename}.key"
    with open(prm, "w") as f:
        f.write("\n".join(_tinker_parameters(root, angle_kinds)) + "\n")

    atoms = list(topology.atoms())
    bonded = [[] for _ in atoms]
    for bond in topology.bonds():
        i, j = bond[0].index, bond[1].index
        bonded[i].append(j + 1)
        bonded[j].append(i + 1)
    positions = structure.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    title = os.path.basename(filename)
    with open(xyz, "w") as f:
        f.write(f"{len(atoms):>7}  {title} (written by imolcraft from {os.path.basename(pdb)})\n")
        for atom, position, partners in zip(atoms, positions, bonded):
            symbol = atom.element.symbol if atom.element is not None else atom.name[:3]
            f.write(f"{atom.index + 1:>7}  {symbol:<3}"
                    + "".join(f"{x:>13.6f}" for x in position)
                    + f"{types[atom.index]:>7}"
                    + "".join(f"{p:>7}" for p in sorted(partners)) + "\n")

    grid = [_smooth_grid(math.ceil(PME_GRID_DENSITY * length)) for length in lengths]
    lines = [
        f"parameters  {os.path.basename(prm)}",
        "",
        f"# periodic box from {os.path.basename(pdb)} (Angstrom, degrees)",
        f"x-axis  {lengths[0]:.4f}",
        f"y-axis  {lengths[1]:.4f}",
        f"z-axis  {lengths[2]:.4f}",
        f"alpha   {alpha:.4f}",
        f"beta    {beta:.4f}",
        f"gamma   {gamma:.4f}",
        "",
        "#-------------",
        "# MD setup: the number of steps, the time step, the ensemble, the",
        "# temperature and the pressure are dynamic9 arguments",
        "#-------------",
        f"integrator       {run['integrator']}",
        f"thermostat       {run['thermostat']}",
        f"barostat         {run['barostat']}",
        f"tau-temperature  {run['tau-temperature']}",
        f"tau-pressure     {run['tau-pressure']}",
        "",
        "#-------------",
        "# induced dipoles (SCF)",
        "#-------------",
        f"polar-alg        {run['polar-alg']}",
        f"polar-eps        {run['polar-eps']}",
        f"polar-iter       {run['polar-iter']}",
        f"polar-predict    {run['polar-predict']}",
        "",
        "#-------------",
        "# cutoffs and PME",
        "#-------------",
        f"vdw-cutoff       {cutoff}",
        "vdw-correction",
        "ewald",
        f"ewald-cutoff     {cutoff}",
        f"pme-grid         {grid[0]} {grid[1]} {grid[2]}",
        f"pme-order        {run['pme-order']}",
        "",
        "#-------------",
        "# GPU and output",
        "#-------------",
        f"cuda-device      {run['cuda-device']}",
        "archive",
        "verbose",
    ]
    with open(key, "w") as f:
        f.write("\n".join(lines) + "\n")
    return [prm, xyz, key]


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
