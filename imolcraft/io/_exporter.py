from .exporter_gmx import exporter_gmx
from .exporter_lmp import exporter_lmp

#: Supported output formats and the function writing each one.
_EXPORTERS = {
    "gmx": exporter_gmx,
    "lmp": exporter_lmp,
}


def exporter(pdb, system, filename, fmt, ffxml=None, settings=None):
    """
    Export a system to the specified format.

    Parameters
    ----------
    pdb : str
        The path to the PDB file.
        The pdb file should contain the topology information.
    system : str or None
        The path to the system xml file of openmm. Not used for
        ``fmt="tinker"``, which reads the force field from ``ffxml``.
    filename : str
        The filename of the output file without the extension
        (``.top``/``.gro``, ``.data`` or ``.prm``/``.xyz``/``.key`` is added).
    fmt : str
        The format to export to ('gmx' for GROMACS, 'lmp' for LAMMPS,
        'tinker' for Tinker-HP / Tinker9 with an AMOEBA force field).
        Named ``fmt`` rather than ``format`` so that the builtin of that name
        stays reachable inside this function.
    ffxml : str, optional
        For ``fmt="tinker"`` only: the AMOEBA ForceField XML of the system
        (the ``amoeba.xml`` the Crafter writes). Tinker needs the atom types
        and parameters of the force field, which a serialized System no
        longer holds.
    settings : dict, optional
        For ``fmt="tinker"`` only: run settings of the key file that replace
        the defaults of :data:`imolcraft.crafter.amoeba.TINKER_RUN_SETTINGS`.
    """
    if fmt == "tinker":
        if ffxml is None:
            raise ValueError(
                "fmt='tinker' needs ffxml=, the AMOEBA force field XML of the "
                "system (amoeba.xml from the Crafter)."
            )
        from imolcraft.crafter.amoeba import xml2tinker

        xml2tinker(pdb, ffxml, filename, settings=settings)
        return
    if fmt not in _EXPORTERS:
        raise ValueError(
            "Unsupported format. Use 'gmx' for GROMACS, 'lmp' for LAMMPS or "
            "'tinker' for Tinker."
        )
    if ffxml is not None or settings is not None:
        raise ValueError(f"ffxml= and settings= are only used with fmt='tinker', not {fmt!r}.")
    _EXPORTERS[fmt](pdb, system, filename)
