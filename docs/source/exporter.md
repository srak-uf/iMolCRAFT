# Exporter: Generating MD Input Files from Prepared Systems

## Overview

The **Exporter** turns a prepared system (a PDB file with bond information and a serialized OpenMM `System`) into the input files of an MD engine. GROMACS is the supported target; LAMMPS output is experimental. The `system.xml` and `supercell_bonds.pdb` written by {doc}`Crafter.build() <crystal>` are exactly the inputs it expects.

```{warning}
**The LAMMPS exporter (`fmt="lmp"`) is experimental and is not considered stable.**
Its output has received far less validation than the GROMACS exporter, and the generated
data file may be incomplete or incorrect for some systems. Always verify the resulting
topology, force field parameters and box definition before running a production simulation.
The GROMACS exporter (`fmt="gmx"`) is the recommended and supported path.

LAMMPS itself is **not** included in `env.yml`. The `lammps` conda-forge package cannot be
installed alongside `ambertools>=25` because the two require incompatible `libnetcdf`
versions. iMolCRAFT never invokes the `lmp` binary -- it only writes input files -- so this
does not affect any iMolCRAFT functionality. If you want to run the exported input, install
LAMMPS separately (for example in its own conda environment).
```

## `exporter(pdb, system, filename, fmt)`

| Argument | Description |
|----------|-------------|
| `pdb` | PDB file with CONECT records (the topology) |
| `system` | OpenMM `System` serialized to XML |
| `filename` | Output name without extension |
| `fmt` | `"gmx"` (GROMACS) or `"lmp"` (LAMMPS). Anything else raises `ValueError` |

The argument is called `fmt`, not `format`; `format=` raises a `TypeError`.

| `fmt` | Files written | Notes |
|-------|---------------|-------|
| `gmx` | `{filename}.top`, `{filename}.gro` | Written through ParmEd; existing files are overwritten. Virtual sites are written as `[ virtual_sites2 ]` / `[ virtual_sites3 ]`, see [below](#virtual-sites-in-the-gromacs-topology) |
| `lmp` | `{filename}.data` | Written straight from the OpenMM `System`. A system the data file cannot represent raises `NotImplementedError`, see [below](#the-lammps-data-file) |

### Virtual sites in the GROMACS topology

| OpenMM virtual site | GROMACS |
|---------------------|---------|
| `TwoParticleAverageSite` | `[ virtual_sites2 ]`, funct 1 |
| `ThreeParticleAverageSite` | `[ virtual_sites3 ]`, funct 1 |
| `OutOfPlaneSite` | `[ virtual_sites3 ]`, funct 4 |
| `LocalCoordinatesSite` | not supported, raises `ValueError` |

The averaging weights have to sum to one. The sites are massless particles of
their molecule, and every exception of the `System` that involves a site is
listed in `[ exclusions ]` (the 1-4 ones also in `[ pairs ]`), because GROMACS
does not derive exclusions for virtual sites as OpenMM does.

### The LAMMPS data file

The data file is written for an input script with `units real`,
`atom_style full`, `bond_style harmonic`, `angle_style harmonic`,
`dihedral_style fourier` and `improper_style cvff`. The pair style,
`special_bonds` (the exclusions and the 1-4 scaling of the force field) and
kspace are not part of a data file and are left to the input script. The
file holds one epsilon and sigma per atom type, which OpenMM combines by the
Lorentz-Berthelot rules, so the input script also needs
`pair_modify mix arithmetic`; the LAMMPS default is `geometric`.

Terms with equal parameters share one atom / bond / angle / dihedral / improper
type, and atom types are also split by molecular species. Molecule IDs are the
bonded fragments, whatever the residue names. The box is the CRYST1 record of
the PDB file, or the default box of the `System` without one.

These systems are refused with a `NotImplementedError`:

- forces other than `NonbondedForce`, `HarmonicBondForce`, `HarmonicAngleForce`,
  `PeriodicTorsionForce` and `CMMotionRemover`,
- parameter offsets,
- virtual sites,
- constraints without a bond term (create the system with `constraints=None`
  and `rigidWater=False`),
- nonbonded exceptions between atoms more than three bonds apart,
- nonbonded exceptions that one `special_bonds` setting cannot reproduce, such
  as a 1-4 scaling that differs from pair to pair or lies outside the range
  from 0 to 1.

## Example

The notebook and its input files are in [examples/exporter](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/exporter).

### 1. Generating `system.xml` from a PDB file and force field XML files

`Crafter.build()` already writes `system.xml`. To make one by hand:

```python
from openmm import XmlSerializer
from openmm.app import PME, ForceField, PDBFile
from openmm.unit import nanometer

pdb = PDBFile("supercell_bonds.pdb")
forcefield = ForceField("gaffxml_0.xml")
system = forcefield.createSystem(
    pdb.topology, nonbondedMethod=PME, nonbondedCutoff=0.5 * nanometer, constraints=None
)

with open("system.xml", "w") as output:
    output.write(XmlSerializer.serialize(system))
```

### 2. Exporting to MD engine formats

```python
from imolcraft.io import exporter

exporter("supercell_bonds.pdb", "system.xml", "liquid", fmt="gmx")   # liquid.top, liquid.gro
exporter("supercell_bonds.pdb", "system.xml", "liquid", fmt="lmp")   # liquid.data (experimental)
```

To run the MD itself, use `imolcraft.calculator.MDCalculator`, which drives OpenMM or GROMACS from the same `.ffxml` and `.pdb` and calls this exporter internally for GROMACS (see {doc}`thermodyn_perturb`).
