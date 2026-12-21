# Crafter: Polarizable AMOEBA Liquids and Crystals from Poltype2

## Overview

With `forcefield.fftype: amoeba` the Crafter builds a liquid box or a crystal supercell with the polarizable AMOEBA force field instead of GAFF. The parameters of each molecule come from a [Poltype2](https://github.com/TinkerTools/poltype2) run (its `final.key` and `final.xyz`), and monatomic ions such as Li⁺ are taken from a complete Tinker parameter file such as `amoebabio18.prm`. No QM is run by iMolCRAFT: Poltype2 has already fitted the multipoles and torsions, so `prep()` is not needed.

The Crafter converts every molecule to an OpenMM ForceField XML file, merges them into one `amoeba.xml`, packs the box with packmol exactly as for a GAFF liquid, and writes the OpenMM system. The box is then sampled with OpenMM ({class}`~imolcraft.calculator.omm.OpenMMCalculator` or `software: openmm`). GROMACS has no AMOEBA, and the GROMACS exporter refuses such a system.

## Workflow

1. **Poltype2** (outside iMolCRAFT): parametrize each molecule. Give every molecule its own `atmidx` (for example 401 for FSI⁻ and 501 for EC); clashing numbers are renumbered when the files are merged, but distinct ones keep the numbers Tinker knows.
2. **Write the YAML** listing the Poltype2 results and the ions.
3. **Build**: `Crafter("crafter.yml").build()`.
4. **Sample** with OpenMM from `supercell_bonds.pdb` and `amoeba.xml`.

## Configuration via `crafter.yml`

```yaml
forcefield:
  fftype: amoeba
  # Header of the Poltype2 keys. Optional: by default the `parameters` line
  # of each key is followed, or the file of that name next to the key.
  header: poltype2/ParameterFiles/amoebabio18_header.prm

structure:
  type: liquid
  molecules:
    - {prm: poltype2/ParameterFiles/amoebabio18.prm, atom: Li+, resname: LI}  # an ion
    - {key: FSA/final.key, xyz: FSA/final.xyz, resname: FSI}                 # Poltype2 results
    - {key: EC/final.key, xyz: EC/final.xyz, resname: EC}
  nmols: [10, 10, 60]
  density_kgm3: 1400
  fixed_property: nmols
  priority_property: density
```

The `geoopt` and `charge` sections are not needed. `nmols`, `density_kgm3`, `cell_A`, `fixed_property` and `priority_property` mean the same as for a GAFF liquid, see {doc}`liquid`. Paths are resolved as given or relative to the YAML file.

### Molecule entries

| Keys | Molecule |
|------|----------|
| `key`, `xyz` | A Poltype2 result: the `final.key` and `final.xyz` of the run |
| `prm`, `atom` | A monatomic ion of a complete Tinker parameter file (not a header). `atom` is the type number (`351`) or the symbol of its `atom` line (`Li+`); a symbol several types share must be given as a number |
| `resname` | Optional, for either kind: the residue name of the molecule in the force field and in the packed PDB. Default `M1`, `M2`, ... in the order of the list. Names must differ |

For an ion the Crafter takes the `atom`, `vdw` (of its class), `multipole` and `polarize` lines of the type, and the `vdwpr` line of its class with itself. Pair terms with other classes of the file (for example Na⁺ with protein carbonyl oxygens in amoebabio18) are dropped, since those classes are not in the system, and the dropped lines are printed.

```{note}
The Poltype2 header and amoebabio18 are read from your own installation each
time; iMolCRAFT does not ship them. Check the license of the parameter files
before you redistribute the generated files.
```

### Crystals

For a crystal, give the CIF as for a GAFF crystal (see {doc}`crystal`) and list every kind of molecule of the CIF in `molecules`:

```yaml
structure:
  type: crystal
  cif: ordered_Li(FSA)(C2)2_233K.cif
  repeat: [2, 2, 2]
  molecules:
    - {key: FSA/final.key, xyz: FSA/final.xyz, resname: FSI}
    - {key: SN/final.key, xyz: SN/final.xyz, resname: SN}
    - {prm: amoebail22.prm, atom: Li+, resname: LI}
```

The Crafter finds the molecules of the CIF as it does for GAFF and matches each kind to the entry with the same elements and bonds, so neither the order of the entries nor the order of the atoms has to agree with the CIF. A kind of molecule that matches no entry, or several, stops the build with an error naming its formula; an entry that is not in the CIF is left out with a message. The supercell keeps the geometry of the CIF and its residues are named after the `resname` of their entry. `nmols`, `density_kgm3` and the other packing keys do not apply.

### Output Files

| File | Content |
|------|---------|
| `MOL_{i}/MOL_{i}.xml` | Force field of molecule `i`, converted with {func}`~imolcraft.crafter.amoeba.tinker2xml` |
| `MOL_{i}/MOL_{i}.pdb` | One molecule with the bonds of the Tinker xyz, written with {func}`~imolcraft.crafter.amoeba.tinker2pdb`; packmol places it as it is |
| `MOL_{i}/MOL_{i}.key`, `MOL_{i}.xyz` | For an ion only: the key holding the settings and the parameters of the ion, and a one-atom xyz ({func}`~imolcraft.crafter.amoeba.extract_tinker_ion`) |
| `amoeba.xml` | All molecules in one force field ({func}`~imolcraft.crafter.amoeba.merge_amoeba_xml`) |
| `supercell.pdb`, `supercell_bonds.pdb` | The packed box (a liquid) or the supercell (a crystal; only `supercell_bonds.pdb`), with CONECT records in the latter; residues are named after `resname` |
| `system.xml` | Serialized OpenMM `System` with the AMOEBA forces (PME, OpenMM's default mutual polarization) |

`get_ffxml()` writes the `MOL_{i}/` files and `amoeba.xml` without packing a box.

## Sampling with OpenMM

```python
from imolcraft.crafter import Crafter
from imolcraft.calculator.md import md_sample

Crafter("crafter.yml").build()
md_sample(
    "supercell_bonds.pdb", "amoeba.xml", "electrolyte.xtc",
    ensemble="isonpt", temperature_K=313.15, dispcorr=True,
    relax_steps=500000, prod_steps=1500000, device="CUDA",
    polarization="mutual",            # or "extrapolated", about twice as fast
)
```

`polarization` and `mutualInducedTargetEpsilon` apply to AMOEBA force fields only. `extrapolated` is a good choice for long runs; `direct` is a different polarization model from the one Poltype2 fits and is not recommended for production. The cutoff (`rcut_nm`, default 1.2 nm) must be less than half of the box edge.

## Production MD with Tinker-HP / Tinker9

Like GROMACS for fixed-charge boxes, production runs of AMOEBA boxes go to Tinker. The exporter writes the box of the Crafter as Tinker files:

```python
from imolcraft.io import exporter

exporter("supercell_bonds.pdb", None, "lifsi_ec", fmt="tinker", ffxml="amoeba.xml")
```

| File | Content |
|------|---------|
| `lifsi_ec.prm` | The whole force field: the global settings and every molecule, with no header file needed |
| `lifsi_ec.xyz` | The atoms with their Tinker atom types and bonds; no box line |
| `lifsi_ec.key` | `parameters lifsi_ec.prm`, the box (`x-axis` ...), and the run settings |

The run settings are {data}`~imolcraft.crafter.amoeba.TINKER_RUN_SETTINGS`: RESPA integrator, Bussi thermostat (`tau-temperature 0.1` ps), Monte Carlo barostat, mutual polarization converged to `polar-eps 1e-5` with ASPC prediction, 9 Å vdW and Ewald cutoffs with the long-range vdW correction, PME order 5 and a grid of 1.2 points per Å, and `cuda-device 0`. Replace any of them with `settings=`, e.g. `settings={"cutoff": 10.0}`; the cutoff must be less than half the box. The number of steps, the time step, the ensemble, the temperature and the pressure are given to `dynamic9` on the command line:

```bash
# 1,000,000 steps of 1 fs, a frame every 1 ps, NPT (4) at 298.15 K and 1 atm
dynamic9 lifsi_ec.xyz -k lifsi_ec.key 1000000 1.0 1.0 4 298.15 1.0
```

The torsion, pi-torsion and stretch-bend units of the Poltype2 files are folded into the constants, so the `.prm` writes them as 1.0. Read back by OpenMM's `TinkerFiles`, the files give the same energy, term by term, as `amoeba.xml`.

## Limitations

- A crystal has to be ordered: every molecule of a kind needs the same bonds (a disordered CIF stops the build).
- The force-field trainer optimizes AMOEBA parameters with `ThermodynamicTrainer` only; the scan trainers and `SumTrainer` do not support AMOEBA yet.
- GROMACS cannot run AMOEBA, so `software: gromacs` and the GROMACS exporter are not available for these boxes; use the Tinker exporter instead.
- Terms Poltype2 does not produce for small molecules (`tortors`, `strtors`, `angtors`, `ureybrad`, ...) and AMOEBA+ charge penetration are refused by the converter.
