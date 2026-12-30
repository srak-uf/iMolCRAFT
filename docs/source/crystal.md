# Crafter: Crystal Systems for MD Simulations

## Overview

The **Crafter** automates the preparation of molecular systems for molecular dynamics (MD) simulations. This page covers the **crystal** workflow: Crafter reads a crystal structure (CIF or any other format ASE can read), splits it into molecules, runs a QM geometry optimization and a charge fit for each unique species, assigns GAFF parameters and writes an OpenMM system together with a supercell PDB. The result can be exported to GROMACS (or, experimentally, LAMMPS).

A complete notebook is in [examples/crafter/crystal](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/crafter/crystal); [examples/crafter/pf6](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/crafter/pf6) shows a system with PF<sub>6</sub><sup>-</sup>.

## Workflow

1. **Load** the crystal structure and split it into molecules. All molecules with the same bond connectivity share one entry in `mol_info`, whether or not they are symmetry-equivalent, and their geometries are kept as conformers of that species. Isomers that differ only in configuration are not told apart.
2. **Optimize** each species in vacuum at the QM level (`prep(do_opt=True)`). The optimized geometry is used only for the charge fit; the supercell is built from the crystal coordinates as given.
3. **Charge** each species by RESP (or AM1-BCC through antechamber, with `charge.software: g16`) and scale the charges (`prep(do_charge=True)`).
4. **Parameterize** with GAFF and **repeat** the unit cell into a supercell (`build()`).
5. **Export** to an MD engine format with `imolcraft.io.exporter`.

## Key Components

### Crafter Class

```python
from imolcraft.crafter import Crafter

craft = Crafter("craft_params.yml")   # same as Crafter(); craft.from_yaml("craft_params.yml")
craft.prep(do_opt=True, do_charge=True)
craft.build()
craft.save_crafter("crafter.pkl")
```

**Key Methods:**

| Method | Purpose |
|--------|---------|
| `from_yaml(filename)` | Load the settings and the structure from a YAML file |
| `prep(do_opt=True, do_charge=True)` | QM geometry optimization and charge fit for every species |
| `build()` | Generate the GAFF force field, the supercell and the OpenMM system. Needs the charges from `prep(do_charge=True)` |
| `get_ffxml()` | Write only the `gaffxml_{i}.xml` files, without building the system |
| `save_crafter(filename="crafter.pkl")` | Save the Crafter object to a pickle file |
| `load_crafter(filename)` | Load a previously saved Crafter object |

**Key Attributes:**

- `mol_info`: dictionary keyed by `MOL_0`, `MOL_1`, ... with the structures, charges and settings of each unique species
- `structure`: the `structure` section of the YAML file
- `params_geoopt`, `params_charge`, `params_ff`: the `geoopt`, `charge` and `forcefield` sections

### Configuration via `craft_params.yml`

```yaml
geoopt:
  basis: 6-311+g(2d,p)        # Basis set for the QM optimization
  method: wb97xd               # DFT method (translated to wb97x-d for Psi4)
  software: psi4               # psi4 or g16

charge:
  type: resp                   # resp (psi4 or g16) or am1bcc (antechamber; needs software: g16)
  software: psi4               # psi4 or g16
  # params:                    # optional; the RESP level of theory (Psi4 needs both keys)
  #   method: hf               # defaults: hf / 6-31G* (Psi4), hf / 6-31g(d) (Gaussian)
  #   basis: 6-31g(d)

forcefield:
  fftype: gaff-2.11            # GAFF version
  iontype: amber/ions/ionsff99_tip3p.xml  # Ion parameters (the default; or Gmanr / Madrid / Wu-Wick / SMM for Li+)
  charge_scale_ion: 0.8        # Charge scaling for ions

structure:
  type: crystal                # "crystal" or "liquid"
  cif: structure.cif           # Crystal structure file
  repeat: [2, 2, 2]            # Supercell repetition (a, b, c)
```

Relative paths in `structure` are resolved against the directory of the YAML file when they are not found as given. All four sections `geoopt`, `charge`, `forcefield` and `structure` are required, and any other top-level section raises an error.

A key inside a section that nothing reads is reported with a warning when the file is loaded, together with the key that was probably meant:

```text
UserWarning: Unknown keys in the forcefield section: 'charge_scale_ions' (did you mean 'charge_scale_ion'?).
```

The `geoopt` section is exempt with `software: g16`, where any other key is handed to Gaussian. A `structure.type` other than `crystal` or `liquid` is reported the same way.

A commented template of the file is printed by

```bash
python -m imolcraft.config crafter > craft_params.yml
```

or returned as a string by `imolcraft.config.template("crafter")`.

### Output Files

| File | Written by | Content |
|------|-----------|---------|
| `MOL_{i}/` | `prep()` | QM inputs and outputs of species `i`: `MOL_{i}.xyz`, `MOL_{i}.sdf`, `MOL_{i}_bonds.pdb`, the charges in `MOL_{i}_resp.mol2` (`MOL_{i}_am1bcc.mol2` with `type: am1bcc`) and the optimization of conformer `j` in `MOL_{i}_{j}_psi4.*` (Psi4) or `MOL_{i}_{j}.com` / `.log` (Gaussian) |
| `gaffxml_{i}.xml` | `build()` | OpenMM force field of species `i` |
| `MOL_{i}/*.mol2.gaff`, `molecule.frcmod`, `gaff.dat` | `build()` | Intermediate files of antechamber and parmchk2 |
| `supercell_bonds.pdb` | `build()` | Supercell with CONECT records |
| `system.xml` | `build()` | Serialized OpenMM `System` |
| `crafter.pkl`, `MOL_{i}/mol_info.pkl` | `save_crafter()` | Crafter state, stamped with the iMolCRAFT version and the git commit |

Everything is written into the current working directory, not next to the YAML file. `build()` reads the `MOL_{i}/` files of `prep()` again, so a Crafter restored with `load_crafter()` has to be built in the directory it was prepared in.

The external programs behind these steps (Psi4 or Gaussian 16, antechamber, parmchk2 and, for liquids, packmol) are looked up before they are started, and one that fails stops the run with its output; see {doc}`installation`. The Gaussian geometry optimization, which ASE runs, and the Psi4 RESP fit, which openff-recharge runs, report their errors in their own way.

### Exporter Function

```python
from imolcraft.io import exporter

exporter(
    pdb="supercell_bonds.pdb",   # PDB file with bonds
    system="system.xml",         # OpenMM system XML file
    filename="crystal",          # Output name without extension
    fmt="gmx",                   # "gmx" for GROMACS, "lmp" for LAMMPS
)
```

- **GROMACS** (`fmt="gmx"`): `crystal.top` and `crystal.gro`
- **LAMMPS** (`fmt="lmp"`, *experimental*): `crystal.data`

```{warning}
The LAMMPS exporter is experimental and not considered stable; verify its output before use.
LAMMPS is not installed by `env.yml`. See {doc}`exporter` for details.
```

## Key Parameters Reference

### Geometry Optimization (`geoopt`)

| Parameter | Type | Example | Description |
|-----------|------|---------|-------------|
| `basis` | str | `6-311+g(2d,p)` | Basis set (this is the default) |
| `method` | str | `wb97xd` | DFT method (this is the default) |
| `software` | str | `psi4` or `g16` | QM software, required. Psi4 optimizes with geomeTRIC; with `g16` any further key except `rmsd`, `keys` and `do_calc` is passed to the ASE Gaussian calculator (default `opt: maxcycle=256`) |
| `rmsd` | float | `0.2` | A conformer within this RMSD (Å) of an already optimized copy of the same species is not optimized again. Default 0.2 |
| `keys` | list | `[MOL_0]` | Optimize only these species. Default: all |

When a species has several optimized conformers, the charges are fitted on the one of lowest energy. Psi4 takes its memory and thread count from the machine (the available memory and the largest power of two of the usable cores); the YAML file has no key for them.

### Charge Calculation (`charge`)

| Parameter | Type | Options | Description |
|-----------|------|---------|-------------|
| `type` | str | `resp`, `am1bcc` | Charge model, default `resp`. `am1bcc` runs antechamber/sqm alone, without Gaussian, but is refused with `software: psi4` |
| `software` | str | `psi4`, `g16` | QM software for the electrostatic potential. Any value other than `psi4`, and a missing key, takes the Gaussian path |
| `params` | dict | `{method: hf, basis: 6-31g(d)}` | Optional level of theory of the RESP fit. With `psi4` give both `method` and `basis`; other keys are ignored. With `g16` the dictionary is merged over the defaults (`method: hf`, `basis: 6-31g(d)`, `pop: mk`, `ioplist: [6/33=2, 6/42=6]`) and handed to the ASE Gaussian calculator, so its other keywords (`mem`, `nprocshared`, ...) may be given too |
| `keys` | list | `[MOL_0]` | Fit only these species. Default: all. `build()` needs the charges of every species, so it fails after a `prep()` that left some out |

```{note}
`method` and `basis` written directly under `charge:` (as in older examples) are ignored, with a warning. Put them under `charge.params`.
```

### Force Field (`forcefield`)

| Parameter | Type | Options | Description |
|-----------|------|---------|-------------|
| `fftype` | str | `gaff-2.11`, `gaff-2.1`, `gaff-1.81`, `gaff-1.8`, `gaff-1.4` | GAFF version. Other force-field families are not supported |
| `iontype` | str | `Gmanr`, `Madrid`, `Wu-Wick`, `SMM`, or a path to an XML file. Default `amber/ions/ionsff99_tip3p.xml` | Ion force field parameters. The four names each supply Li<sup>+</sup> alone; every other ion falls back to the default Amber library. A path is taken as it stands if it exists, otherwise as relative to the `ffxml` directory of openmmforcefields |
| `charge_scale_ion` | float | 0.0-1.0 | Scale factor for the charges of every species with a net charge, monatomic ions included. Without either scaling key the charges are not scaled |
| `charge_scale_neutral` | float | 0.0-1.0 | Scale factor for the charges of neutral molecules. Ignored when `charge_scale_ion` is also given |
| `fsa_assign` | dict | default `{FSA: {S: s6, N: n, O: o, F: f}}` | GAFF atom types forced on the S, N and O atoms of an FSA-like anion (a two-coordinated N bonded to a hexavalent S, e.g. FSA or TFSA). The `F` entry is not used: F keeps the type antechamber gives it. A dictionary given here replaces the default, so it must hold `S`, `N` and `O` |

The net charge of each species is assigned automatically and cannot be set in the YAML file. Monatomic ions get their usual charge (Li to Cs +1, Mg to Ba +2, F to I -1). A polyatomic species with an odd number of electrons is taken for an ion: its charge is the number of quaternary nitrogens, +1 for an imidazolium ring, and otherwise the share that makes the whole system neutral, when that share is an integer. A polyatomic species with an even number of electrons is taken as neutral, which is wrong for an ion such as B<sub>12</sub>H<sub>12</sub><sup>2-</sup>; check `craft.mol_info[key]["netcharge"]` after `prep()` for unusual ions. After the scaling the charges of a species are shifted so that they sum to its (scaled) net charge exactly. PF<sub>6</sub><sup>-</sup> is recognized from its SMILES and receives a dedicated template instead of GAFF.

### Structure Definition (`structure`)

| Parameter | Type | Options | Description |
|-----------|------|---------|-------------|
| `type` | str | `crystal`, `liquid` | System type |
| `cif` | str | File path | Crystal structure file (CIF, or any format ASE can read) |
| `repeat` | list | `[2, 2, 2]` | Supercell repetition factors (a, b, c). Default `[1, 1, 1]` |
