# Trainer: Distance Scan Fitting

## Overview

The **DistanceTrainer** fits nonbonded parameters (charges, Lennard-Jones sigma and epsilon) to a QM energy profile along the distance between two atoms, for example between an ion and the coordinating atom of a solvent molecule. It is the counterpart of the {doc}`dihedral fit <dihedral>` for intermolecular interactions and shares its loss function, optimizer settings and hooks.

Two classes are involved:

- `imolcraft.calculator.distance.DistanceCalculator` holds the pair of molecules, runs or loads the QM scan and runs the force-field scan
- `imolcraft.trainer.DistanceTrainer` optimizes the force field against the QM energies

A complete notebook is in [examples/trainer/distance](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/trainer/distance); [examples/trainer/distance_vsite](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/trainer/distance_vsite) does the same for a force field with virtual sites and Boltzmann weights.

## DistanceCalculator

```python
from ase.io import read
from imolcraft.calculator.distance import DistanceCalculator

atoms = read("SNLi.log")          # succinonitrile + Li+, any format ASE reads

calculator = DistanceCalculator(
    atoms,
    1,                             # nc: net charge of the whole system
    "cn__Li",                      # label: prefix of the Gaussian files
    scan_idx=[[5, 10]],            # one [i, j] pair of atom indices per scan
    directory="distance_scan",
)
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `atoms` | | ASE `Atoms` of the pair of molecules. The cell and the periodicity are dropped |
| `nc` | | Net charge of the system. Positional, the second argument |
| `label` | | Prefix of the Gaussian input and log files |
| `scan_idx` | | List of `[i, j]` atom index pairs (counted from 0), one per scan |
| `scan_ranges` | `None` | One array of distances in Å per scan. By default each scan runs from 0.8 times the distance in `atoms` up to 6.0 Å in steps of 0.1 times that distance (both rounded to 0.1 Å) |
| `directory` | `None` | Where the Gaussian files go. Default: the current working directory |
| `qmparams` | `None` | Keywords of the ASE Gaussian calculator. Default `{"method": "wb97xd", "basis": "6-311+g(2d,p)", "opt": "modredundant"}`. A dictionary given here replaces the default as a whole, so it has to hold `"opt": "modredundant"` itself |

**Key attributes:**

- `qm_scan`, `ff_scan`: one dictionary per scan with the lists `distance_A`, `energy_kjmol` and `atoms`
- `scan_ranges`: the distances of each scan

**Key methods:**

- `do_qmscan(dist_idx=None, do_calc=True, reuse=False)`: one constrained Gaussian 16 optimization per distance, the scanned distance frozen, each point starting from the geometry of the one before. The files are `<directory>/<label>_dist_<i>__<r>.com` and `.log`, with `<r>` the distance to two decimals. `do_calc=False` only writes the inputs. `reuse=True` reads a point that already ran to its end with the very same input from its log instead of running it again, under the conditions described for the [dihedral scans](dihedral.md). Psi4 is not supported for scans. The results are appended to `qm_scan`, so call it once per calculator
- `do_ffscan(ffxml, dist_idx=None, ini_geom="QM")`: relaxed force-field scan with the distance restrained. `ini_geom="QM"` walks the QM geometries at the QM distances; any other value scans the distances of `scan_ranges`, the first point from `atoms` and each next one from the relaxed geometry before it

### Loading scans that were run elsewhere

There is no loader for a directory of finished points; read the logs with ASE and fill `qm_scan`, sorted by distance:

```python
import glob
import numpy as np
from ase import units

scan = calculator.qm_scan[0]
for log in glob.glob("distance_scan/*.log"):
    a = read(log)
    scan["distance_A"].append(a.get_distance(5, 10))
    scan["energy_kjmol"].append(a.get_potential_energy() / (units.kJ / units.mol))
    scan["atoms"].append(a)

order = np.argsort(scan["distance_A"])
for key in scan:
    scan[key] = [scan[key][i] for i in order]
```

Points that should not enter the fit, such as the strongly repulsive ones at short distance, are removed from these three lists in the same way before the trainer is set up.

## DistanceTrainer

```python
from functools import partial
from imolcraft.trainer import DistanceTrainer
from imolcraft.trainer.loss import loss_energy

lossfn = partial(loss_energy, weight_scheme="uniform", zeropoint="qmmin")

trainer = DistanceTrainer(
    ffxml_list=["SN.xml", "Li.xml"],   # one force field per molecule type
    nums_ffxml=[1, 1],                 # number of molecules of each type
    pdbfile="initial.pdb",             # the pair, with CONECT records
    calculator=calculator,
    loss_fn=lossfn,
    opt_fftypes=["NonbondedForce/charge", "NonbondedForce/sigma"],
    lr=0.005,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ffxml_list` | list | | Force field XML files, merged in this order |
| `nums_ffxml` | list | | Number of molecules of each force field in `pdbfile` |
| `pdbfile` | str | | PDB file of the scanned system, in the atom order of the calculator |
| `calculator` | DistanceCalculator | | Calculator holding the QM scan |
| `loss_fn` | callable | | Usually a `partial` of `loss_energy`; see the [loss parameters](dihedral.md) of the dihedral fit |
| `relax_steps` | int | `20` | The force-field geometries are relaxed again every `relax_steps` epochs |
| `opt_fftypes` | list | charge, sigma, epsilon of `NonbondedForce` | Parameters to optimize. `VirtualSite/...` weights can be added for a force field with virtual sites |
| `lr` | float or list | `0.01` | Learning rate |
| `clip` | float or list | `0.1` | Largest update per step. `lr` and `clip` each take one number or a list with one value per entry of `opt_fftypes` |
| `optimizer_algo` | str | `"adam"` | optax optimizer |
| `label` | str | names and counts joined, e.g. `SN1_Li1` | Prefix of the output files |
| `param_floors` | dict | LJ floors | Lower bounds, as in {doc}`thermodyn_perturb` |

The charge vector has one entry per atom of each molecule type, in the order of the XML files (here 0 to 9 the succinonitrile, 10 the Li<sup>+</sup>). Equivalent atoms (same atom type and same initial charge) are put back to their mean charge after every step, which is also what the XML files (`loop_*.xml`, `<label>_best.xml`) carry. To keep the net charge of each molecule, register hooks with `add_modifyfn` as for the thermodynamic trainer, before `fit` is called:

```python
from imolcraft.trainer.dmff_utils import neutralize

def grad_modify(grads):
    # keep the charge of Li+ (index 10) fixed
    charge = grads["NonbondedForce"]["charge"]
    grads["NonbondedForce"]["charge"] = charge.at[10].set(0.0)
    return grads

def ffparams_modify(ffparams):
    # the solvent (indices 0-9) stays neutral, the system keeps +0.8
    return neutralize(ffparams, trainer.natoms_list, nc=0.8,
                      target_lists=[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
                      target_charges=[0.0])

trainer.add_modifyfn("after_grad", grad_modify)
trainer.add_modifyfn("after_update", ffparams_modify)

trainer.setup()
trainer.fit(steps=300, checkpoint_frequency=10)
```

### Output Files

| File | Content |
|------|---------|
| `xmlfiles/<label>.xml` | Starting force field (the input XML files merged by the trainer) |
| `xmlfiles/loop_<label>-<epoch>.xml` | Force field at every relaxed scan |
| `<label>_best.xml` | Force field of the smallest loss (`best_epoch`, `best_params`, `best_loss`) |
| `train_state_<label>.pkl` | Checkpoint, every `checkpoint_frequency` epochs and after the last one |
| `vs_<pdb name>` | The input PDB with the virtual sites of the force field added |

`trainer.epochs` and `trainer.losses` hold the learning curve, and `calculator.do_ffscan("<label>_best.xml")` gives the fitted profile to compare with `calculator.qm_scan`.

```{note}
`DistanceTrainer.from_checkpoint` is switched off and raises `NotImplementedError`. The checkpoint is still written and can be read with `pickle`, but a run cannot be resumed from it; `fit()` called again on the same object continues from the last epoch.
```
