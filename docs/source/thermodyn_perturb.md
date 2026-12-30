# Trainer: Thermodynamic Gradient
## Overview

The **Thermodynamic Trainer** is a specialized trainer class in iMolCRAFT designed to optimize force field parameters by directly matching thermodynamic properties computed from molecular dynamics (MD) simulations. Unlike conventional force field fitting approaches that rely on isolated geometries or single-state calculations, the thermodynamic gradient method leverages ensemble reweighting techniques to efficiently compute gradients with respect to force field parameters for multiple thermodynamic states simultaneously.

Built on top of [DMFF](https://github.com/deepmodeling/DMFF) (Differentiable Molecular Force Field), the thermodynamic gradient method utilizes automatic differentiation through JAX to enable efficient backpropagation of gradients through complex MD simulations and trajectory reweighting operations.

This approach is particularly powerful for liquid electrolytes and molecular crystal electrolytes, where accurate prediction of thermodynamic properties (density, radial distribution functions, lattice parameters, etc.) is critical for capturing the correct ionic interactions and structural features.

## Theoretical Foundation

### Ensemble Reweighting via MBAR

The core innovation of the thermodynamic gradient method is the use of the **Multistate Bennett Acceptance Ratio (MBAR)** algorithm to reweight MD trajectories. MBAR enables efficient estimation of thermodynamic properties across multiple force field states by reweighting configurations from reference trajectories, avoiding the need for expensive separate simulations for each parameter perturbation.

Key capabilities provided by MBAR:

1. **Observable reweighting**: Estimate thermodynamic properties (density, RDF, etc.) for perturbed force field parameters using trajectories from reference states
2. **Free energy estimation**: Compute relative free energies between different force field states
3. **Effective sample size monitoring**: Assess the quality and reliability of reweighting during optimization

### Differentiable Trajectory Reweighting with DMFF

The key advantage of iMolCRAFT's approach is that all MBAR operations and energy calculations are implemented in a fully differentiable manner using DMFF and JAX. DMFF provides:

- **Differentiable force field evaluation**: Energy functions are implemented with automatic differentiation support through JAX
- **Efficient energy computation**: Neighbor list and cutoff management optimized for GPU execution
- **OpenMM integration**: Seamless compatibility with OpenMM force field specifications (XML format)

Combined with trajectory reweighting, this enables:

- Automatic differentiation through the entire trajectory reweighting pipeline
- Direct computation of gradients of thermodynamic properties with respect to force field parameters
- End-to-end optimization connecting high-accuracy calculations with thermodynamic property matching

## Key Features of iMolCRAFT Thermodynamic Fitting

### Molecular Symmetry Consideration

iMolCRAFT leverages molecular graph analysis to identify equivalent atoms, bonds, and dihedrals within molecules. This symmetry-aware fitting is expected to reduce the number of independent parameters while ensuring chemical consistency and improving transferability across similar molecular systems.

### Charge Scaling Strategy

One of the critical features for electrolyte systems is the **charge scaling** capability, which enables direct optimization of relative charge distributions while maintaining key chemical constraints. iMolCRAFT allows:

- **Independent charge optimization**: Scale charges for different molecule types (ions, solvents) independently during the same optimization run
- **Parameter constraints**: Enforce net charge constraints for ionic species and other chemical requirements using parameter modification functions

Through custom gradient and parameter modification functions, iMolCRAFT can determine the **optimal charge scaling factors** that best reproduce experimental or high-accuracy calculated thermodynamic properties. This is particularly valuable for liquid electrolytes where the correct relative electrostatic strength between cations, anions, and solvent molecules is critical for accurate property prediction.

## ThermodynamicTrainer Architecture

### Workflow

1. **Initialization**: User specifies force field XML files (OpenMM format), PDB structure, thermodynamic states (temperature, pressure, ensemble), and target properties

2. **MD Sampling**: For each thermodynamic state:
   - Generate reference MD trajectories with OpenMM or GROMACS (`MDCalculator`); DMFF is used only to re-evaluate their energies
   - Apply annealing and equilibration protocols
   - Store configurations and energies

3. **MBAR Setup**: 
   - Construct MBAR estimator with reference states and trajectories using DMFF's differentiable energy function backend
   - Optimize MBAR weights using PyMBAR backend
   - Prepare energy functions via DMFF for all states with automatic differentiation support

4. **Gradient Computation**:
   - For each thermodynamic state, compute energy function outputs using DMFF's differentiable potential functions
   - Reweight trajectories using MBAR weights
   - Compute observables (density, RDF, ADF) from weighted configurations
   - Compute loss function comparing predicted vs. target properties
   - Backpropagate through DMFF's JAX-based computational graph to obtain parameter gradients

5. **Parameter Update**:
   - Update force field parameters with an optax optimizer (`optimizer_algo`, default `"adam"`) and gradient clipping (`clip`, default `0.1`)
   - Monitor effective sample sizes
   - Trigger resampling if convergence degrades

6. **Resampling** (when needed):
   - Re-run MD simulations with updated force field parameters
   - Update MBAR estimator with new trajectories and states
   - Ensure consistent sampling across the parameter landscape

### Key Components

#### Loss Functions

The thermodynamic trainer supports multiple observable types and computes a combined loss function:

```{math}
\mathcal{L}_{\text{total}} = \sum_{\text{scalar}} w_i \mathcal{L}_{i} + \sum_{\text{distribution}} w_j \mathcal{L}_{j}
```

where {math}`w_i` and {math}`w_j` are the weight factors (specified in `target_params`) that balance the importance of different properties, and {math}`\mathcal{L}_i`, {math}`\mathcal{L}_j` are the individual loss functions for scalar and distribution observables respectively.

**Scalar Properties** - Direct comparison of thermodynamic properties:

For scalar quantities like density and lattice parameters, the loss is computed as:

```{math}
\mathcal{L}_{\text{scalar}} = \frac{(A_{\text{target}} - A_{\text{pred}})^2}{A_{\text{target}}^2}
```

where {math}`A_{\text{pred}}` is the predicted property value and {math}`A_{\text{target}}` is the target value.

Supported scalar observables:
- **Density** ({math}`\rho`): Mean density of the system
- **Lattice Parameters** ({math}`L_a`, {math}`L_b`, {math}`L_c`): Dimensions of periodic box for crystal systems

**Distribution Similarity Metrics** - Measures for comparing probability distributions (RDF, ADF):

**Wright Factor** - Normalized mean squared error between distributions:

```{math}
W = \frac{\sum_i (g_{\text{ff},i} - g_{\text{gt},i})^2}{\sum_i g_{\text{gt},i}^2}
```

where {math}`g_{\text{ff}}` is the predicted distribution and {math}`g_{\text{gt}}` is the target distribution.

**Jensen-Shannon Divergence** - Symmetric divergence between probability distributions:

```{math}
D_{\text{JS}} = \frac{1}{2} D_{\text{KL}}(g_{\text{ff}} \| M) + \frac{1}{2} D_{\text{KL}}(g_{\text{gt}} \| M)
```

where {math}`M = \frac{1}{2}(g_{\text{ff}} + g_{\text{gt}})` and {math}`D_{\text{KL}}` is the Kullback-Leibler divergence.

Supported distribution observables:
- **Radial Distribution Functions (RDF)**: Pair correlations between atoms
- **Angular Distribution Functions (ADF)**: Angle distributions in molecular systems

#### Usage Examples
You can find the [example](https://github.com/srak-uf/iMolCRAFT/tree/dev/examples/trainer/LiSLBF4)
**Basic Example: Scalar Properties and Distributions**

```python
from functools import partial
from imolcraft.trainer.loss import loss_thermodynamicperturbation

# Choose loss function for distribution metrics:
# Option 1: "wrightfactor" - Normalized mean squared error (default for RDF)
lossfn = partial(loss_thermodynamicperturbation, 
                 losstype_distribfn="wrightfactor")

# Option 2: "jsdivergence" - Symmetric divergence (more robust for ADF)
# lossfn = partial(loss_thermodynamicperturbation, 
#                  losstype_distribfn="jsdivergence")

# Combine scalar properties and distribution functions
target_params = [{
    # Scalar properties
    "density_gcm3": {"gt": 1.2, "weight": 0.1},
    "La_A": {"gt": 20.624, "weight": 0.1},
    "Lb_A": {"gt": 17.707, "weight": 0.1},
    "Lc_A": {"gt": 18.337, "weight": 0.1},
    
    # Distribution functions (reference data stored in txt files)
    "rdf": {
        "Li-O": {"gt": "rdf_Li_O.txt", "elem1": "Li", "elem2": "O", "weight": 1.0, "rcut12_A": 8.0},
        "Li-F": {"gt": "rdf_Li_F.txt", "elem1": "Li", "elem2": "F", "weight": 1.0, "rcut12_A": 8.0},
        "Li-Li": {"gt": "rdf_Li_Li.txt", "elem1": "Li", "elem2": "Li", "weight": 1.0, "rcut12_A": 8.0},
    },
}]
```

iMolCRAFT provides the parser from the [yml file](https://github.com/srak-uf/iMolCRAFT/blob/dev/examples/trainer/LiSLBF4/dmff.yml). 
```
params = parser_dmffyaml("dmff.yml")
```

A commented template of that file is printed by

```bash
python -m imolcraft.config trainer > dmff.yml
```

or returned as a string by `imolcraft.config.template("trainer")`. It lists
every key of the `sampling` section: the required ones, `ensemble` and
`pressure_bar` with example values, the others with the value they take when
left out.

File format for RDF/ADF data (space or tab-separated, 2 columns):
```
# distance_or_angle   distribution_value
0.0    0.0
0.1    0.0
0.2    0.1
...
```

#### Ensemble Support

The `ensemble` key of a sampling block takes one of:
- `nve`: fixed energy and volume
- `nvt` (canonical): fixed volume and temperature
- `isonpt`: isotropic barostat
- `anisonpt`: each axis scaled independently (for crystal systems)
- `trinpt`: fully flexible (triclinic) cell

#### Resampling Strategy

Adaptive resampling is triggered when:
- Loss becomes NaN (see below)
- Effective sample size drops below user-specified threshold
- `resample_freq` epochs (default `50`) have passed since the last sampling

This ensures the method remains stable across the optimization landscape.

A NaN or Inf loss is not given up on right away: every replica is resampled
with `trainer.ffxml`, the force field the loss was measured with, and the loss
of the same epoch is computed again, the parameters untouched.
`nan_resample_retries` (default `1`, `0` disables) sets how many such rounds
are allowed; each costs a full resampling. A loss still NaN afterwards falls
back to the old behaviour, a small random perturbation of the parameters and
the epoch recorded as NaN. Resampling cures a NaN of the sampling only; one
from the parameters themselves is prevented by the
[lower bounds](#gradient-and-parameter-modification-functions).

#### Validation Properties

Properties listed in the optional `validation` section of the YAML are computed
on every freshly sampled trajectory and recorded, but they never enter the loss.
They are an independent score, measured on a trajectory run with the current
parameters rather than reweighted from the stored ones.

The properties themselves are declared once, in `imolcraft.trainer.properties`,
whether they are fitted or monitored: `PROPERTY_KINDS` says whether a property is a **scalar**
(one number per frame) or a **distribution** (a curve per frame),
`PROPERTY_KEYS` what it needs to be computed, and `VALIDATION_ONLY_PROPERTIES`
which of them the loss cannot fit. The tables `targets` and `validation` are
checked against are derived from those three.

| `property` | kind | computed value | keys of the property | optional keys |
| --- | --- | --- | --- | --- |
| `density_gcm3` | scalar | density, g/cm^3 | -- | -- |
| `La_A`, `Lb_A`, `Lc_A` | scalar | cell length, A | -- | -- |
| `rdf` | distribution | radial distribution function | `elem1`, `elem2`, `rcut12_A` | `dr_A`, `intermolecular` |
| `adf` | distribution | angle distribution function | `elem1`, `elem2`, `elem3`, `rcut12_A`, `rcut23_A` | -- |
| `dself_cm2s` (validation only) | scalar | self-diffusion coefficient, cm^2/s | `select` | `msd_type`, `fit_range`, `start`, `stop`, `step` |

Every property the loss fits can also be validated -- useful to watch one on a
replica it is not fitted on. The reverse does not hold: `dself_cm2s` is
**validation only** and is rejected in `targets`, because the thermodynamic
perturbation reweights the configurations a trajectory stored, which says
nothing about how fast they interconvert. It has to be measured on the
trajectory as it was run, i.e. at a resampling.

##### Metrics

Every entry with a reference is also recorded as its deviation from it, one
number per entry: they are kept apart rather than summed, so what a run is
judged by stays your call. How that deviation is measured is the `metric` key
of the entry, written next to `gt`:

```yaml
    rho:
        property: density_gcm3
        gt: 1.568
        metric: relerr        # this is the whole syntax
```

Each kind of property has its own set of metric names, and all of them are zero
for a perfect match:

| `metric` | kind | recorded value | |
| --- | --- | --- | --- |
| `relerr` | scalar | `(pred - gt) / gt` | **default**; signed, so the record says in which direction the property is off |
| `absrelerr` | scalar | `abs(pred - gt) / abs(gt)` | the same without its sign |
| `sqrelerr` | scalar | `(pred - gt)^2 / gt^2` | the form the scalar targets are fitted with |
| `diff` | scalar | `pred - gt` | in the unit of the property, not dimensionless |
| `wrightfactor` | distribution | `sum((pred - gt)^2) / sum(gt^2)` | **default**; the metric the loss uses for a fitted distribution |
| `jsdivergence` | distribution | Jensen-Shannon divergence | the loss's other distribution metric |

The rules `parser_dmffyaml` enforces:

- a name from the wrong kind, or one that does not exist, is rejected with the
  list of the names that kind accepts -- there is no silently ignored `metric`
- `metric` without `gt` is rejected too: a deviation needs something to deviate
  from
- for a distribution `gt` is mandatory in any case, and is the same two-column
  file the targets use; a curve cannot be followed epoch by epoch, so its
  deviation is all that is recorded
- for a scalar `gt` is optional: without it the value is still followed, it is
  just not turned into a deviation

```yaml
validation:
    dself_Li:                 # your own name for the entry
        property: dself_cm2s
        select: element Li    # MDAnalysis selection to follow
        msd_type: xyz         # optional, default xyz
        fit_range: [0.1, 0.5] # optional, fraction of the MSD used for the fit
        gt: 1.0e-6            # optional reference value, in cm^2/s
        metric: relerr        # optional, how far it is from gt
    rho:
        property: density_gcm3
        gt: 1.568
    rdf_Li_O:
        property: rdf
        elem1: Li
        elem2: O
        rcut12_A: 8.0
        gt: reference_rdf_Li_O.txt
        metric: wrightfactor  # optional, or jsdivergence
```

```python
params = parser_dmffyaml("dmff.yml")
trainer = ThermodynamicTrainer(
    ...,
    target_params=params["targets"],
    validation_params=params["validation"],
)
```

The results live in the checkpoint, like the rest of the training state:

- `validation_history` / `validation_dev_history`: one record per resampling of
  the values and of their deviations, keyed `sample_{i}/{entry}`. Every record
  also says which force field it describes: `epoch`, and `ffxml`, the file
  itself. That is the force field the trajectories were sampled with, which is
  the one written at the end of the epoch that resampled -- the number printed
  by `Resampling ... by xmlfiles/epoch_LABEL-N.xml` -- and not the epoch being
  run at the time. The first record comes from `setup`, on the force field the
  run starts from
- `validation_pred` / `validation_dev` / `validation_curves`: the latest values,
  the latest deviations, and the curves they came from, the MSD as
  `(lagtime_ps, msd_A2)` columns and a distribution as `(x, pred, gt)` columns

and are restored by `from_checkpoint`. Only the scalars appear among the values,
a distribution having none; the deviations hold every entry that has a
reference. Three figures are written next to the learning curve:
`validation_LABEL.png`, the values against the epoch with their references,
`validation_dev_LABEL.png`, the deviations against the epoch with a line at
zero, and `validation_curves_LABEL_{i}.png`, the curves behind them -- the one
to look at to check that the MSD is straight over the fitted window.

##### Choosing the epoch from the validation

The trainer's `best_epoch` / `best_params` (and the `*_best.xml` it writes)
are the epoch of smallest **loss**. The validation says something else: it is
measured on trajectories run with the parameters of the epoch and never enters
the loss. `imolcraft.trainer.selection` turns the validation history into a
choice of epoch, after the run, without touching `best_epoch`:

```python
from imolcraft.trainer.selection import select_epoch, format_epoch_selection

sel = select_epoch("train_state_s_opt.pkl")   # or a directory, the dict, the trainer
print(sel.epoch, sel.ffxml, f"{sel.score:+.3f} +/- {sel.score_se:.3f}")
print(format_epoch_selection(sel))            # the same report the CLI prints
```

```bash
# same thing as a report; needs the conda environment because the checkpoint
# holds jax arrays
python -m imolcraft.trainer.selection s_opt
```

###### Why the loss does not choose the epoch

A property in `imolcraft.trainer.properties.VALIDATION_ONLY_PROPERTIES` --
`dself_cm2s` is the usual one -- can never be a target: it is measured on the
fresh trajectory and there is no reweighted estimate of it, so it does not
enter the loss at any epoch. On a real run the two are simply unrelated (the
partial correlation between the loss and the deviation, epoch removed, is
+0.007), and a loss that dips at one epoch says nothing at all about how good
the self-diffusion coefficient is there. Choosing the epoch of smallest loss
inside a promising stretch of the run therefore just picks the noise of the
loss. The loss is used for one thing only: to say where the burn-in ended.

The deviation itself is noisy too. One validation point of a self-diffusion
coefficient out of a few nanoseconds scatters by `sigma` ~ 0.13 in relative
terms, which is as large as the drift the training produces, so a single
epoch cannot be told from its neighbours. What can be told apart is the
*average over a stretch of neighbouring epochs*, whose error is
`sigma / sqrt(w)` for `w` points.

###### The rule

1. The evaluation points are the records of `validation_history` -- the
   resampled epochs, at which the MBAR weights are uniform so that both the
   loss and the validation are out of sample. NaN/inf values are dropped and
   counted in `notes`.
2. The deviation is recomputed as `(pred - gt) / gt` from the `gt` of the
   entry, so it does not depend on the `metric` of the YAML. Only an entry
   without `gt` falls back to `validation_dev_history`, which is then in
   whatever that metric gives -- the unit of the property for `diff` -- and a
   note says so. `score`, `score_se`, `sigma`, `optimism` and `dev_at_epoch`
   are all in that same unit; nothing is converted.
3. **Burn-in.** The loss is smoothed with a centred running median of five
   points (the window shrinks at the two ends, so every point has a smoothed
   value) and the points before it first falls to `loss_tol` (default 1.5)
   times its smallest value over the whole run are dropped. A single spike of
   the loss cannot move that boundary, which is why the median is used.
   Points after the boundary are never dropped, so the range kept is
   contiguous.
4. **Window.** `w = clip(round(n / 5), 5, 35)` points, with `n` the number of
   points kept. The window is counted in points, not in epochs, so a run that
   validates rarely is smoothed just as much as one that validates often.
5. **Choice.** The deviation is averaged over every full window of `w`
   consecutive points and the window of smallest `|mean|` wins; the adopted
   epoch is its centre point (the lower of the two middle points when `w` is
   even). Nothing else enters this step -- no loss, no tie-break inside the
   window -- so the same checkpoint always gives the same epoch.

```python
w = clip(round(n / 5), 5, 35)
k = argmin over windows of |mean(dev[k : k + w])|
epoch = epochs[k + (w - 1) // 2]
```

###### How to read the score

`score` is the mean deviation of the adopted window and `score_se` is
`sigma / sqrt(w)`, with `sigma` estimated from the differences of neighbouring
points (`sqrt(mean(diff ** 2) / 2)`), which cancels the drift.

The score is **optimistic**, and the report says so on its own line. It is the
smallest `|mean|` out of `n_windows` windows, so a minimum comes out low even
when the validation does not depend on the epoch at all -- by about
`optimism = 2 * score_se`. Quote the score as `score +/- score_se`, never on
its own, and do not promise that the adopted force field reproduces it: on the
run shipped with the tests the report is `-0.155 +/- 0.024` while the
deviation of that epoch measured on points the rule never saw is `-0.186`.

The report prints the window mean next to `used_mean`, the mean deviation of
**every** point the selection kept, which is what taking no decision at all
would give. The difference between the two is what the window claims to have
gained, and `optimism` is how much a minimum out of `n_windows` windows gains
for nothing. Read one against the other: on the run shipped with the tests the
window is 0.082 closer to zero than the -0.236 of all 136 points used, against
an optimism of 0.049, so about half of what the window shows is the choice
flattering itself. A gain no larger than the optimism means the validation
does not really single out that part of the run.

`dev_at_epoch`, the single point at the adopted epoch, is reference only and
scatters by `sigma` (0.127 on that run), not by the standard error.

Nothing in the module is random: there is no seed and no sampling anywhere, so
the same checkpoint always gives the same epoch.

###### What `notes` may say

- *the adopted window sits in a higher-loss part of the run*: the mean loss of
  the window is above the median loss of the points used. The epoch is **not**
  moved -- the loss is not what this rule optimises -- but it is worth looking
  at the force field before shipping it.
- *the smoothed loss climbs back above ...*: the loss rose again after the
  burn-in. Those points are kept anyway so that the range stays contiguous.
- *`burn_in=N` keeps ... point(s) from before ...*: the burn-in you asked for
  is in front of the one the loss would have set, so part of the range used
  comes from a run that had not converged yet.
- *... is few* / *... is many*: the window hit its lower (5) or upper (35)
  limit, so the score is noisier, or the smoothing relatively weaker, than the
  rule intends.
- *the best window is the first or the last full window of the run*: the
  deviation may still be moving there. The `(w - 1) // 2` points at the start
  and the `w // 2` at the end can never be adopted, by construction.
- *no gt found ...*: the deviation comes from `validation_dev_history` and is
  in the unit that `metric` gives.
- *some validation points are not resampled epochs*: they are not out of
  sample; check the validation settings.

`select_epoch` needs a `monitor` (`sample_{i}/{entry}`) only when the run
validates more than one entry; with a single one it is found. It raises
`ValueError` rather than falling back quietly when fewer than ten points are
left after the burn-in. `burn_in=EPOCH` (`--burn-in`) replaces the automatic
burn-in by "keep the points after this epoch" and `window=N` (`--window`)
overrides the window; both are there to check how much the answer moves, and
the defaults are what the rule is validated with.

## Target history

Besides the loss, the trainer keeps what the force field of every epoch gives
for the targets themselves: the reweighted density, cell lengths, RDF and ADF
curves the loss is computed from. They are appended to
`trainer.target_history`, one record per epoch, and saved in the checkpoint as
`target_history`, next to `target_gt`:

```python
import pickle

with open("train_state_ff_opt.pkl", "rb") as f:
    state = pickle.load(f)

state["target_gt"]   # the references, one dict per replica
history = state["target_history"]
epochs = [record["epoch"] for record in history]
rho = [record["sample_0/density_gcm3"] for record in history]
rdf_last = history[-1]["sample_0/rdf/Li-O"]   # the reweighted curve
```

A record carries `epoch` and `ffxml`, the force field whose parameters the
loss of that epoch was measured with (the file rendered at the end of the
previous epoch, or the one the run started from for epoch 0), `loss`, and per
replica, keyed `sample_{i}/...`: the replica's own `loss`, its effective sample
sizes `neff` (keyed by state name, None when the estimate failed), `resampled`,
whether its frames were freshly sampled for this epoch, and the reweighted
targets, a scalar as `sample_{i}/{target}` and a distribution as
`sample_{i}/{target}/{kind}`. How much of that is kept is chosen with the
`target_log` argument of `ThermodynamicTrainer`:

| `target_log` | Recorded per epoch |
| --- | --- |
| `"none"` | Nothing. |
| `"low"` | `epoch`, `ffxml`, the losses, `neff`, `resampled` and the reweighted scalar targets. |
| `"medium"` (default) | `"low"` plus the reweighted RDF and ADF curves, one per kind. |
| `"all"` | `"medium"` plus the per-frame values every target was reweighted from, under `sample_{i}/frames/...`, recorded for a replica in the epoch its frames were resampled and left out until the next resampling. |

```python
trainer = ThermodynamicTrainer(..., target_log="all")
```

`"all"` adds one curve per frame at every resampling, so the checkpoint grows
by frames × bins per distribution each time; it is meant for a run one wants
to re-analyse offline. The history is restored by `from_checkpoint`, and
passing `target_log` there changes the mode for the continued run.

## Usage Example
### 1. Parameter optimization
```python
from imolcraft.trainer import ThermodynamicTrainer
from imolcraft.trainer.loss import loss_thermodynamicperturbation
from imolcraft.trainer.dmff_utils import neutralize
from functools import partial
import jax.numpy as jnp

# Define loss function
lossfn = partial(loss_thermodynamicperturbation, 
                 losstype_distribfn="wrightfactor")

# Initialize trainer
trainer = ThermodynamicTrainer(
    ffxml_list=["BF4_bond.xml", "SL.xml", "Li.xml"],
    nums_ffxml=[1, 1, 1],
    pdbfile="supercell_bonds.pdb",
    loss_fn=lossfn,
    sampling_params=[{
        "init_structure": "supercell_bonds.pdb",
        "temperature_K": 300.0,
        "pressure_bar": 1.0,
        "rcut_nm": 0.8,
        "nonbondedmethod": "PME",
        "dt_fs": 1.0,
        "ensemble": "anisonpt",
        "relax_steps": 20000,
        "prod_steps": 100000,
        "nstxout": 1000,
        "neff": 50,
        "dispcorr": True,
        # Optional: heat to 500 K over 50000 steps, then cool back over 100000
        "anneal_T": [300.0, 500.0, 300.0],
        "anneal_steps": [50000, 100000],
    }],
    target_params=[{
        "density_gcm3": {"gt": 0.8, "weight": 0.01},
        "La_A":{...},
        "rdf": {...},
    }],
    opt_fftypes=["NonbondedForce/charge", 
                 "NonbondedForce/epsilon",
                 "NonbondedForce/sigma"],
    label="ff_opt",
    lr=1e-4
)

# If you use parser_dmffyaml,
# trainer = ThermodynamicTrainer(
#     ffxml_list=["BF4_bond.xml", "SL.xml", "Li.xml"],
#     nums_ffxml=[1, 1, 1],
#     pdbfile="supercell_bonds.pdb",
#     loss_fn=lossfn,
#     sampling_params=params["sampling"],
#     target_params=params["targets"],
#     validation_params=params["validation"],
#     opt_fftypes=["NonbondedForce/charge",
#                  "NonbondedForce/epsilon",
#                  "NonbondedForce/sigma"],
#     label="lbs_opt",
#     lr=1e-4
# )

# Optional: Define custom charge scaling with gradient and parameter modification
def grad_modify(grads):
    """Couple gradients between different ionic species for charge neutrality"""
    grads_Li = grads["NonbondedForce"]["charge"][20]
    total_grads_BF4 = jnp.sum(grads["NonbondedForce"]["charge"][0:4])
    scale_grads_BF4 = -1.0 * (grads_Li / total_grads_BF4)
    grads["NonbondedForce"]["charge"] = grads["NonbondedForce"]["charge"].at[0:4].set(
        grads["NonbondedForce"]["charge"][0:4] * scale_grads_BF4
    )
    return grads

def ffparams_modify(ffparams):
    """Maintain charge neutrality constraints"""
    ffparams = neutralize(ffparams, trainer.natoms_list,
                          target_lists=[[5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]],
                          target_charges=[0.0])
    return ffparams

# Register modification functions
trainer.add_modifyfn("after_grad", grad_modify)
trainer.add_modifyfn("after_update", ffparams_modify)

# Setup and train
trainer.setup()
trainer.fit(steps=100, checkpoint_frequency=10)
```

#### Sampling Parameters

`sampling_params` carries one block per replica. Only the settings that say
which state is being sampled are required, since guessing one would quietly fit
something else:

| Key | Meaning |
| --- | --- |
| `init_structure` | PDB file the replica starts from. |
| `temperature_K` | Temperature of the state. |
| `rcut_nm` | Nonbonded cutoff. |
| `nonbondedmethod` | `"PME"` or `"LJPME"`. |
| `ensemble` | One of `nve`, `nvt`, `isonpt`, `anisonpt`, `trinpt`. |
| `neff` | Effective sample count below which the replica is resampled. |

Everything else may be left out:

| Key | Left out |
| --- | --- |
| `software` | `openmm`. `gromacs` runs the replica with GROMACS instead (see below). |
| `pressure_bar` | Required for the NPT ensembles: it is the set point of the barostat and the pressure of the PV term of the reweighting. A fixed-volume replica may leave it out and gets no PV term. |
| `dispcorr` | No dispersion correction. |
| `dt_fs`, `nstxout`, `relax_steps`, `prod_steps` | `MDCalculator` uses its own defaults. |
| `useHbondConstraint`, `rigidWater` | Bonds to hydrogen are constrained (`True`); water is flexible (`False`). |
| `anneal_T`, `anneal_steps`, `anneal_interval` | No annealing. |

Each block becomes one `imolcraft.calculator.MDCalculator`, which hands the
run to `OpenMMCalculator` or `GMXCalculator` according to `software`. The
calculator names its settings exactly as the keys above are named, so a
sampling block needs no translation and the defaults of the second half live
in `MDCalculator.SETTINGS` rather than being restated here. `neff` is not a
setting of the MD and stays with the trainer.

```{note}
`parser_dmffyaml` (the YAML route used by the examples) applies defaults of its
own before the trainer sees the blocks: it requires `init_structure`,
`relax_steps` and `prod_steps`, and fills in `dt_fs: 1.0`, `ensemble: nvt`,
`temperature_K: 300`, `nstxout: 100`, `rcut_nm: 1.2`, `nonbondedmethod: PME`
and `dispcorr: false`. It also writes the parsed file next to the input as
`<name>_parsed.yaml`.

A key it does not know is reported with a warning, together with the key that
was probably meant, in the `sampling` section, in every target and validation
block and at the top level of the file:

    UserWarning: Unknown keys in the sampling section: 'temprature_K' (did you mean 'temperature_K'?).

`device`, `md_log` and `md_logfile` are reported as well when they appear in
the `sampling` section: the trainer takes them as arguments and does not read
them from the file. A sampling block handed to the trainer as a Python dict
is not checked.
```

#### Checks before the first MD

`setup()` checks the settings below before it starts the first MD, so that a
mistake in one of them costs seconds instead of one sampling; a `SumTrainer`
runs the same checks for both of its trainers before either samples. The
errors of these checks name the block or the setting they are about, e.g.
`target rdf: Li-O: elem2 = 'Ox' matches no atom of vs_supercell.pdb, whose
elements are B, F, Li, O, S.` They are a `ValueError`, a `KeyError` for a key
a block lacks, or the `OSError` of a file that cannot be read: a built-in one
(`FileNotFoundError`, `IsADirectoryError`, `PermissionError`, ...) keeps its
type, any other comes out as `OSError` with the original as its cause.

The tables are what is checked, not everything that can stop a run after its
MD: what depends on the trajectory, such as how many frames an MSD fit is left
with or whether any triplet lies within the cutoffs of an ADF, cannot be told
beforehand. A run that went through with a correct fit before these checks
existed still does.

The checks read target and validation blocks made of plain data, as a YAML
file or plain dicts give them: dicts, lists, tuples, strings, numbers,
booleans, None, NumPy numbers and arrays, paths, and what else a YAML file can
hold (dates, binary data, sets). A block that holds anything else - an open
file, an iterator, an object of a class of your own, a dict subclass - is left
unchecked for the analysis, and so are the blocks of several replicas handed
over in anything but a list or a tuple. A warning that your own filter turns
into an error is passed on as the warning it is.

| Checked | Raises |
| --- | --- |
| `device` is an OpenMM platform of the installation. The energies the reweighting starts from are computed with OpenMM on it whichever software samples, so `software: gromacs` on a GPU needs `CUDA` or `OpenCL` as well, not `GPU`. | `ValueError` |
| Every target, every pair or triplet under `rdf` / `adf` and every validation block is a mapping of settings, not None, a number or a list, and has the keys its property takes, also when it was handed to the trainer as a dict and not read by `parser_dmffyaml`. | `ValueError`, `KeyError` |
| `weight` of every target and `gt` of a scalar target are numbers. | `ValueError` |
| `rcut12_A` and `dr_A` of an `rdf` block are finite numbers with `0 < dr_A <= rcut12_A`; `rcut12_A` and `rcut23_A` of an `adf` block are numbers above zero. A string such as `"2.0"` is not a number here. | `ValueError` |
| The `gt` of an `rdf` / `adf` block given as the path of a file can be read; under a validation block it also has as many bins as the analysis gives, `int(rcut12_A / dr_A)` for an RDF and 180 for an ADF. A `gt` given as lines is not read ahead. | `OSError` (`FileNotFoundError`, `IsADirectoryError`, ...), `ValueError` |
| `elem1`, `elem2` and `elem3` of an `adf` block each match an atom of the structure. | `ValueError` |
| `select` of a `dself_cm2s` block is a selection MDAnalysis can read and matches an atom; `msd_type` is valid, and so is a `fit_range` given as a list or a tuple; `start`, `stop` and `step`, where given, are integers, `step` not zero. | `ValueError` |
| The `metric` of a validation block is valid where the block is scored, and the `gt` of a scalar one is not zero under a metric that divides by it (`relerr`, `absrelerr`, `sqrelerr`). | `ValueError` |

Four more are checked when the loss function is
`loss_thermodynamicperturbation`, as it is or preset with `functools.partial`.
With each of them the standard loss is NaN or Inf, which makes every step a
random one, or wrong, or fails when it is first evaluated, after the first MD:

| Checked for the standard loss | Raises |
| --- | --- |
| `weight` is finite, and the `gt` of a scalar target finite and not zero. | `ValueError` |
| The `gt` file of an `rdf` / `adf` target has as many bins as the analysis gives. | `ValueError` |
| `elem1` and `elem2` of an `rdf` target each match an atom; the RDF is NaN in every frame otherwise. | `ValueError` |
| A preset `losstype_distribfn` is `"wrightfactor"` or `"jsdivergence"` when the replica has a block under `rdf` or `adf`. | `ValueError` |

A loss function of your own, a lambda around the standard one included, is
handed its targets unjudged in these four respects, since it may make
something else of them; an unknown `losstype_distribfn` then raises when the
loss is first evaluated, after the first MD.

Two cases a run goes through with are reported with a `UserWarning`: an `rdf`
block naming an element the structure lacks where that is not refused (a
validation block, whose record is NaN while the fit is untouched, or a target
of a loss function of your own), and a `select` that matches nothing in the
starting structure but asks MDAnalysis for a position (`prop z > 20`,
`around 3 element O`), since it may match in the trajectory.

What the trainer refuses when it is built is not one of these checks and is
as it was, with Python's own message: the `gt` of a scalar validation block
that is not a number (`could not convert string to float`) and a validation
block that gives a `gt` and no `property` (`KeyError: 'property'`). Two things
are reported
with a `UserWarning` there: an entry of `opt_fftypes` that is not the name of
a parameter, under which nothing is optimized, and a key of `param_floors`
that is not one. The names are those of the parameter tree, `Force/parameter`
(`NonbondedForce/sigma`); a force alone (`NonbondedForce`) names no parameter.

#### Choosing the MD Software

`software` names the program that samples the replica, with the same
lower-case literal names the QM `software` of the crafter uses (`psi4`,
`g16`): `openmm` (default) or `gromacs`. Anything else, `GROMACS` included,
is refused with `Unknown software`. The choice is per replica and is
recorded in the checkpoint with the other MD settings, so a restart samples
with the same program.

```yaml
sampling:
  - init_structure: supercell.pdb
    software: gromacs
    ensemble: isonpt
    temperature_K: 300.0
    pressure_bar: 1.0
    rcut_nm: 1.2
    nonbondedmethod: PME
    neff: 100
    relax_steps: 20000      # required by parser_dmffyaml
    prod_steps: 100000
    ntomp: 8
```

Both programs read the same keys (`rcut_nm`, `temperature_K`, `dt_fs`,
`ensemble`, `pressure_bar`, `anneal_T`, ...), in the same units. GROMACS adds
its own (`compressibility_bar`, `tau_t_ps`, `tau_p_ps`, `tcoupl`, `pcoupl`,
`relax_pcoupl`, `min_steps`, `emtol`, `gmx_bin`, `mpi_command`, `ntmpi`, `ntomp`, `maxwarn`,
`mdp_templates`, `mdp_extra`, `workdir`; see `GMXCalculator`), while
`anneal_interval` and `rigidWater` mean something to OpenMM only.
`imolcraft.calculator.SOFTWARE_SETTINGS` lists which key belongs to which. A
key of the other program is dropped when it holds its default value, so an
OpenMM block that spells out `anneal_interval: 100` runs under GROMACS as it
is, and refused with a `ValueError` otherwise, so `ntomp: 8` under OpenMM
does not go unnoticed.

The trainer's `device` is the OpenMM platform name for `openmm`; for
`gromacs` anything but `CPU` asks `mdrun` for the GPU (`-nb gpu`). A force
field that places virtual sites (`average2`, `average3`, `outOfPlane`) is
sampled with GROMACS as well: the exporter writes them as
`[ virtual_sites2 ]` / `[ virtual_sites3 ]` with OpenMM's exclusions.
`localCoords` sites are refused when the run exports the topology.

#### Restarting from a Checkpoint

A checkpoint records the complete recipe of every replica's MD, defaults
filled in, alongside the arguments the trainer was built with. Restarting
therefore needs nothing but the checkpoint:

```python
trainer = ThermodynamicTrainer.from_checkpoint("train_state_ff_opt.pkl")
trainer.fit(500, 2)
```

`from_checkpoint` runs `setup()` itself, so the returned trainer samples the
restored force field and is ready to fit. Pass `setup=False` to get it back
without running the MD. Any argument given overrides what the checkpoint says,
which is how a run is resumed with a different learning rate or on a different
device.

Two things cannot be recorded and have to be supplied again:

- a `loss_fn` written as a lambda, since it cannot be pickled. It is stored as
  None and `from_checkpoint` then asks for it. A `partial` of a module-level
  loss, as in the example above, is recorded fine.
- anything registered with `add_modifyfn`, which has to be registered again
  after the restart.

The MD is rebuilt from the recorded recipe rather than re-derived from
`sampling_params`, so a default that changed since the checkpoint was written
cannot silently change what gets sampled. Passing `sampling_params` replaces the
recorded recipe as a whole: give complete blocks, since an optional key left out
takes its default and not the recorded value.

#### Simulated Annealing

Each replica may walk its thermostat through an arbitrary temperature schedule
before the relaxation at `temperature_K` begins. Two sampling keys describe it:

| Key | Meaning |
| --- | --- |
| `anneal_T` | Temperature corners of the schedule, in kelvin. |
| `anneal_steps` | MD steps spent on each leg between them, so one entry fewer than `anneal_T`. |
| `anneal_interval` | How often, in MD steps, the set point is refreshed along a leg (default 100). |

`anneal_T: [300, 500, 300]` with `anneal_steps: [50000, 100000]` heats from
300 K to 500 K over 50000 steps and cools back over 100000. The set point moves
linearly along each leg and lands exactly on the corner, so the ramp reads as
continuous rather than as a handful of jumps. Leaving `anneal_T` or
`anneal_steps` out, or setting either to `null`, skips the annealing entirely.
Both are sequences, a list in the YAML or a list or tuple from Python: a ramp
needs a temperature to start from and one to end at, so a bare number is
rejected rather than read as a one-leg schedule.

The schedule is per replica, so a multi-state fit can anneal each state
differently, and it is recorded in the checkpoint alongside the other sampling
settings.

#### MD Logging

The MD of every replica reports its progress and per-step state data through
one destination, chosen with the `md_log` argument of `ThermodynamicTrainer`:

| `md_log` | Destination |
| --- | --- |
| `"stdout"` | The terminal (default). |
| `"file"` | `md_logfile`, or `mdlogs/{label}_sample_{i}.log` (named after the trajectory) when that is left out, giving one file per replica. |
| `"none"` | Nothing is written and no reporter is attached at all. |

```python
trainer = ThermodynamicTrainer(..., md_log="file")
```

Passing an explicit `md_logfile` makes every replica share, and overwrite, that
one file; leave it out to keep the per-replica default.

#### Gradient and Parameter Modification Functions

The example above demonstrates two key custom modification functions that enable advanced charge scaling strategies:

**`grad_modify(grads)` - Gradient modification for charge coupling**

This function is called after computing gradients but before parameter updates. It couples gradients between different ionic species to maintain charge relationships:

- **Input**: Dictionary of gradients with structure `grads["NonbondedForce"]["charge"][atom_index]`
- **Operation**: 
  - Extract gradient of Li charge at atom index 20
  - Sum gradients for all BF₄⁻ atoms (indices 0:4)
  - Compute scaling factor to ensure opposite charge changes (e.g., Li⁺ increases → BF₄⁻ decreases proportionally)
  - Apply scaled gradients back to BF₄ atoms
- **Purpose**: Ensures charge neutrality is maintained during optimization while allowing independent scaling of cation vs. anion charges

**`ffparams_modify(ffparams)` - Parameter modification with hard constraints**

This function is called after parameter updates to enforce chemical constraints:

- **Input**: Dictionary of force field parameters
- **Operation**: Uses `neutralize()` utility to restore net charge constraints
  - `target_lists`: List of atom indices for each constraint group (e.g., all BF₄ atoms)
  - `target_charges`: Target net charge for each group (e.g., `0.0` for the neutral solvent above, or `-0.8` for a scaled BF₄⁻ as in `examples/trainer/LiSLBF4/ff_fit.py`)
- **Purpose**: Ensures that any numerical drift from charge updates is corrected, maintaining chemical validity

**Lower bounds on the parameters**

A Lennard-Jones sigma divides a distance and a negative epsilon turns the
well into a barrier, so after every step the trainer puts a parameter that
fell below its bound back to the value it held before the step -- not onto
the bound, where a switched-off site has no gradient to climb back with. Each
correction prints a line; a run full of them means `lr` or `clip` is too large:

```
Warning: NonbondedForce/sigma was pushed below 0.001 in 2 place(s), the lowest to -0.00417. Held at the values of the previous step. Repeated warnings mean lr or clip is too large for this parameter.
```

The bounds are the `param_floors` argument, keyed like `opt_fftypes`:

| `param_floors` | Effect |
| --- | --- |
| omitted (`None`) | `imolcraft.trainer.base.DEFAULT_PARAM_FLOORS`: `NonbondedForce/sigma` at `1e-3` nm, `NonbondedForce/epsilon` at `0` kJ/mol. |
| `{}` | Nothing is bounded. |
| `{"NonbondedForce/sigma": 0.05, "HarmonicBondForce/k": 0.0}` | Exactly these, replacing the defaults. |

```python
trainer = ThermodynamicTrainer(..., param_floors={"NonbondedForce/sigma": 0.05})
```

A bound naming a force the field does not carry is ignored, with a warning
when it is one you wrote rather than a default; charges and
torsion force constants are deliberately not bounded. The correction runs
*before* the `"after_update"` hook below, which keeps the last word, and every
checkpoint records the bounds it was given.

A bound cannot catch a NaN (`NaN < 1e-3` is `False`), so the step guards
itself twice more: non-finite gradients take the same random perturbation a
NaN loss does, and a parameter that comes out NaN or Inf after the update is
put back to its previous value before the bounds are applied. The best force
field (`best_params`, `<label>_best.xml`) is tracked over the finite losses
only, so a NaN epoch does not freeze it.

**`trainer.add_modifyfn(hook_point, function)` - API for registering modifications**

This method registers custom modification functions at specific points in the optimization loop:

- **Hook points available**:
  - `"after_grad"`: Called after gradient computation, before parameter update (modify gradients)
  - `"after_update"`: Called after parameter update (enforce hard constraints)

- **Usage**:
  ```python
  trainer.add_modifyfn("after_grad", grad_modify)
  trainer.add_modifyfn("after_update", ffparams_modify)
  ```

- **One function per hook point**: registering a second function for the same hook point replaces the first, so combine several modifications into one function

This approach enables sophisticated parameter optimization strategies while maintaining chemical validity throughout training.

### 2. Results and restarts

Every `checkpoint_frequency` epochs the trainer writes `train_state_{label}.pkl`
(the complete state) and `chkpoint_{label}.xml` (the current force field).
Other outputs of a run:

| File | Content |
| --- | --- |
| `{label}.xml` | The input force fields merged into one file |
| `xmlfiles/epoch_{label}-{N}.xml` | Force field after epoch `N` |
| `{label}_best.xml` | Force field of the smallest finite loss (`best_epoch`, `best_params`, `best_loss`) |
| `xtcfiles/{label}_sample_{i}.xtc` | Trajectory of replica `i` (GROMACS files go under `gmxfiles/`) |
| `{label}_learning_curve.png` | Learning curve (also `logy_` and `logylogx_` variants) |
| `sample_{label}_{i}.png` | Predicted against reference properties of replica `i` |

For example, the training curve can be plotted from the checkpoint:

```python
import pickle
import matplotlib.pyplot as plt

with open("train_state_2rdf_1adf.pkl", mode="rb") as f:
    state = pickle.load(f)

plt.plot(state["epochs"], state["losses"])
plt.xlabel("Epochs")
plt.ylabel("Loss")
```

To continue a run, only the checkpoint and the hooks are needed (see
*Restarting from a Checkpoint* above). `from_checkpoint` already runs
`setup()`, so do not call it again:

```python
from functools import partial
from imolcraft.trainer import ThermodynamicTrainer
from imolcraft.trainer.loss import loss_thermodynamicperturbation

trainer = ThermodynamicTrainer.from_checkpoint(
    "train_state_lbs_opt.pkl",
    lr=5e-5,                     # optional overrides
    setup=False,                 # register the hooks before sampling
)
trainer.add_modifyfn("after_grad", grad_modify)
trainer.add_modifyfn("after_update", ffparams_modify)
trainer.setup()
trainer.fit(100, 2)
```

<!-- SumTrainer is not documented yet (niche tool). Uncomment to publish.

### 3. Combining trainers with `SumTrainer`

`imolcraft.trainer.base.SumTrainer` optimizes one parameter vector against the
weighted sum of two trainers' losses, for example a `ThermodynamicTrainer` and
a `DihedralTrainer`, or two thermodynamic fits of different systems:

```python
from imolcraft.trainer.base import SumTrainer

joint = SumTrainer(
    trainer_liquid, trainer_crystal,
    opt_fftypes=["NonbondedForce/charge", "NonbondedForce/sigma"],
    weight=[1.0, 0.5],
    lr=1e-4,
)
joint.setup()
joint.fit(100, 10)        # writes train_state_{label1}_{label2}.pkl
```

It takes the same `optimizer_algo`, `lr`, `clip`, `param_floors` and
`restart_xml` arguments as the trainers it combines, and
`SumTrainer.from_checkpoint(path, trainer1, trainer2)` restores it. Its
`setup()` sets up both sub-trainers, so call it once on the `SumTrainer` (also
after `from_checkpoint`) and not on the sub-trainers.
-->

## Advantages

1. **Thermodynamic Accuracy**: Directly optimizes force fields to match experimental or high-accuracy calculated properties
2. **Differentiability**: Full gradient information through DMFF enables efficient optimization with modern optimizers
3. **Symmetry-Aware Fitting**: Automatically respects molecular symmetry, reducing parameter space and improving transferability
4. **Optimal Charge Scaling**: Determines the optimal charge scaling factors for different molecule types (ions vs. neutral molecules) through gradient-based optimization
5. **Multi-State Efficiency**: MBAR reweighting avoids expensive re-simulation for each parameter change
6. **Adaptive Sampling**: Automatic resampling ensures robust convergence
7. **Specialized for Electrolytes**: Optimized for systems with strong electrostatic interactions via charge scaling method

## References

- X. Wang, L. Zhang,\* K. Yu,\*  *et al.* , "DMFF: An Open-Source Automatic Differentiable Platform for Molecular Force Field Development." *J. Chem. Theory and Comput.*, 19(17), 5897-5909 (2023). doi: [10.1021/acs.jctc.2c01297](https://doi.org/10.1021/acs.jctc.2c01297)
