# Changelog

All notable changes to iMolCRAFT are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Versions follow `0.MINOR.PATCH`: a release that breaks compatibility in any
way — a renamed or retired YAML key, a moved import path, a changed argument
name, a default that changes results, a new shape for a saved pickle, a
feature switched off — moves the minor number. A release of nothing but bug
fixes and backwards-compatible additions moves the patch number.

## [Unreleased]

### Changed

- **`fit()` always saves its last epoch.** Checkpoints were written only at
  the multiples of `checkpoint_frequency`, so `fit(250)` with the default of
  100 left epochs 201 to 249 out. A `checkpoint_frequency` that is not a whole
  number of 1 or more raises `ValueError` before the first epoch.
- A checkpoint is written to `<name>.tmp` files that replace the previous one
  when they are complete, so a run that dies while it saves no longer leaves
  a truncated checkpoint.
- A trainer restored with `from_checkpoint` goes on with the epoch after the
  one saved. It used to run that number a second time, which shifted the
  numbers of the histories and of `xmlfiles/epoch_{label}-{N}.xml` by one, and
  with them the epochs at which a `DihedralTrainer` relaxes its scans.
- **A failed external program stops the run.** Gaussian (the dihedral and
  distance scans and the ESP of RESP), antechamber (GAFF atom types and
  AM1-BCC), parmchk2 and Psi4 are now started through
  `imolcraft.external.run_shell`, which raises a `RuntimeError` with the
  command and the end of what the program printed when the exit code is not
  zero (Gaussian prints into its log, which the command names).
  The exit code used to be ignored for all but Psi4, so the failure surfaced
  later as an output file that was missing or could not be read; a failed
  dihedral scan returned `None` for its angles and energies instead of
  raising. The log of a scan that stopped half way stays on disk, though
  `load_g16scan` may not be able to read it.
  RESP keeps retrying antechamber until the mol2 is written, and packmol is
  judged by the box it writes rather than by its exit code, as before. Both
  now remove the file an earlier run left under the same name first: it
  used to be taken for the result of a run that failed, so that RESP could
  return the charges, and `pdb2packmol` the box, of the earlier run.
  Interrupting a run kills the program it started.
- `load_g16scan` no longer rewrites the log it reads. The version banner some
  builds of Gaussian print is adjusted for cclib in memory, and the file stays
  as Gaussian wrote it, which `reuse=True` (below) depends on.
- **Some wrong trainer settings are found before the first MD.**
  `ThermodynamicTrainer.setup()` checks the settings listed at the end of
  this entry before it samples anything, and `SumTrainer.setup()` runs the
  same checks for both of its trainers before either samples. A mistake in
  one of them used to stop the run only after its first MD, or to make the
  loss NaN, Inf or wrong. The list is what is checked, not everything that
  can stop a run after its MD, and a run that went through with a correct
  fit still does. A warning the caller's filter turns into an error is passed
  on as the warning it is. The errors of these checks name the block or the
  setting they are about
  (`target rdf: Li-O: elem2 = 'Ox' matches no atom of vs_supercell.pdb, whose
  elements are B, F, Li, O, S.`) and are a `ValueError`, a `KeyError` for a
  key a block lacks, or the `OSError` of a file that cannot be read: a
  built-in one (`FileNotFoundError`, `IsADirectoryError`, `PermissionError`,
  ...) keeps its type, any other comes out as `OSError` with the original
  as its cause.
  What the trainer refuses when it is built is not one of these checks and
  is as before, with Python's own message: the `gt` of a scalar validation
  block that is not a number (`could not convert string to float`) and a
  validation block that gives a `gt` and no `property` (`KeyError:
  'property'`).
  `loss_thermodynamicperturbation` itself now raises a `ValueError` for a
  `losstype_distribfn` it does not know, where every `rdf` and `adf` target
  used to count as zero; a run with no block under `rdf` or `adf` is
  unaffected.
  Four things are reported with a `UserWarning`, since a run goes through
  with them. `setup()` reports an `rdf` block naming an element the
  structure lacks where that is not refused (a validation block, or a target
  of a loss function of one's own), and a `select` that reads the
  coordinates and matches nothing in the starting structure, which may match
  in the trajectory. Building a trainer reports an entry of `opt_fftypes`
  that is not the name of a parameter, under which nothing is optimized
  (`NonbondedForce` instead of `NonbondedForce/sigma`, or a misspelled
  name), and a key of `param_floors` that is not one, which bounds nothing.
  `OpenMMCalculator` (and `MDCalculator` with `software: openmm`) refuses an
  unknown `nonbondedmethod` or `md_log` when it is built, as `GMXCalculator`
  does, instead of when it is run. `mse_energy` raises a
  `NotImplementedError` for `weight_scheme="nonboltzmann"` in place of the
  `UnboundLocalError` it ran into.
  Checked by `setup()` before the first MD, for blocks that came out of
  `parser_dmffyaml` and for blocks handed to the trainer as dicts alike:
  - `device` is an OpenMM platform of the installation, which a run with
    `software: gromacs` found out only when the reweighting asked OpenMM for
    it;
  - a target, a pair or triplet under `rdf` / `adf` and a validation block
    are mappings of settings, not None, a number or a list, and have the
    keys their property takes;
  - `weight` of a target and `gt` of a scalar target are numbers;
  - `rcut12_A` and `dr_A` of an `rdf` block are finite numbers with
    `0 < dr_A <= rcut12_A`, and `rcut12_A` and `rcut23_A` of an `adf` block
    are numbers above zero;
  - the `gt` of an `rdf` / `adf` block that is the path of a file can be
    read, and under a validation block holds as many bins as the analysis
    gives; a `gt` given as lines is not read ahead;
  - `elem1` to `elem3` of an `adf` block match an atom of the structure;
  - `select` of a `dself_cm2s` block is a selection MDAnalysis can read that
    matches an atom, `msd_type` is valid and so is a `fit_range` given as a
    list or a tuple, and `start`, `stop` and `step`, where given, are
    integers with a `step` other than zero;
  - the `metric` of a validation block is valid where it is read, and the
    `gt` of a scalar one is not zero under a metric that divides by it;
  - with `loss_thermodynamicperturbation` as the loss function, as it is or
    preset with `functools.partial`: `weight` is finite and the `gt` of a
    scalar target finite and not zero, the `gt` file of an `rdf` / `adf`
    target holds as many bins as the analysis gives, `elem1` and `elem2` of
    an `rdf` target match an atom (its RDF is NaN in every frame otherwise),
    and a preset `losstype_distribfn` names a loss when there is a block
    under `rdf` or `adf`. With each of these the standard loss was NaN or
    Inf, which makes every step a random one, or wrong, or failed when it
    was first evaluated; a loss function of one's own is handed its targets
    unjudged in these respects.

### Added

- **Finished QM scans can be reused.** `DihedralCalculator.do_qmscan`,
  `DistanceCalculator.do_qmscan` and `Crafter.get_dihedral_qm` take `reuse`,
  False by default. With `reuse=True` a Gaussian job that already ran to its
  end with the very same input is read from its log instead of being started
  again, so a script the queue killed part way through its scans picks up
  where it stopped. A job that ends normally now leaves a record next to its
  log, `<label>.log.record`, whatever `reuse` says: the digests of the input
  it ran and of the log. A log is reused only if both still match; a changed
  level of theory or geometry, a log that did not end with a whole `Normal
  termination` line, a log that was replaced or edited since and a log
  without a record are run. An input that reads another file (a checkpoint
  through `guess=read`) is not determined by its text alone and should not be
  reused, nor should one of several `--Link1--` steps, and two processes must
  not run the same label in the same directory at once. The single point
  behind RESP and the geometry optimizations are not covered and run every
  time.
- A program that is not on `PATH` is reported with a `FileNotFoundError`
  before anything is started, saying what needs it and where it comes from
  (`g16 not found on PATH, needed for software: g16 and the QM dihedral /
  distance scans. Gaussian 16 is not part of the conda environment: ...`). It
  used to show up as an empty log that failed to parse, or as
  `Psi4 optimization failed with exit code 32512`.
- `python -m imolcraft.external` lists the external programs (antechamber,
  parmchk2, packmol, psi4, gmx, g16) with the path each was found at, or what
  needs it when it is missing.
- `pdb2packmol` warns when packmol could not satisfy its distance tolerance
  (`ENDED WITHOUT PERFECT PACKING`). The box it wrote is still used, as it
  was, but no longer without a word. A packmol run that writes no box at all
  raises a `RuntimeError` instead of failing on the missing file. The output
  of packmol is printed while it runs, as before, now through Python's
  standard output.
- **A liquid box can be built again.** packmol was run with a seed drawn
  anew for every box, so no box could be reproduced. `structure.seed` in the
  `Crafter` YAML file of a liquid, or the `seed` argument of `pdb2packmol`,
  sets the seed: an integer from 0 to 2147483647, checked when the file is
  loaded (`-1`, packmol's "seed from the clock", is refused). The same seed,
  PDB files, numbers, cell and packmol version give the same `supercell.pdb`.
  Without it a seed is drawn as before. `packmol seed: ...` is printed in both
  cases, so the box of a finished run can be rebuilt from its output. For the
  second `build()` of one `Crafter` to give that box too, `pdb2packmol` no
  longer writes the cell it rescaled (`fixed_property: density` with
  `priority_property: cell`) back into the list it was given: the second box
  used to be derived from the first one's cell and could hold fewer molecules.
- **Misspelled YAML keys are reported.** A key nothing reads used to be taken
  for an absent one, so a misspelled setting ran with its default without a
  word. `parser_dmffyaml` now warns about such keys in the `sampling`
  section, in every target and validation block and at the top level of the
  file, and `Crafter` in its `charge`, `forcefield` and `structure` sections
  and, with `software: psi4`, in `geoopt`; the warning names the key that was
  probably meant. `device`, `md_log` or `md_logfile` in a `sampling` section
  (the trainer takes them as arguments) are reported the same way. These are
  `UserWarning`s: no file is refused for a key nothing reads.
- **`Crafter` checks its settings when the YAML file is read**, before any QM
  runs. A value the step that reads it cannot work with raises a `ValueError`
  that names the key and the values it takes: an unknown `geoopt.software`,
  `charge.type`, `forcefield.fftype` or `structure.type`, `am1bcc` together
  with `psi4`, a charge scale that is not one number, a `repeat` that is
  neither a positive integer nor three of them and, for a liquid, an unknown
  word for `fixed_property` or `priority_property`, a `molecules` that holds
  no file, a `nmols` without a positive whole number for each of them, and a
  `cell_A` or `density_kgm3` its pair of properties reads and cannot work
  with. A `structure` without its `cif`, or without `molecules` or `nmols`,
  raises a `KeyError`. These used to surface after the geometry optimizations
  (the `charge` settings) or in `build()`, after the charge fits as well.

  A setting that works, but probably not as it was meant, or that only one
  of the steps needs, is read with a `UserWarning`: a `charge.software` other
  than `psi4` or `g16` where RESP is fitted (Gaussian is run, as for every
  name but `psi4`; for `am1bcc` antechamber alone is run, whatever the
  software, and nothing is said); a `geoopt` section without `software`, a
  `forcefield` section without `fftype` and a liquid without the `cell_A` or
  `density_kgm3` its pair reads (one call of `prep()` or `build()` needs
  them, another does not); an `iontype` that is neither a bundled name nor a
  file (it is read for a monatomic ion only); more entries in `nmols` than in
  `molecules`; a mapping in the place of the list of `nmols` (read by index)
  or of `molecules` (read for its keys); a `cell_A` of three lengths and
  three angles that are not 90 degrees (packmol packs the rectangular box of
  the lengths); and `cell` / `cell` or `density` / `density` for
  `fixed_property` / `priority_property`, which are not implemented and pack
  the numbers of `nmols` into `cell_A` as they stand. `build()` now reads
  `nmols` as `prep()` does, by index and with `int`, so that `10.0`, `"10"`
  and, where the numbers are derived, a mapping give a box instead of
  stopping in `math.gcd`. Only the files of the `structure.type` are looked
  up: a `cif` left in the section of a liquid used to be, and the `molecules`
  were then not looked for next to the YAML file.

  Four kinds of file that ran before are known to be refused: one with a
  YAML boolean in the place of a number (`charge_scale_ion: false` scaled the
  charge of every ion to zero, and `true` counted as 1, as a number of
  molecules, a repetition, a density or an angle of the cell as well) or
  with a charge scale of `.inf` or `.nan`; one that built an empty system or
  atoms on top of each other, with a `repeat` of zero or of more than three
  numbers or with an empty `molecules`; one with a value its step could
  never work with whose step was never run, such as an unknown
  `geoopt.software` with `prep(do_opt=False)`, or a wrong `fftype`, `repeat`
  or number of molecules in a file that was handed to `prep()` alone; and
  one with a list in the place of a charge scale (`charge_scale_ion: [0.8]`,
  which NumPy stretched over the charge of a cation). A section that is not
  a mapping is not looked into, as before, and neither are settings put on a
  `Crafter` by hand. A net charge that cannot be worked out is reported by
  `get_rdkitmol` with the molecule it belongs to, instead of `nc must be an
  integer, but got None`.
- `python -m imolcraft.config {crafter,trainer}` prints a commented template of
  the YAML file `Crafter` or `parser_dmffyaml` reads;
  `imolcraft.config.template(kind)` returns it as a string. The trainer
  template lists every key of the `sampling` section, the optional ones with
  the value they take when left out.

### Fixed

- `parser_dmffyaml` reports a missing `gt` or `weight` of an `rdf` / `adf`
  target when the file is parsed, as it does for a scalar target. It used to
  surface as a bare `KeyError` once the trainer was set up.
- `Crafter.get_dihedral_ff` works. Every call failed, since it handed no
  force field on. It is now `get_dihedral_ff(ffxml,
  keys=None, angles=None, ini_geom="QM")`; the `do_calc` argument is gone.
- `Crafter.get_dihedral_qm` scans a molecule with its net charge. It was left
  out, so that an ion failed with an RDKit error or could be scanned as a
  neutral molecule. The first scan of a molecule without a net charge still takes
  it for neutral, now with a warning. When the net charge has changed since the last scan, the
  scans of the old charge are dropped, also those restored from a pickle.
- `DihedralCalculator.do_ffscan` says so when the QM scan it is to take the
  geometries or angles from is missing, instead of raising an `IndexError` or
  scanning no angle.
- A trainer takes a list for `lr` next to one number for `clip`, and the
  other way round. A list for `lr` alone raised `TypeError`, and a list for
  `clip` alone was handed to the optimizer whole for every parameter type.
  A tuple is read as a list. A list of the wrong length still raises
  `ValueError`, which now names the argument at fault.
- `Crafter` names the sections its YAML file lacks instead of raising a bare
  `KeyError` for the first of them.
- **`DihedralTrainer` and `DistanceTrainer` fit the force field they write.**
  The XML files of a trainer carry the mean charge of equivalent atoms (same
  atom type and same initial charge). The `ThermodynamicTrainer` puts these
  means back into its parameters after every step; the two scan trainers did
  not, so each atom kept its own charge there and the loss was measured with
  charges that `{label}_best.xml` and `xmlfiles/loop_{label}-{epoch}.xml` do
  not hold. They now take the means after every step as well, which leaves
  the net charge as it is. **This changes the result of a fit that optimizes
  `NonbondedForce/charge`** on a molecule with equivalent atoms, also as a
  sub-trainer of a `SumTrainer`: the charges of equivalent atoms can no
  longer drift apart. A fit of other parameters is unaffected as long as the
  charges of equivalent atoms are equal: an `after_update` hook that sets
  the charge of only some of them has its values averaged as well. A
  checkpoint of a `DihedralTrainer` written before this is restored with
  the charges it holds, which are averaged at the end of the first step.
- **`{label}_best.xml` and `best_params` are the force field of the smallest
  loss.** The loss of an epoch is measured with the parameters the epoch
  starts from, and `fit()` took the snapshot after the update, so the file
  and `best_params` held the parameters one step later than `best_loss` and
  `best_epoch` say: those of `xmlfiles/epoch_{label}-{best_epoch + 1}.xml`.
  They are now the ones of `xmlfiles/epoch_{label}-{best_epoch}.xml`, or of
  the initial force field when `best_epoch` is 0, in a run that was not
  restarted. The trainers fitting a scan write no such files and are
  corrected alike. `best_loss` and `best_epoch` are unchanged. A checkpoint
  written before this keeps the `best_params` it holds until a smaller loss
  replaces them.
- The user manual (`docs/source`) and the README are brought in line with
  the code. The corrections that matter most when following the manual: the
  `sampling` section is a mapping, not a list, for GROMACS as well; the
  indices of the `grad_modify` example of the thermodynamic trainer left out
  one fluorine of BF4 (`0:4` for `0:5`); a restart needs the files the
  checkpoint points to, not the checkpoint alone; a GROMACS NPT replica
  without annealing needs `relax_pcoupl`; `do_ffscan` takes the QM angles by
  default and `ini_geom="QM"` ignores `angles`; a dihedral fit needs a QM
  scan for every entry of `scan_list`; `am1bcc` does not run Gaussian;
  `charge.params` needs both `method` and `basis` with Psi4; the `F` entry
  of `fsa_assign` is not used; the merged starting force field is
  `xmlfiles/<label>.xml`. New in the manual: the `IMOLCRAFT_GMX_*` environment
  variables, `imolcraft.io.exporter` in the API reference, and
  links to the examples no page mentioned.

### Removed

- `jax-md` from `env.yml` and `env_cuda.yml`. Neither iMolCRAFT nor DMFF
  imports it.

## [0.5.0] — 2026-12-31

This release breaks compatibility: an import is removed, the LAMMPS data
file changes and the Crafter assigns GAFF2 atom types for `gaff-2.x`, so it
moves the minor number.

### Changed

- `imolcraft.calculator`, `imolcraft.crafter`, `imolcraft.io` and
  `imolcraft.trainer` import a submodule when one of its names is first used
  instead of importing all of them up front, and `cclib` and the OpenFF
  toolkit are loaded by the functions that need them.
  `python -m imolcraft.trainer.selection` starts in a fraction of a second.
  Every public name is still importable from where it was. A star import
  (`from imolcraft.trainer import *`) no longer brings in the submodules
  themselves (`base`, `trainer`, `selection`, ...), which it did as a side
  effect; import them by name (`from imolcraft.trainer import base`). Names
  of other packages that happened to be importable from here, never meant as
  API, are gone: `cclib` from `imolcraft.calculator` and its `dihedral` and
  `psi4geoopt`, `Molecule` from `imolcraft.io` and its `mol2`, and `Molecule`,
  `Quantity` and `unit` from `imolcraft.crafter.ffxml`. Importing
  `imolcraft.crafter` or `imolcraft.trainer` still switches JAX to 64 bit, now
  through the environment variable `JAX_ENABLE_X64` if JAX is not loaded yet.
  Programs started from there inherit it, so JAX runs in 64 bit in them too.
  The molecules `gafftemplate2xml` takes are annotated as `Any`, no longer as
  the OpenFF `Molecule`.
- The LAMMPS exporter (`exporter(..., fmt="lmp")`) writes the data file
  straight from the OpenMM System instead of going through OpenFF Interchange.
  Terms with equal parameters now share one atom / bond / angle / dihedral /
  improper type, where every term used to get a type of its own, and atom
  types are also split by molecular species. Molecule IDs are bonded
  fragments. The title line names iMolCRAFT and its version, a rectangular box
  has no `xy xz yz` line, and without a CRYST1 record the default box of the
  system is written instead of a 100 Å cube. The input script is expected to
  use `units real`, `atom_style full`, `bond_style harmonic`,
  `angle_style harmonic`, `dihedral_style fourier` and `improper_style cvff`.
- The LAMMPS exporter refuses systems the data file cannot represent with a
  `NotImplementedError`: forces other than NonbondedForce, HarmonicBondForce,
  HarmonicAngleForce, PeriodicTorsionForce and CMMotionRemover, parameter
  offsets, virtual sites, constraints without a bond term, nonbonded
  exceptions between atoms more than three bonds apart, and exceptions that
  one `special_bonds` setting cannot reproduce, such as a pair-specific 1-4
  scaling or one outside the range from 0 to 1.
- The user manual (`docs/source`) is brought up to date with 0.4.3: the
  exporter is called with `fmt=`, the Crafter pages document `charge.params`,
  the valid `fixed_property` values and the files each step writes, the
  installation page names the `imc_cpu` / `imc_cuda` environments and the
  `docs` / `test` extras, the dihedral and thermodynamic trainer pages use the
  current signatures (`fit(steps, checkpoint_frequency)`, the restart through
  `from_checkpoint`), and the API reference gains
  `imolcraft.calculator.gmx` / `md` / `omm` and `imolcraft.provenance`. The
  overview figure is replaced.
- The exporter page of the manual describes the virtual sites the GROMACS
  exporter writes and the LAMMPS data file as it is written now: the styles
  it is meant for, how types and molecule IDs are assigned, and the systems
  that are refused.

### Added

- **Virtual sites under GROMACS.** The GROMACS exporter
  (`imolcraft.io.exporter(..., "gmx")`, and through it `GMXCalculator` and
  `software: gromacs`) now writes the virtual sites of the OpenMM System:
  `TwoParticleAverageSite` (`average2`) as `[ virtual_sites2 ]` funct 1,
  `ThreeParticleAverageSite` (`average3`) as `[ virtual_sites3 ]` funct 1
  and `OutOfPlaneSite` (`outOfPlane`) as `[ virtual_sites3 ]` funct 4. The
  sites are massless particles of their molecule (atom types `VS1`,
  `VS2`, ...), tied to their first particle by a `funct 5` connection, and
  every exception of the System that involves a site is listed in
  `[ exclusions ]` (the 1-4 ones also in `[ pairs ]`), because GROMACS does
  not derive exclusions for virtual sites as OpenMM does. Averaging weights
  must sum to one, as the trainer's weight update keeps them.
  `LocalCoordinatesSite` (`localCoords`) is refused with a `ValueError`.
  Single-point energy tests with charged sites (`gmx` marker) check the
  result against OpenMM, including SN (`average2`) and TIP5P water
  (`outOfPlane`) interleaved in one box.
- `imolcraft.io.exporter_lmp.write_lammps(topology, system, positions,
  filename)` writes a data file from in-memory OpenMM objects.
- `GMXCalculator` takes `relax_pcoupl`, the barostat of the relax stage only
  (None, the default, keeps `pcoupl` there). With the default
  `pcoupl: Parrinello-Rahman`, an NPT run without annealing stopped in the
  relax grompp: the stage starts from generated velocities, grompp warns that
  Parrinello-Rahman can be unstable from there, and `maxwarn: 0` makes that
  warning fatal. `relax_pcoupl: C-rescale` relaxes with a first-order
  barostat and keeps Parrinello-Rahman for production.

### Fixed

- `ThermodynamicTrainer.setup` keeps the optimizer state of a trainer restored
  with `from_checkpoint(..., setup=False)`. It was initialized again, so the
  run went on without its Adam momenta. `SumTrainer` was not affected.
  A recorded optimizer state that does not fit the optimizer of the restart,
  in its structure or in the shape of an entry (another `optimizer_algo`, other
  `opt_fftypes`, a force field with another number of parameters), is replaced
  by a new one instead of failing at the first step. A state that fits is kept,
  whatever the values of the parameters.
- `ThermodynamicTrainer.from_checkpoint` and `SumTrainer.from_checkpoint` keep
  the groups of equivalent atoms of the run. They were found again from the
  trained charges, so two groups of one atom type whose charges had come within
  0.001 e became one and stayed so for the rest of the run. The checkpoint of
  `SumTrainer` (`train_state_{label}.pkl`) gains the key `rescharges` for this,
  as that of `ThermodynamicTrainer` already had. A checkpoint written without
  it is still read; its groups are found from the charges as before.
- `ThermodynamicTrainer` evaluates the energy in the same way after a restart
  and for a list of sampling blocks as for a single block, without `jax.jit`
  around the potential. On a GPU the jitted energies scattered by about
  1.4 kJ/mol per frame against the plain ones and against OpenMM, and a
  restarted run had fewer effective samples than before the restart.
- Virtual-site weights are no longer exchanged between molecules when the
  force field is written back to XML. DMFF kept them in the order in which the
  molecules first appear in the box, iMolCRAFT writes them in the order of the
  XML, so a box listing the molecules in another order than the XML got the
  weights of one molecule on the sites of another, even with weights that are
  not optimized. Needs the DMFF version that stores them in XML order; the
  conda environment has to be updated. Runs with several molecules carrying
  virtual sites of one type should be checked: the weights in the XML of the
  last epoch must agree with the initial ones where they were not optimized.
  Do not resume a checkpoint of an affected run: the optimizer state has the
  old order. Checkpoints of runs with the same order in box and XML are fine.
- `SumTrainer` keeps `VirtualSite` in its joint parameters (same DMFF version).
- The Crafter gives molecules GAFF2 atom types when `fftype` is `gaff-2.x`.
  `antechamber` was called with `-at 2`, which it silently reads as GAFF1, so
  GAFF1 types were looked up in the GAFF2 parameter file. **Force fields
  generated for some molecules change**: secondary amides, secondary amines
  and urea get their own nitrogen types (`ns`, `n7`, `nt`) with different
  Lennard-Jones parameters. With `gaff-2.11`, sulfolane and ethylene carbonate
  only have their ring carbons renamed from `c3` to `c5`, with the same
  parameters; BF4, PF6, FSA, TFSA, DMC, monoglyme and succinonitrile do not
  change. `gaff-1.x` is not affected.
- The Crafter uses the geometry Gaussian optimized when `geoopt.software` is
  `g16`. It kept the input geometry with the optimized energy, so partial
  charges and QM dihedral scans started from the structure before the
  optimization. **Charges of such force fields can change.** Conformers that reused
  the result of a similar one, and `software: psi4`, were right.
- `DihedralCalculator.do_ffscan` with `ini_geom="FF"` scans every dihedral at
  the angles of its own QM scan. With `angles="QM"` or `None`, one call over
  several dihedrals took the angles of the first for all of them.
  `DihedralTrainer` makes that call every `relax_steps` steps, so fits of two
  or more dihedrals compared force field and QM energies at different angles
  from the first rescan on. **Such fits change**, the more the further the QM
  grids are apart. In the DMC example (9.4 degrees) the fitted curves stay
  almost the same, while the loss no longer levels off at 0.31. Fits of a
  single dihedral, and scans whose QM grids are the same, are not affected.
- `ThermodynamicTrainer` rejoins the molecules of a GROMACS trajectory, virtual
  sites included, before it enters MBAR. GROMACS wraps every atom into the box
  on its own, while the OpenMM reference energy takes the 1-4 pairs and
  exclusions without periodic images, so a molecule across the boundary got a
  wrong reference energy and the weights collapsed onto a few frames. Every
  fit with `software: gromacs` is affected; fits with OpenMM are not. Training
  results of earlier GROMACS runs should be checked again.
- `ThermodynamicTrainer.from_checkpoint(..., sampling_params=...)` runs the MD
  of the new sampling parameters. The MD of the checkpoint was restored over
  them, while the reweighting used the new ones, so a run resumed at another
  temperature sampled the old one and took the frames for the new. **Runs
  resumed with other MD settings in `sampling_params` are wrong and should be
  run again**, from a checkpoint written before that restart: later ones record
  the old MD next to the new sampling parameters, and losses and optimizer state
  that came from it. Restarts without that argument, or with only `neff`
  changed, are not affected.
- An atom whose charge lies within 0.001 e of two groups of its type joins only
  the first of them. It was put in both and counted twice, which moved the
  charges of the molecules after its own in the XML to other atoms: in the
  energies of DMFF, and from the first step of a `ThermodynamicTrainer` on also
  in the XML files it writes and in its MD. With charges among the optimized
  parameters the training stopped at the second step with an error about
  shapes; without them it went on. Checkpoints of affected runs hold the wrong
  groups; start those runs again from the initial force field.
- Nested `SumTrainer`s train their innermost trainers. The parameters went down
  one level only and the inner `SumTrainer` did not call `after_step` of its
  own trainers, so those kept the initial force field: no resampling, no XML,
  no history, and gradients of the old parameters. Every trainer now gets the
  parameters, runs its "after_update" hook and finishes each step once.
  Scripts that worked around this by calling `after_step` of the inner
  trainers themselves have to drop that part, or it runs twice.
- `SumTrainer` combines trainers of which only one has virtual sites; it stopped
  with `Dict key mismatch`.
- `SumTrainer` starts from the current parameters of its trainers. It went back
  to the XML files they were created from, also when they had been trained.
  Values from `restart_xml` now reach the sub-trainers before the first step.
- A `SumTrainer` restored with `from_checkpoint` writes its current
  Lennard-Jones and bonded parameters to the joint XML; they stayed at the
  values of the checkpoint. The XML files of the sub-trainers were right.
  Without `restart_xml` the force field saved in the checkpoint is written to
  `xmlfiles/restored_<label>.xml` and read back from there.
- `SumTrainer` keeps the charges its trainers averaged over equivalent atoms, so
  a restart no longer continues with those from before the average, and
  `restart_xml` is no longer overwritten when it has the name of the merged XML.
- The `opt_fftypes` of the outermost `SumTrainer` decide which non-finite
  gradients matter, at every level.
- A NaN or Inf produced by an "after_grad" hook no longer gets into the
  optimizer state, where it blocked the parameter for the rest of the run.
- `Psi4GeoOptimizer` derives its thread count, a power of two, from the cores
  the process may use (its CPU affinity) instead of all cores of the machine.
  A Slurm job on 8 cores of a 64-core node used to run 64 threads on them.
- Examples that no longer ran or silently optimized nothing:
  `examples/crafter/pf6` (import typo, no density for the default packing
  mode), `examples/trainer/distance` (`NonbondedForce/charges` and a missing
  PDB file) and `examples/trainer/distance_vsite` (`VirtualSite/weight`
  instead of `VirtualSite/vsite_w2_type_2`). The example YAML files drop
  `charge.basis` / `charge.method`, which the Crafter ignores.
- `examples/trainer/2rdf_1adf_density/loss_jsdivergence` fitted with the
  Wright factor; it now uses `losstype_distribfn="jsdivergence"`.
- `examples/trainer/2rdf_1adf_density_vsite/dmff.yml` sampled a 4320-atom box
  (`merged_supercell_bonds.pdb`) while the trainer read the 960-atom
  `supercell_bonds.pdb`, which stopped the run at the first trajectory load.
- The examples were re-run against 0.4.3 and are committed with their outputs.
  The thermodynamic trainers are shortened to about 50 epochs (the original
  counts are noted in the cells). `examples/crafter/crystal` and
  `examples/exporter/system.xml` are regenerated; the old files described a
  4x4x4 supercell that matched neither the YAML nor the PDB next to them.
- The second virtual site of succinonitrile (`M2`) in
  `examples/trainer/2rdf_1adf_density_vsite/SN.xml`,
  `examples/trainer/distance_vsite/SN.xml` and `tests/data/vsite_average2.xml`
  was built from `N2` and `C2`, the CH2 carbon at the other end of the
  molecule, rather than from `N2` and its own nitrile carbon `C4`. The site
  therefore sat off the C≡N axis (0.70 Å from N at 23° with weight 1.2 in
  `tests/data/vsite_average2.xml`) while `M1` sat on it (0.23 Å, 0°). `M2` now uses `atomName2="C4"`, so both
  sites extend their C≡N bond. Force fields optimized from these files
  carry the asymmetric `M2` and should be re-optimized.
- The training step no longer discards the whole gradient when only parameters
  outside `opt_fftypes` differentiate into NaN or Inf (e.g. the zero-epsilon
  Lennard-Jones type of a virtual site); those entries are set to zero and the
  step uses the real gradient.
- A step whose loss or gradients stay NaN or Inf perturbs the parameters at
  random, as documented. The values of the parameters themselves were used as
  gradients, so repeated steps of this kind pushed each optimized parameter
  towards zero, by up to `lr` per step. `fit` now draws a new perturbation every
  epoch; it was the same each time, which alone would add up to a steady drift.
  The momentum of earlier real gradients still fades out over the first of
  these steps. Runs without the "Skipping this step" warning are not affected.
- Such a step leaves integer parameters (periodicities and the like) as they
  are. The optimizer passes the gradient of an integer parameter on as its
  update, so the perturbation changed these integers along with the rest.
- `zeropoint="auto"`, the default of `loss_energy` and `mse_energy`, removes the
  mean deviation between the force field and the QM energies as documented. It
  left the offset in place and only scaled the residuals by `1 - 1/N`, so
  dihedral and distance fits were driven by the difference between the two zeros
  of energy. **Fits and losses that used the default change**, so the minor
  number moves; `zeropoint="qmmin"`, which the examples use, and
  `zeropoint=None` do not change. A checkpoint from a fit with the default holds
  losses on the old scale, `best_loss` included, so start such a fit again
  instead of resuming it.

### Removed

- The stray `docs/docs/` apidoc output and the committed Psi4 `docs/timer.dat`.
- The `ValueError` that refused a force field with virtual sites in
  `GMXCalculator.run` and, at construction, in a `ThermodynamicTrainer`
  replica with `software: gromacs`.
- `imolcraft.io.exporter_lmp.to_lammps_non_rectangular`. Use `write_lammps`.

## [0.4.3] — 2026-09-24

### Changed

- `ThermodynamicTrainer` writes its sampling trajectories as
  `xtcfiles/{label}_sample_{i}.xtc` instead of `xtcfiles/sample_{i}.xtc`. 

### Fixed

- `SumTrainer` now sets the `.loss` of its sub-trainers. Their own `after_step`
  reads it (the target history and the NaN recovery), so with `target_log`
  other than `"none"` a `ThermodynamicTrainer` inside a `SumTrainer` stopped
  with an `AttributeError` at the end of the first epoch.

## [0.4.2] — 2026-09-14

### Changed

- `imolcraft.trainer.selection.select_epoch` now chooses the epoch by smoothing
  the validation deviation instead of by the loss inside a band. The monitored
  property is validation-only (`dself_cm2s` and the like never enter the loss)
  and is uncorrelated with the loss, so picking the smallest loss inside the
  best band was latching onto single-epoch loss dips. The new rule drops the
  burn-in (the points before the running median of the loss first falls to
  `loss_tol` times its smallest value), averages the signed relative deviation
  over a window of `w = clip(round(n / 5), 5, 35)` consecutive points and adopts
  the centre point of the window whose mean is closest to zero. On a held-out
  check this halves the error of the adopted epoch (|dev| 0.153 against 0.227
  for the old rule and 0.242 for no selection). The same run that used to give
  epoch 882 now gives epoch 618.
- `--loss-tol` (and the `loss_tol` argument) keeps its name and its default 1.5
  but now gates the burn-in on the smoothed loss instead of admitting bands.
- `EpochSelection` reports the window instead of the bands: `window`,
  `n_windows`, `window_lo`, `window_hi`, `n_used`, `used_lo`, `used_hi`,
  `burn_in_points`, `burn_in_lo`, `burn_in_epoch`, `burn_in_request`,
  `window_request`, `loss_tol`, `sigma`, `optimism`, `dev_at_epoch`,
  `used_mean`, `window_loss_mean`, `loss_median` and `loss_ratio`. The
  `abs_score` property is gone with `select_run`, the only thing that ranked
  by it. `n_points` now counts every finite validation point of the run,
  before the burn-in. `score` is the window mean and comes with `score_se`; it
  is the smallest of many windows, so it flatters the epoch by about
  `2 * score_se` even with no signal, and the report says so. It is printed
  next to `used_mean`, the mean deviation of every point kept, which is what
  taking no decision at all would give, so that what the window claims to have
  gained can be read against that optimism. `select_epoch` also takes
  `burn_in` (an epoch threshold) and `window` (a window in points) to override
  the two automatic steps. Nothing in the module draws a random number.

### Removed

- The band rule and everything that belonged to it: `Band`,
  `SelectionDiagnostics`, `RunSelection`, `select_run`,
  `format_run_selection`, `DEFAULT_BAND_COUNT`, `DEFAULT_Z`,
  `DEFAULT_BOOTSTRAP`, the `band_count` / `n_boot` arguments of `select_epoch`
  and the `--band-count`, `--z`, `--bootstrap` and `--sensitivity` options of
  `python -m imolcraft.trainer.selection`. Comparing several runs is no longer
  part of the module.
- The permutation test that had been reported alongside the choice, and with
  it `PermutationDiagnostics`, `DEFAULT_PERMUTATION`, the `diagnostics` field
  of `EpochSelection`, the `diagnostics` / `n_perm` / `seed` arguments of
  `select_epoch` and the `--permutations` / `--no-diagnostics` options of the
  command line. It answered a question (is there any epoch dependence at all)
  that is easier to read off `score` against `used_mean` and `optimism`, which
  the report now prints. No part of the module uses `numpy.random` any more.

## [0.4.1] — 2026-09-08

### Added

- `imolcraft.trainer.selection` (new module), which picks the epoch of a
  `ThermodynamicTrainer` run from its validation history, after the fact.
  `select_epoch(train_state)` reads a checkpoint (path, directory, dict or the
  trainer itself), splits the resampled epochs into `band_count` (default 5)
  bands of equal size, drops the bands whose mean loss is above `loss_tol`
  (default 1.5) times the smallest, takes the band whose mean signed relative
  deviation `(pred - gt) / gt` of the monitored property is closest to zero,
  and adopts the epoch of smallest loss inside it; the band mean and its
  standard error are the validation score of the run, and the `ffxml` of the
  adopted epoch is reported with it. `select_run` compares several runs (a
  learning-rate sweep, say): the runs within `z * sqrt(SE_a^2 + SE_b^2)`
  (default `z = 2.5`) of the best are tied, and the tie is broken by the mean
  loss of the best band. Both return dataclasses (`EpochSelection`,
  `RunSelection`) that carry the bands, the notes on the assumptions (lag-1
  autocorrelation of the within-band residuals, points that are not
  resampled epochs, missing `gt`) and, apart from the decision, a one-way F
  statistic and a bootstrap estimate of the selection bias.
  `python -m imolcraft.trainer.selection train_state_x.pkl [...]
  [--sensitivity 3 5 8]` prints the same as tables. The `best_epoch` /
  `best_params` of the trainer are unchanged and still mean the smallest loss.

## [0.4.0] — 2026-09-07

### Added

- `imolcraft.calculator.GMXCalculator` (new module
  `imolcraft/calculator/gmx.py`), which samples one thermodynamic state with
  GROMACS through `gmx grompp` / `gmx mdrun`. It takes the same `.pdb` as
  `MDCalculator`, names its settings exactly as `MDCalculator` does
  (`rcut_nm`, `temperature_K`, `dt_fs`, `nstxout`, `relax_steps`,
  `prod_steps`, `ensemble`, ...), and follows the same `to_dict` /
  `from_dict` and `run(ffxml, trajectory)` contract, so it is a drop-in
  replacement. `run` takes the same `.ffxml` as `MDCalculator.run`: the
  OpenMM `System` is built exactly as `MDCalculator` builds it (same
  `Modeller.addExtraParticles`, `nonbondedMethod`, `nonbondedCutoff` and
  dispersion correction), serialized, and turned into the `.top` / `.gro`
  through `imolcraft.io.exporter(..., fmt="gmx")` in a temporary directory
  that is removed afterwards, while the `.mdp`, `.tpr`, `.log`, `.edr` and
  `.cpt` files of every stage are kept under `workdir` (default
  `gmxfiles/`). Hydrogen constraints are applied from the mdp
  (`constraints = h-bonds`) rather than baked into the exported System. The
  Ewald parameters are OpenMM's: `ewald-rtol`, `ewald-rtol-lj` and
  `fourierspacing` are derived from OpenMM's error tolerance (5e-4) so that
  the splitting parameter is identical; `"LJPME"` writes
  `lj-pme-comb-rule = Geometric` and `vdw-modifier = Potential-Shift`
  explicitly. The pair-list radius is left to GROMACS:
  `verlet-buffer-tolerance` is written at the GROMACS default
  (0.005 kJ/mol/ps) and no `rlist` is, so grompp and mdrun set `rlist` and
  `nstlist` from that tolerance; pass both `verlet-buffer-tolerance = -1`
  and `rlist` through `mdp_extra` to fix the list manually. A single-point energy test against OpenMM (bonded terms agree
  to < 1e-3 kJ/mol, Lennard-Jones to < 1e-3 kJ/mol with PME and < 5e-3
  kJ/mol with LJPME, Coulomb to 3e-5 relative) is
  part of the `gmx`-marked tests. A
  force field with virtual sites is refused with a `ValueError`: the GROMACS
  exporter does not translate OpenMM virtual sites to `[ virtual_sites2 ]`,
  a known limitation of this first version. `anneal_interval` and `rigidWater`
  are accepted for compatibility and have no effect. GROMACS-specific
  settings (`pressure_bar`, `compressibility_bar`,
  `tau_t_ps`, `tau_p_ps`, `tcoupl`, `pcoupl`, `min_steps`, `emtol`,
  `gmx_bin`, `mpi_command`, `ntmpi`, `ntomp`, `maxwarn`, `mdp_templates`,
  `mdp_extra`, `workdir`) are additions. The production trajectory is
  written as `.xtc` under `xtcfiles/` (no `.trr`). The `.mdp` files of
  srak-uf/gromacs_tutorial ship as package data under `imolcraft/data/mdp/`
  and are used as templates.
  The four execution settings (`gmx_bin`, `mpi_command`, `ntmpi`, `ntomp`)
  default to `None` and are resolved at run time as argument > environment
  variable (`IMOLCRAFT_GMX_BIN`, `IMOLCRAFT_GMX_MPI_COMMAND`,
  `IMOLCRAFT_GMX_NTMPI`, `IMOLCRAFT_GMX_NTOMP`; listed in
  `imolcraft.calculator.gmx.GMX_ENV`) > default (`gmx`, no launcher, threads
  left to mdrun), so a batch script can point a trainer at `gmx_mpi` under
  `srun`/`mpirun` without the checkpoint recording the job's launcher. A
  launcher combined with `ntmpi` is refused (`gmx_mpi` does not take
  `-ntmpi`). `mpi_command` may be a list or a string; a string (argument or
  variable) is split like a shell would when the command is built. `ntmpi`
  and `ntomp` must be positive integers, from either source. The resolved
  mdrun command and the source of each value are written to the MD log at
  the start of a run.
- `gmx_sample(...)`, a thin wrapper over `GMXCalculator`.
- pytest marker `gmx` for tests that need the `gmx` binary.
- **The MD software is chosen with one setting**: `MDCalculator(init_structure,
  software="openmm")` (default) or `software="gromacs"` runs the sampling with
  `OpenMMCalculator` or with `GMXCalculator`, which `MDCalculator` now holds
  (`MDCalculator.backend`) and delegates `run`, `to_dict`, `device`, `md_log`
  and `md_logfile` to. The key is named as the QM `software` of the crafter
  is, takes the same lower-case literal names and refuses anything else with
  `Unknown software`. A sampling block of `ThermodynamicTrainer` therefore
  selects the software with `software: gromacs`, per replica, and the choice
  is recorded in the checkpoint like any other setting. `MDCalculator.SETTINGS`
  is the union of both and `imolcraft.calculator.SOFTWARE_SETTINGS` says which
  setting applies to which; a setting of the other software given a
  non-default value is refused with a `ValueError` rather than silently
  ignored (a default value, such as the `anneal_interval: 100` of the
  existing YAML files, is dropped). A force field with virtual sites combined
  with `software="gromacs"` is refused when the trainer is built. `md_sample`
  takes `software` as well.
- `imolcraft.calculator.OpenMMCalculator` (new module
  `imolcraft/calculator/omm.py`), the OpenMM calculator itself, usable
  directly as `GMXCalculator` is.
- `pressure_bar` is now a setting of the OpenMM sampling too (default 1.0 bar),
  so both softwares read the same key.

### Changed

- **The OpenMM implementation moved from `imolcraft/calculator/md.py` to
  `imolcraft/calculator/omm.py` as `OpenMMCalculator`.** `MDCalculator` stays
  in `md.py` as the software-selecting entry point and delegates instead of
  running the MD itself: constructing it, `run`, `to_dict` / `from_dict` and
  the `device` / `md_log` / `md_logfile` attributes are unchanged, but code
  that reached into internals such as `anneal_legs` or `_build_simulation`
  now finds them on `MDCalculator.backend`. The parts shared by both
  softwares (`VALID_ENSEMBLES`, `MD_LOG_MODES`, `NONBONDED_METHODS`,
  `resolve_nonbondedmethod`, the annealing schedule and the MD log) live in
  the new `imolcraft/calculator/_mdcommon.py`, which `omm.py` and `gmx.py`
  both import so that neither depends on the other; the public names are
  still importable from `imolcraft.calculator.md`. `omm.py`, `_mdcommon.py`
  and `md.py` define `__all__`, so `openmm`, `app`, `unit`, `sys` and
  `contextlib` no longer leak into the `imolcraft.calculator` namespace.
- **`MDCalculator.to_dict()` records `software` and `pressure_bar`**, and a
  `gromacs` record carries the GROMACS settings instead of the OpenMM-only
  ones (`anneal_interval`, `rigidWater`). A record written before this
  release restores as `software="openmm"` with `pressure_bar=1.0`, which is
  what it used to do; a record written now cannot be read by an earlier
  version.

### Fixed

- **The OpenMM barostat ignored `pressure_bar` and always ran at 1 bar**, while
  the reweighting used the requested pressure as the PV term, so a sampling
  block with `pressure_bar: 100` sampled 1 bar and analysed 100 bar. All three
  NPT barostats now take `pressure_bar`. Runs at the default 1 bar are
  unaffected; an NPT run with any other `pressure_bar` changes.

## [0.3.2] — 2026-09-05

### Added

- **A `ThermodynamicTrainer` epoch whose loss is NaN or Inf is resampled and
  recomputed** before being given up on. `nan_resample_retries` (default `1`,
  `0` disables) sets how many rounds; it is stored in the checkpoint and
  accepted by `from_checkpoint`. A loss still NaN afterwards falls back to the
  previous perturb-and-continue behaviour.
- **A Lennard-Jones sigma can no longer be driven to zero or below, nor an
  epsilon negative, by an optimizer step.** A parameter that fell below its
  bound is put back to its previous value, with a printed warning. The bounds
  are the new `param_floors` argument of every trainer: `None` (default) is
  `imolcraft.trainer.base.DEFAULT_PARAM_FLOORS`, sigma at `1e-3` nm and
  epsilon at `0`; `{}` bounds nothing. They are stored in the checkpoint and
  accepted by `from_checkpoint`; a checkpoint written before 0.3.2 gets the
  defaults. This changes the trajectory of a run that previously walked
  through a negative epsilon and kept going.
- `ThermodynamicTrainer` keeps a **target history**: one record per epoch of
  what the force field of that epoch gives for every target, next to the
  loss. A record carries `epoch`, `ffxml`, `loss` and, per replica, the loss,
  the effective sample sizes, whether the frames were freshly sampled, and
  the MBAR-reweighted targets keyed `sample_{i}/{target}` (a distribution as
  `sample_{i}/{target}/{kind}`). It lives in `trainer.target_history`, is
  saved in the checkpoint as `target_history` and comes back through
  `from_checkpoint`. The new `target_log` argument picks how much is kept:
  `"low"` the scalars only, `"medium"` (default) the RDF and ADF curves as
  well, `"all"` also the per-frame values behind them whenever a replica was
  resampled, `"none"` nothing.
- Every validation record of `ThermodynamicTrainer` now carries an `ffxml`
  key next to `epoch`: the force field file the values were measured on. It
  traces a record back to its parameters even when the XML files have been
  renamed or a restart broke the numbering. `plot_validation` skips it, as it
  does `epoch`, so it draws no panel for it.

### Fixed

- **The validation history of `ThermodynamicTrainer` labelled every record one
  epoch behind the force field it was measured on.** `after_step` renders the
  force field of the next epoch, `xmlfiles/epoch_<label>-<N+1>.xml`, and
  resamples with it, but the record was stamped with the epoch being run, `N`.
  A record now carries the epoch of the force field that produced it, so it
  matches both the number in the XML file name printed by `Resampling ... by`
  and the epoch of the loss measured on that same force field. The record
  written by `setup` keeps epoch 0, the initial force field, which also
  removes the duplicate epoch 0 that appeared when the first epoch resampled.
  Histories restored from a checkpoint written before this fix keep their old
  labels, so a run continued across it mixes the two conventions.
- **A parameter that came out NaN or Inf ended the run**, the next epoch
  writing a force field OpenMM refuses. Non-finite gradients now take the
  same perturbation route a NaN loss does, and a parameter that is NaN or Inf
  after the update is put back to its previous value, with a printed warning.
- **A NaN loss froze the best force field for the rest of the run.** The best
  is now tracked over the finite losses only; NaN epochs stay in `losses`.
- **A checkpoint without the best-so-far snapshot made a restart report
  `Best Loss: None at epoch None`.** The best loss and its epoch are read off
  the restored history instead; `best_params` stays None.
- Two packmol scratch files are untracked again and, with `.claude/`, ignored.

## [0.3.1] — 2026-08-26

### Added

- Four Li<sup>+</sup> ion force fields shipped with iMolCRAFT and selectable
  by name through the existing `iontype` key: `Gmanr`, `Madrid`, `Wu-Wick` and
  `SMM`, with parameters from <https://doi.org/10.1021/acs.jpcb.3c05591>. The
  names are matched case insensitively and are resolved one ion at
  a time: they supply lithium alone, and every other ion falls back to
  `amber/ions/ionsff99_tip3p.xml`, which stays the default when `iontype` is
  left out entirely. `iontype` still accepts a path — one that exists is used
  as it stands, otherwise it is read relative to the `ffxml` directory of
  openmmforcefields, as before.

### Fixed

- **Every single-atom ion but the first one in the `iontype` library was
  given the wrong Lennard-Jones parameters.** The writer narrowed the atom
  types of the library down to the ion at hand but left the parameter arrays
  full length, and DMFF pairs the two positionally, so Na<sup>+</sup>,
  K<sup>+</sup>, Cl<sup>-</sup> and the rest were all written out with the
  sigma and epsilon of Li<sup>+</sup>, the first entry of
  `amber/ions/ionsff99_tip3p.xml`. Charges were never affected.
- Assigning an ion that the chosen `iontype` file has no parameters for raised
  an `UnboundLocalError` from inside the writer. It now says which element is
  missing from which file.

## [0.3.0] — 2026-08-26

### Added

- `imolcraft.calculator.MDCalculator`, which samples one thermodynamic state
  and remembers how. Its state is fixed at construction while the force field
  and the trajectory are arguments of `run()`, so `to_dict()` hands over the
  complete recipe of a run, defaults included, and `from_dict()` rebuilds it.
- `ThermodynamicTrainer.from_checkpoint()` restores from the pickle alone. The
  checkpoint records the recipe of every replica's MD alongside the arguments
  the trainer was built with, so a restart reads
  `ThermodynamicTrainer.from_checkpoint("train_state_x.pkl")`. Every other
  argument stays available and overrides what the checkpoint says. It runs
  `setup()` itself unless given `setup=False`. A loss function that cannot be
  pickled is recorded as None and asked for; anything registered with
  `add_modifyfn` still has to be registered again.
- A choice of where the MD progress and per-step state data go: `md_log`
  (`"stdout"`, `"file"` or `"none"`) and `md_logfile`, on both `MDCalculator`
  and `ThermodynamicTrainer`. `"file"` writes one log per trajectory under
  `mdlogs/`, and `"none"` attaches no `StateDataReporter` at all.
- Annealing along an arbitrary temperature schedule: `anneal_T` lists the
  temperature corners and `anneal_steps` the MD steps of each leg between
  them, so `anneal_T: [300, 500, 300]` with `anneal_steps: [50000, 100000]`
  heats and then cools. `anneal_interval` sets how often the thermostat set
  point is refreshed along a leg.
- A `validation` section for the thermodynamic trainer. The properties in it
  are computed on every resampled trajectory and recorded, but never enter the
  loss.
- Mean squared displacement and the self-diffusion coefficient in the
  analyzer, with options for saving and plotting them.
- A provenance stamp in every pickle iMolCRAFT writes: the package version and
  the git commit of the source that produced it.
- Sampling settings that may now be left out entirely: `pressure_bar` and
  `dispcorr`, and the MD settings `dt_fs`, `nstxout`, `relax_steps`,
  `prod_steps`, `anneal_T`, `anneal_steps` and `anneal_interval`, whose
  defaults live in `MDCalculator.SETTINGS`.

### Changed

- **`md_sample` moved** from `imolcraft.trainer.dmff_utils` to
  `imolcraft.calculator.md`, where it is a thin wrapper over `MDCalculator`.
- **`md_sample` arguments renamed** after the sampling keys, so a sampling
  block needs no translation: `initialpdb` → `init_structure`, `T` →
  `temperature_K`, `rc` → `rcut_nm`, `dt` → `dt_fs`,
  `useDispersionCorrection` → `dispcorr`.
- **`pressure_bar` is required by the NPT ensembles** and raises when absent,
  where the YAML parser used to inject 1 bar silently. A fixed-volume replica
  may omit it and gets no PV term, where it previously defaulted to 1.0. MBAR
  weights, the loss and the effective sample size are unaffected — a per-state
  constant is absorbed by the free-energy offset — but the absolute `utarget`
  values shift.
- **Trainer checkpoints changed shape.** They gained `md_params`,
  `restart_args`, `initial_ffxml`, `resample_counter` and `loss_fn`, and lost
  the per-field copies of `T_K`, `P_bar`, `rc_nm`, `dt_fs`, `ensemble`,
  `neff`, `relax_steps`, `prod_steps`, `nstxout` and the annealing settings,
  which duplicated `sampling_params` and were never read back. A checkpoint
  written by an earlier version says so rather than restoring half a trainer.
- `VALID_ENSEMBLES`, `MD_LOG_MODES` and the nonbonded-method resolver moved to
  `imolcraft.calculator.md` alongside the MD they describe.
- The annealing ramps continuously to each corner instead of jumping to the
  peak temperature and stepping down in stages, and it lands exactly on the
  temperature it is aimed at.
- The Langevin integrator damping coefficient was adjusted.
- The conda environment moved to NumPy 2.

### Removed

- **The sampling keys `anneal_Tmax`, `anneal_totalsteps` and
  `anneal_totaltime`**, replaced by the schedule above. A YAML still carrying
  them anneals not at all.
- **`DistanceTrainer.from_checkpoint`** raises `NotImplementedError`. It
  restored validation attributes that only `ThermodynamicTrainer` ever sets
  up, so it had been raising `AttributeError` since the validation section
  arrived, and nothing depends on restoring that trainer. `write_checkpoint`
  is untouched and still records everything a restore would need.

### Fixed

- The YAML parser filled in a default named `anneal_totaltime` while the
  trainer read `anneal_totalsteps`, so the setting was never actually
  defaulted.
- `.gitignore` named run artefacts one path at a time and missed every new run
  label, leaving checkpoints, plots and trajectories untracked in the working
  tree. It matches them by the templates the code formats instead.

## 0.2.1 and earlier

Not itemized. `0.2.1` was set on 2026-04-08 and the releases before it were
not tagged, so their history lives in `git log` alone.

[Unreleased]: https://github.com/srak-uf/iMolCRAFT/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/srak-uf/iMolCRAFT/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/srak-uf/iMolCRAFT/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/srak-uf/iMolCRAFT/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/srak-uf/iMolCRAFT/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/srak-uf/iMolCRAFT/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/srak-uf/iMolCRAFT/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/srak-uf/iMolCRAFT/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/srak-uf/iMolCRAFT/releases/tag/v0.3.0
