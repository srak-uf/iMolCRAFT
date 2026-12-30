"""
Training an AMOEBA force field with the ThermodynamicTrainer.

The 40-atom electrolyte box (Li+, FSI- and three ethylene carbonates) is
sampled for a few frames with OpenMM; the tests check that the trainer reads
the AMOEBA force field, that the reweighting works with batches of frames,
and that an optimization step writes a force field OpenMM can read, with the
molecular charges kept.
"""

import os
import shutil
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import openmm as mm
import openmm.app as app
import pytest
from dmff.mbar import buildInputEnergyFunction

from imolcraft.trainer import ThermodynamicTrainer
from imolcraft.trainer.amoeba.training import AMOEBA_PARAM_FLOORS, MolecularCharges, is_amoeba_xml
from imolcraft.trainer.batch_energy import batched_input_energy_function
from imolcraft.trainer.loss import loss_thermodynamicperturbation

DATA = Path(__file__).parent.parent / "data"

SAMPLING = {
    "init_structure": "amoeba_electrolyte.pdb",
    "ensemble": "isonpt",
    "dt_fs": 1.0,
    "rcut_nm": 0.9,
    "temperature_K": 298.15,
    "pressure_bar": 1.0,
    "anneal_T": None,
    "anneal_steps": None,
    "anneal_interval": 100,
    "relax_steps": 20,
    "prod_steps": 120,
    "nstxout": 20,
    "neff": 1,
    "dispcorr": True,
    "nonbondedmethod": "PME",
    "useHbondConstraint": False,
}


def _charges_by_residue(xml, pdb):
    """Total charge of every residue of the OpenMM System of ``xml``."""
    system = app.ForceField(xml).createSystem(app.PDBFile(pdb).topology, nonbondedMethod=app.NoCutoff)
    force = [f for f in system.getForces() if isinstance(f, mm.AmoebaMultipoleForce)][0]
    charges = [force.getMultipoleParameters(i)[0]._value for i in range(system.getNumParticles())]
    return [
        sum(charges[a.index] for a in residue.atoms())
        for residue in app.PDBFile(pdb).topology.residues()
    ]


@pytest.fixture(scope="module")
def trainer(tmp_path_factory):
    """A trainer on the electrolyte box, set up (sampled once) in a folder of its own."""
    folder = tmp_path_factory.mktemp("amoeba_trainer")
    for name in ("amoeba_electrolyte.xml", "amoeba_electrolyte.pdb"):
        shutil.copy(DATA / name, folder / name)
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        trainer = ThermodynamicTrainer(
            ffxml_list=["amoeba_electrolyte.xml"],
            nums_ffxml=[1],
            pdbfile="amoeba_electrolyte.pdb",
            loss_fn=partial(loss_thermodynamicperturbation, losstype_distribfn="wrightfactor"),
            sampling_params=dict(SAMPLING),
            target_params={"density_gcm3": {"weight": 1.0, "gt": 0.05}},
            opt_fftypes=["AmoebaVdwForce/epsilon", "AmoebaMultipoleForce/c0"],
            label="amoeba_opt",
            lr=1e-3,
            md_log="none",
        )
        trainer.setup()
        trainer.folder = folder
        yield trainer
    finally:
        os.chdir(cwd)


@pytest.mark.tp
def test_the_trainer_reads_an_amoeba_force_field(trainer):
    assert trainer.is_amoeba
    assert trainer.rescharges is None
    assert trainer.frames_per_batch == 8
    assert set(trainer.param_floors) <= set(AMOEBA_PARAM_FLOORS)
    assert "AmoebaVdwForce/epsilon" in trainer.param_floors
    assert set(trainer.ffparams) >= {"AmoebaVdwForce", "AmoebaMultipoleForce", "AmoebaBondForce"}
    assert trainer.molecular_charges is not None
    assert sorted(trainer.molecular_charges.charges(trainer.ffparams["AmoebaMultipoleForce"]["c0"]).values()) == \
        pytest.approx([-1.0, 0.0, 1.0], abs=1e-6)


@pytest.mark.tp
def test_loss_and_gradients(trainer):
    loss, grads = trainer.get_loss_gradients()
    assert np.isfinite(float(loss))
    epsilon = np.asarray(grads["AmoebaVdwForce"]["epsilon"])
    assert np.all(np.isfinite(epsilon)) and np.any(epsilon != 0.0)
    c0 = np.asarray(grads["AmoebaMultipoleForce"]["c0"])
    assert np.all(np.isfinite(c0)) and np.any(c0 != 0.0)


@pytest.mark.tp
def test_batches_of_frames_give_the_same_loss_and_gradients(trainer):
    """
    Evaluating the frames two at a time instead of all in one batch changes
    nothing but the memory. The induced dipoles are solved iteratively and a
    batch iterates until all its frames have converged, so the two agree to
    the tolerance of that solver rather than to rounding.
    """
    results = {}
    for frames in (2, 8):
        trainer.frames_per_batch = frames
        results[frames] = trainer.get_loss_gradients()
    (loss_2, grads_2), (loss_8, grads_8) = results[2], results[8]
    assert float(loss_2) == pytest.approx(float(loss_8), rel=1e-9)
    for a, b in zip(jax.tree_util.tree_leaves(grads_8), jax.tree_util.tree_leaves(grads_2)):
        scale = max(float(np.max(np.abs(np.asarray(a)), initial=0.0)), 1e-30)
        assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-7, atol=1e-7 * scale)


@pytest.mark.tp
def test_the_frames_are_evaluated_in_double_precision(trainer):
    """The xtc stores single precision; the batched energies promote it."""
    positions, boxes, pairs, volumes = trainer.estimator._input
    assert positions.dtype == jnp.float64 and boxes.dtype == jnp.float64
    assert pairs.dtype == jnp.int32


@pytest.mark.tp
def test_sampled_energies_follow_the_dmff_energies(trainer):
    """
    The energies OpenMM gave the sampled frames and the DMFF energies of the
    same frames differ by a constant only (the reweighting needs no more).
    """
    estimator = trainer.estimator
    positions, boxes, pairs, volumes = estimator._input
    efunc = trainer.efuncs[0]
    dmff = np.asarray(jax.vmap(lambda p, b, q: efunc(p, b, q, trainer.ffparams))(positions, boxes, pairs))
    pv = 0.06023 * np.asarray(volumes) * trainer.P_bar[0]
    sample = estimator.samples[0]
    # energy_data holds beta * (U + PV) of every frame, in a row
    openmm = np.asarray(sample.energy_data[sample.from_state])[0] / (1000.0 / 8.314 / trainer.T_K[0]) - pv
    difference = dmff - openmm
    assert len(difference) >= 5
    assert np.std(difference) < 0.02           # kJ/mol; kT is 2.5


@pytest.mark.tp
def test_a_training_step_writes_a_force_field_openmm_reads(trainer):
    before = {k: dict(v) for k, v in trainer.ffparams.items()}
    trainer.fit(1, checkpoint_frequency=1)
    epsilon = np.asarray(trainer.ffparams["AmoebaVdwForce"]["epsilon"])
    assert not np.allclose(epsilon, np.asarray(before["AmoebaVdwForce"]["epsilon"]))
    # untouched types stay as they were
    assert np.array_equal(
        np.asarray(trainer.ffparams["AmoebaVdwForce"]["sigma"]), np.asarray(before["AmoebaVdwForce"]["sigma"])
    )
    xml = trainer.folder / trainer.ffxml
    assert xml.is_file() and is_amoeba_xml(str(xml))
    # the new parameters are in the file, and the molecules kept their charges
    hamiltonian_epsilon = np.asarray(trainer.ff.getParameters().parameters["AmoebaVdwForce"]["epsilon"])
    assert np.allclose(hamiltonian_epsilon, epsilon)
    charges = _charges_by_residue(str(xml), str(trainer.folder / "amoeba_electrolyte.pdb"))
    assert sorted(charges) == pytest.approx([-1.0, 0.0, 0.0, 0.0, 1.0], abs=1e-8)
    c0 = np.asarray(trainer.ffparams["AmoebaMultipoleForce"]["c0"])
    assert not np.allclose(c0, np.asarray(before["AmoebaMultipoleForce"]["c0"]))


# ---------------------------------------------------------------------------
# Pieces that need no MD
# ---------------------------------------------------------------------------

def test_batched_energies_equal_dmff(tmp_path):
    """The batched energy function is the DMFF one, values and derivatives."""
    def potential(positions, box, pairs, params):
        d = positions[pairs[:, 0]] - positions[pairs[:, 1]]
        return params["k"] * jnp.sum(jnp.sum(d * d, axis=-1) ** 2) + jnp.trace(box) * params["k"] ** 2

    rng = np.random.default_rng(0)
    frames = 7
    positions = jnp.array(rng.normal(size=(frames, 5, 3)))
    boxes = jnp.array(np.tile(np.eye(3) * 2.0, (frames, 1, 1)) + rng.normal(scale=0.01, size=(frames, 3, 3)))
    pairs = jnp.array(np.tile(np.array([[0, 1, 1], [1, 3, 0], [2, 4, 0]]), (frames, 1, 1)))
    volumes = jnp.array(rng.uniform(7.0, 9.0, frames))
    params = {"k": jnp.array(0.7)}
    for ensemble in ("nvt", "npt"):
        reference = buildInputEnergyFunction(potential, ensemble=ensemble, pressure=3.0)
        batched = batched_input_energy_function(potential, ensemble=ensemble, pressure=3.0, frames_per_batch=3)
        args = (positions, boxes, pairs, volumes)
        assert np.allclose(batched(*args, params), reference(*args, params), rtol=1e-12)

        def weighted(function, p):
            return jnp.sum(jnp.exp(-function(*args, p) / 50.0))

        g_ref = jax.grad(lambda p: weighted(reference, p))(params)["k"]
        g_bat = jax.grad(lambda p: weighted(batched, p))(params)["k"]
        assert float(g_bat) == pytest.approx(float(g_ref), rel=1e-10)


def test_molecular_charges_are_kept():
    """Changing the charges of entries shared by molecules leaves each molecule's charge alone."""
    topology = app.Topology()
    chain = topology.addChain()
    for name, n in (("AAA", 3), ("AAA", 3), ("BBB", 2), ("ION", 1)):
        residue = topology.addResidue(name, chain)
        for k in range(n):
            topology.addAtom(f"X{k}", app.element.carbon, residue)
    # entries: AAA uses 0, 1, 1; BBB uses 1, 2; the ion uses 3
    entry_of_atom = np.array([0, 1, 1, 0, 1, 1, 1, 2, 3])
    c0 = jnp.array([0.4, -0.2, 0.2, 1.0])
    constraint = MolecularCharges(topology, entry_of_atom, c0)
    assert constraint.charges(c0) == pytest.approx({"AAA": 0.0, "BBB": 0.0, "ION": 1.0})
    moved = {"AmoebaMultipoleForce": {"c0": c0 + jnp.array([0.05, 0.01, -0.03, 0.02]), "thole": jnp.ones(4)}}
    fixed = constraint.apply(moved)
    assert constraint.charges(fixed["AmoebaMultipoleForce"]["c0"]) == pytest.approx(
        {"AAA": 0.0, "BBB": 0.0, "ION": 1.0}, abs=1e-12
    )
    assert fixed["AmoebaMultipoleForce"]["thole"] is moved["AmoebaMultipoleForce"]["thole"]
    # the correction is the smallest one: it is orthogonal to the allowed changes
    change = np.asarray(fixed["AmoebaMultipoleForce"]["c0"] - moved["AmoebaMultipoleForce"]["c0"])
    null = np.linalg.svd(constraint.matrix)[2][np.linalg.matrix_rank(constraint.matrix):]
    assert np.allclose(null @ change, 0.0, atol=1e-12)
    # nothing to do when the charges already add up
    assert constraint.apply({"AmoebaMultipoleForce": {"c0": c0}})["AmoebaMultipoleForce"]["c0"] is c0


def test_amoeba_and_fixed_charge_files_are_not_mixed(tmp_path):
    from imolcraft.trainer.base import _is_amoeba

    assert _is_amoeba([str(DATA / "amoeba_electrolyte.xml")])
    assert not _is_amoeba([str(DATA / "ethane.xml")])
    with pytest.raises(ValueError, match="mix"):
        _is_amoeba([str(DATA / "amoeba_electrolyte.xml"), str(DATA / "ethane.xml")])


@pytest.mark.tp
def test_an_amoeba_trainer_restores_from_its_checkpoint(trainer):
    """The checkpoint of the training step rebuilds an AMOEBA trainer."""
    if not (trainer.folder / "train_state_amoeba_opt.pkl").is_file():
        trainer.fit(1, checkpoint_frequency=1)
    cwd = os.getcwd()
    os.chdir(trainer.folder)
    try:
        restored = ThermodynamicTrainer.from_checkpoint("train_state_amoeba_opt.pkl", setup=False)
    finally:
        os.chdir(cwd)
    assert restored.is_amoeba and restored.frames_per_batch == 8
    assert restored.losses == trainer.losses[: len(restored.losses)]
    assert set(restored.ffparams) == set(trainer.ffparams)
