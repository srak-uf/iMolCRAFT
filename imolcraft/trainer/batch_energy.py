"""
Energies of many frames in batches, for the MBAR reweighting.

``dmff.mbar.buildTrajEnergyFunction`` and ``buildInputEnergyFunction``
evaluate the potential of every frame at once with ``jax.vmap``. Taking the
derivative then keeps the intermediate results of all frames in memory, which
an AMOEBA box of a few thousand atoms cannot afford for hundreds of frames.
The functions here give the same energies, frame by frame, but evaluate
``frames_per_batch`` frames at a time (``jax.vmap`` over a batch inside a
``jax.lax.scan`` over the batches) and recompute the intermediates of a batch
during the backward pass (``jax.checkpoint``), so the memory is that of one
batch whatever the number of frames.

``jax.lax.map`` with ``batch_size`` would do the same, but in JAX 0.5.0 its
derivative fails for the AMOEBA potential (a gather of the induced dipoles
comes out with a wrong shape), while the explicit scan over vmapped batches
works.

They are drop-in replacements: the same arguments and return values as the
DMFF functions, which :class:`dmff.mbar.TargetState` and
:class:`dmff.mbar.MBAREstimator` expect. One difference: the coordinates and
cells are taken in double precision. An xtc trajectory stores them in single
precision, and the DMFF functions compute the geometry in it, which leaves
noise of about 1e-4 kJ/mol in the energy of a small AMOEBA box (the order of
the operations decides the rounding, so even the batch size changes it).
"""

import jax
import jax.numpy as jnp
import numpy as np
from dmff.common.nblist import build_pairs_batch

#: kJ/mol per (bar nm^3), the PV term of an NPT ensemble as DMFF writes it.
PV_FACTOR = 0.06023


def _batch_energy(potential_func, ensemble, pressure):
    """
    Energies of a batch of frames plus the PV term of an NPT ensemble, with
    its intermediates recomputed in the backward pass.
    """
    npt = {"NVT": 0.0, "NPT": 1.0}[ensemble.upper()]

    def energy(batch, parameters):
        positions, boxes, pairs, volumes = batch
        positions = jnp.asarray(positions, dtype=jnp.float64)
        boxes = jnp.asarray(boxes, dtype=jnp.float64)
        volumes = jnp.asarray(volumes, dtype=jnp.float64)
        energies = jax.vmap(lambda x, b, p: potential_func(x, b, p, parameters))(positions, boxes, pairs)
        return energies + npt * pressure * PV_FACTOR * volumes

    return jax.checkpoint(energy)


def batched_input_energy_function(potential_func, ensemble="nvt", pressure=1.0, frames_per_batch=8):
    """
    Counterpart of ``dmff.mbar.buildInputEnergyFunction``: a function
    ``energy(positions, boxes, pairs, volumes, parameters)`` of arrays with
    one row per frame, evaluated ``frames_per_batch`` frames at a time.
    """
    batch_energy = _batch_energy(potential_func, ensemble, pressure)

    def energy_function(pos_list, box_list, pairs_list, vol_list, parameters):
        inputs = (pos_list, box_list, pairs_list, vol_list)
        frames = pos_list.shape[0]
        size = max(1, min(frames_per_batch, frames))
        batches = -(-frames // size)
        # the last batch is filled up with copies of the last frame, whose
        # energies are dropped again
        fill = batches * size - frames

        def batched(x):
            if fill:
                x = jnp.concatenate([x, jnp.repeat(x[-1:], fill, axis=0)])
            return x.reshape((batches, size) + x.shape[1:])

        _, energies = jax.lax.scan(
            lambda carry, batch: (carry, batch_energy(batch, parameters)),
            None,
            tuple(batched(x) for x in inputs),
        )
        return energies.reshape(-1)[:frames]

    return energy_function


def batched_trajectory_energy_function(potential_func, cov_map, cutoff, ensemble="nvt", pressure=1.0,
                                       frames_per_batch=8, nblist_workers=1):
    """
    Counterpart of ``dmff.mbar.buildTrajEnergyFunction`` (periodic, ``rs``
    neighbour list): a function ``energy(trajectory, parameters,
    return_input=False)`` of an mdtraj trajectory. With ``return_input`` it
    also returns the positions, boxes, pair lists and volumes, which the
    estimator keeps for the next calls.

    The pair lists are stored as 32-bit integers, which halves the memory
    they take for long trajectories. They are built in this process unless
    ``nblist_workers`` asks for more: forking a process that runs JAX can
    hang or crash the workers.
    """
    batched = batched_input_energy_function(potential_func, ensemble, pressure, frames_per_batch)

    def energy_function(traj, parameters, return_input=False):
        xyz = np.asarray(traj.xyz)
        boxes = np.asarray(traj.unitcell_vectors)
        pairs = build_pairs_batch(
            xyz, boxes, cutoff, np.asarray(cov_map), backend="rs",
            n_workers=nblist_workers, dtype=np.int32,
        )
        inputs = (
            jnp.array(xyz, dtype=jnp.float64), jnp.array(boxes, dtype=jnp.float64),
            jnp.array(pairs), jnp.array(traj.unitcell_volumes, dtype=jnp.float64),
        )
        energies = batched(*inputs, parameters)
        if return_input:
            return (energies, *inputs)
        return energies

    return energy_function
