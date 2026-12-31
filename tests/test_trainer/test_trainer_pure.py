"""Regression tests for trainer parts needing no external program or long MD"""
import os
import re

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from imolcraft.trainer import dmff_utils
from imolcraft.trainer.base import (
    _broadcast_lr_clip,
    _build_optimizer,
    _nan_recovery_gradients,
)
from imolcraft.trainer.dmff_utils import neutralize
from imolcraft.trainer.properties import (
    DISTRIBUTION_TARGETS,
    PROPERTY_KEYS,
    PROPERTY_KINDS,
    REQUIRED_TARGET_KEYS,
    REQUIRED_VALIDATION_KEYS,
    SCALAR_TARGETS,
)
from imolcraft.trainer.loss import (
    _squared_error,
    jsdivergence,
    mse_energy,
    wrightfactor,
)

TESTS = os.path.join(os.path.dirname(__file__), "..")


# ---------------------------------------------------------------- loss.py
@pytest.mark.parametrize("zeropoint", ["auto", "qmmin", None])
def test_squared_error_is_non_negative(zeropoint):
    e_qm = jnp.array([0.0, 1.0, 3.0, 2.0])
    e_ff = jnp.array([0.5, 1.2, 2.6, 2.4])
    se = _squared_error(e_ff, e_qm, zeropoint)
    assert se.shape == e_qm.shape
    assert jnp.all(se >= 0)


def test_squared_error_qmmin_anchors_at_the_qm_minimum():
    """qmmin aligns both curves at the QM minimum, so the error there is 0"""
    e_qm = jnp.array([2.0, 0.0, 3.0])
    e_ff = jnp.array([5.0, 1.0, 7.0])
    se = _squared_error(e_ff, e_qm, "qmmin")
    assert se[jnp.argmin(e_qm)] == pytest.approx(0.0)


def test_squared_error_auto_removes_the_mean_deviation():
    e_qm = jnp.array([0.0, 1.0, 2.0, 3.0])
    e_ff = e_qm + jnp.array([4.0, 6.0, 5.0, 5.0])
    se = _squared_error(e_ff, e_qm, "auto")
    assert jnp.allclose(se, jnp.array([1.0, 1.0, 0.0, 0.0]))


@pytest.mark.parametrize("weight_scheme", ["uniform", "boltzmann"])
@pytest.mark.parametrize("zeropoint", ["auto", "qmmin"])
def test_mse_energy_ignores_a_constant_offset(weight_scheme, zeropoint):
    """Force field and QM energies have unrelated zeros of energy"""
    e_qm = jnp.array([0.0, 1.0, 3.0, 2.0])
    e_ff = jnp.array([0.5, 1.2, 2.6, 2.4])
    plain, shifted = (
        mse_energy(e, e_qm, weight_scheme=weight_scheme, zeropoint=zeropoint)
        for e in (e_ff, e_ff - 500.0)
    )
    assert float(plain) > 0
    assert float(shifted) == pytest.approx(float(plain), rel=1e-3)


@pytest.mark.parametrize("weight_scheme", ["uniform", "boltzmann"])
@pytest.mark.parametrize("zeropoint", ["auto", "qmmin", None])
def test_mse_energy_is_zero_for_identical_energies(weight_scheme, zeropoint):
    e = jnp.array([0.0, 1.0, 3.0, 2.0, 5.0])
    mse = mse_energy(e, e, weight_scheme=weight_scheme, zeropoint=zeropoint)
    assert float(mse) == pytest.approx(0.0, abs=1e-12)


def test_mse_energy_rejects_unknown_weight_scheme():
    with pytest.raises(ValueError, match="Unknown weight scheme"):
        mse_energy(jnp.ones(3), jnp.ones(3), weight_scheme="hoge")


def test_nonboltzmann_is_listed_but_not_implemented():
    """Known unimplemented branch. Delete this test once it is implemented"""
    with pytest.raises(NotImplementedError, match="'nonboltzmann' is not implemented"):
        mse_energy(jnp.ones(3), jnp.zeros(3), weight_scheme="nonboltzmann")


def test_wrightfactor_and_jsdivergence_vanish_for_equal_distributions():
    g = jnp.array([0.1, 0.4, 0.3, 0.2])
    assert float(wrightfactor(g, g)) == pytest.approx(0.0, abs=1e-12)
    assert float(jsdivergence(g, g)) == pytest.approx(0.0, abs=1e-12)


# ----------------------------------------------------------- dmff_utils.py
def _ffparams(charges):
    return {"NonbondedForce": {"charge": jnp.array(charges)}}


@pytest.mark.parametrize("nc", [0, -1, 2])
def test_neutralize_reaches_the_requested_net_charge(nc):
    natoms = jnp.array([2, 3, 1, 4])
    out = neutralize(_ffparams([0.3, -0.2, 0.5, -0.9]), natoms, nc=nc)
    net = jnp.dot(out["NonbondedForce"]["charge"], natoms)
    assert float(net) == pytest.approx(nc, abs=1e-6)


def test_neutralize_honours_the_constrained_groups():
    natoms = jnp.array([2, 3, 1, 4])
    out = neutralize(
        _ffparams([0.3, -0.2, 0.5, -0.9]),
        natoms,
        nc=0,
        target_lists=[[0, 1]],
        target_charges=[1.0],
    )
    charges = out["NonbondedForce"]["charge"]
    constrained = jnp.dot(charges[jnp.array([0, 1])], natoms[jnp.array([0, 1])])
    assert float(constrained) == pytest.approx(1.0, abs=1e-6)
    assert float(jnp.dot(charges, natoms)) == pytest.approx(0.0, abs=1e-6)


def test_neutralize_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="!= len\\(natoms_list\\)"):
        neutralize(_ffparams([0.1, 0.2]), jnp.array([1, 2, 3]))


def test_neutralize_rejects_mismatched_targets():
    with pytest.raises(ValueError, match="len\\(target_lists\\) != len"):
        neutralize(
            _ffparams([0.1, 0.2]),
            jnp.array([1, 2]),
            target_lists=[[0], [1]],
            target_charges=[0.0],
        )


def test_every_property_is_declared_once_and_completely():
    """The property list lives in one place, holding both kind and required keys"""
    assert set(PROPERTY_KINDS) == set(PROPERTY_KEYS)
    assert set(PROPERTY_KINDS.values()) <= {"scalar", "distribution"}


def test_the_loss_takes_every_property_but_the_validation_only_ones():
    """The optimization targets are every property except the validation-only ones"""
    # The two sets the loss side branches on are derived from the same table
    assert set(SCALAR_TARGETS) | set(DISTRIBUTION_TARGETS) == set(
        REQUIRED_TARGET_KEYS
    )


def test_a_validated_distribution_always_needs_its_reference():
    """Distributions record the distance to a reference, so validation needs gt too"""
    for name, kind in PROPERTY_KINDS.items():
        assert ("gt" in REQUIRED_VALIDATION_KEYS[name]) is (kind == "distribution")


# ----------------------------------------------------------------- base.py
def test_broadcast_lr_clip_expands_scalars():
    lr, clip = _broadcast_lr_clip(0.01, 0.1, ["a", "b", "c"])
    assert lr == [0.01] * 3
    assert clip == [0.1] * 3


def test_broadcast_lr_clip_passes_lists_through():
    lr, clip = _broadcast_lr_clip([1.0, 2.0], [0.1, 0.2], ["a", "b"])
    assert lr == [1.0, 2.0] and clip == [0.1, 0.2]


@pytest.mark.parametrize(
    "lr, clip, expected_lr, expected_clip",
    [
        ([1.0, 2.0], 0.1, [1.0, 2.0], [0.1, 0.1]),
        (0.01, [0.1, 0.2], [0.01, 0.01], [0.1, 0.2]),
        ((1.0, 2.0), (0.1, 0.2), [1.0, 2.0], [0.1, 0.2]),
    ],
)
def test_broadcast_lr_clip_reads_each_on_its_own(lr, clip, expected_lr, expected_clip):
    """a list for lr next to one number for clip used to raise TypeError"""
    assert _broadcast_lr_clip(lr, clip, ["a", "b"]) == (expected_lr, expected_clip)


@pytest.mark.parametrize(
    "lr, clip, name",
    [
        ([1.0], [0.1, 0.2], "lr"),
        ([1.0, 2.0], [0.1], "clip"),
        ([1.0], 0.1, "lr"),
        (0.01, [0.1], "clip"),
    ],
)
def test_broadcast_lr_clip_rejects_mismatched_lengths(lr, clip, name):
    with pytest.raises(ValueError, match=f"Length of {name} must match"):
        _broadcast_lr_clip(lr, clip, ["a", "b"])


def test_nan_recovery_gradients_are_small_and_drawn_per_epoch():
    params = {"NonbondedForce": {"charge": jnp.array([0.5, -0.5, 1.0])}}
    first, again, later = (
        _nan_recovery_gradients(params, epoch)["NonbondedForce"]["charge"]
        for epoch in (3, 3, 4)
    )
    assert float(jnp.max(jnp.abs(first))) < 0.01
    assert jnp.array_equal(first, again)
    assert not jnp.allclose(first, later)


def test_nan_recovery_step_leaves_integer_parameters_alone():
    # the optimizer hands the gradient of an integer leaf on as the update,
    # where a random fraction would round the integer down
    params = {
        "PeriodicTorsionForce": {
            "k": jnp.array([1.0, 2.0, 3.0, 4.0]),
            "periodicity": jnp.array([3, 3, 3, 3], dtype=jnp.int32),
        }
    }
    _, optimizer = _build_optimizer(
        params, ["PeriodicTorsionForce/k"], "adam", [0.01], [1.0]
    )
    opt_state = optimizer.init(params)
    stepped = params
    for epoch in range(5):
        grads = _nan_recovery_gradients(stepped, epoch)
        updates, opt_state = optimizer.update(grads, opt_state)
        stepped = optax.apply_updates(stepped, updates)

    after = stepped["PeriodicTorsionForce"]
    assert after["periodicity"].dtype == jnp.int32
    assert jnp.array_equal(after["periodicity"], jnp.array([3, 3, 3, 3]))
    assert not jnp.allclose(after["k"], params["PeriodicTorsionForce"]["k"])


# -------------------------------------------------------------- trainer.py
def test_ffparams_without_charge_strips_charge_and_vsite():
    from imolcraft.trainer.trainer import _ffparams_without_charge

    ffparams = {
        "NonbondedForce": {"charge": 1, "sigma": 2, "epsilon": 3},
        "VsiteForce": {"weight": 9},
        "HarmonicBondForce": {"k": 4},
    }
    stripped = _ffparams_without_charge(ffparams)
    assert stripped == {
        "NonbondedForce": {"sigma": 2, "epsilon": 3},
        "HarmonicBondForce": {"k": 4},
    }


def test_qm_energies_stacks_the_scans():
    from imolcraft.trainer.trainer import _qm_energies

    qm_scan = [{"energy_kjmol": [0.0, 1.0]}, {"energy_kjmol": [2.0, 3.0]}]
    assert np.array_equal(np.asarray(_qm_energies(qm_scan)), [[0.0, 1.0], [2.0, 3.0]])


def test_sum_loss_and_grads_accumulates():
    from imolcraft.trainer.trainer import _sum_loss_and_grads

    ffparams = {"a": jnp.array([1.0, 2.0])}
    pairs = [
        (1.0, {"a": jnp.array([1.0, 1.0])}),
        (2.0, {"a": jnp.array([3.0, 4.0])}),
    ]
    loss, grads = _sum_loss_and_grads(ffparams, pairs)
    assert loss == pytest.approx(3.0)
    assert jnp.array_equal(grads["a"], jnp.array([4.0, 5.0]))


# ------------------------------------------------------- checkpoint round trip
def _ethane_pdb(path):
    """Build a bonded PDB matching ethane.xml"""
    from ase import Atoms
    from openmm.app import PDBFile

    from imolcraft.crafter.asemol import aseatoms2pdb, asemol_wrapper, merge_asemols

    atoms = Atoms(
        "CH3CH3",
        positions=[
            [-2.79452060, 1.06849313, 0.0],
            [-2.43786617, 0.05968313, 0.0],
            [-2.43784776, 1.57289132, -0.87365150],
            [-3.86452060, 1.06850632, 0.0],
            [-2.28117838, 1.79444941, 1.25740497],
            [-2.63623472, 2.80382250, 1.25642745],
            [-2.63944749, 1.29118098, 2.13105486],
            [-1.21118019, 1.79274272, 1.25838372],
        ],
    )
    aw = asemol_wrapper(atoms)
    molatoms, _, _ = aw.get_ase_molecules(out_nX=True)
    aseatoms2pdb(str(path), merge_asemols(molatoms))
    pdb_omm = PDBFile(str(path))
    atomlist = [a for a in pdb_omm.topology.atoms()]
    for b in aw.get_bonds():
        pdb_omm.topology.addBond(atomlist[b[0]], atomlist[b[1]])
    with open(path, "w") as f:
        PDBFile.writeFile(pdb_omm.topology, pdb_omm.positions, f)
    return str(path)


def _dummy_trainer_cls():
    """Minimal sub-trainer that runs neither MD nor QM"""
    import jax

    from imolcraft.trainer.base import BaseTrainer

    class DummyTrainer(BaseTrainer):
        def setup(self):
            if getattr(self, "opt_state", None) is None:
                self.opt_state = self.optimizer.init(self.ffparams)

        def get_loss_gradients(self):
            grads = jax.tree_util.tree_map(
                lambda x: jnp.ones_like(x) * 0.1, self.ffparams
            )
            return jnp.float32(1.0), grads

    return DummyTrainer


@pytest.fixture
def sum_trainer_env(tmp_path, monkeypatch):
    pytest.importorskip("dmff")
    monkeypatch.chdir(tmp_path)
    ffxml = os.path.join(TESTS, "data", "ethane.xml")
    pdbfile = _ethane_pdb(tmp_path / "ethane.pdb")
    DummyTrainer = _dummy_trainer_cls()

    def make(label, **kwargs):
        options = {
            "ffxml_list": [ffxml],
            "nums_ffxml": [1],
            "pdbfile": pdbfile,
            "loss_fn": None,
            "opt_fftypes": ["NonbondedForce/charge"],
            "label": label,
            "lr": 0.01,
            "clip": 0.1,
        }
        options.update(kwargs)
        return DummyTrainer(**options)

    return make


def test_sumtrainer_writes_a_non_empty_checkpoint(sum_trainer_env, tmp_path):
    """dump_dict is really pickled (the old implementation wrote an empty file)"""
    import pickle

    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"),
        opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 2.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)

    ckpt = tmp_path / f"train_state_{trainer.label}.pkl"
    assert ckpt.exists() and ckpt.stat().st_size > 0

    with open(ckpt, "rb") as f:
        dump = pickle.load(f)
    assert {"ffparams", "opt_state", "epoch", "losses", "weight"} <= set(dump)
    assert dump["weight"] == [1.0, 2.0]


def test_sumtrainer_roundtrip_restores_the_optimizer_state(sum_trainer_env, tmp_path):
    """opt_state missing from the sub pickle is restored and survives setup()"""
    import jax

    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"),
        opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 2.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)

    ckpt = str(tmp_path / f"train_state_{trainer.label}.pkl")
    restored = SumTrainer.from_checkpoint(ckpt, make("t1"), make("t2"))
    restored.setup()

    def same(a, b):
        return jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda x, y: bool(jnp.array_equal(x, y)), a, b)
        )

    assert same(restored.ffparams, trainer.ffparams)
    assert same(restored.opt_state, trainer.opt_state)
    assert restored.weight == trainer.weight
    assert [float(x) for x in restored.losses] == [float(x) for x in trainer.losses]
    # The restored values are distributed to the sub-trainers as well
    sub = restored.trainer1.ffparams["NonbondedForce"]["charge"]
    joint = restored.ffparams["NonbondedForce"]["charge"]
    assert jnp.array_equal(sub, joint[: len(sub)])


def test_sumtrainer_can_continue_after_restore(sum_trainer_env, tmp_path):
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"),
        opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)

    ckpt = str(tmp_path / f"train_state_{trainer.label}.pkl")
    restored = SumTrainer.from_checkpoint(ckpt, make("t1"), make("t2"))
    restored.setup()
    before = restored._epoch
    restored.fit(steps=1, checkpoint_frequency=10)
    assert restored._epoch > before


def test_every_trainer_supports_checkpointing():
    """All four classes have their own write_checkpoint and from_checkpoint"""
    from imolcraft.trainer import (
        DihedralTrainer,
        DistanceTrainer,
        ThermodynamicTrainer,
    )
    from imolcraft.trainer.base import SumTrainer

    for cls in (DistanceTrainer, DihedralTrainer, ThermodynamicTrainer, SumTrainer):
        assert "write_checkpoint" in cls.__dict__, cls.__name__
        assert "from_checkpoint" in cls.__dict__, cls.__name__


def test_checkpoint_filenames_carry_the_label():
    """All four write train_state_{label}.pkl (no clash inside SumTrainer)"""
    import inspect

    from imolcraft.trainer import (
        DihedralTrainer,
        DistanceTrainer,
        ThermodynamicTrainer,
    )
    from imolcraft.trainer.base import SumTrainer

    for cls in (DistanceTrainer, DihedralTrainer, ThermodynamicTrainer, SumTrainer):
        src = inspect.getsource(cls.__dict__["write_checkpoint"])
        assert 'f"train_state_{self.label}.pkl"' in src, cls.__name__
        assert '"train_state.pkl"' not in src, cls.__name__


def test_loop_xml_filenames_carry_the_label():
    """The periodic relaxation xml also uses xmlfiles/loop_{label}-{epoch}.xml"""
    import inspect

    from imolcraft.trainer.trainer import _ScanTrainerMixin

    src = inspect.getsource(_ScanTrainerMixin._render_loop_xml)
    assert 'f"xmlfiles/loop_{self.label}-{epoch}.xml"' in src

    from imolcraft.trainer import DihedralTrainer, DistanceTrainer

    for cls in (DistanceTrainer, DihedralTrainer):
        after_step = inspect.getsource(cls.__dict__["after_step"])
        assert "_render_loop_xml(epoch)" in after_step, cls.__name__
        assert "loop-" not in after_step, cls.__name__


def test_scan_trainers_keep_the_mean_charge_of_equivalent_atoms(sum_trainer_env):
    """
    The XML files carry the mean charge of equivalent atoms. The parameters
    used to keep one charge per atom, so the next loss was measured with a
    force field no file held.
    """
    import openmm.app as app

    from imolcraft.trainer.trainer import _ScanTrainerMixin

    base = type(sum_trainer_env("probe"))

    class ScanDummy(_ScanTrainerMixin, base):
        pass

    trainer = sum_trainer_env("scan")
    trainer.__class__ = ScanDummy
    charges = trainer.ffparams["NonbondedForce"]["charge"]
    # the two carbons (atoms 0 and 4) are equivalent; move one of them
    # in a float type of its own, as an "after_update" hook may leave it
    trainer.ffparams["NonbondedForce"]["charge"] = (
        charges.at[0].add(0.02).astype(jnp.float32)
    )
    total = float(trainer.ffparams["NonbondedForce"]["charge"].sum())

    trainer._push_params_to_ff()

    after = trainer.ffparams["NonbondedForce"]["charge"]
    assert after.dtype == jnp.float32
    assert float(after[0]) == pytest.approx(float(charges[0]) + 0.01, abs=1e-7)
    assert float(after[4]) == pytest.approx(float(after[0]), abs=1e-7)
    assert float(after.sum()) == pytest.approx(total, abs=1e-6)

    trainer.ff.renderXML("scan.xml")
    (template,) = app.ForceField("scan.xml")._templates.values()
    in_xml = [atom.parameters["charge"] for atom in template.atoms]
    assert in_xml == pytest.approx([float(q) for q in after], abs=1e-6)


def _decreasing_loss_trainer_cls(losses):
    """Sub-trainer that returns the given loss sequence in order"""
    import jax

    from imolcraft.trainer.base import BaseTrainer

    class ScriptedTrainer(BaseTrainer):
        def setup(self):
            self._i = 0
            if getattr(self, "opt_state", None) is None:
                self.opt_state = self.optimizer.init(self.ffparams)

        def get_loss_gradients(self):
            value = losses[min(self._i, len(losses) - 1)]
            self._i += 1
            grads = jax.tree_util.tree_map(
                lambda x: jnp.ones_like(x) * 0.1, self.ffparams
            )
            return jnp.float32(value), grads

    return ScriptedTrainer


def test_best_is_none_before_training(sum_trainer_env):
    """The attributes exist even before fit runs (previously an AttributeError)"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    assert t1.best_params is None and t1.best_epoch is None and t1.best_loss is None

    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    assert trainer.best_params is None
    assert trainer.best_epoch is None
    assert trainer.best_loss is None


def test_best_snapshot_survives_a_restart(sum_trainer_env, tmp_path):
    """A worse loss after resuming does not overwrite the previous best"""
    import jax

    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)

    assert trainer.best_params is not None
    assert trainer.best_loss is not None
    best_loss = float(trainer.best_loss)
    best_epoch = trainer.best_epoch

    ckpt = str(tmp_path / f"train_state_{trainer.label}.pkl")
    restored = SumTrainer.from_checkpoint(ckpt, make("t1"), make("t2"))
    restored.setup()

    assert float(restored.best_loss) == pytest.approx(best_loss)
    assert restored.best_epoch == best_epoch
    assert jax.tree_util.tree_all(
        jax.tree_util.tree_map(
            lambda a, b: bool(jnp.array_equal(a, b)),
            restored.best_params,
            trainer.best_params,
        )
    )

    # Running further keeps the best while the loss stays worse
    restored.fit(steps=1, checkpoint_frequency=10)
    assert float(restored.best_loss) <= best_loss


def test_best_checkpoint_fields_are_stored_by_every_trainer():
    import inspect

    from imolcraft.trainer import (
        DihedralTrainer,
        DistanceTrainer,
        ThermodynamicTrainer,
    )
    from imolcraft.trainer.base import SumTrainer

    for cls in (DistanceTrainer, DihedralTrainer, ThermodynamicTrainer, SumTrainer):
        write_src = inspect.getsource(cls.__dict__["write_checkpoint"])
        assert "_best_checkpoint_fields()" in write_src, cls.__name__

    # DistanceTrainer restore is disabled for now, so only check the writing side
    for cls in (DihedralTrainer, ThermodynamicTrainer, SumTrainer):
        from_src = inspect.getsource(cls.__dict__["from_checkpoint"])
        assert "_restore_best(dump_dict)" in from_src, cls.__name__


def test_distance_trainer_restore_is_switched_off():
    """Restore is off for now: NotImplementedError instead of breaking silently"""
    import pytest

    from imolcraft.trainer import DistanceTrainer

    with pytest.raises(NotImplementedError, match="switched off"):
        DistanceTrainer.from_checkpoint("train_state_x.pkl")


def test_fit_runs_exactly_the_requested_number_of_steps(sum_trainer_env, tmp_path):
    """fit(steps) runs exactly steps epochs (it used to run steps+1)"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=2, checkpoint_frequency=1000)

    assert trainer._epoch == 2
    assert len(trainer.losses) == 2
    assert trainer.epochs == [0, 1]


def test_fit_continues_from_the_previous_call(sum_trainer_env, tmp_path):
    """Splitting fit into several calls gives the same total epoch count"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    trainer.fit(steps=2, checkpoint_frequency=1000)
    trainer.fit(steps=3, checkpoint_frequency=1000)

    assert trainer._epoch == 5
    assert trainer.epochs == list(range(5))


# --------------------------------------- ThermodynamicTrainer resampling decision
def _thermo_stub(neff, states=(), resample=(), n_replicas=None):
    import types

    return types.SimpleNamespace(
        neff=list(neff),
        estimator=types.SimpleNamespace(
            states=[types.SimpleNamespace(name=n) for n in states]
        ),
        resample=list(resample),
        sampling_params=[{}] * (len(neff) if n_replicas is None else n_replicas),
    )


def test_run_md_trajectory_carries_the_label():
    """Two trainers with the same replica name write different trajectories"""
    import types

    from imolcraft.trainer import ThermodynamicTrainer

    seen = []
    calc = types.SimpleNamespace(
        run=lambda ffxml, trajectory: seen.append(trajectory) or trajectory
    )
    for label in ("lbs_cry", "lbs_liq"):
        stub = types.SimpleNamespace(label=label, ffxml="ff.xml", md_calculators=[calc])
        ThermodynamicTrainer._run_md(stub, 0, "sample_0")

    assert seen == ["lbs_cry_sample_0.xtc", "lbs_liq_sample_0.xtc"]


def test_needs_resample_matches_by_name_not_position():
    """Look at the own replica's contribution even if the state order changes"""
    from imolcraft.trainer import ThermodynamicTrainer

    # After resampling sample_1, estimator.states is ordered [0, 2, 1]
    ieff = {"sample_0": 100, "sample_2": 100, "sample_1": 3, "Total": 203}
    stub = _thermo_stub([10, 10, 10])

    decisions = [
        ThermodynamicTrainer._needs_resample(stub, ii, ieff) for ii in range(3)
    ]
    assert decisions == [False, True, False]


def test_needs_resample_ignores_the_total_entry():
    from imolcraft.trainer import ThermodynamicTrainer

    # A small Total alone does not trigger resampling if the own contribution suffices
    ieff = {"sample_0": 100, "Total": 1}
    stub = _thermo_stub([10])
    assert ThermodynamicTrainer._needs_resample(stub, 0, ieff) is False


def test_needs_resample_tolerates_a_missing_entry():
    """Does not crash when the own state is not registered yet"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _thermo_stub([10, 10])
    assert ThermodynamicTrainer._needs_resample(stub, 1, {"sample_0": 5}) is False


def test_resample_indices_selects_the_flagged_replicas():
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _thermo_stub(
        [10, 10, 10], states=("sample_0", "sample_1", "sample_2"),
        resample=(False, True, False),
    )
    assert ThermodynamicTrainer._resample_indices(stub) == [1]

    stub = _thermo_stub(
        [10, 10], states=("sample_0", "sample_1"), resample=(True, True)
    )
    assert ThermodynamicTrainer._resample_indices(stub) == [0, 1]


def test_resample_indices_covers_everything_when_nothing_registered():
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _thermo_stub([10, 10, 10], states=(), resample=(False, False, False))
    assert ThermodynamicTrainer._resample_indices(stub) == [0, 1, 2]


def test_state_name_is_shared_by_setup_and_resample():
    import inspect

    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer.trainer import _state_name

    assert _state_name(3) == "sample_3"
    for name in ("setup", "_resample", "_needs_resample"):
        src = inspect.getsource(ThermodynamicTrainer.__dict__[name])
        assert "_state_name(" in src, name
        assert 'f"sample_{' not in src, name


# ------------------------------------------------------------ hook effectiveness
_HOOK_MARK = -77.0


def _pure_hook(tree):
    """Return a new modified dict without touching the argument (as contracted)"""
    nb = dict(tree["NonbondedForce"])
    nb["charge"] = nb["charge"].at[0].set(_HOOK_MARK)
    out = dict(tree)
    out["NonbondedForce"] = nb
    return out


def _marked(trainer):
    return any(
        float(v) == _HOOK_MARK for v in trainer.ffparams["NonbondedForce"]["charge"]
    )


def test_sub_after_update_hook_takes_effect(sum_trainer_env):
    """after_update registered on a sub also takes effect through SumTrainer"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    t1.add_modifyfn("after_update", _pure_hook)
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1000)

    assert _marked(trainer)
    assert _marked(t1)


def test_parent_after_update_hook_takes_effect(sum_trainer_env):
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.add_modifyfn("after_update", _pure_hook)
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1000)

    assert _marked(trainer)
    # The parent hook's result is distributed to the subs as well
    assert _marked(trainer.trainer1)


def test_sub_hooks_run_before_the_parent_hook(sum_trainer_env):
    """A sub sees its own half; the parent sees the whole concatenated vector"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    order = []

    def sub_hook(tree):
        order.append(("sub", len(tree["NonbondedForce"]["charge"])))
        return tree

    def parent_hook(tree):
        order.append(("parent", len(tree["NonbondedForce"]["charge"])))
        return tree

    t1.add_modifyfn("after_update", sub_hook)
    trainer.add_modifyfn("after_update", parent_hook)
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1000)

    assert [who for who, _ in order] == ["sub", "parent"]
    sub_len = order[0][1]
    parent_len = order[1][1]
    assert parent_len == 2 * sub_len


def test_do_modify_returns_the_value_when_no_hook_is_registered(sum_trainer_env):
    """An unregistered hook kind does not return None (assignment stays safe)"""
    make = sum_trainer_env
    trainer = make("t1")
    sentinel = {"a": 1}
    assert trainer._do_modify("no_such_hook", sentinel) is sentinel


def _opt_counts(state):
    """Collect every step counter from the optax state"""
    import jax

    return [
        int(x)
        for x in jax.tree_util.tree_leaves(state)
        if getattr(x, "shape", None) == () and x.dtype in (jnp.int32, jnp.int64)
    ]


def test_sub_optimizer_state_is_not_advanced(sum_trainer_env):
    """A sub applying no update does not advance its optimizer state either"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 5.0],
        lr=0.01, clip=0.1,
    )
    trainer.setup()
    before = _opt_counts(t1.opt_state)
    trainer.fit(steps=3, checkpoint_frequency=1000)

    # Only the parent advances three times
    assert _opt_counts(trainer.opt_state) == [c + 3 for c in before]
    assert _opt_counts(t1.opt_state) == before
    assert _opt_counts(t2.opt_state) == before


def test_sub_after_step_sees_its_own_loss(sum_trainer_env):
    """The sub after_step can read .loss (ThermodynamicTrainer._record_targets)"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    seen = []
    t1.after_step = lambda: seen.append(("t1", float(t1.loss)))
    t2.after_step = lambda: seen.append(("t2", float(t2.loss)))
    trainer.setup()
    trainer.fit(steps=2, checkpoint_frequency=1000)

    assert seen == [("t1", 1.0), ("t2", 1.0)] * 2


def test_sub_checkpoints_follow_the_joint_frequency(sum_trainer_env):
    """With checkpoint_frequency > 1 the subs write at the same epochs as the parent"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    written = {"t1": [], "t2": []}
    stepped = {"t1": [], "t2": []}

    def spy(sub):
        # the same epoch test as ThermodynamicTrainer.write_checkpoint
        def write_checkpoint(checkpoint_frequency):
            if sub._epoch % checkpoint_frequency == 0:
                written[sub.label].append(sub._epoch)
        sub.write_checkpoint = write_checkpoint
        sub.after_step = lambda: stepped[sub.label].append(sub._epoch)

    spy(t1)
    spy(t2)
    trainer.setup()
    trainer.fit(steps=7, checkpoint_frequency=3)

    assert written == {"t1": [0, 3, 6], "t2": [0, 3, 6]}
    assert stepped == {"t1": list(range(7)), "t2": list(range(7))}
    assert trainer.epochs == t1.epochs == t2.epochs == list(range(7))


def test_sub_after_grad_hook_still_applies(sum_trainer_env):
    """The after_grad hook still works even without optimizer.update"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    t1, t2 = make("t1"), make("t2")
    trainer = SumTrainer(
        t1, t2, opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0],
        lr=0.01, clip=0.1,
    )
    seen = []

    def hook(grads):
        seen.append(len(grads["NonbondedForce"]["charge"]))
        return jax.tree_util.tree_map(lambda x: x * 0.0, grads)

    import jax

    t1.add_modifyfn("after_grad", hook)
    trainer.setup()
    before = trainer.ffparams["NonbondedForce"]["charge"]
    trainer.fit(steps=1, checkpoint_frequency=1000)

    assert seen, "after_grad was not called"
    # Only trainer1's gradient was zeroed, so only the first half stays fixed
    half = seen[0]
    charge = trainer.ffparams["NonbondedForce"]["charge"]
    assert charge[:half].tolist() == before[:half].tolist()
    assert charge[half:].tolist() != before[half:].tolist()


# ------------------------------------ ThermodynamicTrainer validation records
def _validation_stub(params, pred, dev=None, label="t", ffxml="epoch_t-3.xml"):
    import types

    return types.SimpleNamespace(
        validation_params=params,
        validation_pred=pred,
        validation_dev=[{} for _ in params] if dev is None else dev,
        validation_curves=[{} for _ in params],
        validation_history=[],
        validation_dev_history=[],
        ffxml=ffxml,
        label=label,
    )


def test_record_validation_labels_the_values_by_replica():
    """Recorded in the history keyed by replica index and item name"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _validation_stub(
        [{"dself_Li": {}}, {"dself_Li": {}}],
        [{"dself_Li": 1.0}, {"dself_Li": 2.0}],
    )
    ThermodynamicTrainer._record_validation(stub, 3)

    assert stub.validation_history == [
        {
            "epoch": 3,
            "ffxml": "epoch_t-3.xml",
            "sample_0/dself_Li": 1.0,
            "sample_1/dself_Li": 2.0,
        }
    ]


def test_record_validation_keeps_the_values_of_the_untouched_replicas():
    """A replica that was not resampled is still recorded with its previous value"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _validation_stub(
        [{"dself_Li": {}}, {"dself_Li": {}}],
        [{"dself_Li": 1.0}, {"dself_Li": 2.0}],
    )
    ThermodynamicTrainer._record_validation(stub, 3)
    # Only sample_0 was resampled; keep the force field used at that point
    stub.validation_pred[0] = {"dself_Li": 1.5}
    stub.ffxml = "epoch_t-8.xml"
    ThermodynamicTrainer._record_validation(stub, 8)

    assert stub.validation_history[-1] == {
        "epoch": 8,
        "ffxml": "epoch_t-8.xml",
        "sample_0/dself_Li": 1.5,
        "sample_1/dself_Li": 2.0,
    }


def test_record_validation_is_skipped_without_any_target():
    """A run without validation configured creates no history"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _validation_stub([{}, {}], [{}, {}])
    ThermodynamicTrainer._record_validation(stub, 0)

    assert stub.validation_history == []


def test_update_validation_is_skipped_without_any_target():
    """With empty validation, no trajectory is read (a missing file does not crash)"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _validation_stub([{}], [{}])
    stub.pdbfile_vsite = ["nonexistent.pdb"]
    ThermodynamicTrainer._update_validation(stub, 0, "nonexistent.xtc")

    assert stub.validation_pred == [{}]
    assert stub.validation_dev == [{}]
    assert stub.validation_curves == [{}]


def test_resample_records_the_epoch_of_the_force_field_it_sampled_with(monkeypatch):
    """The recorded epoch is the number of the xml used for resampling (= _epoch + 1)"""
    import types
    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer import trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "get_target_pred_frame", lambda *a, **k: {})

    recorded = []
    stub = types.SimpleNamespace(
        _epoch=180,
        ffxml="xmlfiles/epoch_t-181.xml",
        estimator=types.SimpleNamespace(states=[], optimize_mbar=lambda: None),
        sampling_params=[{}],
        target_params=[{}],
        pdbfile_vsite=["x.pdb"],
        target_pred_frame=[{}],
        _resample_indices=lambda: [0],
        _run_md=lambda idx, name: "sample_0.xtc",
        _add_sample=lambda idx, name, xtc: None,
        _update_validation=lambda idx, xtc: None,
        _record_validation=lambda epoch: recorded.append(epoch),
    )
    ThermodynamicTrainer._resample(stub)

    # The trajectory was taken after after_step wrote epoch-181.xml, so record 181
    assert recorded == [181]


def test_record_validation_keeps_the_deviations_in_their_own_history():
    """Deviations stay in a history separate from the values, split per item"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub = _validation_stub(
        [{"rho": {}, "rdf_Li_O": {}}],
        [{"rho": 1.5}],
        dev=[{"rho": -0.05, "rdf_Li_O": 0.02}],
    )
    ThermodynamicTrainer._record_validation(stub, 3)

    # Only scalars carry values; deviations cover everything including distributions
    assert stub.validation_history == [
        {"epoch": 3, "ffxml": "epoch_t-3.xml", "sample_0/rho": 1.5}
    ]
    assert stub.validation_dev_history == [
        {
            "epoch": 3,
            "ffxml": "epoch_t-3.xml",
            "sample_0/rho": -0.05,
            "sample_0/rdf_Li_O": 0.02,
        }
    ]


# ---------------------------------------------------------- target history
def _target_stub(target_log, fresh=(True,)):
    """A two-target stub replica: a density and one RDF, both reweighted"""
    import types

    n = len(fresh)
    return types.SimpleNamespace(
        _epoch=4,
        target_log=target_log,
        loss=3.0,
        losses_per_replica=[1.5 for _ in range(n)],
        wresults=[
            {"density_gcm3": 0.9, "rdf": {"Li-O": jnp.ones(5)}} for _ in range(n)
        ],
        target_pred_frame=[
            {"density_gcm3": jnp.ones(3), "rdf": {"Li-O": jnp.ones((3, 5))}}
            for _ in range(n)
        ],
        _fresh_frames=list(fresh),
        sampling_params=[{} for _ in range(n)],
        target_history=[],
    )


def _record_targets(stub, neff=None):
    from imolcraft.trainer import ThermodynamicTrainer

    if neff is None:
        neff = [{"sample_0": 40.0, "total": 40.0}] * len(stub.sampling_params)
    ThermodynamicTrainer._record_targets(stub, "xmlfiles/epoch_t-4.xml", neff)


def test_target_record_low_keeps_the_scalars_only():
    """low: losses, neff, the resampled flag and the scalar targets"""
    stub = _target_stub("low")
    _record_targets(stub)

    assert stub.target_history == [
        {
            "epoch": 4,
            "ffxml": "xmlfiles/epoch_t-4.xml",
            "loss": 3.0,
            "sample_0/loss": 1.5,
            "sample_0/neff": {"sample_0": 40.0, "total": 40.0},
            "sample_0/resampled": True,
            "sample_0/density_gcm3": 0.9,
        }
    ]


def test_target_record_medium_adds_the_distribution_curves():
    stub = _target_stub("medium")
    _record_targets(stub)

    record = stub.target_history[0]
    assert record["sample_0/rdf/Li-O"].shape == (5,)
    # the reweighted curve, not the per-frame ones
    assert not any(key.startswith("sample_0/frames/") for key in record)


def test_target_record_all_adds_the_frames_of_the_fresh_replicas_only():
    """all: per-frame values ride along once per resampling, per replica"""
    stub = _target_stub("all", fresh=(True, False))
    _record_targets(stub, neff=[{"sample_0": 40.0}, None])

    record = stub.target_history[0]
    assert record["sample_0/resampled"] is True
    assert record["sample_1/resampled"] is False
    assert record["sample_1/neff"] is None
    assert record["sample_0/frames/density_gcm3"].shape == (3,)
    assert record["sample_0/frames/rdf/Li-O"].shape == (3, 5)
    assert "sample_1/frames/density_gcm3" not in record
    assert record["sample_1/rdf/Li-O"].shape == (5,)
    # recorded, so the frames count as seen: the next record has none
    assert stub._fresh_frames == [False, False]
    _record_targets(stub, neff=[{"sample_0": 40.0}, None])
    assert not any(
        key.startswith("sample_0/frames/") for key in stub.target_history[1]
    )


def test_target_record_none_records_nothing_but_clears_the_flags():
    stub = _target_stub("none")
    _record_targets(stub)

    assert stub.target_history == []
    assert stub._fresh_frames == [False]


def test_thermodynamic_records_the_targets_before_resampling():
    """after_step records with the ffxml of this epoch, before rendering the next"""
    import inspect

    from imolcraft.trainer import ThermodynamicTrainer

    src = inspect.getsource(ThermodynamicTrainer.__dict__["after_step"])
    assert src.index("ffxml = self.ffxml") < src.index("renderXML")
    assert src.index("self._record_targets(ffxml, neff)") < src.index(
        "self._resample()"
    )
    # the history rides in the checkpoint and a restart puts it back
    src = inspect.getsource(ThermodynamicTrainer.__dict__["write_checkpoint"])
    assert '"target_history": self.target_history' in src
    src = inspect.getsource(ThermodynamicTrainer.__dict__["from_checkpoint"])
    assert 'dump_dict.get("target_history", [])' in src
# ------------------------------------------- NaN loss recovery by resampling
def _retry_stub(retries, losses, epoch=5, n=2, estimator=True):
    """
    Minimal ``self`` for :meth:`ThermodynamicTrainer._retry_invalid_loss`.

    ``losses[0]`` is the loss handed to the retry loop, the rest are what the
    recomputations return in order. ``calls["resample"]`` counts the
    resampling rounds, ``calls["epochs"]`` the epochs they were filed under.
    """
    import types

    calls = {"loss": 0, "resample": 0, "epochs": []}
    seq = list(losses)

    def get_loss_gradients():
        calls["loss"] += 1
        return seq[min(calls["loss"], len(seq) - 1)], {"grads": calls["loss"]}

    def _resample(record_epoch=None):
        calls["resample"] += 1
        calls["epochs"].append(record_epoch)

    stub = types.SimpleNamespace(
        _epoch=epoch,
        ffxml="xmlfiles/epoch_x-5.xml",
        nan_resample_retries=retries,
        sampling_params=[{}] * n,
        resample=[False] * n,
        _nan_resampled=False,
        estimator=types.SimpleNamespace() if estimator else None,
        get_loss_gradients=get_loss_gradients,
        _resample=_resample,
    )
    return stub, calls, seq[0], {"grads": 0}


def test_base_trainer_attempts_no_recovery_and_thermodynamic_retries_once():
    """Nothing to renew in the base, one resampling round by default in the other"""
    import inspect

    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer.base import BaseTrainer

    # the base has nothing to resample, so a NaN comes straight back out
    loss, grads = BaseTrainer._retry_invalid_loss(
        object(), float("nan"), {"grads": 0}
    )
    assert bool(jnp.isnan(loss)) is True and grads == {"grads": 0}
    signature = inspect.signature(ThermodynamicTrainer.__init__)
    assert signature.parameters["nan_resample_retries"].default == 1


@pytest.mark.parametrize(
    "retries, losses, expected_calls, expect_nan",
    [
        (3, [1.5, 2.5], {"loss": 0, "resample": 0}, False),
        (2, [float("nan")] * 4, {"loss": 2, "resample": 2}, True),
        (0, [float("nan"), 1.0], {"loss": 0, "resample": 0}, True),
    ],
    ids=["finite-never-retried", "stays-invalid-after-rounds", "zero-retries"],
)
def test_the_retry_loop_stops_where_it_should(
    retries, losses, expected_calls, expect_nan
):
    from imolcraft.trainer import ThermodynamicTrainer

    stub, calls, loss, grads = _retry_stub(retries, losses)
    out_loss, out_grads = ThermodynamicTrainer._retry_invalid_loss(
        stub, loss, grads
    )

    assert {key: calls[key] for key in expected_calls} == expected_calls
    assert bool(jnp.isnan(out_loss)) is expect_nan
    if expected_calls["loss"] == 0:
        # nothing was recomputed, so the input comes back as it was
        assert out_grads == {"grads": 0}
        if not expect_nan:
            assert out_loss == pytest.approx(losses[0], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_an_invalid_loss_is_recovered_and_recomputed(bad):
    """A NaN or Inf loss is retried, and the retry replaces loss and gradients"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub, calls, loss, grads = _retry_stub(2, [bad, 0.25])
    out_loss, out_grads = ThermodynamicTrainer._retry_invalid_loss(
        stub, loss, grads
    )

    assert out_loss == 0.25
    assert out_grads == {"grads": 1}
    # one recovery was enough, so the second retry was never spent
    assert calls["loss"] == 1 and calls["resample"] == 1


def test_each_trainer_retries_its_own_loss_before_giving_up(sum_trainer_env,
                                                             monkeypatch):
    """The retry runs on the trainer holding the data; the perturbation after it"""
    import jax

    import imolcraft.trainer.base as base
    from imolcraft.trainer.base import BaseTrainer, SumTrainer

    make = sum_trainer_env
    events = []
    rescued = {"loss": jnp.float32(jnp.nan)}

    def retry(self, loss, grads):
        events.append(("retry", self.label))
        return rescued["loss"], grads

    def nan_loss(trainer):
        return lambda: (
            jnp.float32(jnp.nan),
            jax.tree_util.tree_map(jnp.zeros_like, trainer.ffparams),
        )

    monkeypatch.setattr(BaseTrainer, "_retry_invalid_loss", retry)
    monkeypatch.setattr(
        base, "_nan_recovery_gradients",
        lambda ffparams, epoch: events.append(("perturb",)) or ffparams,
    )

    # the retry fails: the perturbation follows it, once
    solo = make("solo")
    solo.setup()
    solo.get_loss_gradients = nan_loss(solo)
    solo.training_step()
    assert events == [("retry", "solo"), ("perturb",)]

    # the retry rescues each half on its own, so nothing is perturbed
    events.clear()
    rescued["loss"] = jnp.float32(0.5)
    joint = SumTrainer(
        make("t1"), make("t2"),
        opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    joint.setup()
    for sub in (joint.trainer1, joint.trainer2):
        sub.get_loss_gradients = nan_loss(sub)
    joint.training_step()
    assert sorted(events) == [("retry", "t1"), ("retry", "t2")]


def test_only_the_thermodynamic_half_of_a_sum_resamples(sum_trainer_env):
    """The plain half falls through the base no-op, the other one resamples"""
    import types

    import jax

    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    plain, thermo = make("plain"), make("thermo")
    calls = {"resample": 0, "epochs": []}

    def _resample(record_epoch=None):
        calls["resample"] += 1
        calls["epochs"].append(record_epoch)

    # give one half the resampling retry loop and the state it reads
    thermo._retry_invalid_loss = types.MethodType(
        ThermodynamicTrainer._retry_invalid_loss, thermo
    )
    thermo._epoch = 7
    thermo.ffxml = "xmlfiles/epoch_x-7.xml"
    thermo.nan_resample_retries = 1
    thermo.sampling_params = [{}, {}]
    thermo.resample = [False, False]
    thermo._nan_resampled = False
    thermo.estimator = types.SimpleNamespace()
    thermo._resample = _resample

    joint = SumTrainer(
        plain, thermo,
        opt_fftypes=["NonbondedForce/charge"], weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    joint.setup()
    for sub in (plain, thermo):
        sub.get_loss_gradients = (
            lambda sub=sub: (
                jnp.float32(jnp.nan),
                jax.tree_util.tree_map(jnp.zeros_like, sub.ffparams),
            )
        )
    joint.training_step()

    # only the thermodynamic half resamples, for the epoch it is retrying,
    # and the plain half has no _resample to call in the first place
    assert calls["resample"] == 1 and calls["epochs"] == [7]
    assert not hasattr(plain, "_resample")
    assert thermo.resample == [False, False]


def test_recovery_resamples_every_replica_for_the_epoch_being_retried():
    from imolcraft.trainer import ThermodynamicTrainer

    stub, calls, loss, grads = _retry_stub(
        1, [float("nan"), 0.5], epoch=665, n=3
    )
    ThermodynamicTrainer._retry_invalid_loss(stub, loss, grads)

    # the trajectories belong to the epoch being retried, not to the next one
    assert calls["epochs"] == [665]
    # every replica is renewed, and the flags are left clean for after_step
    assert stub.resample == [False, False, False]
    assert stub._nan_resampled is True


def test_recovery_does_nothing_before_setup():
    """Without an estimator there is nothing to resample into"""
    from imolcraft.trainer import ThermodynamicTrainer

    stub, calls, loss, grads = _retry_stub(
        1, [float("nan")] * 2, estimator=False
    )
    ThermodynamicTrainer._retry_invalid_loss(stub, loss, grads)
    assert calls["resample"] == 0
    assert stub.resample == [False, False]
    assert stub._nan_resampled is False


def test_after_step_does_not_resample_twice_for_the_same_invalid_loss():
    """A recovery resampling this step makes the one in after_step redundant"""
    import inspect

    from imolcraft.trainer import ThermodynamicTrainer

    src = inspect.getsource(ThermodynamicTrainer.__dict__["after_step"])
    assert "if loss_is_invalid and not self._nan_resampled:" in src
    # and the flag is cleared, so the next step is judged on its own
    assert "self._nan_resampled = False" in src


def test_resample_files_the_validation_record_under_the_given_epoch(monkeypatch):
    import types

    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer import trainer as trainer_module

    monkeypatch.setattr(
        trainer_module, "get_target_pred_frame", lambda *a, **k: {"frame": 1}
    )
    recorded = []
    stub = types.SimpleNamespace(
        _epoch=11,
        ffxml="ff.xml",
        resample_counter=42,
        sampling_params=[{}],
        pdbfile_vsite=["vs.pdb"],
        target_params=[{}],
        target_pred_frame=[None],
        estimator=types.SimpleNamespace(
            states=[], optimize_mbar=lambda: recorded.append("mbar")
        ),
        _resample_indices=lambda: [0],
        _run_md=lambda idx, name: f"{name}.xtc",
        _add_sample=lambda idx, name, xtc: None,
        _update_validation=lambda idx, xtc: None,
        _record_validation=lambda epoch: recorded.append(epoch),
    )

    ThermodynamicTrainer._resample(stub, record_epoch=stub._epoch)
    assert recorded == [11, "mbar"]
    assert stub.resample_counter == 0

    recorded.clear()
    ThermodynamicTrainer._resample(stub)
    assert recorded == [12, "mbar"]


# --------------------------------------- lower bounds on physical parameters
def _tree(sigma, epsilon, charge=(0.5, -0.5)):
    return {
        "NonbondedForce": {
            "sigma": jnp.array(sigma, dtype=jnp.float64),
            "epsilon": jnp.array(epsilon, dtype=jnp.float64),
            "charge": jnp.array(charge, dtype=jnp.float64),
        }
    }


def test_the_defaults_bound_sigma_and_epsilon_only():
    """A charge is signed and a torsion constant may change sign, so neither is bound"""
    from imolcraft.trainer.base import DEFAULT_PARAM_FLOORS

    assert set(DEFAULT_PARAM_FLOORS) == {
        "NonbondedForce/sigma",
        "NonbondedForce/epsilon",
    }
    # a sigma divides a distance, so it has to stay clear of zero, while a
    # switched-off Lennard-Jones site is a legitimate epsilon of zero
    assert DEFAULT_PARAM_FLOORS["NonbondedForce/sigma"] > 0.0
    assert DEFAULT_PARAM_FLOORS["NonbondedForce/epsilon"] == 0.0


def test_a_bound_the_force_field_does_not_carry_is_dropped():
    """A trainer fitting torsions alone carries no sigma, and must not raise"""
    from imolcraft.trainer.base import _resolve_param_floors

    torsions = {"PeriodicTorsionForce": {"proper_k": jnp.array([1.0])}}
    assert _resolve_param_floors(torsions, None) == {}
    assert _resolve_param_floors(
        torsions, {"HarmonicBondForce/k": 0.0, "PeriodicTorsionForce/proper_k": -5.0}
    ) == {"PeriodicTorsionForce/proper_k": -5.0}


def test_a_feasible_step_is_left_untouched():
    from imolcraft.trainer.base import _resolve_param_floors, enforce_param_floors

    previous = _tree([0.30, 0.31], [0.5, 0.6])
    stepped = _tree([0.29, 0.32], [0.4, 0.0])
    floors = _resolve_param_floors(stepped, None)

    out, report = enforce_param_floors(stepped, previous, floors)
    assert report == {}
    # the very same tree comes back, so nothing was copied for nothing
    assert out is stepped
    # an epsilon of zero is on its bound, not below it
    assert float(out["NonbondedForce"]["epsilon"][1]) == 0.0
    # and no bounds at all short-circuits the same way
    out, report = enforce_param_floors(_tree([-1.0], [-1.0]), previous, {})
    assert report == {} and float(out["NonbondedForce"]["sigma"][0]) == -1.0


def test_a_parameter_pushed_below_its_bound_is_held_at_the_previous_value():
    """Not parked on the bound: a sigma at the bound has no gradient left"""
    from imolcraft.trainer.base import _resolve_param_floors, enforce_param_floors

    previous = _tree([0.30, 0.31], [0.5, 0.6])
    stepped = _tree([-0.02, 0.32], [0.4, -0.1])
    floors = _resolve_param_floors(stepped, None)

    out, report = enforce_param_floors(stepped, previous, floors)

    assert list(out["NonbondedForce"]["sigma"]) == [0.30, 0.32]
    assert list(out["NonbondedForce"]["epsilon"]) == [0.4, 0.6]
    assert report["NonbondedForce/sigma"] == {"count": 1, "lowest": -0.02}
    assert report["NonbondedForce/epsilon"]["count"] == 1
    # neither input tree was written to
    assert list(previous["NonbondedForce"]["sigma"]) == [0.30, 0.31]
    assert list(stepped["NonbondedForce"]["sigma"]) == [-0.02, 0.32]


def test_a_previous_value_below_the_bound_is_raised_onto_it():
    """A force field that started out unphysical still comes out feasible"""
    from imolcraft.trainer.base import (
        DEFAULT_PARAM_FLOORS,
        _resolve_param_floors,
        enforce_param_floors,
    )

    previous = _tree([-0.5, 0.31], [0.5, 0.6])
    stepped = _tree([-0.6, 0.32], [0.5, 0.6])
    floors = _resolve_param_floors(stepped, None)

    out, _ = enforce_param_floors(stepped, previous, floors)
    assert float(out["NonbondedForce"]["sigma"][0]) == pytest.approx(
        DEFAULT_PARAM_FLOORS["NonbondedForce/sigma"]
    )


def test_the_after_update_hook_sees_the_corrected_parameters(sum_trainer_env):
    """The floors come before the hook, on the joint tree of a SumTrainer too"""
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    seen = {}

    def hook_for(name):
        def hook(ffparams):
            seen[name] = [float(v) for v in ffparams["NonbondedForce"]["sigma"]]
            return ffparams

        return hook

    # a learning rate of 1 nm per step takes every sigma well below zero
    solo = make("solo", opt_fftypes=["NonbondedForce/sigma"], lr=1.0, clip=10.0)
    solo.add_modifyfn("after_update", hook_for("solo"))
    solo.setup()
    before = [float(v) for v in solo.ffparams["NonbondedForce"]["sigma"]]
    solo.training_step()
    assert seen["solo"] == before

    joint = SumTrainer(
        make("t1", opt_fftypes=["NonbondedForce/sigma"]),
        make("t2", opt_fftypes=["NonbondedForce/sigma"]),
        opt_fftypes=["NonbondedForce/sigma"], weight=[1.0, 1.0], lr=1.0, clip=10.0,
    )
    joint.trainer1.add_modifyfn("after_update", hook_for("t1"))
    joint.add_modifyfn("after_update", hook_for("joint"))
    joint.setup()
    joint.training_step()
    assert set(seen) == {"solo", "t1", "joint"}
    assert all(value > 0.0 for values in seen.values() for value in values)


@pytest.mark.parametrize("given", [None, {}])
def test_a_real_trainer_resolves_the_bounds_it_was_given(sum_trainer_env, given):
    """None asks for the defaults of its force field, {} for nothing"""
    from imolcraft.trainer.base import DEFAULT_PARAM_FLOORS

    trainer = sum_trainer_env("t1", param_floors=given)
    expected = {} if given == {} else {
        name: float(floor) for name, floor in DEFAULT_PARAM_FLOORS.items()
    }
    assert trainer.param_floors == expected
    assert trainer.param_floors_given == given


def test_every_trainer_records_the_bounds_it_was_given():
    """A restart must not silently drop back to the defaults"""
    import inspect

    from imolcraft.trainer import DihedralTrainer, DistanceTrainer

    # SumTrainer is covered by the restart test below
    for cls in (DistanceTrainer, DihedralTrainer):
        src = inspect.getsource(cls.__dict__["write_checkpoint"])
        assert '"param_floors": self.param_floors_given' in src, cls.__name__

    from imolcraft.trainer import ThermodynamicTrainer

    # this one rebuilds itself from restart_args rather than from loose keys
    src = inspect.getsource(ThermodynamicTrainer.__dict__["__init__"])
    assert '"param_floors": param_floors' in src
    src = inspect.getsource(ThermodynamicTrainer.__dict__["from_checkpoint"])
    assert '"param_floors": param_floors' in src


def test_the_bounds_survive_a_sumtrainer_restart(sum_trainer_env, tmp_path):
    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
        param_floors={"NonbondedForce/sigma": 0.05},
    )
    trainer.setup()
    trainer.write_checkpoint(1)

    restored = SumTrainer.from_checkpoint(
        f"train_state_{trainer.label}.pkl", make("t1"), make("t2")
    )
    assert restored.param_floors == {"NonbondedForce/sigma": 0.05}


def test_a_real_step_cannot_drive_sigma_negative(sum_trainer_env, capsys):
    """End to end: the optimizer overshoots by far, and sigma stays physical"""
    trainer = sum_trainer_env(
        "sig", opt_fftypes=["NonbondedForce/sigma"], lr=1.0, clip=10.0
    )
    trainer.setup()
    before = [float(v) for v in trainer.ffparams["NonbondedForce"]["sigma"]]
    trainer.fit(steps=1, checkpoint_frequency=1000)
    after = [float(v) for v in trainer.ffparams["NonbondedForce"]["sigma"]]

    # a learning rate of 1 nm per step takes every sigma well below zero
    assert all(value > 0.0 for value in after)
    assert after == before
    out = capsys.readouterr().out
    assert "NonbondedForce/sigma was pushed below" in out
    assert "lr or clip is too large" in out


# -------------------------------------------------- guards against NaN and Inf
@pytest.mark.parametrize(
    "leaf, expected",
    [(2.0, True), (float("nan"), False), (float("inf"), False), (float("-inf"), False)],
)
def test_tree_is_finite_looks_into_every_leaf(leaf, expected):
    """One bad element anywhere in the nesting is enough"""
    from imolcraft.trainer.base import tree_is_finite

    tree = {
        "NonbondedForce": {
            "sigma": jnp.array([0.3, 0.35]),
            "epsilon": jnp.array([0.5, 0.0]),
        },
        "PeriodicTorsionForce": {"k": jnp.array([-1.0, leaf])},
    }
    assert tree_is_finite(tree) is expected
    assert tree_is_finite({}) is True


def test_a_finite_tree_is_handed_back_untouched():
    from imolcraft.trainer.base import restore_nonfinite_params

    stepped = _tree([0.3, 0.35], [0.5, 0.6])
    out, count = restore_nonfinite_params(stepped, _tree([0.2, 0.25], [0.4, 0.5]))

    assert count == 0
    assert out is stepped


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_only_the_non_finite_entries_go_back(bad):
    """A step good everywhere else is kept, entry by entry"""
    from imolcraft.trainer.base import restore_nonfinite_params

    previous = _tree([0.30, 0.31], [0.50, 0.51], charge=(0.5, -0.5))
    stepped = _tree([bad, 0.41], [0.60, bad], charge=(0.7, -0.7))
    out, count = restore_nonfinite_params(stepped, previous)

    assert count == 2
    # the entries that went bad hold exactly what they held before the step
    assert float(out["NonbondedForce"]["sigma"][0]) == 0.30
    assert float(out["NonbondedForce"]["epsilon"][1]) == 0.51
    # the ones that did not are the stepped values
    assert float(out["NonbondedForce"]["sigma"][1]) == pytest.approx(
        0.41, rel=1e-6, abs=1e-12
    )
    assert float(out["NonbondedForce"]["epsilon"][0]) == pytest.approx(
        0.60, rel=1e-6, abs=1e-12
    )
    # a charge is not bounded but is still rescued from being non-finite
    assert jnp.allclose(
        out["NonbondedForce"]["charge"],
        jnp.array([0.7, -0.7]),
        rtol=1e-6,
        atol=1e-12,
    )
    # neither input tree was written to
    assert out is not stepped
    assert not jnp.isfinite(stepped["NonbondedForce"]["sigma"][0])
    assert float(previous["NonbondedForce"]["sigma"][0]) == 0.30
    assert float(previous["NonbondedForce"]["epsilon"][1]) == 0.51


def test_a_finite_loss_with_bad_gradients_still_perturbs(sum_trainer_env,
                                                         monkeypatch):
    """A loss can be finite and still differentiate into NaN or Inf"""
    import jax

    import imolcraft.trainer.base as base
    from imolcraft.trainer.base import tree_is_finite

    trainer = sum_trainer_env("grad", opt_fftypes=["NonbondedForce/sigma"])
    trainer.setup()
    before = trainer.ffparams

    def bad_gradients():
        grads = jax.tree_util.tree_map(lambda x: jnp.full_like(x, jnp.nan),
                                       trainer.ffparams)
        return jnp.float32(1.0), grads

    trainer.get_loss_gradients = bad_gradients
    calls = []
    real = base._nan_recovery_gradients
    monkeypatch.setattr(
        base, "_nan_recovery_gradients",
        lambda *args: (calls.append(1), real(*args))[1],
    )
    trainer.training_step()

    # the perturbation route was taken and nothing non-finite got through
    assert len(calls) == 1
    assert tree_is_finite(trainer.ffparams)
    assert not jnp.allclose(
        trainer.ffparams["NonbondedForce"]["sigma"],
        before["NonbondedForce"]["sigma"],
        rtol=1e-6,
        atol=1e-12,
    )


def test_non_finite_parameters_never_reach_the_force_field(sum_trainer_env,
                                                           monkeypatch, capsys):
    """Whatever the optimizer produces, the step ends on a finite tree"""
    import jax

    import imolcraft.trainer.base as base
    from imolcraft.trainer.base import tree_is_finite

    trainer = sum_trainer_env("bad", opt_fftypes=["NonbondedForce/sigma"])
    trainer.setup()
    before = [float(v) for v in trainer.ffparams["NonbondedForce"]["sigma"]]

    # an update straight out of a poisoned optimizer state
    monkeypatch.setattr(
        base.optax, "apply_updates",
        lambda params, updates: jax.tree_util.tree_map(
            lambda x: jnp.full_like(x, jnp.nan), params
        ),
    )
    trainer.training_step()

    assert tree_is_finite(trainer.ffparams)
    after = [float(v) for v in trainer.ffparams["NonbondedForce"]["sigma"]]
    assert after == before
    assert "came out NaN or Inf after the update" in capsys.readouterr().out


def _sigma_epsilon_gradients(trainer, sigma, epsilon):
    """Gradients of ``trainer`` with sigma and epsilon filled with the given values"""
    import jax

    grads = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 0.1, trainer.ffparams)
    grads["NonbondedForce"]["sigma"] = jnp.full_like(
        trainer.ffparams["NonbondedForce"]["sigma"], sigma
    )
    grads["NonbondedForce"]["epsilon"] = jnp.full_like(
        trainer.ffparams["NonbondedForce"]["epsilon"], epsilon
    )
    return jnp.float32(1.0), grads


def _count_recovery_calls(monkeypatch):
    """Spy on the perturbation route and return the list its calls are added to"""
    import imolcraft.trainer.base as base

    calls = []
    real = base._nan_recovery_gradients
    monkeypatch.setattr(
        base, "_nan_recovery_gradients",
        lambda *args: (calls.append(1), real(*args))[1],
    )
    return calls


def test_repeated_nan_losses_do_not_push_the_parameters_away(sum_trainer_env):
    """A row of NaN epochs wanders around the start instead of leaving it"""
    lr, steps = 1e-4, 100
    trainer = sum_trainer_env("nan", opt_fftypes=["NonbondedForce/sigma"], lr=lr)
    trainer.setup()
    before = trainer.ffparams["NonbondedForce"]["sigma"]
    grads = trainer.ffparams
    trainer.get_loss_gradients = lambda: (jnp.float32(jnp.nan), grads)
    for trainer._epoch in range(steps):
        trainer.training_step()

    shift = jnp.abs(trainer.ffparams["NonbondedForce"]["sigma"] - before)
    # the same gradients every time would add up to steps * lr
    assert 0 < float(jnp.max(shift)) < 0.5 * steps * lr


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_bad_gradients_outside_opt_fftypes_keep_the_real_gradient(
    bad, sum_trainer_env, monkeypatch, capsys
):
    """A virtual site's epsilon going NaN must not throw away the sigma gradient"""
    from imolcraft.trainer.base import tree_is_finite

    trainer = sum_trainer_env("skip", opt_fftypes=["NonbondedForce/sigma"])
    trainer.setup()
    before = trainer.ffparams["NonbondedForce"]["sigma"]
    trainer.get_loss_gradients = lambda: _sigma_epsilon_gradients(trainer, 0.1, bad)
    calls = _count_recovery_calls(monkeypatch)
    trainer.training_step()

    assert calls == []
    assert bool(jnp.all(trainer.ffparams["NonbondedForce"]["sigma"] < before))
    assert tree_is_finite(trainer.ffparams)
    out = capsys.readouterr().out
    assert "not optimized (NonbondedForce/epsilon) were set to zero" in out
    assert "Skipping this step" not in out


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_bad_gradients_of_an_optimized_parameter_still_perturb(
    bad, sum_trainer_env, monkeypatch, capsys
):
    """One bad optimized leaf is enough, even when everything else is finite"""
    trainer = sum_trainer_env("opt", opt_fftypes=["NonbondedForce/sigma"])
    trainer.setup()
    trainer.get_loss_gradients = lambda: _sigma_epsilon_gradients(trainer, bad, 0.1)
    calls = _count_recovery_calls(monkeypatch)
    trainer.training_step()

    assert len(calls) == 1
    assert "Skipping this step" in capsys.readouterr().out


def test_a_nan_loss_perturbs_even_with_finite_optimized_gradients(monkeypatch):
    from imolcraft.trainer.base import _guard_gradients

    calls = _count_recovery_calls(monkeypatch)
    grads = {"A": {"x": jnp.array([1.0]), "y": jnp.array([jnp.nan])}}
    _guard_gradients(jnp.float32(jnp.nan), grads, grads, ["A/x"], 0)

    assert len(calls) == 1


def test_sumtrainer_keeps_the_real_gradient_past_bad_unoptimized_leaves(
    sum_trainer_env, monkeypatch, capsys
):
    """Both the guard of each half and the joint one let the step through"""
    from imolcraft.trainer.base import SumTrainer, tree_is_finite

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1", opt_fftypes=["NonbondedForce/sigma"]),
        make("t2", opt_fftypes=["NonbondedForce/sigma"]),
        opt_fftypes=["NonbondedForce/sigma"], weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    before = trainer.ffparams["NonbondedForce"]["sigma"]
    for sub in (trainer.trainer1, trainer.trainer2):
        sub.get_loss_gradients = (
            lambda sub=sub: _sigma_epsilon_gradients(sub, 0.1, jnp.nan)
        )
    calls = _count_recovery_calls(monkeypatch)
    trainer.training_step()

    assert calls == []
    assert bool(jnp.all(trainer.ffparams["NonbondedForce"]["sigma"] < before))
    assert tree_is_finite(trainer.ffparams)
    out = capsys.readouterr().out
    assert "NonbondedForce/epsilon" in out
    assert "Skipping this step" not in out


@pytest.mark.parametrize(
    "sub_fftypes, sigma, epsilon, expected_recoveries",
    [
        # epsilon is optimized by the subs only, so its NaN must not perturb
        (["NonbondedForce/sigma", "NonbondedForce/epsilon"], 0.1, jnp.nan, 0),
        # sigma is optimized by the parent only, so its NaN must not be zeroed
        (["NonbondedForce/charge"], jnp.nan, 0.1, 2),
    ],
    ids=["optimized-by-subs-only", "optimized-by-parent-only"],
)
def test_sumtrainer_guards_the_halves_by_the_parent_opt_fftypes(
    sub_fftypes, sigma, epsilon, expected_recoveries, sum_trainer_env, monkeypatch,
    capsys,
):
    """The joint optimizer steps the parameters, so its opt_fftypes decide"""
    from imolcraft.trainer.base import SumTrainer, tree_is_finite

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1", opt_fftypes=sub_fftypes),
        make("t2", opt_fftypes=sub_fftypes),
        opt_fftypes=["NonbondedForce/sigma"], weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    before = trainer.ffparams["NonbondedForce"]["sigma"]
    for sub in (trainer.trainer1, trainer.trainer2):
        sub.get_loss_gradients = (
            lambda sub=sub: _sigma_epsilon_gradients(sub, sigma, epsilon)
        )
    calls = _count_recovery_calls(monkeypatch)
    trainer.training_step()

    # one guard per half, each deciding the way the parent's list says
    assert len(calls) == expected_recoveries
    assert tree_is_finite(trainer.ffparams)
    out = capsys.readouterr().out
    assert ("Skipping this step" in out) is (expected_recoveries > 0)
    if expected_recoveries == 0:
        assert bool(jnp.all(trainer.ffparams["NonbondedForce"]["sigma"] < before))
        assert "not optimized (NonbondedForce/epsilon)" in out


@pytest.mark.parametrize(
    "keys, opt_fftypes, expected",
    [
        (("NonbondedForce", "sigma"), ["NonbondedForce/sigma"], True),
        (("NonbondedForce", "epsilon"), ["NonbondedForce/sigma"], False),
        (("A", "B", "c"), ["A/B/c"], True),
        (("A", "B", "d"), ["A/B/c"], False),
        (("A", "B", "c"), ["A/B"], True),
        (("A", "C", "c"), ["A/B"], False),
        # whole keys are compared, not a shared string prefix
        (("NonbondedForce", "sigma"), ["NonbondedForce/sig"], False),
        # a leaf above the path of an entry is not selected by it
        (("A", "B"), ["A/B/c"], False),
        (("A", "B"), [], False),
    ],
)
def test_is_optimized_walks_the_split_keys(keys, opt_fftypes, expected):
    from imolcraft.trainer.base import _is_optimized

    assert _is_optimized(keys, opt_fftypes) is expected


def test_guard_zeroes_only_the_bad_entries_of_unoptimized_leaves(capsys):
    """Finite entries, optimized leaves and integer leaves are left as they are"""
    from imolcraft.trainer.base import _guard_gradients

    optimized = jnp.array([1e-30, -0.0, 2.5], dtype=jnp.float32)
    integers = jnp.array([2, 3], dtype=jnp.int32)
    grads = {
        "A": {
            "B": {
                "opt": optimized,
                "skip": jnp.array([[jnp.nan, 1.5], [jnp.inf, -jnp.inf]]),
            },
            "n": integers,
        },
        "C": {"fine": jnp.array([4.0, 5.0])},
    }
    out = _guard_gradients(jnp.float32(1.0), grads, grads, ["A/B/opt"], 0)

    assert out["A"]["B"]["opt"] is optimized
    assert out["A"]["n"] is integers
    assert out["C"]["fine"] is grads["C"]["fine"]
    skip = out["A"]["B"]["skip"]
    assert skip.dtype == grads["A"]["B"]["skip"].dtype and skip.shape == (2, 2)
    assert skip.tolist() == [[0.0, 1.5], [0.0, 0.0]]
    # the input was not written to
    assert bool(jnp.isnan(grads["A"]["B"]["skip"][0, 0]))
    assert "(A/B/skip) were set to zero" in capsys.readouterr().out


def test_guard_treats_every_leaf_below_a_subtree_entry_as_optimized(monkeypatch):
    from imolcraft.trainer.base import _guard_gradients

    calls = _count_recovery_calls(monkeypatch)
    grads = {"A": {"B": {"x": jnp.array([jnp.nan]), "y": jnp.array([1.0])}}}
    _guard_gradients(jnp.float32(1.0), grads, grads, ["A/B"], 0)

    assert len(calls) == 1


def test_guard_hands_finite_gradients_back_untouched(capsys):
    from imolcraft.trainer.base import _guard_gradients

    grads = {"A": {"x": jnp.array([1.0]), "n": jnp.array([1], dtype=jnp.int32)}}
    assert _guard_gradients(jnp.float32(1.0), grads, grads, ["A/x"], 0) is grads
    assert "Warning" not in capsys.readouterr().out


def _fit_stub(losses, tmp_path):
    """Minimal ``self`` for :meth:`BaseTrainer.fit` returning fixed losses"""
    import types

    seq = list(losses)
    rendered = []

    def training_step():
        stub.loss = seq[stub._epoch]
        stub.ffparams = {"step": stub._epoch}

    stub = types.SimpleNamespace(
        loss=None,
        ffparams={"step": -1},
        losses=[],
        epochs=[],
        best_params=None,
        best_epoch=None,
        best_loss=None,
        label=str(tmp_path / "stub"),
        _epoch=0,
        before_step=lambda: None,
        after_step=lambda: None,
        training_step=training_step,
        write_checkpoint=lambda frequency: None,
        ff=types.SimpleNamespace(renderXML=lambda path: rendered.append(path)),
    )
    return stub, rendered


def test_the_best_force_field_is_the_one_its_loss_was_measured_with(tmp_path):
    """
    The loss of an epoch belongs to the parameters the step starts with. The
    snapshot used to be taken after the update and after after_step had put
    the updated parameters into the force field, one step too late.
    """
    from imolcraft.trainer.base import BaseTrainer

    stub, _ = _fit_stub([3.0, 1.0, 2.0], tmp_path)
    in_force_field = {"value": stub.ffparams}
    written = []
    stub.ff.renderXML = lambda path: written.append(in_force_field["value"])
    stub.after_step = lambda: in_force_field.update(value=stub.ffparams)
    BaseTrainer.fit(stub, steps=3, checkpoint_frequency=1000)

    assert stub.best_epoch == 1
    # epoch 1 starts with what the step of epoch 0 left behind
    assert stub.best_params == {"step": 0}
    # and the two files were written with the parameters of their own loss
    assert written == [{"step": -1}, {"step": 0}]


def test_sumtrainer_best_xml_is_the_force_field_before_the_update(sum_trainer_env):
    """The same on a real trainer: a constant loss leaves epoch 0 the best"""
    import jax

    from imolcraft.trainer.base import SumTrainer

    make = sum_trainer_env
    trainer = SumTrainer(
        make("t1"), make("t2"), opt_fftypes=["NonbondedForce/charge"],
        weight=[1.0, 1.0], lr=0.01, clip=0.1,
    )
    trainer.setup()
    start = trainer.ffparams
    trainer.ff.renderXML("start.xml")
    trainer.fit(steps=2, checkpoint_frequency=1000)

    assert trainer.best_epoch == 0
    assert jax.tree_util.tree_all(
        jax.tree_util.tree_map(
            lambda a, b: bool(jnp.array_equal(a, b)), trainer.best_params, start
        )
    )
    with open(f"{trainer.label}_best.xml") as best, open("start.xml") as first:
        assert best.read() == first.read()
    # the step did move the charges, so the file after it is another one
    with open(f"{trainer.label}_best.xml") as best, open(
        f"xmlfiles/epoch_{trainer.label}-1.xml"
    ) as updated:
        assert best.read() != updated.read()


def test_a_nan_epoch_does_not_freeze_the_best_force_field(tmp_path):
    """min() over a history holding a NaN returns NaN and never compares True"""
    from imolcraft.trainer.base import BaseTrainer

    nan = float("nan")
    stub, rendered = _fit_stub([nan, 3.0, 1.0], tmp_path)
    BaseTrainer.fit(stub, steps=3, checkpoint_frequency=1000)

    assert stub.best_loss == pytest.approx(1.0, rel=1e-6, abs=1e-12)
    assert stub.best_epoch == 2
    # the parameters the loss of epoch 2 was measured with are those the
    # step of epoch 1 left behind
    assert stub.best_params == {"step": 1}
    # the NaN epoch is still in the history, it is just never the best one
    assert len(stub.losses) == 3 and jnp.isnan(jnp.float32(stub.losses[0]))
    # epoch 1 and epoch 2 each improved on what came before
    assert len(rendered) == 2


def _best_stub(losses, epochs):
    """Minimal ``self`` for :meth:`BaseTrainer._restore_best`"""
    import types

    return types.SimpleNamespace(
        losses=list(losses),
        epochs=list(epochs),
        best_params=None,
        best_epoch=None,
        best_loss=None,
    )


def test_a_recorded_best_snapshot_is_restored_as_it_stands():
    from imolcraft.trainer.base import BaseTrainer

    stub = _best_stub([3.0, 1.0, 2.0], [0, 1, 2])
    BaseTrainer._restore_best(
        stub,
        {"best_params": {"step": 1}, "best_epoch": 1, "best_loss": 1.0},
    )

    assert stub.best_params == {"step": 1}
    assert stub.best_epoch == 1
    assert stub.best_loss == pytest.approx(1.0, rel=1e-6, abs=1e-12)


def test_an_old_checkpoint_takes_its_best_from_the_history():
    """Before the snapshot was recorded the run printed the historical minimum"""
    from imolcraft.trainer.base import BaseTrainer

    stub = _best_stub([float("nan"), 3.0, 1.0, 2.0], [10, 11, 12, 13])
    BaseTrainer._restore_best(stub, {"losses": stub.losses})

    assert stub.best_loss == pytest.approx(1.0, rel=1e-6, abs=1e-12)
    assert stub.best_epoch == 12
    # the parameters of that epoch were never recorded, so there is no snapshot
    assert stub.best_params is None


def test_a_history_of_nothing_but_nan_leaves_the_best_unset():
    from imolcraft.trainer.base import BaseTrainer

    nan = float("nan")
    stub = _best_stub([nan, nan], [0, 1])
    BaseTrainer._restore_best(stub, {})

    assert stub.best_loss is None
    assert stub.best_epoch is None
    assert stub.best_params is None

    empty = _best_stub([], [])
    BaseTrainer._restore_best(empty, {})
    assert empty.best_loss is None and empty.best_epoch is None


# ------------------------------------------------ MD software of a sampling block
SUPERCELL_PDB = os.path.join(TESTS, "data", "supercell_bonds.pdb")
NOVSITE_FFXML = os.path.join(TESTS, "data", "supercell_bonds_novsite.xml")
VSITE_FFXML = os.path.join(TESTS, "data", "vsite_average2.xml")
CHARGED_VSITE_FFXML = os.path.join(TESTS, "data", "vsite_average2_charged.xml")


def _sampling_block(**overrides):
    """A sampling block as an existing YAML writes it, anneal_interval: 100 included"""
    block = {
        "init_structure": SUPERCELL_PDB,
        "ensemble": "nvt",
        "rcut_nm": 1.2,
        "temperature_K": 300.0,
        "nonbondedmethod": "PME",
        "neff": 2,
        "relax_steps": 10,
        "prod_steps": 10,
        "nstxout": 5,
        "anneal_interval": 100,
        "pressure_bar": 1.0,
    }
    block.update(overrides)
    return block


@pytest.fixture
def thermo_trainer_env(tmp_path, monkeypatch):
    """Build a ThermodynamicTrainer without running setup (no MD, no MBAR)"""
    pytest.importorskip("dmff")
    monkeypatch.chdir(tmp_path)
    from imolcraft.trainer import ThermodynamicTrainer

    def make(sampling_params, ffxml=NOVSITE_FFXML, **kwargs):
        options = {
            "ffxml_list": [ffxml],
            "nums_ffxml": [1],
            "pdbfile": SUPERCELL_PDB,
            "loss_fn": None,
            "sampling_params": sampling_params,
            "target_params": [
                {"density_gcm3": {"weight": 1.0, "gt": 0.4}}
            ] * len(sampling_params),
            "opt_fftypes": ["NonbondedForce/charge"],
            "label": "engine",
            "md_log": "none",
        }
        options.update(kwargs)
        return ThermodynamicTrainer(**options)

    return make


def test_software_gromacs_in_a_sampling_block_selects_the_gmx_backend(
    thermo_trainer_env,
):
    """F9: the key reaches the calculator with pressure_bar and the GROMACS settings"""
    from imolcraft.calculator import GMXCalculator

    trainer = thermo_trainer_env(
        [_sampling_block(software="gromacs", ensemble="isonpt", pressure_bar=3.0,
                         ntomp=2, workdir="gmxrun")],
        device="CUDA", md_log="file", md_logfile="md.log",
    )
    calculator = trainer.md_calculators[0]
    assert calculator.software == "gromacs"
    assert type(calculator.backend) is GMXCalculator
    assert calculator.backend.pressure_bar == 3.0
    assert calculator.backend.ntomp == 2 and calculator.backend.workdir == "gmxrun"
    # the run-time settings of the trainer win over the block, on the backend
    assert calculator.backend.device == "CUDA"
    assert calculator.backend.md_log == "file"
    assert calculator.backend.md_logfile == "md.log"
    # the same key feeds the PV term of the reweighting
    assert trainer.P_bar == [3.0]


def test_each_replica_picks_its_own_software(thermo_trainer_env):
    from imolcraft.calculator import GMXCalculator, OpenMMCalculator

    trainer = thermo_trainer_env(
        [_sampling_block(), _sampling_block(software="gromacs")]
    )
    assert [c.software for c in trainer.md_calculators] == ["openmm", "gromacs"]
    assert type(trainer.md_calculators[0].backend) is OpenMMCalculator
    assert type(trainer.md_calculators[1].backend) is GMXCalculator


def test_a_virtual_site_force_field_runs_under_gromacs(thermo_trainer_env):
    """F10: the GROMACS exporter writes virtual sites, so the trainer takes the pair"""
    trainer = thermo_trainer_env([_sampling_block(software="gromacs")], ffxml=VSITE_FFXML)
    assert trainer.num_vsites == 2
    assert trainer.md_calculators[0].software == "gromacs"


def test_the_checkpoint_records_the_software_and_restores_the_backend(
    thermo_trainer_env, tmp_path
):
    """The md_params carry software, so a restart builds the same backends"""
    import pickle

    from imolcraft.calculator import GMXCalculator, OpenMMCalculator
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env(
        [_sampling_block(), _sampling_block(software="gromacs", ntomp=2)]
    )
    trainer.opt_state = None  # set by setup, which is not run here
    trainer.write_checkpoint(1)

    ckpt = tmp_path / "train_state_engine.pkl"
    with open(ckpt, "rb") as handle:
        dump = pickle.load(handle)
    assert [r["software"] for r in dump["md_params"]] == ["openmm", "gromacs"]
    assert dump["md_params"][0]["pressure_bar"] == 1.0
    assert "ntomp" not in dump["md_params"][0] and dump["md_params"][1]["ntomp"] == 2

    restored = ThermodynamicTrainer.from_checkpoint(
        str(ckpt), loss_fn=lambda *args: 0.0, setup=False, md_log="stdout"
    )
    assert type(restored.md_calculators[0].backend) is OpenMMCalculator
    assert type(restored.md_calculators[1].backend) is GMXCalculator
    assert restored.md_calculators[1].backend.ntomp == 2
    # the override given to from_checkpoint reached the backends
    assert all(c.backend.md_log == "stdout" for c in restored.md_calculators)


def test_new_sampling_params_replace_the_recorded_md(thermo_trainer_env, tmp_path):
    """The MD has to sample the state the reweighting assumes"""
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block(anneal_interval=7)], device="CUDA")
    trainer.opt_state = None
    trainer.write_checkpoint(1)

    block = _sampling_block(temperature_K=400.0, prod_steps=20, pressure_bar=5.0)
    del block["anneal_interval"]
    restored = ThermodynamicTrainer.from_checkpoint(
        str(tmp_path / "train_state_engine.pkl"),
        loss_fn=lambda *args: 0.0, sampling_params=[block], setup=False,
    )
    backend = restored.md_calculators[0].backend
    assert restored.T_K == [400.0] and backend.temperature_K == 400.0
    assert restored.P_bar == [5.0] and backend.pressure_bar == 5.0
    assert backend.prod_steps == 20
    # a key left out takes the default, not the value of the checkpoint
    assert backend.anneal_interval == backend.SETTINGS["anneal_interval"]
    # what belongs to the run is still restored
    assert backend.device == "CUDA" and backend.md_log == "none"


def test_a_new_sampling_block_brings_its_own_structure(thermo_trainer_env, tmp_path):
    """MD and potential have to agree on the atoms, for a bare dict as well"""
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block()])
    trainer.opt_state = None
    trainer.write_checkpoint(1)

    pdbfile = str(tmp_path / "two.pdb")
    _two_molecule_pdb(pdbfile, [(2.0, 0, 0), (0, 2.0, 0), (0, 0, 2.0)])
    block = _sampling_block(init_structure=pdbfile)
    for sampling_params in (block, [block]):
        restored = ThermodynamicTrainer.from_checkpoint(
            str(tmp_path / "train_state_engine.pkl"),
            loss_fn=lambda *args: 0.0, sampling_params=sampling_params, setup=False,
        )
        assert restored.pdbfile == [pdbfile]
        assert restored.md_calculators[0].init_structure == pdbfile
        n_atoms = trainer.topology[0].getNumAtoms()
        assert restored.topology[0].getNumAtoms() == 2 * n_atoms


def test_a_checkpoint_written_before_the_choice_restores_as_openmm(
    thermo_trainer_env, tmp_path
):
    """C4: md_params without software (nor pressure_bar) still read"""
    import pickle

    from imolcraft.calculator import OpenMMCalculator
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block()])
    trainer.opt_state = None
    trainer.write_checkpoint(1)
    ckpt = tmp_path / "train_state_engine.pkl"
    with open(ckpt, "rb") as handle:
        dump = pickle.load(handle)
    for record in dump["md_params"]:
        del record["software"], record["pressure_bar"]
    with open(ckpt, "wb") as handle:
        pickle.dump(dump, handle)

    restored = ThermodynamicTrainer.from_checkpoint(
        str(ckpt), loss_fn=lambda *args: 0.0, setup=False
    )
    assert restored.md_calculators[0].software == "openmm"
    assert type(restored.md_calculators[0].backend) is OpenMMCalculator
    assert restored.md_calculators[0].backend.pressure_bar == 1.0


# ------------------------------------------- virtual-site weights and the XML
def test_vsite_weights_go_back_to_the_molecule_they_came_from(tmp_path):
    """
    The XML lists BF4- first, the box sulfolane: writing parameters nobody has
    changed back into the force field must leave its weights as they are.
    """
    pytest.importorskip("dmff")
    from dmff import Hamiltonian
    from openmm import app

    data = os.path.join(TESTS, "data")

    def weights(ff):
        return {
            (residue["name"], site["siteName"]): (
                float(site["weight1"]), float(site["weight2"])
            )
            for residue in ff.ffinfo["Residues"] for site in residue["vsites"]
        }

    ffxml = os.path.join(data, "vsite_mix_sl_bf4.xml")
    ff = Hamiltonian(ffxml)
    ff.createPotential(app.PDBFile(os.path.join(data, "vsite_mix_block.pdb")).topology)
    ff = dmff_utils.update_ffinfo_from_params(ff, ff.getParameters().parameters)
    ff.renderXML(str(tmp_path / "written.xml"))

    expected = weights(Hamiltonian(ffxml))
    written = weights(Hamiltonian(str(tmp_path / "written.xml")))
    assert len(set(expected.values())) == 2
    assert written.keys() == expected.keys()
    for site, values in expected.items():
        assert written[site] == pytest.approx(values), site


def test_sum_trainer_keeps_the_virtual_site_weights(thermo_trainer_env):
    import jax
    from imolcraft.trainer.base import SumTrainer

    first, second = (
        thermo_trainer_env([_sampling_block()], ffxml=VSITE_FFXML, label=label)
        for label in ("a", "b")
    )
    joint = SumTrainer(first, second, opt_fftypes=["VirtualSite/vsite_w2_type_2"])
    assert jax.tree_util.tree_structure(joint.ffparams) == (
        jax.tree_util.tree_structure(joint.ffparams_mapping)
    )
    np.testing.assert_allclose(
        joint.ffparams["VirtualSite"]["vsite_w2_type_2"],
        np.concatenate([
            trainer.ffparams["VirtualSite"]["vsite_w2_type_2"]
            for trainer in (first, second)
        ]),
    )


# ---------------------------------- GROMACS trajectories before the reweighting
def _two_molecule_pdb(path, cell):
    """Two copies of the test molecule, 0.6 nm apart, in the given cell (nm)"""
    from openmm import Vec3, app, unit

    pdb = app.PDBFile(SUPERCELL_PDB)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    shift = Vec3(0.0, 0.6, 0.0) * unit.nanometer
    modeller.add(pdb.topology, [position + shift for position in pdb.positions])
    modeller.topology.setPeriodicBoxVectors(
        [Vec3(*vector) for vector in cell] * unit.nanometer
    )
    with open(path, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    return str(path)


@pytest.mark.parametrize("ffxml", [NOVSITE_FFXML, CHARGED_VSITE_FFXML],
                         ids=["novsite", "vsite"])
@pytest.mark.parametrize(
    "cell",
    [[(4, 0, 0), (0, 4, 0), (0, 0, 4)], [(4, 0, 0), (1, 4, 0), (1, -1, 4)]],
    ids=["cubic", "triclinic"],
)
def test_reference_energy_does_not_depend_on_how_gromacs_wraps_the_atoms(
    thermo_trainer_env, tmp_path, ffxml, cell
):
    """
    Frames that differ only by a translation of everything, each atom wrapped
    into the box on its own, are one configuration with one energy.
    """
    import mdtraj as md
    from dmff.mbar import MBAREstimator
    from openmm import unit

    pdb = _two_molecule_pdb(tmp_path / "two.pdb", cell)
    trainer = thermo_trainer_env(
        [_sampling_block(init_structure=pdb, software="gromacs")],
        ffxml=ffxml, pdbfile=pdb, nums_ffxml=[2], device="CPU",
    )
    _, positions, system = trainer.md_calculators[0].backend._build_system(
        trainer.ffxml
    )
    # on the 0.001 nm grid of an xtc, so that all frames are rounded alike
    whole = np.round(np.asarray(positions.value_in_unit(unit.nanometer)), 3)
    cell = np.array(cell, dtype=float)
    frames = []
    for step in range(8):
        fractional = (whole + step / 8 * cell.sum(axis=0)) @ np.linalg.inv(cell)
        frames.append((fractional - np.floor(fractional)) @ cell)
    traj = md.Trajectory(np.array(frames), md.load(trainer.pdbfile_vsite[0]).topology)
    traj.unitcell_vectors = np.array([cell] * len(frames))
    traj.save_xtc("wrapped.xtc")

    trainer.estimator = MBAREstimator()
    trainer._add_sample(0, "sample_0", "wrapped.xtc")

    # each molecule is back in one piece, its virtual sites with it
    xyz = trainer.estimator.samples[0].trajectory.xyz
    per_molecule = len(whole) // 2
    for start in (0, per_molecule):
        molecule = slice(start, start + per_molecule)
        np.testing.assert_allclose(
            xyz[:, molecule] - xyz[:, [start]],
            np.broadcast_to(whole[molecule] - whole[start], xyz[:, molecule].shape),
            atol=2e-3,
        )
    # and the reference energy, in kT, is that of the first frame
    energies = np.ravel(trainer.estimator.states[0].calc_energy(
        trainer.estimator.samples[0].trajectory
    ))
    np.testing.assert_allclose(energies, energies[0], atol=0.05)


def test_monatomic_ions_have_nothing_to_rejoin():
    import mdtraj as md
    import openmm
    from imolcraft.trainer.trainer import _make_molecules_whole

    topology = md.Topology()
    chain = topology.add_chain()
    system = openmm.System()
    for _ in range(2):
        topology.add_atom("Li", md.element.lithium, topology.add_residue("LI", chain))
        system.addParticle(6.94)
    xyz = np.array([[[0.1, 0.1, 0.1], [3.9, 3.9, 3.9]]])
    traj = md.Trajectory(xyz, topology)
    traj.unitcell_vectors = 4.0 * np.eye(3)[None]
    _make_molecules_whole(traj, system)
    np.testing.assert_allclose(traj.xyz, xyz, atol=1e-6)


# --------------------------------------------------------- nested SumTrainer
def _nested(make, **leaf_options):
    """SumTrainer(SumTrainer(a, b), c), the options going to every trainer"""
    from imolcraft.trainer.base import SumTrainer

    options = {"opt_fftypes": ["NonbondedForce/charge"], "lr": 0.01, "clip": 0.1}
    leaves = [make(label, **leaf_options) for label in "abc"]
    inner = SumTrainer(*leaves[:2], **options)
    return SumTrainer(inner, leaves[2], **options), inner, leaves


def _charge(trainer):
    return np.asarray(trainer.ffparams["NonbondedForce"]["charge"])


def test_nested_leaves_get_the_updated_parameters(sum_trainer_env):
    outer, inner, leaves = _nested(sum_trainer_env)
    start = _charge(outer)
    outer.setup()
    outer.fit(steps=2, checkpoint_frequency=1000)

    assert np.all(np.abs(_charge(outer) - start) > 1e-3)
    np.testing.assert_array_equal(
        np.concatenate([_charge(leaf) for leaf in leaves]), _charge(outer)
    )
    np.testing.assert_array_equal(_charge(inner), _charge(outer)[: len(_charge(inner))])


def test_every_nested_trainer_finishes_each_step_once(sum_trainer_env):
    """after_step resamples and writes the XML: neither skipped nor repeated"""
    outer, inner, leaves = _nested(sum_trainer_env)
    calls = []
    for leaf in leaves:
        leaf.after_step = lambda leaf=leaf: calls.append((leaf.label, leaf._epoch))
        leaf.add_modifyfn(
            "after_update", lambda p, leaf=leaf: calls.append(leaf.label) or p
        )
    outer.setup()
    outer.fit(steps=2, checkpoint_frequency=1000)

    assert calls == [
        entry for epoch in range(2)
        for entry in ["a", "b", "c", ("a", epoch), ("b", epoch), ("c", epoch)]
    ]
    for trainer in (outer, inner, *leaves):
        assert trainer.epochs == [0, 1]
        assert len(trainer.losses) == 2


def test_the_outermost_opt_fftypes_decide_on_nested_nan_gradients(
    sum_trainer_env, monkeypatch
):
    """The inner trainer names sigma, but only the charges are stepped"""
    import jax
    import imolcraft.trainer.base as base

    outer, inner, leaves = _nested(sum_trainer_env)
    inner.opt_fftypes = ["NonbondedForce/sigma"]
    perturbed = []
    monkeypatch.setattr(
        base, "_nan_recovery_gradients", lambda p, epoch: perturbed.append(1) or p
    )

    def nan_in(name):
        def get_loss_gradients():
            grads = jax.tree_util.tree_map(
                lambda x: jnp.ones_like(x) * 0.1, leaves[0].ffparams
            )
            nonbonded = grads["NonbondedForce"]
            nonbonded[name] = nonbonded[name].at[0].set(jnp.nan)
            return jnp.float32(1.0), grads
        return get_loss_gradients

    outer.setup()
    leaves[0].get_loss_gradients = nan_in("sigma")
    outer.training_step()
    assert not perturbed
    leaves[0].get_loss_gradients = nan_in("charge")
    outer.training_step()
    assert perturbed


@pytest.mark.parametrize("nested", [False, True])
def test_a_nan_out_of_after_grad_does_not_reach_the_optimizer(sum_trainer_env, nested):
    import jax
    from imolcraft.trainer.base import tree_is_finite

    trainer = _nested(sum_trainer_env)[0] if nested else sum_trainer_env("solo")
    trainer.setup()
    trainer.add_modifyfn(
        "after_grad", lambda g: jax.tree_util.tree_map(lambda x: x * jnp.nan, g)
    )
    trainer.training_step()
    assert tree_is_finite(trainer.opt_state)
    trainer.add_modifyfn("after_grad", lambda g: g)
    before = _charge(trainer)
    trainer.training_step()
    assert np.all(_charge(trainer) != before)


def test_a_sum_starts_from_the_current_values_of_its_trainers(sum_trainer_env):
    from imolcraft.trainer.base import SumTrainer

    first, second = sum_trainer_env("t1"), sum_trainer_env("t2")
    first.setup()
    first.fit(steps=2, checkpoint_frequency=1000)
    joint = SumTrainer(first, second, opt_fftypes=["NonbondedForce/charge"])
    np.testing.assert_array_equal(
        _charge(joint), np.concatenate([_charge(first), _charge(second)])
    )

    # a force field to restart from overrides them, in the sub-trainers as well
    restarted = SumTrainer(
        first, second, opt_fftypes=["NonbondedForce/charge"], restart_xml=joint.ffxml
    )
    np.testing.assert_allclose(_charge(first), _charge(second))
    np.testing.assert_array_equal(
        _charge(restarted), np.concatenate([_charge(first), _charge(second)])
    )


@pytest.mark.parametrize("order", ["vsite first", "vsite last"])
def test_sum_of_a_trainer_with_and_one_without_virtual_sites(
    thermo_trainer_env, order
):
    """E.g. BF4- with virtual sites in one box, plain solvent in the other"""
    import jax
    from imolcraft.trainer.base import SumTrainer

    with_sites = thermo_trainer_env([_sampling_block()], ffxml=VSITE_FFXML, label="v")
    without = thermo_trainer_env([_sampling_block()], label="n")
    assert "VirtualSite" not in without.ffparams
    halves = [with_sites, without][:: 1 if order == "vsite first" else -1]
    keys = [jax.tree_util.tree_structure(half.ffparams) for half in halves]
    sites = np.asarray(with_sites.ffparams["VirtualSite"]["vsite_w2_type_2"])

    joint = SumTrainer(*halves, opt_fftypes=["NonbondedForce/charge"], lr=0.01)
    for half in halves:
        half.setup = lambda: None
        half.after_step = lambda: None
        half.write_checkpoint = lambda frequency: None
        half.get_loss_gradients = lambda half=half: (
            jnp.float32(1.0), jax.tree_util.tree_map(jnp.ones_like, half.ffparams)
        )
    joint.setup()
    before = _charge(joint)
    joint.fit(steps=1, checkpoint_frequency=1000)

    assert np.all(_charge(joint) != before)
    assert [jax.tree_util.tree_structure(half.ffparams) for half in halves] == keys
    np.testing.assert_array_equal(
        _charge(joint), np.concatenate([_charge(half) for half in halves])
    )
    np.testing.assert_array_equal(
        joint.ffparams["VirtualSite"]["vsite_w2_type_2"], sites
    )


def test_a_restored_sum_writes_its_current_parameters(sum_trainer_env, tmp_path):
    """Lennard-Jones values too, which the generators of the force field write"""
    from dmff import Hamiltonian
    from imolcraft.trainer.base import SumTrainer

    types = ["NonbondedForce/charge", "NonbondedForce/sigma"]
    trainer = SumTrainer(
        sum_trainer_env("t1"), sum_trainer_env("t2"), opt_fftypes=types, lr=0.01
    )
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)
    restored = SumTrainer.from_checkpoint(
        str(tmp_path / f"train_state_{trainer.label}.pkl"),
        sum_trainer_env("t1"), sum_trainer_env("t2"),
    )
    restored.setup()

    def written():
        restored.ff.renderXML("written.xml")
        return Hamiltonian("written.xml").getParameters().parameters["NonbondedForce"]

    np.testing.assert_allclose(
        written()["sigma"], restored.ffparams["NonbondedForce"]["sigma"]
    )
    restored.fit(steps=1, checkpoint_frequency=1000)
    np.testing.assert_allclose(
        written()["sigma"], restored.ffparams["NonbondedForce"]["sigma"]
    )


def test_the_joint_parameters_follow_what_after_step_changes(sum_trainer_env):
    """ThermodynamicTrainer averages the charges of equivalent atoms there"""
    outer, inner, leaves = _nested(sum_trainer_env)

    def average(leaf):
        charge = leaf.ffparams["NonbondedForce"]["charge"]
        leaf.ffparams["NonbondedForce"]["charge"] = jnp.full_like(charge, charge.mean())

    for leaf in leaves:
        leaf.after_step = lambda leaf=leaf: average(leaf)
    outer.setup()
    outer.fit(steps=2, checkpoint_frequency=1000)
    for trainer, own in ((outer, leaves), (inner, leaves[:2])):
        np.testing.assert_array_equal(
            _charge(trainer), np.concatenate([_charge(leaf) for leaf in own])
        )


def test_restart_xml_is_not_overwritten(sum_trainer_env):
    """The file of a previous run has the name a new merge would use"""
    from imolcraft.trainer.base import SumTrainer

    options = {"opt_fftypes": ["NonbondedForce/charge"]}
    first = SumTrainer(sum_trainer_env("t1"), sum_trainer_env("t2"), **options)
    with open(first.ffxml, "a") as handle:
        handle.write("<!-- mine -->")
    SumTrainer(
        sum_trainer_env("t1"), sum_trainer_env("t2"), restart_xml=first.ffxml, **options
    )
    with open(first.ffxml) as handle:
        assert handle.read().endswith("<!-- mine -->")


def _joint_xml(trainer):
    """All parameters the joint force field would write now"""
    from dmff import Hamiltonian

    trainer.ff.renderXML("joint.xml")
    ff = Hamiltonian("joint.xml")
    params = ff.getParameters().parameters
    # Residue charges only enter the parameters with a topology
    params["NonbondedForce"]["charge"] = np.array(
        [
            float(atom["charge"])
            for residue in ff.ffinfo["Residues"]
            for atom in residue["particles"]
        ]
    )
    return params


def test_a_restored_sum_keeps_what_is_no_parameter(sum_trainer_env, tmp_path):
    """A force field given as restart_xml may differ in more than its values"""
    import re
    from imolcraft.trainer.base import SumTrainer

    def make():
        return sum_trainer_env("t1"), sum_trainer_env("t2")

    options = {"opt_fftypes": ["NonbondedForce/charge"], "lr": 0.01}
    with open(SumTrainer(*make(), **options).ffxml) as handle:
        text = handle.read()
    text, count = re.subn(r'coulomb14scale="[^"]+"', 'coulomb14scale="0.61"', text)
    text, count2 = re.subn(r'periodicity1="[^"]+"', 'periodicity1="4"', text)
    assert count and count2
    (tmp_path / "edited.xml").write_text(text)

    trainer = SumTrainer(*make(), restart_xml="edited.xml", **options)
    trainer.setup()
    trainer.fit(steps=1, checkpoint_frequency=1)
    restored = SumTrainer.from_checkpoint(f"train_state_{trainer.label}.pkl", *make())
    restored.setup()
    restored.fit(steps=1, checkpoint_frequency=1000)
    with open(restored.ffxml) as handle:
        written = handle.read()
    assert set(re.findall(r'coulomb14scale="([^"]+)"', written)) == {"0.61"}
    assert set(re.findall(r'periodicity1="([^"]+)"', written)) == {"4"}


def test_a_restored_sum_writes_the_xml_it_was_saved_with(sum_trainer_env):
    """Mean charges in the XML, also when the trainers do not average their own"""
    import jax
    from imolcraft.trainer.base import SumTrainer

    def make():
        subs = sum_trainer_env("t1"), sum_trainer_env("t2")
        for sub in subs:
            # equivalent atoms pulled apart
            sub.get_loss_gradients = lambda sub=sub: (
                jnp.float32(1.0),
                jax.tree_util.tree_map(
                    lambda x: jnp.cos(jnp.arange(x.size, dtype=float)).reshape(x.shape),
                    sub.ffparams,
                ),
            )
        return subs

    trainer = SumTrainer(*make(), opt_fftypes=["NonbondedForce/charge"], lr=0.01)
    trainer.setup()
    trainer.fit(steps=2, checkpoint_frequency=1)
    saved = _joint_xml(trainer)["NonbondedForce"]["charge"]
    assert not np.allclose(saved, _charge(trainer))
    restored = SumTrainer.from_checkpoint(f"train_state_{trainer.label}.pkl", *make())
    np.testing.assert_allclose(
        _joint_xml(restored)["NonbondedForce"]["charge"], saved, atol=1e-7
    )
    np.testing.assert_array_equal(_charge(restored), _charge(trainer))


def test_a_new_sum_of_trained_trainers_can_be_written_at_once(sum_trainer_env):
    from imolcraft.trainer.base import SumTrainer

    types = ["NonbondedForce/charge", "NonbondedForce/sigma"]
    first = sum_trainer_env("t1", opt_fftypes=types)
    first.setup()
    first.fit(steps=2, checkpoint_frequency=1000)
    joint = SumTrainer(first, sum_trainer_env("t2"), opt_fftypes=types)
    for name in ("charge", "sigma"):
        np.testing.assert_allclose(
            _joint_xml(joint)["NonbondedForce"][name],
            joint.ffparams["NonbondedForce"][name], atol=1e-7,
        )


def test_restarts_keep_groups_of_atoms_whose_charges_came_close(
    thermo_trainer_env, tmp_path
):
    """C1 and C2 have one type but charges of their own, also when they meet"""
    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer.base import SumTrainer
    from imolcraft.trainer.dmff_utils import update_ffinfo_from_params

    with open(os.path.join(TESTS, "data", "ethane.xml")) as handle:
        text = handle.read()
    text = text.replace('name="C1" type="c3" charge="0.01699"',
                        'name="C1" type="c3" charge="0.11699"')
    (tmp_path / "ethane.xml").write_text(text)
    pdb = _ethane_pdb(tmp_path / "ethane.pdb")
    with open(pdb) as handle:
        atoms = [line for line in handle if not line.startswith("CRYST1")]
    with open(pdb, "w") as handle:
        handle.write("CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n"
                     % (30, 30, 30) + "".join(atoms))
    leaves = [
        thermo_trainer_env([_sampling_block(init_structure=pdb)], label=label,
                           ffxml="ethane.xml", pdbfile=pdb)
        for label in ("a", "b")
    ]
    joint = SumTrainer(*leaves, opt_fftypes=["NonbondedForce/charge"])
    # atoms 0 and 4 are the carbons; 5e-4 is below the tolerance of the grouping
    charge = joint.ffparams["NonbondedForce"]["charge"]
    joint.ffparams["NonbondedForce"]["charge"] = charge.at[
        np.array([0, 4, 8, 12])].set(np.array([0.05, 0.0505, 0.05, 0.0505]))
    joint._scatter_to_subtrainers()
    for leaf in leaves:
        leaf.opt_state = None
    joint.opt_state = None
    joint._sync_force_field()
    for leaf in leaves:
        update_ffinfo_from_params(leaf.ff, leaf.ffparams)
    joint.write_checkpoint(1)

    again = [
        ThermodynamicTrainer.from_checkpoint(
            f"train_state_{label}.pkl", loss_fn=lambda *args: 0.0, setup=False)
        for label in ("a", "b")
    ]
    restored = SumTrainer.from_checkpoint(f"train_state_{joint.label}.pkl", *again)
    for trainer in (*again, restored):
        assert [len(residue["c3"]) for residue in trainer.rescharges] == [2] * len(
            trainer.rescharges)
    for leaf in again:
        np.testing.assert_allclose(_charge(leaf)[[0, 4]], [0.05, 0.0505], atol=1e-7)
    np.testing.assert_allclose(
        _joint_xml(restored)["NonbondedForce"]["charge"], _charge(joint), atol=1e-7)


@pytest.mark.parametrize("change", ["order", "charges"])
def test_a_given_force_field_decides_on_the_groups_itself(
    sum_trainer_env, tmp_path, change
):
    """A restart_xml may list the atoms differently or part equivalent ones"""
    from dmff import Hamiltonian
    from imolcraft.trainer.base import SumTrainer

    options = {"opt_fftypes": ["NonbondedForce/charge"]}
    make = lambda: (sum_trainer_env("t1"), sum_trainer_env("t2"))
    with open(SumTrainer(*make(), **options).ffxml) as handle:
        lines = handle.readlines()
    first = {name: next(i for i, line in enumerate(lines) if f'name="{name}"' in line)
             for name in ("C1", "H1")}
    if change == "order":
        lines[first["C1"]], lines[first["H1"]] = lines[first["H1"]], lines[first["C1"]]
        at = first["H1"]
    else:
        at = first["C1"]
    lines[at] = re.sub(r'charge="[^"]+"', 'charge="0.25"', lines[at])
    (tmp_path / "edited.xml").write_text("".join(lines))
    given = [float(atom["charge"]) for residue in Hamiltonian("edited.xml").ffinfo["Residues"]
             for atom in residue["particles"]]
    assert given.count(0.25) == 1

    trainer = SumTrainer(*make(), restart_xml="edited.xml", **options)
    np.testing.assert_allclose(_charge(trainer), given, atol=1e-7)
    np.testing.assert_allclose(
        _joint_xml(trainer)["NonbondedForce"]["charge"], given, atol=1e-7)


def test_a_new_sum_takes_the_groups_of_its_trainers(sum_trainer_env, tmp_path):
    """Not those of the XML files its trainers were first created with"""
    from imolcraft.trainer.base import SumTrainer

    options = {"opt_fftypes": ["NonbondedForce/charge"]}
    with open(os.path.join(TESTS, "data", "ethane.xml")) as handle:
        text = handle.read()
    (tmp_path / "parted.xml").write_text(text.replace(
        'name="H1" type="hc" charge="-0.005663"', 'name="H1" type="hc" charge="0.025"'))
    first = sum_trainer_env("t1", restart_xml="parted.xml")
    assert len(first.rescharges[0]["hc"]) == 2
    joint = SumTrainer(first, sum_trainer_env("t2"), **options)
    np.testing.assert_allclose(
        _joint_xml(joint)["NonbondedForce"]["charge"], _charge(joint), atol=1e-7)
    # and does not share them
    joint.rescharges[0]["hc"].clear()
    assert len(first.rescharges[0]["hc"]) == 2


def test_a_restart_evaluates_the_charges_the_md_reads(thermo_trainer_env):
    """Also when atoms of one group do not have the same charge yet"""
    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer.dmff_utils import update_ffinfo_from_params

    trainer = thermo_trainer_env([_sampling_block()])
    group = next(g["index"] for residue in trainer.rescharges for atoms in residue.values()
                 for g in atoms.values() if len(g["index"]) > 1)
    charge = trainer.ffparams["NonbondedForce"]["charge"]
    trainer.ffparams["NonbondedForce"]["charge"] = charge.at[group[0]].add(5e-4)
    update_ffinfo_from_params(trainer.ff, trainer.ffparams)
    trainer.opt_state = None
    trainer.write_checkpoint(1)
    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_engine.pkl", loss_fn=lambda *args: 0.0, setup=False)
    read = [float(atom["charge"]) for residue in restored.ff.ffinfo["Residues"]
            for atom in residue["particles"]]
    np.testing.assert_allclose(_charge(restored), read, atol=1e-7)
    np.testing.assert_allclose(_charge(restored), _charge(trainer), atol=1e-7)


def test_one_block_a_list_and_a_restart_evaluate_the_energy_alike(thermo_trainer_env):
    """None of them under jit, whose energies differ from the plain ones on a GPU"""
    import jax
    from imolcraft.trainer import ThermodynamicTrainer

    target = {"density_gcm3": {"weight": 1.0, "gt": 0.4}}
    single = thermo_trainer_env(_sampling_block(), target_params=target)
    single.opt_state = None
    single.write_checkpoint(1)
    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_engine.pkl", loss_fn=lambda *args: 0.0, setup=False
    )
    several = thermo_trainer_env([_sampling_block(), _sampling_block()])
    jitted = type(jax.jit(lambda x: x))
    for trainer, count in ((single, 1), (restored, 1), (several, 2)):
        assert len(trainer.efuncs) == count
        assert not any(isinstance(efunc, jitted) for efunc in trainer.efuncs)


@pytest.mark.parametrize("stored", [True, False])
def test_a_restored_sum_keeps_groups_of_its_own(sum_trainer_env, tmp_path, stored):
    """A restart_xml gave the sum other groups than its trainers have"""
    import pickle
    from imolcraft.trainer.base import SumTrainer

    make = lambda: (sum_trainer_env("t1"), sum_trainer_env("t2"))
    options = {"opt_fftypes": ["NonbondedForce/charge"]}
    with open(SumTrainer(*make(), **options).ffxml) as handle:
        text = handle.read()
    (tmp_path / "parted.xml").write_text(text.replace(
        'name="H1" type="hc" charge="-0.005663"', 'name="H1" type="hc" charge="0.025"', 1))
    trainer = SumTrainer(*make(), restart_xml="parted.xml", **options)
    trainer.setup()
    trainer.write_checkpoint(1)
    ckpt = tmp_path / f"train_state_{trainer.label}.pkl"
    if not stored:  # as before the groups were written
        dump = pickle.loads(ckpt.read_bytes())
        del dump["rescharges"]
        ckpt.write_bytes(pickle.dumps(dump))
    restored = SumTrainer.from_checkpoint(str(ckpt), *make())
    assert len(restored.rescharges[0]["hc"]) == 2
    np.testing.assert_allclose(
        _joint_xml(restored)["NonbondedForce"]["charge"], _charge(trainer), atol=1e-7)


@pytest.fixture
def setup_without_md(monkeypatch):
    """ThermodynamicTrainer.setup without MD and MBAR"""
    from imolcraft.trainer import ThermodynamicTrainer
    from imolcraft.trainer import trainer as module

    monkeypatch.setattr(ThermodynamicTrainer, "_run_md", lambda self, i, name: None)
    monkeypatch.setattr(ThermodynamicTrainer, "_add_sample", lambda self, *args: None)
    monkeypatch.setattr(ThermodynamicTrainer, "_update_validation", lambda self, *args: None)
    monkeypatch.setattr(module, "get_target_gt", lambda *args: {})
    monkeypatch.setattr(module, "get_target_pred_frame", lambda *args: {})
    monkeypatch.setattr(module.MBAREstimator, "optimize_mbar", lambda self: None)


@pytest.mark.parametrize("setup_in_restore", [True, False])
def test_setup_keeps_the_restored_optimizer_state_and_history(
    thermo_trainer_env, setup_without_md, setup_in_restore
):
    import jax
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block()])
    trainer.setup()
    start = trainer.opt_state
    grads = jax.tree_util.tree_map(jnp.ones_like, trainer.ffparams)
    _, trainer.opt_state = trainer.optimizer.update(grads, trainer.opt_state)
    trainer.losses, trainer.epochs, trainer._epoch = [0.5, 0.25], [0, 1], 2
    trainer.write_checkpoint(1)

    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_engine.pkl", loss_fn=lambda *args: 0.0, setup=setup_in_restore)
    if not setup_in_restore:
        restored.setup()
    assert (restored.losses, restored.epochs, restored._epoch) == ([0.5, 0.25], [0, 1], 2)

    def equal(one, other):
        return all(np.array_equal(a, b) for a, b in zip(
            jax.tree_util.tree_leaves(one), jax.tree_util.tree_leaves(other), strict=True))

    assert equal(restored.opt_state, trainer.opt_state)
    assert not equal(restored.opt_state, start)


@pytest.mark.parametrize("setup_in_restore", [True, False])
@pytest.mark.parametrize("change", [
    {"optimizer_algo": "adagrad"},
    {"opt_fftypes": ["NonbondedForce/epsilon"], "lr": 0.01, "clip": 0.1},
])
def test_a_restart_with_another_optimizer_starts_it_anew(
    thermo_trainer_env, setup_without_md, change, setup_in_restore
):
    import jax
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block()])
    trainer.setup()
    trainer.write_checkpoint(1)
    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_engine.pkl", loss_fn=lambda *args: 0.0, setup=setup_in_restore, **change)
    if not setup_in_restore:
        restored.setup()
    grads = jax.tree_util.tree_map(jnp.ones_like, restored.ffparams)
    updates, _ = restored.optimizer.update(grads, restored.opt_state)
    name = restored.opt_fftypes[0].split("/")[1]
    assert np.all(np.asarray(updates["NonbondedForce"][name]) != 0)


@pytest.mark.parametrize("setup_in_restore", [True, False])
def test_a_restart_with_more_atom_types_starts_the_optimizer_anew(
    thermo_trainer_env, setup_without_md, tmp_path, setup_in_restore
):
    import jax
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = thermo_trainer_env([_sampling_block()], opt_fftypes=["NonbondedForce/sigma"])
    trainer.setup()
    trainer.write_checkpoint(1)
    with open("chkpoint_engine.xml") as handle:
        text = handle.read()
    text = text.replace("</AtomTypes>", '<Type name="XX" class="XX" element="C" mass="12.0"/></AtomTypes>')
    text = re.sub(r"(<NonbondedForce.*?)(</NonbondedForce>)",
                  r'\1<Atom type="XX" sigma="0.3" epsilon="0.1"/>\2', text, flags=re.S)
    (tmp_path / "more.xml").write_text(text)
    restored = ThermodynamicTrainer.from_checkpoint(
        "train_state_engine.pkl", loss_fn=lambda *args: 0.0, initial_ffxml="more.xml",
        setup=setup_in_restore)
    if not setup_in_restore:
        restored.setup()
    sigma = restored.ffparams["NonbondedForce"]["sigma"]
    assert sigma.size == trainer.ffparams["NonbondedForce"]["sigma"].size + 1
    grads = jax.tree_util.tree_map(jnp.ones_like, restored.ffparams)
    updates, _ = restored.optimizer.update(grads, restored.opt_state)
    assert updates["NonbondedForce"]["sigma"].shape == sigma.shape
