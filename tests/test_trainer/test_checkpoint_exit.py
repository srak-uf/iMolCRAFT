"""
The checkpoint a training run leaves behind: at which epochs ``fit`` writes
it, that a write which fails keeps the one on disk, and which epoch a restored
run goes on with.
"""
import os
import pickle
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from imolcraft.trainer.base import (
    BaseTrainer,
    SumTrainer,
    _epoch_after_checkpoint,
    _replacing,
)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
ETHANE_XML = os.path.join(DATA, "ethane.xml")
SUPERCELL_PDB = os.path.join(DATA, "supercell_bonds.pdb")
NOVSITE_FFXML = os.path.join(DATA, "supercell_bonds_novsite.xml")


# ---------------------------------------------------------------- when fit writes
def _fit_stub(tmp_path, training_step=None):
    """Minimal ``self`` for :meth:`BaseTrainer.fit` that notes every checkpoint"""
    written, stepped = [], []

    def step():
        stepped.append(stub._epoch)
        if training_step is not None:
            training_step(stub._epoch)

    stub = types.SimpleNamespace(
        loss=1.0,
        ffparams={},
        losses=[],
        epochs=[],
        best_params=None,
        best_epoch=None,
        best_loss=None,
        label=str(tmp_path / "stub"),
        _epoch=0,
        before_step=lambda: None,
        after_step=lambda: None,
        training_step=step,
        write_checkpoint=lambda frequency: written.append((stub._epoch, frequency)),
        ff=types.SimpleNamespace(renderXML=lambda path: None),
    )
    return stub, written, stepped


def test_fit_saves_its_last_epoch_whatever_the_frequency(tmp_path):
    """Epoch 4 is no multiple of 3; frequency 1 is what makes a trainer write"""
    stub, written, _ = _fit_stub(tmp_path)
    BaseTrainer.fit(stub, steps=5, checkpoint_frequency=3)
    assert written == [(0, 3), (3, 3), (4, 1)]


def test_a_last_epoch_that_is_due_anyway_is_saved_once(tmp_path):
    stub, written, _ = _fit_stub(tmp_path)
    BaseTrainer.fit(stub, steps=4, checkpoint_frequency=3)
    assert written == [(0, 3), (3, 1)]


def test_every_call_of_fit_saves_its_own_last_epoch(tmp_path):
    stub, written, _ = _fit_stub(tmp_path)
    BaseTrainer.fit(stub, steps=2, checkpoint_frequency=1000)
    BaseTrainer.fit(stub, steps=3, checkpoint_frequency=1000)
    assert written == [(0, 1000), (1, 1), (4, 1)]
    assert stub.epochs == list(range(5))

    BaseTrainer.fit(stub, steps=0, checkpoint_frequency=1000)
    assert len(written) == 3


def test_an_interrupted_fit_writes_nothing_on_the_way_out(tmp_path):
    """The trainer is part way through epoch 2 then, which no checkpoint may hold"""
    def interrupt(epoch):
        if epoch == 2:
            raise KeyboardInterrupt

    stub, written, _ = _fit_stub(tmp_path, interrupt)
    with pytest.raises(KeyboardInterrupt):
        BaseTrainer.fit(stub, steps=5, checkpoint_frequency=1000)
    assert written == [(0, 1000)]
    assert stub.epochs == [0, 1]


@pytest.mark.parametrize("frequency", [0, -1, 2.5, float("inf"), float("nan")])
def test_a_frequency_that_is_no_epoch_count_stops_fit_before_it_steps(
    frequency, tmp_path
):
    """0 used to divide by zero after the first, expensive, epoch"""
    stub, written, stepped = _fit_stub(tmp_path)
    with pytest.raises(ValueError, match="checkpoint_frequency"):
        BaseTrainer.fit(stub, steps=3, checkpoint_frequency=frequency)
    assert stepped == [] and written == []


# ----------------------------------------------------------- the files of a write
def test_a_checkpoint_that_is_a_link_stays_one(tmp_path):
    target, link = tmp_path / "scratch.pkl", tmp_path / "state.pkl"
    target.write_text("old")
    link.symlink_to(target)
    with _replacing(str(link)) as (name,):
        with open(name, "w") as f:
            f.write("new")
    assert link.is_symlink() and target.read_text() == "new"


# ------------------------------------------------------------------ real trainers
class _NoScans:
    """Stands in for the calculator of a scan trainer: it holds no scan, so
    the trainer has nothing to fit, and it can be pickled into a checkpoint"""

    def __init__(self):
        self.qm_scan = []
        self.ff_scan = []
        self.relaxed = []

    def do_ffscan(self, ffxml, *args, **kwargs):
        self.relaxed.append(ffxml)


def _ethane_pdb(path):
    """A bonded PDB of the ethane that ethane.xml describes"""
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
    wrapper = asemol_wrapper(atoms)
    molecules, _, _ = wrapper.get_ase_molecules(out_nX=True)
    aseatoms2pdb(str(path), merge_asemols(molecules))
    pdb = PDBFile(str(path))
    by_index = list(pdb.topology.atoms())
    for first, second in wrapper.get_bonds():
        pdb.topology.addBond(by_index[first], by_index[second])
    with open(path, "w") as f:
        PDBFile.writeFile(pdb.topology, pdb.positions, f)
    return str(path)


def _move_the_parameters(trainer, gradient=0.1):
    """Constant gradients in place of a loss, so that every step moves the
    optimized parameters and the optimizer state"""
    trainer.get_loss_gradients = lambda: (
        jnp.float32(1.0),
        jax.tree_util.tree_map(
            lambda x: jnp.ones_like(x) * gradient, trainer.ffparams
        ),
    )
    return trainer


@pytest.fixture
def make_trainer(tmp_path, monkeypatch):
    """
    Builds a trainer of the class asked for, set up and ready to fit, without
    MD, QM or a scan: ``make_trainer("dihedral", label="x")``.
    """
    pytest.importorskip("dmff")
    from imolcraft.trainer import (
        DihedralTrainer,
        DistanceTrainer,
        ThermodynamicTrainer,
    )
    from imolcraft.trainer import trainer as module

    # ThermodynamicTrainer.setup without MD and MBAR
    monkeypatch.setattr(ThermodynamicTrainer, "_run_md", lambda self, i, name: None)
    monkeypatch.setattr(ThermodynamicTrainer, "_add_sample", lambda self, *args: None)
    monkeypatch.setattr(
        ThermodynamicTrainer, "_update_validation", lambda self, *args: None
    )
    monkeypatch.setattr(module, "get_target_gt", lambda *args: {})
    monkeypatch.setattr(module, "get_target_pred_frame", lambda *args: {})
    monkeypatch.setattr(module.MBAREstimator, "optimize_mbar", lambda self: None)

    pdbfile = _ethane_pdb(tmp_path / "ethane.pdb")

    def dihedral(label):
        return DihedralTrainer(
            ffxml=ETHANE_XML, pdbfile=pdbfile, calculator=_NoScans(), loss_fn=None,
            opt_fftypes=["NonbondedForce/charge"], label=label, relax_steps=2,
        )

    def distance(label):
        return DistanceTrainer(
            ffxml_list=[ETHANE_XML], nums_ffxml=[1], pdbfile=pdbfile,
            calculator=_NoScans(), loss_fn=None,
            opt_fftypes=["NonbondedForce/charge"], label=label, relax_steps=2,
        )

    def thermodynamic(label):
        block = {
            "init_structure": SUPERCELL_PDB, "ensemble": "nvt", "rcut_nm": 1.2,
            "temperature_K": 300.0, "nonbondedmethod": "PME", "neff": 2,
            "relax_steps": 10, "prod_steps": 10, "nstxout": 5,
        }
        return ThermodynamicTrainer(
            ffxml_list=[NOVSITE_FFXML], nums_ffxml=[1], pdbfile=SUPERCELL_PDB,
            loss_fn=None, sampling_params=[block],
            target_params=[{"density_gcm3": {"weight": 1.0, "gt": 0.4}}],
            opt_fftypes=["NonbondedForce/charge"], label=label, md_log="none",
            target_log="none",
        )

    def joint(label):
        return SumTrainer(
            _move_the_parameters(dihedral(f"{label}1")),
            _move_the_parameters(dihedral(f"{label}2")),
            opt_fftypes=["NonbondedForce/charge"], lr=0.01,
        )

    builders = {
        "dihedral": dihedral,
        "distance": distance,
        "thermodynamic": thermodynamic,
        "sum": joint,
    }

    def make(kind, label="run"):
        trainer = builders[kind](label)
        trainer.setup()
        return trainer

    return make


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@pytest.mark.parametrize("kind", ["dihedral", "distance", "thermodynamic", "sum"])
def test_a_checkpoint_that_cannot_be_written_keeps_the_one_on_disk(
    kind, make_trainer, monkeypatch
):
    """A run killed while pickling used to leave a truncated file, and the
    force field of the new checkpoint next to the state of none"""
    trainer = make_trainer(kind)
    state = f"train_state_{trainer.label}.pkl"
    ffxml = f"chkpoint_{trainer.label}.xml"
    trainer.write_checkpoint(1)
    has_xml = os.path.exists(ffxml)
    assert has_xml == (kind in ("thermodynamic", "sum"))
    before = open(ffxml).read() if has_xml else None

    def dump_that_dies(obj, f):
        f.write(b"half a pickle")
        raise OSError("disk full")

    def render_something_else(path):
        with open(path, "w") as f:
            f.write("<ForceField>of the new checkpoint</ForceField>")

    trainer._epoch = 5
    with monkeypatch.context() as patch:
        patch.setattr(trainer.ff, "renderXML", render_something_else)
        patch.setattr(pickle, "dump", dump_that_dies)
        with pytest.raises(OSError, match="disk full"):
            trainer.write_checkpoint(1)

    assert _load(state)["epoch"] == 0
    if has_xml:
        assert open(ffxml).read() == before


@pytest.mark.parametrize("kind", ["dihedral", "sum"])
def test_the_checkpoint_of_a_run_holds_its_last_epoch(kind, make_trainer):
    """With the default frequency a run of 3 epochs used to save epoch 0 only"""
    trainer = make_trainer(kind)
    trainer.fit(steps=3)

    saved = _load(f"train_state_{trainer.label}.pkl")
    assert saved["epochs"] == [0, 1, 2] and saved["epoch"] == 2
    assert len(saved["losses"]) == 3
    if kind == "sum":
        # the sub-trainers, whose checkpoints a restart needs as well
        for sub in (trainer.trainer1, trainer.trainer2):
            assert _load(f"train_state_{sub.label}.pkl")["epochs"] == [0, 1, 2]
            np.testing.assert_array_equal(
                _load(f"train_state_{sub.label}.pkl")["ffparams"]["NonbondedForce"]["charge"],
                sub.ffparams["NonbondedForce"]["charge"],
            )


# --------------------------------------------------- the epoch a restart goes on with
@pytest.mark.parametrize(
    "epoch, epochs, expected",
    [
        (2, [0, 1, 2], 3),   # written by fit at the end of epoch 2
        (0, [0], 1),
        (2, [0, 1], 2),      # written by hand after fit(2) returned
        (0, [], 0),          # written before any epoch
        (7, [0, 1, 2, 3, 4, 5, 5, 6, 7], 8),  # a run restarted once before
    ],
)
def test_a_restart_goes_on_with_the_epoch_after_the_checkpoint(epoch, epochs, expected):
    assert _epoch_after_checkpoint({"epoch": epoch, "epochs": epochs}) == expected


def test_a_restored_dihedral_run_numbers_its_epochs_like_one_never_stopped(
    make_trainer, tmp_path
):
    """It used to run epoch 2 a second time: [0, 1, 2, 2, 3]"""
    from imolcraft.trainer import DihedralTrainer

    whole = _move_the_parameters(make_trainer("dihedral", label="whole"))
    whole.fit(steps=5)

    first = _move_the_parameters(make_trainer("dihedral", label="parts"))
    first.fit(steps=3)
    restored = _move_the_parameters(
        DihedralTrainer.from_checkpoint(
            "train_state_parts.pkl", ETHANE_XML, str(tmp_path / "ethane.pdb")
        )
    )
    assert restored._epoch == 3
    # by hand: from_checkpoint does not restore relax_steps, it is back at
    # the default of 20 otherwise and the scans below would not be relaxed
    restored.relax_steps = 2
    restored.fit(steps=2)

    assert restored.epochs == whole.epochs == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(
        restored.ffparams["NonbondedForce"]["charge"],
        whole.ffparams["NonbondedForce"]["charge"],
        rtol=0, atol=1e-6,
    )
    # relax_steps is 2: the scans are relaxed again after the second and the
    # fourth step in both runs, on the force field of that step
    assert whole.calculator.relaxed == [
        "xmlfiles/loop_whole-2.xml", "xmlfiles/loop_whole-4.xml"
    ]
    assert restored.calculator.relaxed == [
        "xmlfiles/loop_parts-2.xml", "xmlfiles/loop_parts-4.xml"
    ]


def test_a_sum_run_restored_with_new_sub_trainers_goes_on_with_the_next_epoch(
    make_trainer,
):
    trainer = make_trainer("sum")
    trainer.fit(steps=3)

    fresh = make_trainer("sum")
    restored = SumTrainer.from_checkpoint(
        f"train_state_{trainer.label}.pkl", fresh.trainer1, fresh.trainer2
    )
    restored.setup()
    assert restored._epoch == 3
    restored.fit(steps=2)
    assert restored.epochs == [0, 1, 2, 3, 4]


def test_a_restored_thermodynamic_run_goes_on_with_the_next_epoch(make_trainer):
    from imolcraft.trainer import ThermodynamicTrainer

    trainer = make_trainer("thermodynamic")
    # what fit leaves when it writes the checkpoint at the end of epoch 2
    trainer.losses, trainer.epochs, trainer._epoch = [0.5, 0.25, 0.2], [0, 1, 2], 2
    trainer.write_checkpoint(1)

    restored = ThermodynamicTrainer.from_checkpoint(
        f"train_state_{trainer.label}.pkl", loss_fn=lambda *args: 0.0
    )
    assert restored.epochs == [0, 1, 2]
    assert restored._epoch == 3
