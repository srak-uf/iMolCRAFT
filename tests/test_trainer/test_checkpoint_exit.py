"""
The checkpoint a training run leaves behind: at which epochs ``fit`` writes
it, that a write which fails cannot damage the one on disk, and which epoch a
restored run goes on with.
"""
import hashlib
import os
import pickle
import shutil
import subprocess
import tempfile
import types
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from imolcraft.trainer.base import (
    BaseTrainer,
    SumTrainer,
    _epoch_after_checkpoint,
    _replaceable,
    _replacing,
    _temporary_for,
)

not_as_root = pytest.mark.skipif(
    os.geteuid() == 0, reason="root is refused nothing by the permissions"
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


def test_an_epoch_whose_checkpoint_fails_is_not_run_twice(tmp_path):
    """The epoch is in the histories, so the next call goes on after it:
    the counter used to stay behind, and the epochs read [0, 0, 1]"""
    stub, written, stepped = _fit_stub(tmp_path)
    save = stub.write_checkpoint

    def disk_full(frequency):
        # the number the hook reads is still the one of the epoch it saves
        assert stub._epoch == stub.epochs[-1]
        raise OSError("disk full")

    stub.write_checkpoint = disk_full
    with pytest.raises(OSError, match="disk full"):
        BaseTrainer.fit(stub, steps=3, checkpoint_frequency=1)
    assert (stub._epoch, stub.epochs, stepped) == (1, [0], [0])

    stub.write_checkpoint = save
    BaseTrainer.fit(stub, steps=2, checkpoint_frequency=1)
    assert stub.epochs == stepped == [0, 1, 2]
    assert written == [(1, 1), (2, 1)]


@pytest.mark.parametrize(
    "frequency", [0, -1, 2.5, None, "10", float("nan"), float("inf")]
)
def test_a_frequency_that_is_no_epoch_count_stops_fit_before_it_steps(
    frequency, tmp_path
):
    """0 used to divide by zero after the first, expensive, epoch"""
    stub, written, stepped = _fit_stub(tmp_path)
    with pytest.raises(ValueError, match="checkpoint_frequency"):
        BaseTrainer.fit(stub, steps=3, checkpoint_frequency=frequency)
    assert stepped == [] and written == []


@pytest.mark.parametrize("frequency", [1, 3, 3.0, np.int64(3)])
def test_a_whole_number_of_epochs_is_a_frequency(frequency, tmp_path):
    stub, written, _ = _fit_stub(tmp_path)
    BaseTrainer.fit(stub, steps=4, checkpoint_frequency=frequency)
    assert stub.epochs == [0, 1, 2, 3]
    assert [epoch for epoch, _ in written] == sorted(
        set(range(0, 4, int(frequency))) | {3}
    )


# ----------------------------------------------------------- the files of a write
def test_replacing_changes_the_files_only_when_all_are_written(tmp_path):
    one, two = tmp_path / "state.xml", tmp_path / "state.pkl"
    one.write_text("old xml")
    two.write_text("old pkl")

    with _replacing(str(one), str(two)) as (temp_one, temp_two):
        with open(temp_one, "w") as f:
            f.write("new xml")
        assert one.read_text() == "old xml"
        with open(temp_two, "w") as f:
            f.write("new pkl")
        assert (one.read_text(), two.read_text()) == ("old xml", "old pkl")

    assert (one.read_text(), two.read_text()) == ("new xml", "new pkl")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.xml"]


def test_replacing_keeps_the_files_of_a_write_that_fails(tmp_path):
    one, two = tmp_path / "state.xml", tmp_path / "state.pkl"
    one.write_text("old xml")
    two.write_text("old pkl")

    with pytest.raises(OSError, match="disk full"):
        with _replacing(str(one), str(two)) as (temp_one, temp_two):
            with open(temp_one, "w") as f:
                f.write("new xml")
            with open(temp_two, "w") as f:
                f.write("half a pic")
            raise OSError("disk full")

    assert (one.read_text(), two.read_text()) == ("old xml", "old pkl")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.xml"]


def test_replacing_writes_a_file_that_was_not_there_in_place(
    tmp_path, monkeypatch
):
    """No earlier file to keep, and a plain write gives the new one its mode"""
    def no_temporary_file(*args, **kwargs):
        raise AssertionError("no temporary file for a file that is not there")

    monkeypatch.setattr(tempfile, "mkstemp", no_temporary_file)
    path = tmp_path / "state.pkl"
    with _replacing(str(path)) as (name,):
        assert name == str(path)
        with open(name, "w") as f:
            f.write("first")
    assert path.read_text() == "first"
    assert [p.name for p in tmp_path.iterdir()] == ["state.pkl"]


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def test_replacing_writes_in_place_where_no_temporary_file_is_to_be_had(tmp_path):
    """A plain write needs none, so it must not fail for the lack of one.
    Here the name leaves no room for what a temporary file adds to it"""
    path = tmp_path / ("s" * 251 + ".pkl")
    path.write_text("old")

    with _replacing(str(path)) as (name,):
        assert name == str(path)
        _write(name, "new")

    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_replacing_does_not_remove_a_file_it_wrote_in_place(tmp_path):
    """The cleanup is for temporary files; this one is the checkpoint itself"""
    path = tmp_path / ("s" * 251 + ".pkl")
    path.write_text("old")

    with pytest.raises(OSError, match="disk full"):
        with _replacing(str(path)) as (name,):
            _write(name, "half")
            raise OSError("disk full")

    assert path.read_text() == "half"


def test_a_temporary_file_has_a_name_of_its_own_next_to_the_file(tmp_path):
    path = tmp_path / "state.pkl"
    path.write_text("old")
    (tmp_path / "state.pkl.tmp").write_text("somebody else's")

    with _replacing(str(path)) as (one,), _replacing(str(path)) as (other,):
        assert one != other
        for temp in (one, other):
            assert os.path.dirname(temp) == str(tmp_path)
            name = os.path.basename(temp)
            assert name.startswith("state.pkl.") and name.endswith(".tmp")
            assert name != "state.pkl.tmp"
            # for its owner alone, and nothing in it yet
            assert os.stat(temp).st_mode & 0o777 == 0o600
            assert os.path.getsize(temp) == 0
            _write(temp, "new")

    assert path.read_text() == "new"
    assert (tmp_path / "state.pkl.tmp").read_text() == "somebody else's"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.pkl.tmp"]


def test_a_temporary_file_that_cannot_stand_in_is_not_left_behind(
    tmp_path, monkeypatch
):
    """Made, found to be of another group, and removed again"""
    path = tmp_path / "state.pkl"
    path.write_text("old")
    group = os.stat(path).st_gid
    lstat = os.lstat

    def of_another_group(name, *args, **kwargs):
        found = lstat(name, *args, **kwargs)
        if str(name) != str(path):
            return found
        return os.stat_result((*found[:5], group + 1, *found[6:]))

    assert _temporary_for(str(path)) is not None
    for left in tmp_path.glob("*.tmp"):
        left.unlink()
    monkeypatch.setattr(os, "lstat", of_another_group)
    assert _temporary_for(str(path)) is None
    assert [p.name for p in tmp_path.iterdir()] == ["state.pkl"]


def test_replacing_leaves_nothing_behind_when_it_is_interrupted(tmp_path):
    """Ctrl-C is no Exception; the next checkpoint must not find its traces"""
    one, two = tmp_path / "state.pkl", tmp_path / "state.xml"
    one.write_text("old pkl")
    two.write_text("old xml")

    with pytest.raises(KeyboardInterrupt):
        with _replacing(str(one), str(two)) as (temp_one, temp_two):
            _write(temp_one, "half a pic")
            raise KeyboardInterrupt

    assert (one.read_text(), two.read_text()) == ("old pkl", "old xml")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.xml"]

    with _replacing(str(one), str(two)) as (temp_one, temp_two):
        _write(temp_one, "new pkl")
        _write(temp_two, "new xml")
    assert (one.read_text(), two.read_text()) == ("new pkl", "new xml")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.xml"]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_a_temporary_file_that_is_not_handed_over_is_not_left(
    error, tmp_path, monkeypatch
):
    """Closing its descriptor failed, after the file was made and before
    the block knew of it: the removal was skipped. Here it is the second of
    two, so the first, which the block does know, has to go as well"""
    one, two = tmp_path / "state.pkl", tmp_path / "state.xml"
    one.write_text("old pkl")
    two.write_text("old xml")
    made = []
    mkstemp, close = tempfile.mkstemp, os.close

    def noted(*args, **kwargs):
        fd, name = mkstemp(*args, **kwargs)
        made.append(fd)
        return fd, name

    def fails_for_the_second(fd):
        close(fd)
        if len(made) == 2 and fd == made[1]:
            made.append(None)  # once: the number is free to be used again
            raise error("after the descriptor was closed")

    monkeypatch.setattr(tempfile, "mkstemp", noted)
    monkeypatch.setattr(os, "close", fails_for_the_second)
    if error is OSError:
        # no temporary file for the second, so none for the first either
        with _replacing(str(one), str(two)) as names:
            assert names == [str(one), str(two)]
            assert list(tmp_path.glob("*.tmp")) == []
    else:
        with pytest.raises(KeyboardInterrupt):
            with _replacing(str(one), str(two)):
                raise AssertionError("the block is not entered")

    assert len(made) == 3
    assert (one.read_text(), two.read_text()) == ("old pkl", "old xml")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pkl", "state.xml"]


def test_one_path_that_cannot_be_replaced_has_all_written_in_place(
    tmp_path, monkeypatch
):
    """Also the ones that could be: no temporary file is made for any"""
    def no_temporary_file(*args, **kwargs):
        raise AssertionError("no temporary file when one path is not plain")

    plain, linked = tmp_path / "state.pkl", tmp_path / "state.xml"
    plain.write_text("old pkl")
    (tmp_path / "elsewhere.xml").write_text("old xml")
    linked.symlink_to("elsewhere.xml")
    assert _replaceable(str(plain)) and not _replaceable(str(linked))

    monkeypatch.setattr(tempfile, "mkstemp", no_temporary_file)
    for paths in ([str(plain), str(linked)], [str(linked), str(plain)]):
        with _replacing(*paths) as names:
            assert names == paths


def test_replacing_does_not_hide_the_failure_behind_one_of_its_cleanup(tmp_path):
    path = tmp_path / "state.pkl"
    path.write_text("old")

    with pytest.raises(ValueError, match="what went wrong"):
        with _replacing(str(path)) as (temp,):
            # in the way of the cleanup, which removes files
            os.remove(temp)
            os.mkdir(temp)
            raise ValueError("what went wrong")
    assert path.read_text() == "old"


def test_replacing_renames_in_the_order_it_was_given(tmp_path, monkeypatch):
    """What goes first is what is left when the second rename does not happen"""
    one, two = tmp_path / "state.pkl", tmp_path / "state.xml"
    one.write_text("old pkl")
    two.write_text("old xml")
    renamed = []
    replace = os.replace
    monkeypatch.setattr(
        os, "replace", lambda src, dst: (renamed.append(dst), replace(src, dst))
    )
    with _replacing(str(one), str(two)) as (temp_one, temp_two):
        _write(temp_two, "xml")
        _write(temp_one, "pkl")
    assert renamed == [str(one), str(two)]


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


def _move_the_charges(trainer):
    """
    A training step of a ThermodynamicTrainer that moves the charges without
    a loss, so that ``fit`` runs everything else of an epoch as it is: the
    force field file of the epoch, the histories and the checkpoint.
    """
    def training_step():
        trainer.loss = 1.0
        # no estimator to weigh them with: after_step resamples, without MD
        trainer.utarget = [None for _ in trainer.sampling_params]
        charge = trainer.ffparams["NonbondedForce"]["charge"]
        trainer.ffparams["NonbondedForce"]["charge"] = charge + 0.01

    trainer.training_step = training_step
    return trainer


def _failing(monkeypatch, module, name, when):
    """Make ``module.name`` raise OSError for the calls ``when`` picks"""
    real = getattr(module, name)

    def call(*args, **kwargs):
        if when(*args, **kwargs):
            raise OSError("refused")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, call)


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


def _charges(ffxml):
    """The charges a force field XML file holds, in the order of the file"""
    import re

    with open(ffxml) as f:
        return np.array([float(q) for q in re.findall(r'charge="([^"]+)"', f.read())])


def _temporary_files():
    return [name for name in os.listdir(".") if name.endswith(".tmp")]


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
    assert _temporary_files() == []


@pytest.mark.parametrize("kind", ["dihedral", "sum"])
def test_the_checkpoint_of_a_run_holds_its_last_epoch(kind, make_trainer):
    """With the default frequency a run of 3 epochs used to save epoch 0 only"""
    trainer = make_trainer(kind)
    trainer.fit(steps=3)

    saved = _load(f"train_state_{trainer.label}.pkl")
    assert saved["epochs"] == [0, 1, 2] and saved["epoch"] == 2
    assert len(saved["losses"]) == 3
    assert _temporary_files() == []
    if kind == "sum":
        # the sub-trainers, whose checkpoints a restart needs as well
        for sub in (trainer.trainer1, trainer.trainer2):
            assert _load(f"train_state_{sub.label}.pkl")["epochs"] == [0, 1, 2]
            np.testing.assert_array_equal(
                _load(f"train_state_{sub.label}.pkl")["ffparams"]["NonbondedForce"]["charge"],
                sub.ffparams["NonbondedForce"]["charge"],
            )


@pytest.mark.parametrize("kind", ["dihedral", "distance", "thermodynamic", "sum"])
def test_an_interrupted_write_leaves_the_next_one_working(
    kind, make_trainer, monkeypatch
):
    trainer = make_trainer(kind)
    state = f"train_state_{trainer.label}.pkl"
    trainer.write_checkpoint(1)

    def interrupted(obj, f):
        f.write(b"half a pickle")
        raise KeyboardInterrupt

    trainer._epoch = 5
    with monkeypatch.context() as patch:
        patch.setattr(pickle, "dump", interrupted)
        with pytest.raises(KeyboardInterrupt):
            trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 0
    assert _temporary_files() == []

    trainer._epoch = 7
    trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 7
    assert _temporary_files() == []


def test_a_sub_trainer_that_cannot_be_saved_leaves_every_file_whole(
    make_trainer, monkeypatch
):
    """The three checkpoints are written one trainer after another, so the
    ones before the failure are of the new epoch and the others of the old;
    each of them can be read, and the epoch that was run stays counted"""
    trainer = make_trainer("sum")
    trainer.fit(steps=1)
    names = [
        f"train_state_{t.label}.pkl"
        for t in (trainer, trainer.trainer1, trainer.trainer2)
    ]

    with monkeypatch.context() as patch:
        _failing(
            patch, pickle, "dump",
            lambda obj, f: os.path.basename(f.name).startswith(names[2]),
        )
        with pytest.raises(OSError, match="refused"):
            trainer.fit(steps=1)

    assert [_load(name)["epochs"] for name in names] == [[0, 1], [0, 1], [0]]
    assert _temporary_files() == []
    assert (trainer._epoch, trainer.epochs) == (2, [0, 1])
    trainer.fit(steps=1)
    assert [_load(name)["epochs"] for name in names] == [[0, 1, 2]] * 3


def test_two_sub_trainers_of_one_label_are_saved_as_they_were_before(make_trainer):
    """They share train_state_same.pkl, the second writing over the first"""
    trainer = SumTrainer(
        _move_the_parameters(make_trainer("dihedral", label="same")),
        _move_the_parameters(make_trainer("dihedral", label="same"), gradient=-0.1),
        opt_fftypes=["NonbondedForce/charge"], lr=0.01,
    )
    trainer.setup()
    trainer.fit(steps=2)

    def charge(sub):
        return np.array(sub.ffparams["NonbondedForce"]["charge"])

    # pushed apart, so that the file tells whose it is
    assert np.abs(charge(trainer.trainer1) - charge(trainer.trainer2)).max() > 1e-2
    saved = _load("train_state_same.pkl")
    np.testing.assert_array_equal(
        saved["ffparams"]["NonbondedForce"]["charge"], charge(trainer.trainer2)
    )
    assert saved["epochs"] == [0, 1]
    assert _load("train_state_same_same.pkl")["epochs"] == [0, 1]
    assert _temporary_files() == []


# ------------------------------------------------- files that are already there
def _mode(path):
    return os.stat(path).st_mode & 0o777


def _inode(path):
    """Tells a file that was written into from one that took its place"""
    return os.stat(path).st_ino


def test_a_file_is_replaced_only_in_the_plain_case(tmp_path, monkeypatch):
    """Everything else is written in place, where it behaves as it always did"""
    _write("own.pkl", "a file of one's own")
    os.symlink("own.pkl", "link.pkl")
    os.symlink("nowhere.pkl", "dangling.pkl")
    os.symlink("missing/../own.pkl", "through_nothing.pkl")
    _write("twice.pkl", "one file under two names")
    os.link("twice.pkl", "second_name.pkl")
    os.mkdir("directory.pkl")

    assert _replaceable("own.pkl")
    assert _replaceable(str(tmp_path / "own.pkl"))
    # nothing there yet: no earlier checkpoint that a new file would save
    assert not _replaceable("new.pkl")
    assert not _replaceable("link.pkl")
    assert not _replaceable("dangling.pkl")
    assert not _replaceable("through_nothing.pkl")
    assert not _replaceable("twice.pkl")
    assert not _replaceable("directory.pkl")
    assert not _replaceable("missing/new.pkl")

    # setuid, setgid, sticky: a write decides what becomes of them
    for bit in (0o4000, 0o2000, 0o1000):
        _write("marked.pkl", "a file with a special bit")
        os.chmod("marked.pkl", 0o644 | bit)
        if os.stat("marked.pkl").st_mode & bit:  # not every system sets it
            assert not _replaceable("marked.pkl")
        os.remove("marked.pkl")

    # Somebody else's file cannot be made without being root. The decision
    # compares the owner with the user, so the user is changed instead.
    monkeypatch.setattr(os, "geteuid", lambda: os.stat("own.pkl").st_uid + 1)
    assert not _replaceable("own.pkl")


@not_as_root
def test_a_file_the_system_would_refuse_is_not_replaced():
    _write("read_only.pkl", "may not be written to")
    os.chmod("read_only.pkl", 0o400)
    assert not _replaceable("read_only.pkl")

    os.mkdir("closed")
    _write("closed/own.pkl", "in a directory that takes no new file")
    os.chmod("closed", 0o555)
    try:
        assert not _replaceable("closed/own.pkl")
        assert not _replaceable("closed/new.pkl")
    finally:
        os.chmod("closed", 0o755)


@pytest.mark.parametrize("kind", ["dihedral", "thermodynamic"])
@pytest.mark.parametrize("what", ["file", "link"])
def test_what_is_there_under_the_old_temporary_name_is_left_as_it_was(
    kind, what, make_trainer, monkeypatch
):
    """<name>.tmp is a name anybody may have used. It was removed, and a
    link under it written through, as long as the temporary file had it"""
    trainer = make_trainer(kind)
    state = f"train_state_{trainer.label}.pkl"
    trainer.write_checkpoint(1)
    _write("notes.txt", "not a checkpoint")
    if what == "file":
        _write(f"{state}.tmp", "keep")
    else:
        os.symlink("notes.txt", f"{state}.tmp")

    def as_it_was():
        assert os.path.islink(f"{state}.tmp") == (what == "link")
        assert open(f"{state}.tmp").read() == (
            "keep" if what == "file" else "not a checkpoint"
        )
        assert _temporary_files() == [f"{state}.tmp"]

    def dump_that_dies(obj, f):
        f.write(b"half a pickle")
        raise OSError("disk full")

    trainer._epoch = 5
    with monkeypatch.context() as patch:
        patch.setattr(pickle, "dump", dump_that_dies)
        with pytest.raises(OSError, match="disk full"):
            trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 0
    as_it_was()

    trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 5
    as_it_was()


def test_a_force_field_linked_to_the_old_temporary_name_of_the_pickle_stays(
    make_trainer,
):
    """The link was written through, into the file that then went on to be
    the pickle: renamed away, it left the link pointing at nothing"""
    trainer = make_trainer("thermodynamic")
    _write("train_state_run.pkl.tmp", "old XML")
    os.symlink("train_state_run.pkl.tmp", "chkpoint_run.xml")

    for epoch in (0, 5):  # the first checkpoint, and one that replaces it
        trainer._epoch = epoch
        trainer.write_checkpoint(1)
        saved = _load("train_state_run.pkl")
        assert saved["epoch"] == epoch
        assert os.path.islink("chkpoint_run.xml")
        assert _digest("chkpoint_run.xml") == saved["initial_ffxml_sha256"]
        assert _digest("train_state_run.pkl.tmp") == saved["initial_ffxml_sha256"]
    assert _restore("train_state_run.pkl")._epoch == 5


def test_the_first_checkpoint_is_written_in_place(make_trainer, monkeypatch):
    """There is nothing yet that a temporary file would keep safe"""
    trainer = make_trainer("thermodynamic")

    def no_temporary_file(*args, **kwargs):
        raise AssertionError("no temporary file for the first checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkstemp", no_temporary_file)
        trainer.write_checkpoint(1)
    saved = _load("train_state_run.pkl")
    assert saved["epoch"] == 0
    assert _digest("chkpoint_run.xml") == saved["initial_ffxml_sha256"]

    # from the second on there is, and it is used
    before = _inode("train_state_run.pkl"), _inode("chkpoint_run.xml")
    trainer.write_checkpoint(1)
    after = _inode("train_state_run.pkl"), _inode("chkpoint_run.xml")
    assert after[0] != before[0] and after[1] != before[1]


def test_a_killed_run_leaves_a_temporary_file_that_nothing_touches(make_trainer):
    """Its name is of that run alone, so no later write clears it away, nor
    trips over it"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)

    # A run killed outright is a block that is never left: nothing after the
    # write runs, the cleanup included. The block is kept alive to the end
    # of the test for that.
    killed = _replacing(state)
    (temp,) = killed.__enter__()
    _write(temp, "half a pickle")
    left = _temporary_files()
    assert left == [os.path.basename(temp)]

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == left
    assert open(temp).read() == "half a pickle"
    del killed


@pytest.mark.parametrize("mode", [0o600, 0o644, 0o200])
def test_a_checkpoint_keeps_the_permissions_it_has(mode, make_trainer):
    """It took those of the temporary file, which opened up a file that had
    been made private. One that may only be written to is replaced as well:
    the temporary file can be read whatever the mode it ends up with"""
    trainer = make_trainer("thermodynamic")
    names = ["train_state_run.pkl", "chkpoint_run.xml"]
    umask = os.umask(0o022)
    try:
        trainer.write_checkpoint(1)
        # what any new file gets
        assert [_mode(name) for name in names] == [0o644, 0o644]
        for name in names:
            os.chmod(name, mode)
        before = [_inode(name) for name in names]
        trainer._epoch = 5
        trainer.write_checkpoint(1)
    finally:
        os.umask(umask)

    assert [_mode(name) for name in names] == [mode, mode]
    assert all(_inode(name) != old for name, old in zip(names, before))
    for name in names:
        os.chmod(name, 0o600)
    saved = _load(names[0])
    assert saved["epoch"] == 5
    assert _digest(names[1]) == saved["initial_ffxml_sha256"]


def test_a_checkpoint_is_private_while_it_is_written(make_trainer, monkeypatch):
    """Under a umask that opens new files up, the one that takes the place
    of a private checkpoint must not be readable in the meantime"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    seen = []
    dump = pickle.dump
    monkeypatch.setattr(
        pickle, "dump", lambda obj, f: (seen.append(_mode(f.name)), dump(obj, f))
    )
    umask = os.umask(0o022)
    try:
        trainer.write_checkpoint(1)
        os.chmod(state, 0o640)
        trainer.write_checkpoint(1)
    finally:
        os.umask(umask)

    # nothing to keep private the first time, a file to stand in for after
    assert seen == [0o644, 0o600]
    assert _mode(state) == 0o640


@pytest.mark.parametrize("mode, set_to", [(0o600, [0o600]), (0o640, [0o600, 0o640])])
def test_the_mode_is_set_again_only_where_it_differs(
    mode, set_to, make_trainer, monkeypatch
):
    """Once on the new temporary file, which the umask may have closed to
    its owner, and once more for a file that is open to others"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.chmod(state, mode)
    asked = []
    fchmod = os.fchmod
    monkeypatch.setattr(
        os, "fchmod", lambda fd, to: (asked.append(to), fchmod(fd, to))
    )

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert asked == set_to
    assert _mode(state) == mode and _load(state)["epoch"] == 5


def test_a_file_system_that_sets_no_mode_gets_a_plain_write(
    make_trainer, monkeypatch
):
    """Some refuse to, and a plain write never asked them"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    before = _inode(state)

    def refused(fd, mode):
        raise PermissionError("no modes here")

    monkeypatch.setattr(os, "fchmod", refused)
    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 5
    assert _inode(state) == before
    assert _temporary_files() == []


@not_as_root
@pytest.mark.parametrize("kind", ["dihedral", "thermodynamic"])
def test_a_umask_that_closes_new_files_to_their_owner_does_no_harm(
    kind, make_trainer
):
    """The temporary file is a new file, and was opened again by name"""
    trainer = make_trainer(kind)
    state = f"train_state_{trainer.label}.pkl"
    trainer.write_checkpoint(1)
    before = _inode(state)

    umask = os.umask(0o400)
    try:
        trainer._epoch = 5
        trainer.write_checkpoint(1)
    finally:
        os.umask(umask)
    assert _load(state)["epoch"] == 5
    assert _mode(state) == 0o644
    # replaced, not written in place for want of a usable temporary file
    assert _inode(state) != before
    assert _temporary_files() == []


@not_as_root
@pytest.mark.parametrize("kind", ["dihedral", "thermodynamic"])
@pytest.mark.parametrize("umask", [0o200, 0o400])
def test_a_first_checkpoint_gets_the_mode_a_plain_write_gives_it(
    kind, umask, make_trainer
):
    """Whatever the umask: the file is made by the write itself"""
    trainer = make_trainer(kind)
    state = f"train_state_{trainer.label}.pkl"
    before = os.umask(umask)
    try:
        with open("plain.bin", "wb") as f:
            f.write(b"what a plain write leaves")
        trainer.write_checkpoint(1)
    finally:
        os.umask(before)

    assert _mode(state) == _mode("plain.bin") == 0o666 & ~umask
    os.chmod(state, 0o600)
    assert _load(state)["epoch"] == 0
    assert _temporary_files() == []


@pytest.mark.parametrize("mode", [0o6755, 0o2644, 0o1644])
def test_a_checkpoint_with_a_special_bit_ends_as_a_plain_write_leaves_it(
    mode, make_trainer
):
    """setuid and setgid are cleared by a write, in some cases, and a new
    file must not bring them back; what this system does is asked of it"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    _write("plain.bin", "before")
    for name in (state, "plain.bin"):
        os.chmod(name, mode)
    if os.stat(state).st_mode & 0o7777 != mode:
        pytest.skip("this system does not set these bits")
    before = _inode(state)
    with open("plain.bin", "wb") as f:
        f.write(b"what a plain write leaves")

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert os.stat(state).st_mode & 0o7777 == os.stat("plain.bin").st_mode & 0o7777
    assert _inode(state) == before
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


def test_a_checkpoint_that_is_a_link_is_written_through_it(make_trainer):
    """Kept on another disk, say. The link was replaced by a file of its own
    and the file it pointed at stayed at the old epoch"""
    trainer = make_trainer("thermodynamic")
    names = ["chkpoint_run.xml", "train_state_run.pkl"]
    trainer.write_checkpoint(1)
    os.mkdir("elsewhere")
    for name in names:
        os.replace(name, f"elsewhere/{name}")
        os.symlink(f"elsewhere/{name}", name)
    before = [_inode(f"elsewhere/{name}") for name in names]

    trainer._epoch = 5
    trainer.write_checkpoint(1)

    assert all(os.path.islink(name) for name in names)
    # written into, as a plain write does: the same two files
    assert [_inode(f"elsewhere/{name}") for name in names] == before
    saved = _load("elsewhere/train_state_run.pkl")
    assert saved["epoch"] == 5
    assert _digest("elsewhere/chkpoint_run.xml") == saved["initial_ffxml_sha256"]
    assert sorted(os.listdir("elsewhere")) == names
    assert _temporary_files() == []
    # and it is read back through the links
    assert _restore("train_state_run.pkl")._epoch == 5


def test_a_link_to_a_file_that_is_not_there_yet_is_written_through(make_trainer):
    trainer = make_trainer("dihedral")
    os.mkdir("elsewhere")
    os.symlink("elsewhere/real.pkl", "train_state_run.pkl")

    trainer.write_checkpoint(1)
    assert os.path.islink("train_state_run.pkl")
    assert _load("elsewhere/real.pkl")["epoch"] == 0
    assert os.listdir("elsewhere") == ["real.pkl"]
    assert _temporary_files() == []


def test_a_link_through_a_directory_that_is_not_there_writes_nowhere(make_trainer):
    """Resolved by name, missing/../state is the file state, which has
    nothing to do with the checkpoint; the system refuses the path"""
    trainer = make_trainer("dihedral")
    _write("state", "not a checkpoint")
    os.symlink("missing/../state", "train_state_run.pkl")

    with pytest.raises(FileNotFoundError):
        trainer.write_checkpoint(1)
    assert open("state").read() == "not a checkpoint"
    assert os.path.islink("train_state_run.pkl")
    assert sorted(name for name in os.listdir(".") if "state" in name) == [
        "state", "train_state_run.pkl"
    ]


def test_a_checkpoint_with_a_second_name_keeps_both(make_trainer):
    """A hard link, as a snapshot tool or the user may have made: a new file
    in its place would leave the other name with the old contents"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.link(state, "second_name.pkl")

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert os.path.samefile(state, "second_name.pkl")
    assert _load("second_name.pkl")["epoch"] == 5
    assert _temporary_files() == []


def test_a_file_of_somebody_else_is_written_into(make_trainer, monkeypatch):
    """What the system then says is the answer: it refuses a file the user
    may not write to, where a new file in its place would have got past it.
    Such a file cannot be made without being root, so the user is changed
    instead and only the choice is seen: no new file, no temporary one"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    before = _inode(state)
    opened = []
    dump = pickle.dump
    monkeypatch.setattr(
        pickle, "dump", lambda obj, f: (opened.append(f.name), dump(obj, f))
    )
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(state).st_uid + 1)

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert opened == [state]
    assert _inode(state) == before
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


def test_a_checkpoint_of_another_group_stays_in_that_group(make_trainer):
    """A new file in its place comes out in the group new files get, which
    takes the checkpoint from the one group and hands it to the other"""
    others = [group for group in os.getgroups() if group != os.getegid()]
    if not others:
        pytest.skip("needs a second group to hand the file to")
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.chown(state, -1, others[0])
    os.chmod(state, 0o660)
    before = _inode(state)

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    found = os.stat(state)
    assert (found.st_gid, found.st_mode & 0o777) == (others[0], 0o660)
    assert found.st_ino == before
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


def test_a_checkpoint_with_an_access_control_list_keeps_it(make_trainer):
    """A new file has none, and the mode it is given is the mask of the
    list where the group stands: the group got what one user had been given"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.chmod(state, 0o600)
    if not shutil.which("setfacl") or subprocess.run(
        ["setfacl", "-m", f"u:{os.geteuid()}:r", state], capture_output=True
    ).returncode:
        pytest.skip("no access control lists here")
    assert not _replaceable(state)
    listed = os.getxattr(state, "system.posix_acl_access")

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert os.getxattr(state, "system.posix_acl_access") == listed
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


def test_a_checkpoint_with_an_attribute_of_the_users_keeps_it(make_trainer):
    """A new file in its place would come without the note somebody put on it"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    try:
        os.setxattr(state, "user.note", b"the run of the paper")
    except OSError:
        pytest.skip("no extended attributes of the user here")
    assert not _replaceable(state)
    before = _inode(state)

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert os.getxattr(state, "user.note") == b"the run of the paper"
    assert _inode(state) == before
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


def test_a_directory_that_hands_down_an_access_control_list_gets_a_plain_write(
    make_trainer, tmp_path
):
    """A new file there is born with the list of the directory, which the
    checkpoint has not, and the mode it is given then only sets the mask"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.chmod(state, 0o640)
    if not shutil.which("setfacl") or subprocess.run(
        ["setfacl", "-m", "d:u:65534:rw-,d:g::---", str(tmp_path)],
        capture_output=True,
    ).returncode:
        pytest.skip("no access control lists here")
    assert _replaceable(state)
    assert _temporary_for(state) is None
    before = _inode(state)

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert "system.posix_acl_access" not in os.listxattr(state)
    assert _mode(state) == 0o640
    assert _inode(state) == before
    assert _load(state)["epoch"] == 5
    assert _temporary_files() == []


@not_as_root
def test_a_checkpoint_that_may_not_be_written_to_is_refused(make_trainer):
    """A rename asks the directory only; the file is asked by writing to it"""
    trainer = make_trainer("thermodynamic")
    state, ffxml = "train_state_run.pkl", "chkpoint_run.xml"
    trainer.write_checkpoint(1)
    before = open(ffxml).read()
    os.chmod(ffxml, 0o400)

    trainer._epoch = 5
    with pytest.raises(PermissionError):
        trainer.write_checkpoint(1)
    assert open(ffxml).read() == before and _mode(ffxml) == 0o400
    # nor was the pickle, which the force field goes ahead of
    assert _load(state)["epoch"] == 0
    assert _temporary_files() == []


@not_as_root
def test_a_directory_that_takes_no_new_file_has_its_checkpoint_updated(
    make_trainer, tmp_path
):
    """There is no room for a temporary file, and a plain write needs none"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    before = _inode(state)

    os.chmod(tmp_path, 0o555)
    try:
        trainer._epoch = 5
        trainer.write_checkpoint(1)
    finally:
        os.chmod(tmp_path, 0o755)
    assert _inode(state) == before
    assert _load(state)["epoch"] == 5


def test_a_write_in_place_that_fails_leaves_the_file_where_it_is(
    make_trainer, monkeypatch
):
    """No temporary file is made for it, and none is cleared away after:
    least of all the checkpoint, which is the name that was written under"""
    trainer = make_trainer("dihedral")
    state = "train_state_run.pkl"
    trainer.write_checkpoint(1)
    os.link(state, "second_name.pkl")
    seen = []

    def dump_that_dies(obj, f):
        seen.append((f.name, _temporary_files()))
        f.write(b"half a pickle")
        raise OSError("disk full")

    monkeypatch.setattr(pickle, "dump", dump_that_dies)
    with pytest.raises(OSError, match="disk full"):
        trainer.write_checkpoint(1)

    assert seen == [(state, [])]
    # what a plain write leaves: the file, cut short, under both its names
    assert open(state, "rb").read() == b"half a pickle"
    assert os.path.samefile(state, "second_name.pkl")
    assert _temporary_files() == []


@not_as_root
def test_a_pickle_written_in_place_is_not_opened_before_its_force_field(
    make_trainer,
):
    """Opening it cuts it short. The force field goes first, as it always
    did, so one that cannot be written leaves the pickle as it was"""
    trainer = make_trainer("thermodynamic")
    state, ffxml = "train_state_run.pkl", "chkpoint_run.xml"
    trainer.write_checkpoint(1)
    os.link(state, "second_name.pkl")
    os.chmod(ffxml, 0o400)

    trainer._epoch = 5
    with pytest.raises(PermissionError):
        trainer.write_checkpoint(1)
    assert _load(state)["epoch"] == 0


def test_one_file_that_is_not_plain_has_the_whole_checkpoint_written_in_place(
    make_trainer, monkeypatch
):
    """A file written in place next to one that is replaced afterwards is
    not what a plain write of both gives. So neither gets a temporary file:
    the force field is written first and the pickle after it, as always,
    into the files that are there"""
    trainer = make_trainer("thermodynamic")
    state, ffxml = "train_state_run.pkl", "chkpoint_run.xml"
    trainer.write_checkpoint(1)
    os.link(ffxml, "second_name.xml")
    assert _replaceable(state) and not _replaceable(ffxml)
    before = _inode(state), _inode(ffxml)
    written = []
    render, dump = trainer.ff.renderXML, pickle.dump

    def no_temporary_file(*args, **kwargs):
        raise AssertionError("no temporary file when one file is not plain")

    monkeypatch.setattr(tempfile, "mkstemp", no_temporary_file)
    monkeypatch.setattr(
        trainer.ff, "renderXML", lambda path: (written.append(path), render(path))
    )
    monkeypatch.setattr(
        pickle, "dump", lambda obj, f: (written.append(f.name), dump(obj, f))
    )

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    assert written == [ffxml, state]
    assert (_inode(state), _inode(ffxml)) == before
    saved = _load(state)
    assert saved["epoch"] == 5
    assert _digest(ffxml) == saved["initial_ffxml_sha256"]
    assert os.path.samefile(ffxml, "second_name.xml")
    assert _temporary_files() == []


def test_a_checkpoint_written_in_place_fails_as_it_always_did(
    make_trainer, monkeypatch
):
    """Nothing protects it: by the time the pickle fails, the force field is
    the new one and the pickle is cut short"""
    trainer = _move_the_charges(make_trainer("thermodynamic"))
    trainer.fit(steps=1)
    os.link("chkpoint_run.xml", "second_name.xml")

    def dump_that_dies(obj, f):
        f.write(b"half a pickle")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pickle, "dump", dump_that_dies)
        with pytest.raises(OSError, match="disk full"):
            trainer.fit(steps=1)
    assert open("train_state_run.pkl", "rb").read() == b"half a pickle"
    assert _digest("chkpoint_run.xml") == _digest("xmlfiles/epoch_run-2.xml")
    assert _temporary_files() == []


def test_a_pickle_that_is_a_link_to_the_force_field_ends_as_it_always_did(
    make_trainer,
):
    """Two names of one file, written twice: both hold the pickle, which
    comes last. With the force field replaced after the pickle had gone
    through the link, both held the force field and the pickle was nowhere"""
    trainer = make_trainer("thermodynamic")
    os.symlink("chkpoint_run.xml", "train_state_run.pkl")

    for epoch in (0, 5):  # no file yet, and one that could be replaced
        trainer._epoch = epoch
        trainer.write_checkpoint(1)
        assert os.path.islink("train_state_run.pkl")
        assert _load("train_state_run.pkl")["epoch"] == epoch
        assert _load("chkpoint_run.xml")["epoch"] == epoch
        assert _temporary_files() == []


@pytest.mark.parametrize("what", ["fifo", "device"])
def test_a_force_field_that_is_no_regular_file_is_not_read_back(
    what, make_trainer, monkeypatch
):
    """A FIFO has nothing left to read once its reader took it, and a device
    such as /dev/zero no end: reading either back for the digest never
    returned"""
    from imolcraft.trainer import trainer as module

    trainer = make_trainer("thermodynamic")
    state, ffxml = "train_state_run.pkl", "chkpoint_run.xml"
    reader = None
    if what == "fifo":
        os.mkfifo(ffxml)
        reader = os.open(ffxml, os.O_RDONLY | os.O_NONBLOCK)
    elif os.path.exists("/dev/zero"):
        os.symlink("/dev/zero", ffxml)
    else:
        pytest.skip("no /dev/zero here")

    sha256 = module._sha256

    def of_a_regular_file(path):
        # in place of waiting for ever, should the file be read back
        assert os.path.isfile(path), f"{path} is read back"
        return sha256(path)

    monkeypatch.setattr(module, "_sha256", of_a_regular_file)
    try:
        for epoch in (0, 5):  # no pickle yet, and one that could be replaced
            trainer._epoch = epoch
            trainer.write_checkpoint(1)
            saved = _load(state)
            assert saved["epoch"] == epoch
            assert saved["initial_ffxml_sha256"] is None
            if reader is not None:
                assert b"<ForceField" in os.read(reader, 1 << 20)
        assert _temporary_files() == []
    finally:
        if reader is not None:
            os.close(reader)


@not_as_root
def test_a_force_field_that_cannot_be_read_back_is_recorded_without_digest(
    make_trainer,
):
    """Written in place into a file that may only be written to, which a
    plain write does without a word. The restart has nothing to check then"""
    trainer = make_trainer("thermodynamic")
    state, ffxml = "train_state_run.pkl", "chkpoint_run.xml"
    trainer.write_checkpoint(1)
    assert _load(state)["initial_ffxml_sha256"] is not None
    os.link(ffxml, "second_name.xml")
    os.chmod(ffxml, 0o200)

    trainer._epoch = 5
    trainer.write_checkpoint(1)
    saved = _load(state)
    assert saved["epoch"] == 5 and saved["initial_ffxml_sha256"] is None
    os.chmod(ffxml, 0o600)
    assert _restore(state)._epoch == 5


def test_a_file_that_cannot_be_read_does_not_hide_the_advice(make_trainer):
    """A link to nowhere among the files of the epochs raised
    FileNotFoundError in place of the message that names the right one"""
    trainer = _move_the_charges(make_trainer("thermodynamic"))
    trainer.fit(steps=1)
    os.symlink("nowhere.xml", "xmlfiles/epoch_run-0.xml")
    with open("chkpoint_run.xml", "a") as f:
        f.write("<!-- edited -->\n")

    with pytest.raises(ValueError, match="xmlfiles/epoch_run-1.xml holds"):
        _restore("train_state_run.pkl")


def test_a_restart_reads_no_candidate_that_is_no_regular_file(
    make_trainer, monkeypatch
):
    """A FIFO among the files of the epochs kept the restart waiting for a
    writer, in place of the message that names the right file"""
    from imolcraft.trainer import trainer as module

    trainer = _move_the_charges(make_trainer("thermodynamic"))
    trainer.fit(steps=1)
    os.mkfifo("xmlfiles/epoch_run-0.xml")
    with open("chkpoint_run.xml", "a") as f:
        f.write("<!-- edited -->\n")

    sha256 = module._sha256

    def of_a_regular_file(path):
        # in place of waiting for ever, should the FIFO be opened
        assert os.path.isfile(path), f"{path} is read"
        return sha256(path)

    monkeypatch.setattr(module, "_sha256", of_a_regular_file)
    with pytest.raises(ValueError, match="xmlfiles/epoch_run-1.xml holds"):
        _restore("train_state_run.pkl")


def test_the_temporary_file_sits_where_the_system_finds_the_checkpoint(tmp_path):
    """With a link before a ".." in the path, cutting the ".." out names
    another directory than the one the file is in"""
    (tmp_path / "real" / "sub").mkdir(parents=True)
    os.symlink(os.path.join("real", "sub"), "by_link")
    path = os.path.join("by_link", "..", "run.pkl")
    _write(path, "old")
    assert os.path.exists(os.path.join("real", "run.pkl"))

    with _replacing(path) as (name,):
        assert os.path.samefile(os.path.dirname(name), "real")
        assert _temporary_files() == []
        _write(name, "new")

    with open(os.path.join("real", "run.pkl")) as f:
        assert f.read() == "new"
    assert [n for n in os.listdir("real") if n.endswith(".tmp")] == []


@pytest.mark.parametrize("kind", ["thermodynamic", "sum"])
def test_a_plot_that_fails_costs_no_checkpoint(kind, make_trainer, monkeypatch):
    """The plots come after the files are in place, the one of a SumTrainer
    after those of its sub-trainers as well"""
    from imolcraft.trainer import base, trainer as module

    trainer = make_trainer(kind)

    def no_display(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(base, "plot_learning_curve", no_display)
    monkeypatch.setattr(module, "plot_learning_curve", no_display)
    with pytest.raises(RuntimeError, match="no display"):
        trainer.write_checkpoint(1)

    saved = _load(f"train_state_{trainer.label}.pkl")
    assert saved["epoch"] == 0 and _temporary_files() == []
    if kind == "thermodynamic":
        assert _digest(f"chkpoint_{trainer.label}.xml") == saved["initial_ffxml_sha256"]
    else:
        for sub in (trainer.trainer1, trainer.trainer2):
            assert _load(f"train_state_{sub.label}.pkl")["epoch"] == 0


# ------------------------------------------- the force field a checkpoint belongs to
def _digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _restore(checkpoint, **kwargs):
    from imolcraft.trainer import ThermodynamicTrainer

    return ThermodynamicTrainer.from_checkpoint(
        checkpoint, loss_fn=lambda *args: 0.0, **kwargs
    )


def test_a_run_that_dies_between_the_two_renames_is_told_at_restore(
    make_trainer, monkeypatch
):
    """The pickle of epoch 1 next to the force field of epoch 0 used to be
    read together, as a state the run never was in"""
    trainer = _move_the_charges(make_trainer("thermodynamic"))
    trainer.fit(steps=1)
    assert _digest("chkpoint_run.xml") == _load("train_state_run.pkl")["initial_ffxml_sha256"]
    _restore("train_state_run.pkl")

    with monkeypatch.context() as patch:
        _failing(
            patch, os, "replace",
            lambda src, dst: os.path.basename(dst) == "chkpoint_run.xml",
        )
        with pytest.raises(OSError, match="refused"):
            trainer.fit(steps=1)
    # the pickle went first, so the newer state is the one that is left
    assert _load("train_state_run.pkl")["epochs"] == [0, 1]
    assert _digest("chkpoint_run.xml") == _digest("xmlfiles/epoch_run-1.xml")
    assert _temporary_files() == []

    with pytest.raises(ValueError) as error:
        _restore("train_state_run.pkl")
    message = str(error.value)
    assert "chkpoint_run.xml is not the force field train_state_run.pkl" in message
    assert "xmlfiles/epoch_run-2.xml holds the force field of the checkpoint" in message

    # which is how to go on, with nothing of the newer checkpoint lost
    restored = _restore("train_state_run.pkl", initial_ffxml="xmlfiles/epoch_run-2.xml")
    assert (restored.epochs, restored._epoch) == ([0, 1], 2)
    np.testing.assert_allclose(
        restored.ffparams["NonbondedForce"]["charge"],
        trainer.ffparams["NonbondedForce"]["charge"],
        rtol=0, atol=1e-6,
    )


def test_an_edited_force_field_is_not_taken_for_the_one_of_the_checkpoint(
    make_trainer,
):
    trainer = make_trainer("thermodynamic")
    trainer.write_checkpoint(1)
    with open("chkpoint_run.xml") as f:
        text = f.read()
    with open("chkpoint_run.xml", "w") as f:
        f.write(text.replace("<ForceField>", "<ForceField>\n<!-- edited -->", 1))

    with pytest.raises(ValueError, match="no file under xmlfiles/ holds"):
        _restore("train_state_run.pkl")
    # the caller's own choice is not second-guessed
    assert _restore("train_state_run.pkl", initial_ffxml="chkpoint_run.xml")._epoch == 0


def test_a_checkpoint_without_the_digest_is_read_as_before(make_trainer):
    """One written by an earlier version: whatever file it names is read"""
    trainer = make_trainer("thermodynamic")
    trainer.write_checkpoint(1)
    saved = _load("train_state_run.pkl")
    del saved["initial_ffxml_sha256"]
    with open("train_state_run.pkl", "wb") as f:
        pickle.dump(saved, f)
    with open("chkpoint_run.xml") as f:
        text = f.read()
    with open("chkpoint_run.xml", "w") as f:
        f.write(text.replace("<ForceField>", "<ForceField>\n<!-- edited -->", 1))

    assert _restore("train_state_run.pkl")._epoch == 0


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
    fourth = _charges("xmlfiles/loop_whole-4.xml")
    np.testing.assert_allclose(
        _charges("xmlfiles/loop_parts-4.xml"), fourth, rtol=0, atol=1e-6
    )
    # a scan relaxed one step late would show: every step moves the charges
    assert np.abs(fourth - _charges("xmlfiles/loop_whole-2.xml")).max() > 1e-3


def _restored_subs(trainer, tmp_path, checkpoints=None):
    """The sub-trainers of a joint run, each from its own checkpoint"""
    from imolcraft.trainer import DihedralTrainer

    subs = []
    for index, sub in enumerate((trainer.trainer1, trainer.trainer2)):
        checkpoint = f"train_state_{sub.label}.pkl"
        if checkpoints is not None:
            checkpoint = checkpoints[index]
        restored = _move_the_parameters(
            DihedralTrainer.from_checkpoint(
                checkpoint, ETHANE_XML, str(tmp_path / "ethane.pdb")
            )
        )
        # by hand: from_checkpoint does not restore relax_steps
        restored.relax_steps = 2
        subs.append(restored)
    return subs


def test_a_sum_run_restored_from_its_three_checkpoints_goes_on_as_one(
    make_trainer, tmp_path
):
    whole = make_trainer("sum", label="whole")
    whole.fit(steps=5)

    trainer = make_trainer("sum")
    trainer.fit(steps=3)
    subs = _restored_subs(trainer, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restored = SumTrainer.from_checkpoint(f"train_state_{trainer.label}.pkl", *subs)
    restored.setup()
    assert restored._epoch == 3
    assert restored.epochs == subs[0].epochs == subs[1].epochs == [0, 1, 2]

    restored.fit(steps=2)
    assert restored.epochs == subs[0].epochs == subs[1].epochs == whole.epochs
    assert whole.epochs == [0, 1, 2, 3, 4]
    assert len(restored.losses) == len(subs[0].losses) == len(subs[1].losses) == 5
    np.testing.assert_allclose(
        restored.ffparams["NonbondedForce"]["charge"],
        whole.ffparams["NonbondedForce"]["charge"],
        rtol=0, atol=1e-6,
    )


def test_a_sum_run_restored_with_new_sub_trainers_goes_on_with_the_next_epoch(
    make_trainer,
):
    trainer = make_trainer("sum")
    trainer.fit(steps=3)

    fresh = make_trainer("sum")
    # sub-trainers built anew have no history to disagree with
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restored = SumTrainer.from_checkpoint(
            f"train_state_{trainer.label}.pkl", fresh.trainer1, fresh.trainer2
        )
    restored.setup()
    assert restored._epoch == 3
    restored.fit(steps=2)
    assert restored.epochs == [0, 1, 2, 3, 4]


def test_a_run_restarted_twice_restarts_without_a_warning(make_trainer, tmp_path):
    """Sub-trainers built anew at the first restart have a shorter history
    than the joint trainer from then on, which is a sound set all the same"""
    trainer = make_trainer("sum")
    trainer.fit(steps=3)
    checkpoint = f"train_state_{trainer.label}.pkl"

    fresh = make_trainer("sum")
    second = SumTrainer.from_checkpoint(checkpoint, fresh.trainer1, fresh.trainer2)
    second.setup()
    second.fit(steps=2)
    assert second.epochs == [0, 1, 2, 3, 4]
    assert second.trainer1.epochs == second.trainer2.epochs == [3, 4]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        subs = _restored_subs(second, tmp_path)
        third = SumTrainer.from_checkpoint(checkpoint, *subs)
    third.setup()
    third.fit(steps=1)
    assert third.epochs == [0, 1, 2, 3, 4, 5]
    assert subs[0].epochs == subs[1].epochs == [3, 4, 5]


def test_a_restart_takes_the_parameters_of_the_joint_checkpoint_alone(
    make_trainer, tmp_path
):
    """A sub-trainer restored from an earlier checkpoint, as a failure between
    the three writes leaves one, is handed the parameters of the joint one"""
    trainer = make_trainer("sum")
    trainer.fit(steps=1)
    shutil.copy("train_state_run2.pkl", "earlier.pkl")
    trainer.fit(steps=2)

    subs = _restored_subs(trainer, tmp_path, ["train_state_run1.pkl", "earlier.pkl"])
    assert (subs[0].epochs, subs[1].epochs) == ([0, 1, 2], [0])
    earlier = np.array(subs[1].ffparams["NonbondedForce"]["charge"])
    restored = SumTrainer.from_checkpoint(f"train_state_{trainer.label}.pkl", *subs)

    now = np.array(trainer.trainer2.ffparams["NonbondedForce"]["charge"])
    assert np.abs(now - earlier).max() > 1e-3
    np.testing.assert_array_equal(
        restored.trainer2.ffparams["NonbondedForce"]["charge"], now
    )
    assert (restored.epochs, restored._epoch) == ([0, 1, 2], 3)
    assert jax.tree_util.tree_all(
        jax.tree_util.tree_map(
            lambda a, b: bool(jnp.array_equal(a, b)),
            restored.opt_state,
            trainer.opt_state,
        )
    )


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
