from dmff import Hamiltonian
from dmff.api.xmlio import XMLIO
from dmff.optimize import MultiTransform, genOptimizer
from openmm import app
from openmm.app import ForceField, Modeller
import contextlib
import copy
import hashlib
import jax
import jax.numpy as jnp
import os
import pickle
import optax
import stat
import tempfile
import time
from typing import List, Callable, Optional, Any, Union, Tuple
from imolcraft.crafter.ffxml import check_vsite
from imolcraft.crafter.ffxml import merge_xml
from imolcraft.provenance import provenance_fields
from imolcraft.trainer.dmff_utils import (
    get_chgparams_from_rescharges,
    get_rescharges_from_residues,
    update_ffinfo_from_params,
    update_ffinfo_from_rescharges,
    update_rescharges_from_params,
)
import psutil
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


#: Size of the random gradients used when the loss turns NaN or Inf.
_NAN_RECOVERY_SCALE = 0.0001

#: Lower bounds per ``Force/parameter`` name (DMFF units: nm, kJ/mol); a
#: Lennard-Jones sigma must stay clear of zero and epsilon non-negative.
DEFAULT_PARAM_FLOORS = {
    "NonbondedForce/sigma": 1e-3,
    "NonbondedForce/epsilon": 0.0,
}


def _has_attributes_of_its_own(path: str) -> bool:
    """
    Whether a file carries extended attributes a new file in its place would
    not have, or would have and it does not: a POSIX access control list, of
    its own or handed down by the directory, and the attributes a user sets
    (``user.*``). Those the system keeps (``security.*``, ``trusted.*``) are
    not looked at: a new file gets its own. Where the attributes cannot be
    listed, none is taken to be there.
    """
    try:
        names = os.listxattr(path, follow_symlinks=False)
    except (AttributeError, OSError):
        return False
    return any(
        name == "system.posix_acl_access" or name.startswith("user.")
        for name in names
    )


def _replaceable(path: str) -> bool:
    """
    Whether a new file may take the place of ``path`` without that showing:
    the plain case, in which writing a temporary file and renaming it gives
    what writing into ``path`` gives.

    That is an existing regular file of the user's own that may be written
    to, with no second name, no access control list, no extended attribute
    of the user's (``user.*``) and no setuid, setgid or sticky bit, in a
    directory that allows creating a file. A symbolic link, a file with a
    hard link, somebody else's file, one with an access control list, such
    an attribute or one of those bits, one that may not be written to and
    any file in a directory that does not allow creating one are not: a new
    file in their place would cut the link, change the owner, drop the list
    (and hand its mask to the group, which is what the mode shows of it) or
    the attribute, keep the bits a write clears, or succeed where the write
    is refused.

    Nor is a name nothing has yet. There is no earlier file to keep then,
    and a plain write decides the mode of the new one by itself.

    :func:`_temporary_for` adds what only shows on the new file: the group
    and the access control list the directory gives it.
    """
    if not os.access(os.path.dirname(path) or ".", os.W_OK | os.X_OK):
        return False
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(found.st_mode)
        and found.st_mode & 0o7000 == 0
        and found.st_nlink == 1
        and found.st_uid == os.geteuid()
        and os.access(path, os.W_OK)
        and not _has_attributes_of_its_own(path)
    )


def _temporary_for(path: str) -> Optional[str]:
    """
    Create the temporary file that is to take the place of ``path`` and
    return its name, or None when no file made here can stand in for it.

    It is a file of our own under a name nobody else has (``mkstemp``, next
    to ``path``), so nothing that is there is removed or written through,
    and it is for its owner alone, whatever the umask would make of it. It
    cannot stand in when the directory gives it another group than ``path``
    has or an access control list, which ``path`` has not, or when it
    cannot be made at all (a name too long, no room).

    Nothing of the attempt is left unless the name is handed back: the file
    is removed on every other way out, an interrupt included, which then
    goes on up.
    """
    try:
        # the directory the system finds ``path`` in: mkstemp makes the name
        # absolute by cutting ".." out of it before any link is followed,
        # which is another directory when a link stands before the ".."
        fd, temp = tempfile.mkstemp(
            dir=os.path.realpath(os.path.dirname(path) or "."),
            prefix=f"{os.path.basename(path)}.",
            suffix=".tmp",
        )
    except OSError:
        return None
    handed_over = False
    try:
        try:
            os.fchmod(fd, 0o600)
            fits = (
                os.fstat(fd).st_gid == os.lstat(path).st_gid
                and not _has_attributes_of_its_own(temp)
            )
        finally:
            os.close(fd)
        # only now: a file whose descriptor did not close is not handed over
        handed_over = fits
    except OSError:
        pass
    finally:
        if not handed_over:
            with contextlib.suppress(OSError):
                os.remove(temp)
    return temp if handed_over else None


@contextlib.contextmanager
def _replacing(*paths: str):
    """
    The names to write the files ``paths`` of a checkpoint under.

    When every one of them can be replaced (see :func:`_replaceable` and
    :func:`_temporary_for`), each gets a temporary file next to it. The
    temporary files take the place of their paths only after the block has
    written all of them, and a block that is left by an exception, a
    KeyboardInterrupt included, leaves the paths as they were and removes
    the temporary files it made. So whatever fails while a trainer writes
    its checkpoint, the previous one is still whole.

    When one of them cannot, none is: all paths are handed back as they are
    and the whole checkpoint is written in place, as a plain write does and
    in its order. A symbolic link is written through, a hard link keeps its
    file, what the system refuses is refused, and two paths that stand for
    one file behave as they always did. That is also how the first
    checkpoint of a run is written, when there is no file yet. Nothing
    protects files that are written in place, and a write that fails can
    leave them truncated.

    A temporary file is for its owner alone while it is written and takes
    the permission bits of the file it replaces just before the renames. It
    is a new file all the same: the extended attributes the system keeps
    (``security.*``, ``trusted.*``) are those of a new file, and the
    directory holds both files until the rename. Its name,
    ``<name>.<random>.tmp``, is nobody else's, so nothing that is there
    already is touched. For the same reason nothing clears away the
    temporary file of a run that was killed outright while it wrote
    (SIGKILL, a SIGTERM nothing handles, a power cut) and never got to
    remove it. It is safe to delete.

    The renames follow one another, in the order of ``paths``, and cannot be
    taken back: a run that dies between two of them, or a rename that fails,
    leaves the first files of the new checkpoint next to the last files of
    the previous one. What a restart can least do without therefore goes
    first, and ``from_checkpoint`` has to tell such a mix.

    Every block stands for itself: the files of two trainers, such as a
    SumTrainer and its sub-trainers, are not renamed together.
    """
    temps = []  # (temporary file made here, the path it replaces)
    try:
        if all(_replaceable(path) for path in paths):
            for path in paths:
                temp = _temporary_for(path)
                if temp is None:
                    break
                temps.append((temp, path))
        if len(temps) < len(paths):
            # all or nothing: one file written in place next to one that is
            # replaced later would not be what a plain write of both gives
            for temp, _ in temps:
                with contextlib.suppress(OSError):
                    os.remove(temp)
            temps.clear()
        yield [temp for temp, _ in temps] or list(paths)
        for temp, path in temps:
            with open(temp, "rb") as f:
                with contextlib.suppress(FileNotFoundError):
                    mode = os.stat(path).st_mode & 0o777
                    # not set again when it agrees, for the file systems
                    # that refuse to
                    if mode != os.fstat(f.fileno()).st_mode & 0o777:
                        os.fchmod(f.fileno(), mode)
                # on disk before it replaces the only good copy
                os.fsync(f.fileno())
        for temp, path in temps:
            os.replace(temp, path)
    finally:
        for temp, _ in temps:
            # only what this block made, and never hiding what went wrong
            with contextlib.suppress(OSError):
                os.remove(temp)


def _sha256(path: str) -> str:
    """Digest of a file, which tells whether it is still the one recorded."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_checkpoint_frequency(checkpoint_frequency) -> None:
    """Refuse a frequency that is not a whole number of epochs, 1 or more."""
    try:
        valid = checkpoint_frequency >= 1 and checkpoint_frequency == int(
            checkpoint_frequency
        )
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(
            "checkpoint_frequency must be a whole number of epochs, 1 or more; "
            f"got {checkpoint_frequency!r}"
        )


def _epoch_after_checkpoint(dump_dict: dict) -> int:
    """
    The number of the epoch a run restored from ``dump_dict`` goes on with.

    :meth:`BaseTrainer.fit` writes a checkpoint at the end of an epoch and
    ``epoch`` is the number of that epoch, already the last entry of
    ``epochs``, so the run goes on with the one after it. A checkpoint
    written by hand between two calls of ``fit`` holds the number of the next
    epoch and is taken at its word.
    """
    epoch, epochs = dump_dict["epoch"], dump_dict["epochs"]
    if len(epochs) > 0 and epochs[-1] >= epoch:
        return epochs[-1] + 1
    return epoch


def _print_memory(tag: str) -> None:
    """Report the resident set size of this process, for tracking JAX leaks."""
    process = psutil.Process(os.getpid())
    print(f"{tag} Memory Usage: {process.memory_info().rss / 1024**2:.2f} MB")


def _broadcast_lr_clip(lr, clip, opt_fftypes):
    """
    Give every optimized parameter type its own learning rate and clip value.

    A single number is shared by all of them; a list has to line up with
    ``opt_fftypes``.
    """
    if isinstance(lr, list):
        if len(lr) != len(opt_fftypes):
            raise ValueError("Length of lr must match length of opt_fftypes.")
        if len(lr) != len(clip):
            raise ValueError("Length of lr must match length of clip.")
        return lr, clip
    return [lr] * len(opt_fftypes), [clip] * len(opt_fftypes)


def _build_optimizer(ffparams, opt_fftypes, optimizer_algo, lr, clip):
    """
    Build the masked optimizer updating only the requested parameter types.

    Integer parameters (periodicities and the like) are masked out, since they
    are not continuous and must not be moved by the gradient step.
    """
    multiTrans = MultiTransform(ffparams)
    for i, opt_fftype in enumerate(opt_fftypes):
        # DMFF's own nonzero switch appends optax.keep_params_nonnegative,
        # which needs the parameters handed to update() and would bound every
        # type alike, charges included. The bounds that actually apply are
        # enforced after the step instead, see enforce_param_floors.
        multiTrans[opt_fftype] = genOptimizer(
            optimizer=optimizer_algo,
            learning_rate=lr[i],
            clip=clip[i],
            nonzero=False,
        )
    multiTrans.finalize()

    grad_transform = optax.multi_transform(multiTrans.transforms, multiTrans.labels)
    mask = jax.tree_util.tree_map(
        lambda x: x.dtype != jnp.int32 and x.dtype != int, ffparams
    )
    return grad_transform, optax.masked(grad_transform, mask)


def _loss_is_invalid(loss) -> bool:
    """Whether a loss value came out NaN or Inf."""
    return not bool(jnp.isfinite(loss))


def tree_is_finite(tree) -> bool:
    """
    Whether every leaf of a pytree is finite. Reads the answer out as a
    Python bool, so eager only.
    """
    leaves = jax.tree_util.tree_leaves(tree)
    return all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)


def _nan_recovery_gradients(ffparams, epoch):
    """
    Small random gradients, so that a step whose loss or gradients came out NaN
    or Inf moves on from a different point.

    They are drawn anew every epoch. Adam scales a gradient of any size to a
    step of about lr, so the same draw again and again would push the
    parameters steadily in one direction.

    Integer leaves (periodicities and the like) get zeros. The mask of
    :func:`_build_optimizer` passes their gradient on as the update, and a
    random fraction added to an integer would round it down.
    """
    leaves, treedef = jax.tree_util.tree_flatten(ffparams)
    keys = jax.random.split(jax.random.PRNGKey(epoch), len(leaves))
    return treedef.unflatten(
        _NAN_RECOVERY_SCALE * jax.random.normal(key, shape=x.shape)
        if jnp.issubdtype(jnp.result_type(x), jnp.floating)
        else jnp.zeros_like(x)
        for key, x in zip(keys, leaves, strict=True)
    )


def _leaf_keys(path) -> Tuple[str, ...]:
    """The keys leading to a pytree leaf, as ``"Force/parameter"`` splits them."""
    return tuple(str(getattr(entry, "key", entry)) for entry in path)


def _nonfinite_leaves(grads) -> List[Tuple[str, ...]]:
    """
    The key paths of the floating-point leaves holding a NaN or Inf. Integer
    leaves are not looked at, as in the mask of :func:`_build_optimizer`.
    """
    leaves, _ = jax.tree_util.tree_flatten_with_path(grads)
    return [
        _leaf_keys(path)
        for path, leaf in leaves
        if jnp.issubdtype(jnp.result_type(leaf), jnp.floating)
        and not bool(jnp.all(jnp.isfinite(leaf)))
    ]


def _is_optimized(keys: Tuple[str, ...], opt_fftypes: List[str]) -> bool:
    """
    Whether the leaf at ``keys`` is selected by ``opt_fftypes``. Each entry is
    split at "/" and walked from the root, so an entry naming a subtree selects
    every leaf below it.
    """
    for opt_fftype in opt_fftypes:
        target = tuple(opt_fftype.split("/"))
        if keys[: len(target)] == target:
            return True
    return False


def _zero_nonfinite_entries(grads, leaves: List[Tuple[str, ...]]):
    """
    A copy of ``grads`` with the NaN and Inf entries of ``leaves`` set to zero.
    Every other entry and leaf is kept as it is.
    """

    def clean(path, leaf):
        if _leaf_keys(path) not in leaves:
            return leaf
        return jnp.where(jnp.isfinite(leaf), leaf, jnp.zeros_like(leaf))

    return jax.tree_util.tree_map_with_path(clean, grads)


def _guard_gradients(loss, grads, ffparams, opt_fftypes, epoch):
    """
    The gradients to step with.

    A non-finite loss, or non-finite gradients of optimized parameters, give
    the random nudge of :func:`_nan_recovery_gradients`. Non-finite gradients
    of parameters outside ``opt_fftypes`` cannot affect the update, so only
    those entries are set to zero and the real gradient is used. Otherwise
    ``grads`` comes back untouched.
    """
    nonfinite = _nonfinite_leaves(grads)
    if _loss_is_invalid(loss) or any(
        _is_optimized(keys, opt_fftypes) for keys in nonfinite
    ):
        print("Warning: Loss or gradients are NaN or Inf. Skipping this step.")
        return _nan_recovery_gradients(ffparams, epoch)
    if not nonfinite:
        return grads
    names = ", ".join("/".join(keys) for keys in nonfinite)
    print(
        f"Warning: non-finite gradients of parameters that are not optimized "
        f"({names}) were set to zero."
    )
    return _zero_nonfinite_entries(grads, nonfinite)


def restore_nonfinite_params(ffparams, previous):
    """
    Put every NaN or Inf entry of ``ffparams`` back to its value in
    ``previous``; the finite ones are kept.

    Parameters
    ----------
    ffparams : dict
        Parameters as the optimizer step left them.
    previous : dict
        The same tree before the step; read only.

    Returns
    -------
    (ffparams, count) : (dict, int)
        The parameters to carry on with, and how many entries were put back.
        A count of zero means the input is returned unchanged.
    """
    count = 0
    restored = ffparams
    for force, parameters in ffparams.items():
        for name, value in parameters.items():
            bad = ~jnp.isfinite(value)
            n_bad = int(jnp.count_nonzero(bad))
            if n_bad == 0:
                continue
            count += n_bad
            restored = dict(restored)
            restored[force] = dict(restored[force])
            restored[force][name] = jnp.where(bad, previous[force][name], value)
    return restored, count


def _resolve_param_floors(ffparams, param_floors):
    """
    The lower bounds that apply to one parameter tree.

    A bound naming a force or a parameter the tree does not carry is dropped
    rather than raising: :data:`DEFAULT_PARAM_FLOORS` lists what a
    Lennard-Jones force field has, and a trainer fitting torsions alone
    carries none of it. ``None`` asks for the defaults, ``{}`` for no bound.
    """
    floors = DEFAULT_PARAM_FLOORS if param_floors is None else param_floors
    resolved = {}
    for name, floor in floors.items():
        force, _, parameter = name.partition("/")
        if parameter and parameter in ffparams.get(force, {}):
            resolved[name] = float(floor)
    return resolved


def enforce_param_floors(ffparams, previous, floors):
    """
    Hold every bounded parameter at or above its lower bound.

    Held at the previous value rather than at the bound, where a switched-off
    site has no gradient to climb back with; a previous value below the bound
    is raised onto it.

    Parameters
    ----------
    ffparams : dict
        Parameters as the optimizer step left them.
    previous : dict
        The same tree before the step; read only.
    floors : dict
        Bound per ``Force/parameter`` name, as :func:`_resolve_param_floors`
        returns it.

    Returns
    -------
    (ffparams, report) : (dict, dict)
        The parameters to carry on with, and per bounded parameter type the
        number of entries that were held and the lowest value that was
        rejected. An empty report means the step needed no correction.
    """
    if not floors:
        return ffparams, {}

    corrected = ffparams
    report = {}
    for name, floor in floors.items():
        force, _, parameter = name.partition("/")
        value = corrected[force][parameter]
        below = value < floor
        count = int(jnp.count_nonzero(below))
        if count == 0:
            continue
        report[name] = {"count": count, "lowest": float(jnp.min(value))}
        fallback = jnp.maximum(previous[force][parameter], floor)
        # only the branch that changed is rebuilt: the tree is shared with the
        # caller's previous parameters, which must keep their own values
        corrected = dict(corrected)
        corrected[force] = dict(corrected[force])
        corrected[force][parameter] = jnp.where(below, fallback, value)
    return corrected, report


def plot_learning_curve(epochs, losses, label: str) -> None:
    """Write the loss history on linear, log-y and log-log axes."""
    for prefix, xscale, yscale in (
        ("", "linear", "linear"),
        ("logy_", "linear", "log"),
        ("logylogx_", "log", "log"),
    ):
        fig, ax = plt.subplots(1, 1, figsize=(3.25, 2.5))
        ax.set_xscale(xscale)
        ax.set_yscale(yscale)
        ax.plot(epochs, losses)
        if prefix == "":
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
        plt.tight_layout()
        if xscale == "linear":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.savefig(f"{prefix}{label}_learning_curve.png", bbox_inches="tight")
        plt.close(fig)


class BaseTrainer:
    """
    Base class for force field parameter optimization trainers.

    This class manages the setup, optimization, and checkpointing of force field
    parameters using differentiable molecular force fields and JAX-based optimizers.
    """

    def __init__(
        self,
        ffxml_list: Union[str, List[str]],
        nums_ffxml: List[int],
        pdbfile: str,
        loss_fn: Callable[..., float],
        opt_fftypes: List[str],
        label: Optional[str] = None,
        batch_size: int = 1,
        optimizer_algo: str = "adam",
        lr: Union[float, List[float]] = 0.0001,
        clip: Union[float, List[float]] = 0.1,
        param_floors: Optional[dict] = None,
        restart_xml: Optional[str] = None
    ) -> None:

        """
        Initialize the BaseTrainer.

        Parameters
        ----------
        ffxml_list : str or list of str
            List of force field XML file paths or a single path.
        nums_ffxml : list of int
            Number of residues for each ffxml file.
        pdbfile : str
            Path to the PDB file.
        loss_fn : callable
            Loss function to be minimized.
        opt_fftypes : list of str
            List of force field parameter types to optimize.
        label : str, optional
            Label for the training run and output files.
        batch_size : int, optional
            Batch size for training (default: 1).
        optimizer_algo : str, optional
            Optimizer algorithm name (default: 'adam').
        lr : float or list of float, optional
            Learning rate(s) for optimizer (default: 0.0001).
        clip : float or list of float, optional
            Gradient clipping value(s) (default: 0.1).
        param_floors : dict, optional
            Lower bound per ``Force/parameter`` name of the parameters that
            must not go below it, such as ``{"NonbondedForce/sigma": 1e-3}``.
            Default is :data:`DEFAULT_PARAM_FLOORS`, which bounds the
            Lennard-Jones sigma and epsilon; ``{}`` bounds nothing. A bound
            naming something the force field does not carry is ignored.
        restart_xml : str, optional
            Path to the XML file for restarting the training.
        """
        if isinstance(ffxml_list, str):
            self.ffxml_list = [ffxml_list]
        else:
            self.ffxml_list = ffxml_list

        self.nums_ffxml = nums_ffxml
        if len(self.ffxml_list) != len(self.nums_ffxml):
            raise ValueError("Length of ffxml_list and nums_ffxml must be the same.")

        if label is None:
            label = [
                f"{os.path.splitext(os.path.basename(ffxml))[0]}{num}"
                for ffxml, num in zip(self.ffxml_list, self.nums_ffxml)
            ]
            self.label = "_".join(label)
        else:
            self.label = label

        xmlfile = merge_xml(self.ffxml_list, f"{self.label}.xml")

        if restart_xml is not None:
            print(f"Restarting training from {restart_xml}...")
            xmlfile = restart_xml
        self.ffxml = xmlfile
        self.ff = Hamiltonian(self.ffxml)
        self.num_vsites = check_vsite(self.ffxml)
        self._epoch = 0

        self.pdb = app.PDBFile(pdbfile)
        self.pdbfile = pdbfile
        self.potentials = self.ff.createPotential(self.pdb.topology)
        if self.num_vsites > 0:
            modeller = Modeller(self.pdb.topology, self.pdb.positions)
            modeller.addExtraParticles(ForceField(self.ffxml))
            pos = modeller.getPositions()
            self.topology = modeller.topology
        else:
            self.topology = self.pdb.topology
            pos = self.pdb.positions

        vs_pdbfile = f"vs_{os.path.basename(self.pdbfile)}"
        with open(vs_pdbfile, "w") as f:
            app.PDBFile.writeFile(self.topology, pos, f)
        self.pdbfile_vsite = vs_pdbfile
        self.opt_fftypes = opt_fftypes

        ffparams = self.ff.getParameters().parameters
        self.rescharges, self.natoms_list = get_rescharges_from_residues(
            self.ff, ratio=self.nums_ffxml
        )
        self.ffparams = get_chgparams_from_rescharges(ffparams, self.rescharges)

        self.loss_fn = loss_fn
        # resolved against the parameter tree, which is what says whether a
        # bound applies at all, and kept as given for the checkpoint
        self.param_floors_given = param_floors
        self.param_floors = _resolve_param_floors(self.ffparams, param_floors)
        self.lr, self.clip = _broadcast_lr_clip(lr, clip, opt_fftypes)
        self.optimizer_algo = optimizer_algo
        self.grad_transform, self.optimizer = _build_optimizer(
            self.ffparams, self.opt_fftypes, optimizer_algo, self.lr, self.clip
        )

        self.losses = []
        self.epochs = []
        # best-so-far snapshot, filled in by fit()
        self.best_params = None
        self.best_epoch = None
        self.best_loss = None
        self._modifyfns = {}
        # self._modifyfns["after_grad"] returns the given grads unchanged
        self._modifyfns["after_grad"] = lambda grads: grads
        self._modifyfns["after_update"] = lambda ffparams: ffparams

    def _best_checkpoint_fields(self) -> dict:
        """The best-so-far snapshot, for inclusion in a checkpoint."""
        return {
            "best_params": self.best_params,
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
        }

    def _restore_best(self, dump_dict: dict) -> None:
        """
        Restore the best-so-far snapshot from a checkpoint.

        Without it a restarted run forgets the best model of the previous one
        and ``best_params`` would stay None until the historical minimum is
        beaten again. A checkpoint without ``best_loss`` takes it from the
        finite losses of the restored history; ``best_params`` stays None.
        """
        self.best_params = dump_dict.get("best_params")
        self.best_epoch = dump_dict.get("best_epoch")
        self.best_loss = dump_dict.get("best_loss")
        if self.best_loss is None:
            finite = [
                (loss, index)
                for index, loss in enumerate(self.losses)
                if not _loss_is_invalid(loss)
            ]
            if finite:
                self.best_loss, index = min(finite, key=lambda entry: entry[0])
                self.best_epoch = self.epochs[index] if index < len(self.epochs) else None

    def add_modifyfn(self, type_fn: str, fn: Callable[[Any], Any]) -> None:
        """
        Register a hook function to modify gradients or parameters.

        The hook takes the value and **returns** the modified one; the caller
        assigns that return value. It must not rely on modifying its argument
        in place, and it must not return None.

        Parameters
        ----------
        type_fn : {"after_grad", "after_update"}
            Type of hook to register. "after_grad" receives the gradients
            before the optimizer step, "after_update" the parameters after it.
        fn : callable
            Function taking the value and returning the modified value.
        """
        types_modifyfn = [
            "after_grad",
            "after_update",
        ]
        if type_fn not in types_modifyfn:
            raise ValueError(f"Unknown hook type: {type_fn}")
        self._modifyfns[type_fn] = fn

    def _do_modify(self, type_fn: str, *args: Any, **kwargs: Any) -> Any:
        """
        Call the registered hook function if available.

        Parameters
        ----------
        type_fn : str
            Hook type.
        *args, **kwargs :
            Arguments to pass to the hook function.

        Returns
        -------
        Any
            Result of the hook function. With no hook registered the first
            argument is handed back unchanged, so that callers can always
            assign the result.
        """
        if type_fn in self._modifyfns:
            return self._modifyfns[type_fn](*args, **kwargs)
        return args[0] if args else None

    def get_loss_gradients(self) -> Tuple[Any, Any]:
        """
        Compute the loss and its gradients.

        Returns
        -------
        Any
            Loss value and gradients. (To be implemented in subclass)
        """
        pass

    def _retry_invalid_loss(self, loss, grads) -> Tuple[Any, Any]:
        """
        Give the trainer a chance to recompute a NaN or Inf loss. The default
        hands back what it was given; see
        :meth:`~imolcraft.trainer.trainer.ThermodynamicTrainer._retry_invalid_loss`.
        """
        return loss, grads

    def training_step(self) -> None:
        """
        Run one training step: loss, gradients and a parameter update.

        A NaN or Inf loss is retried through :meth:`_retry_invalid_loss`; one
        that survives, or non-finite gradients of optimized parameters, turn
        the step into a small random perturbation (see
        :func:`_guard_gradients`). After the update, non-finite entries are put
        back and the bounded parameters held at their floors, before
        "after_update".
        """
        self.loss, grads = self.get_loss_gradients()
        _print_memory("grad obtained....")
        self.loss, grads = self._retry_invalid_loss(self.loss, grads)
        grads = _guard_gradients(
            self.loss, grads, self.ffparams, self.opt_fftypes, self._epoch
        )
        grads = self._do_modify("after_grad", grads)
        # a NaN out of the hook would stay in the optimizer state for good
        grads = _guard_gradients(
            0.0, grads, self.ffparams, self.opt_fftypes, self._epoch
        )
        _print_memory("grad modify....")
        updates, self.opt_state = self.optimizer.update(grads, self.opt_state)
        self._apply_update(updates)
        self._run_after_update()
        _print_memory("update finished....")

    def _run_after_update(self) -> None:
        """Run the "after_update" hook on the parameters."""
        self.ffparams = self._do_modify("after_update", self.ffparams)

    def _apply_update(self, updates) -> None:
        """
        Apply the update, then put non-finite entries back and hold the
        bounded ones at their floors.
        """
        previous = self.ffparams
        self.ffparams = optax.apply_updates(self.ffparams, updates)
        # non-finite entries first: NaN < floor is False, so a NaN would pass
        # the floor check untouched
        self.ffparams, count = restore_nonfinite_params(self.ffparams, previous)
        if count:
            print(
                f"Warning: {count} parameter(s) came out NaN or Inf after the "
                "update and were put back to the values of the previous step. "
                "Repeated warnings mean the loss or the gradients are diverging."
            )
        self.ffparams, report = enforce_param_floors(
            self.ffparams, previous, self.param_floors
        )
        for name, entry in report.items():
            print(
                f"Warning: {name} was pushed below {self.param_floors[name]:g} in "
                f"{entry['count']} place(s), the lowest to {entry['lowest']:.6g}. "
                "Held at the values of the previous step. Repeated warnings mean "
                "lr or clip is too large for this parameter."
            )

    def before_step(self) -> None:
        """
        This method is called before each training step.
        It can be overridden in subclasses to implement custom behavior.
        """
        pass

    def after_step(self) -> None:
        """
        This method is called after each training step.
        It can be overridden in subclasses to implement custom behavior.
        """
        pass

    def write_checkpoint(self, checkpoint_frequency: int) -> None:
        """
        This method writes the current state of the trainer to a checkpoint file.
        It can be overridden in subclasses to implement custom behavior.

        :meth:`fit` calls it at the end of an epoch, with the frequency it was
        given when the epoch is a multiple of it, and with 1 after the last
        epoch of the call. An implementation writes when ``self._epoch`` is a
        multiple of ``checkpoint_frequency``, so 1 means "now".
        """
        pass

    def fit(self, steps: int, checkpoint_frequency: int = 100) -> None:
        """
        Run the training loop for a given number of steps.

        Calling it again continues from where the previous call stopped, so
        ``fit(10)`` twice runs the same 20 epochs as ``fit(20)`` once.

        Only finite losses can become the best; NaN epochs stay in ``losses``.

        A checkpoint is written at the end of every epoch whose number is a
        multiple of ``checkpoint_frequency`` and at the end of the last epoch
        of the call, so the state a call ends with is always saved. A call
        that is interrupted leaves the checkpoint of the last such epoch: the
        epochs after it are lost, and nothing is written on the way out, since
        the trainer is then part way through an epoch.

        An exception out of :meth:`write_checkpoint` leaves the epoch counted,
        since it was completed: a later call goes on with the next number.

        Parameters
        ----------
        steps : int
            Number of training steps (epochs).
        checkpoint_frequency : int, optional
            Frequency (in epochs) to write checkpoints (default: 100). A whole
            number, 1 or more; anything else raises ``ValueError`` before the
            first step.
        """
        _check_checkpoint_frequency(checkpoint_frequency)
        self.checkpoint_frequency = checkpoint_frequency
        start_epoch = self._epoch
        end_epoch = start_epoch + steps
        for i_epoch in range(start_epoch, end_epoch):
            start_time = time.time()
            self.before_step()
            self.training_step()
            self.after_step()
            if not _loss_is_invalid(self.loss) and (
                self.best_loss is None or self.loss < self.best_loss
            ):
                self.best_params = self.ffparams
                self.best_epoch = self._epoch
                self.best_loss = self.loss
                self.ff.renderXML(f"{self.label}_best.xml")
            self.epochs.append(self._epoch)
            self.losses.append(self.loss)
            last = i_epoch == end_epoch - 1
            try:
                if last or i_epoch % checkpoint_frequency == 0:
                    # 1 is what every write_checkpoint takes for "now", those
                    # of the sub-trainers of a SumTrainer included
                    self.write_checkpoint(1 if last else checkpoint_frequency)
                    _print_memory(f"Epoch {i_epoch}, Loss: {self.loss},")
            finally:
                # after the write, which reads the number, and also when the
                # write fails: the epoch is in the histories either way
                self._epoch += 1
            end_time = time.time()
            print("Loss: ", self.loss)
            print("Best Loss: ", self.best_loss, "at epoch ", self.best_epoch)
            print(f"Epoch {i_epoch} completed in {end_time - start_time:.2f} seconds.")
            print("----")

def _join_trees(tree1, tree2):
    """
    Concatenate two parameter trees leaf by leaf. A parameter only one of them
    has, such as the virtual-site weights, counts as zero values in the other.
    """
    if isinstance(tree1, dict) or isinstance(tree2, dict):
        tree1, tree2 = tree1 or {}, tree2 or {}
        return {
            key: _join_trees(tree1.get(key), tree2.get(key))
            for key in sorted({*tree1, *tree2})
        }
    if tree1 is None:
        return tree2
    if tree2 is None:
        return tree1
    return jnp.concatenate((tree1, tree2), axis=0)


class SumTrainer(BaseTrainer):
    def __init__(self, trainer1, trainer2,
                 opt_fftypes: List[str],
                 weight: List[float] = [1.0, 1.0],
                 optimizer_algo: str = "adam",
                 lr: Union[float, List[float]] = 0.0001,
                 clip: Union[float, List[float]] = 0.1,
                 param_floors: Optional[dict] = None,
                 restart_xml: Optional[str] = None
                 ):
        self.trainer1 = trainer1
        self.trainer2 = trainer2
        self.weight = weight
        # which half every value belongs to: 0 for trainer1, 1 for trainer2
        self.ffparams_mapping = _join_trees(
            jax.tree_util.tree_map(
                lambda x: jnp.zeros_like(x, dtype=int), self.trainer1.ffparams
            ),
            jax.tree_util.tree_map(
                lambda x: jnp.ones_like(x, dtype=int), self.trainer2.ffparams
            ),
        )
        self.ffxml_list = self.trainer1.ffxml_list + self.trainer2.ffxml_list
        self.nums_ffxml = self.trainer1.nums_ffxml + self.trainer2.nums_ffxml

        self.label = f"{self.trainer1.label}_{self.trainer2.label}"

        if restart_xml is None:
            self.ffxml = merge_xml(self.ffxml_list, f"{self.label}.xml")
        else:
            # not merged as well: that would overwrite a restart file of this name
            print(f"Restarting training from {restart_xml}...")
            self.ffxml = restart_xml
        self.ff = Hamiltonian(self.ffxml)

        self.rescharges, self.natoms_list = get_rescharges_from_residues(
            self.ff, ratio=self.nums_ffxml
        )
        if restart_xml is None:
            self.rescharges = copy.deepcopy(trainer1.rescharges + trainer2.rescharges)
        # the sub-trainers may have been trained already, so their values count,
        # not those of the XML files they once started from
        self.ffparams = self._gather_from_subtrainers()
        if restart_xml is not None:
            self.ffparams.update(
                get_chgparams_from_rescharges(
                    self.ff.getParameters().parameters, self.rescharges
                )
            )
            self._scatter_to_subtrainers()
        self._sync_force_field()

        self._epoch = 0
        self.losses = []
        self.epochs = []
        self.best_params = None
        self.best_epoch = None
        self.best_loss = None
        self._modifyfns = {}
        self._modifyfns["after_grad"] = lambda grads: grads
        self._modifyfns["after_update"] = lambda ffparams: ffparams

        self.opt_fftypes = opt_fftypes
        # what the optimizer that takes the step moves; a parent SumTrainer
        # replaces it by its own, see _substep
        self._stepped_fftypes = opt_fftypes
        # the joint tree is the one this optimizer steps, so the bounds are
        # resolved against it rather than against either half
        self.param_floors_given = param_floors
        self.param_floors = _resolve_param_floors(self.ffparams, param_floors)
        self.lr, self.clip = _broadcast_lr_clip(lr, clip, opt_fftypes)
        self.optimizer_algo = optimizer_algo
        self.grad_transform, self.optimizer = _build_optimizer(
            self.ffparams, self.opt_fftypes, optimizer_algo, self.lr, self.clip
        )

    def setup(self) -> None:
        """
        Set up both sub-trainers and the joint optimizer.

        An optimizer state restored by :meth:`from_checkpoint` is kept, so that
        the momenta of the previous run survive a restart.
        """
        self.trainer1.setup()
        self.trainer2.setup()
        if getattr(self, "opt_state", None) is None:
            self.opt_state = self.optimizer.init(self.ffparams)
    
    def _substep(self, trainer, name):
        """
        Loss and gradients of one sub-trainer, with its own "after_grad" hook
        applied.

        The gradients are guarded against the ``opt_fftypes`` of the outermost
        trainer, not of the sub-trainer, because its optimizer is the one that
        steps the parameters.

        The sub-trainer's own optimizer is deliberately left alone: the
        parameters are updated by :meth:`training_step` through the joint
        optimizer, from the concatenated and weighted gradients. Stepping the
        sub optimizer here would leave it holding momenta for updates that were
        never applied, computed from gradients that had not been weighted yet,
        and those momenta would then be written to the sub-trainer checkpoint.
        """
        if isinstance(trainer, SumTrainer):
            trainer._stepped_fftypes = self._stepped_fftypes
        loss, grads = trainer.get_loss_gradients()
        print(f"{name}: {loss}")
        loss, grads = trainer._retry_invalid_loss(loss, grads)
        trainer.loss = loss
        grads = _guard_gradients(
            loss, grads, trainer.ffparams, self._stepped_fftypes, trainer._epoch
        )
        return loss, trainer._do_modify("after_grad", grads)

    def get_loss_gradients(self):
        self.loss1, grads1 = self._substep(self.trainer1, "Loss1")
        self.loss2, grads2 = self._substep(self.trainer2, "Loss2")

        # merge trainer1 and trainer2 ffparams
        loss = self.weight[0] * self.loss1 + self.weight[1] * self.loss2
        grads1 = jax.tree_util.tree_map(lambda x: x * self.weight[0], grads1)
        grads2 = jax.tree_util.tree_map(lambda x: x * self.weight[1], grads2)
        return loss, _join_trees(grads1, grads2)

    def before_step(self):
        self.trainer1._epoch = self._epoch
        self.trainer2._epoch = self._epoch
        self.trainer1.before_step()
        self.trainer2.before_step()

    def training_step(self):
        """
        Perform a single training step: compute loss, gradients, and update parameters.

        Each half was already retried by :meth:`_substep`; the joint tree is
        sanitised before it is split, so neither half is handed a bad value.
        Only non-finite gradients of optimized parameters turn the step into a
        perturbation, see :func:`_guard_gradients`.
        """
        self._stepped_fftypes = self.opt_fftypes
        self.loss, grads = self.get_loss_gradients()
        grads = _guard_gradients(
            self.loss, grads, self.ffparams, self.opt_fftypes, self._epoch
        )
        grads = self._do_modify("after_grad", grads)
        grads = _guard_gradients(
            0.0, grads, self.ffparams, self.opt_fftypes, self._epoch
        )
        updates, self.opt_state = self.optimizer.update(grads, self.opt_state)
        self._apply_update(updates)

        self._scatter_to_subtrainers()
        self._run_after_update()
        self._scatter_to_subtrainers()

    def _run_after_update(self) -> None:
        """
        Run the "after_update" hooks from the bottom up: a sub-trainer sees its
        own half, then this trainer the whole vector they leave behind.
        """
        for trainer in (self.trainer1, self.trainer2):
            trainer._run_after_update()
        self.ffparams = self._gather_from_subtrainers()
        super()._run_after_update()

    def _scatter_to_subtrainers(self) -> None:
        """
        Split the joined parameter vector back into the two sub-trainers, and
        on into theirs. Each gets the parameters it has, see _join_trees.
        """
        def part(params, mapping, own, value):
            if isinstance(own, dict):
                return {
                    key: part(params[key], mapping[key], own[key], value)
                    for key in own
                }
            return params[mapping == value].reshape(own.shape)

        for value, trainer in ((0, self.trainer1), (1, self.trainer2)):
            trainer.ffparams = part(
                self.ffparams, self.ffparams_mapping, trainer.ffparams, value
            )
            if isinstance(trainer, SumTrainer):
                trainer._scatter_to_subtrainers()

    def _gather_from_subtrainers(self):
        """Join the parameters of the two sub-trainers into one vector."""
        return _join_trees(self.trainer1.ffparams, self.trainer2.ffparams)

    def _sync_force_field(self) -> None:
        """
        Put the parameters into the force field object, which writes the XML.
        Equivalent atoms get their mean charge there; ``ffparams`` keeps its own.
        """
        self.ff = update_ffinfo_from_params(self.ff, self.ffparams)
        self.rescharges = update_rescharges_from_params(
            self.rescharges, self.ffparams
        )
        self.ff = update_ffinfo_from_rescharges(self.ff, self.rescharges)
        self.ff.getParameters().parameters = self.ffparams

    def after_step(self) -> None:
        """
        Finish the step of both sub-trainers (their XML files, resampling and
        histories), then write the joint force field.
        """
        for trainer in (self.trainer1, self.trainer2):
            trainer.after_step()
            trainer.epochs.append(self._epoch)
            trainer.losses.append(trainer.loss)
        # they average the charges of equivalent atoms; without this a restart
        # would hand the values before the average back to them
        self.ffparams = self._gather_from_subtrainers()

        self._sync_force_field()
        os.makedirs("xmlfiles", exist_ok=True)
        self.ff.renderXML(f"xmlfiles/epoch_{self.label}-{self._epoch+1}.xml")
        self.ffxml = f"xmlfiles/epoch_{self.label}-{self._epoch+1}.xml"
    
    @classmethod
    def from_checkpoint(
        cls,
        trainer_checkpoint: str,
        trainer1,
        trainer2,
        opt_fftypes: Optional[List[str]] = None,
        weight: Optional[List[float]] = None,
        optimizer_algo: Optional[str] = None,
        lr: Optional[Union[float, List[float]]] = None,
        clip: Optional[Union[float, List[float]]] = None,
        param_floors: Optional[dict] = None,
        restart_xml: Optional[str] = None,
    ) -> "SumTrainer":
        """
        Rebuild a SumTrainer from its own checkpoint.

        The two sub-trainers have to be restored first and passed in: they hold
        the calculators, inputs and estimators that this class does not
        duplicate. What only lives here is the joint optimizer state, which is
        why reading the two sub-checkpoints alone is not enough to continue a
        run: the momenta of the joint optimizer would restart from zero. The
        run goes on with the epoch after the one the checkpoint was written
        in.

        The parameters and the optimizer state are those of this checkpoint
        alone, whatever the sub-trainers hold: they are handed down to them.
        The three checkpoints are written one after another (see
        :meth:`write_checkpoint`), and nothing here checks that the
        sub-trainers passed in were restored from the ones written with this
        one. Their histories, and what else only their own checkpoints hold
        (scan geometries, sampling state), are whatever they were restored
        with.

        Parameters
        ----------
        trainer_checkpoint : str
            Path of the pickle written by :meth:`write_checkpoint`.
        trainer1, trainer2 : BaseTrainer
            The sub-trainers, already restored from their own checkpoints.
        opt_fftypes, weight, optimizer_algo, lr, clip, param_floors : optional
            Override the values stored in the checkpoint.
        restart_xml : str, optional
            Force field XML to take everything from that is not a parameter,
            instead of the force field saved in the checkpoint. The parameters
            are those of the checkpoint. Which atoms are equivalent is then
            found from the charges of this file, else taken from the checkpoint.

        Returns
        -------
        SumTrainer
        """
        with open(trainer_checkpoint, "rb") as f:
            dump_dict = pickle.load(f)

        own_xml = restart_xml is None
        if own_xml:
            # The saved force field, for what is no parameter: periodicities,
            # 1-4 scales and the like. It has to be read in as a file, since the
            # generators only write into the ffinfo they were created with.
            os.makedirs("xmlfiles", exist_ok=True)
            restart_xml = f"xmlfiles/restored_{dump_dict['label']}.xml"
            XMLIO().writeXML(restart_xml, dump_dict["ffinfo"])

        trainer = cls(
            trainer1,
            trainer2,
            opt_fftypes=(
                dump_dict["opt_fftypes"] if opt_fftypes is None else opt_fftypes
            ),
            weight=dump_dict.get("weight", [1.0, 1.0]) if weight is None else weight,
            optimizer_algo=(
                dump_dict["optimizer_algo"]
                if optimizer_algo is None
                else optimizer_algo
            ),
            lr=dump_dict["lr"] if lr is None else lr,
            clip=dump_dict["clip"] if clip is None else clip,
            param_floors=(
                dump_dict.get("param_floors") if param_floors is None
                else param_floors
            ),
            restart_xml=restart_xml,
        )

        if own_xml and "rescharges" in dump_dict:
            # not found again from the trained charges, which may have come close
            trainer.rescharges = dump_dict["rescharges"]
        trainer.ffparams = dump_dict["ffparams"]
        trainer.opt_state = dump_dict["opt_state"]
        trainer._sync_force_field()
        trainer._epoch = _epoch_after_checkpoint(dump_dict)
        trainer.losses = dump_dict["losses"]
        trainer.epochs = dump_dict["epochs"]
        trainer._restore_best(dump_dict)
        # hand the restored parameters down, so the sub-trainers agree with the
        # joint vector before the first step
        trainer._scatter_to_subtrainers()
        return trainer

    def write_checkpoint(self, checkpoint_frequency: int) -> None:
        """
        Save the current training state and plots to a checkpoint file.

        The sub-trainers write their own checkpoints as well; both are needed
        to resume, see :meth:`from_checkpoint`.

        The pickle and the force field of this trainer are written first and
        renamed only when both are complete, so a write that fails leaves
        its previous ones, where both can be replaced (see
        :func:`_replacing`; if one of them cannot, both are written in
        place). Each sub-trainer then writes its own checkpoint
        in the same way, one after the other: the three are not replaced
        together, and a failure in between leaves them from different
        checkpoints. The plot of this trainer comes last, so that it cannot
        cost any of the three.

        Parameters
        ----------
        checkpoint_frequency : int
            Frequency (in epochs) to write checkpoints.
        """
        if self._epoch % checkpoint_frequency == 0:
            with _replacing(
                f"train_state_{self.label}.pkl", f"chkpoint_{self.label}.xml"
            ) as (pkl_out, xml_out):
                # the force field before the pickle is opened, as a plain
                # write goes: that is what a file that cannot be replaced gets
                self.ff.renderXML(xml_out)
                dump_dict = {
                    "ffparams": self.ffparams,
                    "opt_state": self.opt_state,
                    "ffinfo": self.ff.ffinfo,
                    "rescharges": self.rescharges,
                    "epoch": self._epoch,
                    "losses": self.losses,
                    "epochs": self.epochs,
                    "label": self.label,
                    "optimizer_algo": self.optimizer_algo,
                    "opt_fftypes": self.opt_fftypes,
                    "lr": self.lr,
                    "clip": self.clip,
                    "param_floors": self.param_floors_given,
                    "weight": self.weight,
                    **self._best_checkpoint_fields(),
                    **provenance_fields(),
                }
                with open(pkl_out, "wb") as f:
                    pickle.dump(dump_dict, f)

            self.trainer1.write_checkpoint(checkpoint_frequency)
            self.trainer2.write_checkpoint(checkpoint_frequency)

            plot_learning_curve(self.epochs, self.losses, self.label)
