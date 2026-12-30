"""Re-exports of a package that import their submodule on first use."""

import os
import sys
from importlib import import_module


def use_double_precision():
    """
    Switch JAX to 64 bit, as loading dmff does, without loading either.

    A package that used to load dmff on import calls this, so that JAX arrays
    made after the import keep their precision.
    """
    # An import statement for a loaded module only waits for another thread that
    # is still importing it.
    if "dmff" in sys.modules:
        import dmff  # noqa: F401  has done it; the user may have changed it since
    elif "jax" in sys.modules:
        import jax

        jax.config.update("jax_enable_x64", True)
    else:  # read by JAX when it is imported
        os.environ["JAX_ENABLE_X64"] = "True"


def lazy_exports(package, exports):
    """
    Module level ``__getattr__`` and ``__dir__`` (PEP 562) for a package that
    re-exports the public names of its submodules.

    ``import package`` stays cheap, and so does importing one submodule, since
    Python runs the ``__init__`` of the package first either way.

    Parameters
    ----------
    package : str
        ``__name__`` of the package.
    exports : dict
        Submodule name to the names it provides, in the order the submodules
        used to be star-imported. A public name missing here is still found,
        at the price of importing every submodule listed.
    """
    origin = {name: sub for sub, names in exports.items() for name in names}

    def star_names():
        """What ``from .submodule import *`` would give, for every submodule."""
        found = {}
        for sub in exports:
            module = import_module(f"{package}.{sub}")
            names = getattr(module, "__all__", None)
            if names is None:
                names = [n for n in vars(module) if not n.startswith("_")]
            found.update((n, getattr(module, n)) for n in names)
        return found

    def __getattr__(name):
        if name == "__all__":
            return sorted(star_names())
        missing = AttributeError(f"module {package!r} has no attribute {name!r}")
        if name.startswith("_"):
            raise missing
        if name in origin:
            return getattr(import_module(f"{package}.{origin[name]}"), name)
        try:
            return import_module(f"{package}.{name}")
        except ModuleNotFoundError as err:
            if err.name != f"{package}.{name}":
                raise
        found = star_names()
        if name not in found:
            raise missing
        return found[name]

    def __dir__():
        return sorted(set(vars(sys.modules[package])) | set(origin))

    return __getattr__, __dir__
