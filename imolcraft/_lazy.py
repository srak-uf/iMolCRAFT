"""Re-exports of a package that import their submodule on first use."""

import sys
from importlib import import_module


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
            value = getattr(import_module(f"{package}.{origin[name]}"), name)
        else:
            try:
                return import_module(f"{package}.{name}")
            except ModuleNotFoundError as err:
                if err.name != f"{package}.{name}":
                    raise
            found = star_names()
            if name not in found:
                raise missing
            value = found[name]
        setattr(sys.modules[package], name, value)
        return value

    def __dir__():
        return sorted(set(vars(sys.modules[package])) | set(origin))

    return __getattr__, __dir__
