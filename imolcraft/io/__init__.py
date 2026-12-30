from .._lazy import lazy_exports

__getattr__, __dir__ = lazy_exports(__name__, {
    "mol2": ["mol2_to_aseatoms", "read_mol2", "write_mol2"],
    "_exporter": ["exporter"],
})
