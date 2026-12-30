"""Keep the compiled XLA programs of the trainer tests between pytest runs"""
import os

import jax


def pytest_configure(config):
    # config.cache is missing under "-p no:cacheprovider"
    cache = getattr(config, "cache", None)
    if cache is None:
        return
    try:
        directory = cache.mkdir("jax")
    except OSError:
        return
    # read-only checkout: JAX would warn about every program it cannot store
    if not os.access(directory, os.W_OK):
        return
    # JAX keys an entry by program, jaxlib version, flags and device, so an
    # edited loss or an upgraded jaxlib compiles again. "pytest --cache-clear"
    # empties it.
    jax.config.update("jax_compilation_cache_dir", str(directory))
    # the defaults only keep what took over a second; these tests compile
    # hundreds of programs of a few milliseconds each
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
