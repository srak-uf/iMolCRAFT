"""
AMOEBA van der Waals energy (buffered 14-7) in JAX.

Follows ``openmm.AmoebaVdwForce`` of OpenMM 8.5: Halgren's buffered 14-7
potential between interaction sites, the site of a hydrogen moved towards its
heavy atom (the reduction factor), combining rules for unlike types with
explicit pair values on top, and with a cutoff a quintic taper over the last
10% of the cutoff plus a long-range correction.

Units are those of OpenMM (nm, kJ/mol). ``sigma`` is the name OpenMM uses for
the R-min size parameter of a type, stored as a radius; the combined
``sigma`` of a pair is the R-min distance of the pair.

The cutoff acts on the distance of the interaction sites, as in OpenMM's
CUDA and OpenCL platforms and in Tinker. OpenMM's Reference platform is the
exception: it lists the pairs by the distance of the atoms and does not clip
the taper at the cutoff, which changes the energy of hydrogens right at the
cutoff. In a liquid box of 4400 atoms that is about 1e-3 kJ/mol (2e-7 of the
van der Waals energy); boxes without such pairs agree to rounding.
"""

import jax.numpy as jnp

#: Buffering constants of the 14-7 potential (Halgren 1992).
DHAL, GHAL = 0.07, 0.12
#: The taper starts at this fraction of the cutoff.
TAPER_FRACTION = 0.9
#: Upper limit (nm) and steps per nm of the numerical integration of the
#: long-range correction, as in OpenMM (which took them from Tinker).
LRC_RANGE, LRC_STEPS_PER_NM = 20.0, 200

SIGMA_RULES = ("ARITHMETIC", "GEOMETRIC", "CUBIC-MEAN")
EPSILON_RULES = ("ARITHMETIC", "GEOMETRIC", "HARMONIC", "W-H", "HHG")


def _ratio(numerator, denominator):
    """``numerator / denominator``, 0 where the denominator is 0."""
    ok = denominator != 0
    return jnp.where(ok, numerator / jnp.where(ok, denominator, 1.0), 0.0)


def _sqrt(x):
    """Square root with a zero (instead of infinite) derivative at 0."""
    ok = x > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)


def combine_sigma(si, sj, rule):
    """R-min distance of a pair from the radii ``si`` and ``sj`` of its types."""
    if rule == "ARITHMETIC":
        return si + sj
    if rule == "GEOMETRIC":
        return 2.0 * _sqrt(si * sj)
    if rule == "CUBIC-MEAN":
        return 2.0 * _ratio(si**3 + sj**3, si**2 + sj**2)
    raise NotImplementedError(f"AmoebaVdwForce radiusrule {rule!r} is not supported.")


def combine_epsilon(ei, ej, si, sj, rule):
    """Well depth of a pair from the well depths (and radii) of its types."""
    if rule == "ARITHMETIC":
        return 0.5 * (ei + ej)
    if rule == "GEOMETRIC":
        return _sqrt(ei * ej)
    if rule == "HARMONIC":
        return 2.0 * _ratio(ei * ej, ei + ej)
    if rule == "W-H":
        return 2.0 * _sqrt(ei * ej) * _ratio(si**3 * sj**3, si**6 + sj**6)
    if rule == "HHG":
        return 4.0 * _ratio(ei * ej, (_sqrt(ei) + _sqrt(ej)) ** 2)
    raise NotImplementedError(f"AmoebaVdwForce epsilonrule {rule!r} is not supported.")


def type_pair_tables(sigma, epsilon, sigma_rule, epsilon_rule,
                     pair_type1=None, pair_type2=None, pair_sigma=None, pair_epsilon=None):
    """
    R-min distance and well depth for every pair of types.

    ``sigma`` (radii) and ``epsilon`` have one value per type. The explicit
    pair values (``<Pair>`` entries, Tinker ``vdwpr``) replace the combined
    ones; ``pair_sigma`` is the R-min distance itself, not a radius.
    """
    si, sj = sigma[:, None], sigma[None, :]
    ei, ej = epsilon[:, None], epsilon[None, :]
    sig = combine_sigma(si, sj, sigma_rule)
    eps = combine_epsilon(ei, ej, si, sj, epsilon_rule)
    if pair_type1 is not None and len(pair_type1) > 0:
        sig = sig.at[pair_type1, pair_type2].set(pair_sigma).at[pair_type2, pair_type1].set(pair_sigma)
        eps = eps.at[pair_type1, pair_type2].set(pair_epsilon).at[pair_type2, pair_type1].set(pair_epsilon)
    return sig, eps


def buffered_14_7(r, sigma, epsilon):
    """Halgren's buffered 14-7 potential; ``sigma`` is the R-min distance."""
    ok = sigma > 0
    rho = r / jnp.where(ok, sigma, 1.0)
    rho7 = rho**7
    energy = epsilon * ((1.0 + DHAL) / (rho + DHAL)) ** 7 * ((1.0 + GHAL) / (rho7 + GHAL) - 2.0)
    return jnp.where(ok, energy, 0.0)


def taper(r, cutoff):
    """Quintic switch: 1 up to ``0.9 cutoff``, falling smoothly to 0 at the cutoff."""
    start = TAPER_FRACTION * cutoff
    x = jnp.clip((r - start) / (cutoff - start), 0.0, 1.0)
    return 1.0 - x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def minimum_image(dr, box, inv_box):
    """Shortest periodic image of the vectors ``dr`` (rows of ``box`` are the cell vectors)."""
    ds = dr @ inv_box
    return (ds - jnp.floor(ds + 0.5)) @ box


def reduced_positions(positions, parent, reduction, box=None, inv_box=None):
    """
    Interaction sites. The site of atom ``i`` lies on the line from its
    ``parent`` (the heavy atom of a hydrogen, the atom itself otherwise) to the
    atom, at the fraction ``reduction`` of the distance. A reduction of 0
    means no reduction, as in OpenMM.
    """
    factor = jnp.where(reduction == 0.0, 1.0, reduction)
    delta = positions - positions[parent]
    if box is not None:
        delta = minimum_image(delta, box, inv_box)
    return positions[parent] + factor[:, None] * delta


def pair_energy(positions, box, pairs, atom_type, parent, reduction, sig, eps,
                cutoff=None, exclude_13=True):
    """
    Sum of the pair energies.

    Parameters
    ----------
    positions : (n, 3) array, nm
    box : (3, 3) array, nm, rows are the cell vectors. Used only with a cutoff.
    pairs : (m, 3) int array
        DMFF pair list: atom ``i``, atom ``j`` and the number of bonds between
        them (0 if far apart). Only rows with ``i < j`` count; padding rows
        (``i >= j``) are ignored. With a cutoff the list has to hold every
        pair of *atoms* within ``cutoff`` plus twice the largest shift of a
        site from its atom (about 0.02 nm for hydrogens), because the cutoff
        acts on the distance of the sites.
    atom_type : (n,) int array, type of each atom
    parent, reduction : per-atom site definition, see :func:`reduced_positions`
    sig, eps : (t, t) arrays from :func:`type_pair_tables`
    cutoff : float or None
        None means no cutoff and no periodic boundary conditions.
    exclude_13 : bool
        Whether 1-3 pairs are excluded besides 1-2 pairs.
    """
    n = positions.shape[0]
    i = jnp.clip(pairs[:, 0], 0, n - 1)
    j = jnp.clip(pairs[:, 1], 0, n - 1)
    nbonds = pairs[:, 2]
    keep = (pairs[:, 0] < pairs[:, 1]) & (pairs[:, 1] < n) & (nbonds != 1)
    if exclude_13:
        keep = keep & (nbonds != 2)

    if cutoff is None:
        sites = reduced_positions(positions, parent, reduction)
        dr = sites[i] - sites[j]
    else:
        inv_box = jnp.linalg.inv(box)
        sites = reduced_positions(positions, parent, reduction, box, inv_box)
        dr = minimum_image(sites[i] - sites[j], box, inv_box)
    r = jnp.sqrt(jnp.maximum(jnp.sum(dr * dr, axis=-1), 1e-30))

    energy = buffered_14_7(r, sig[atom_type[i], atom_type[j]], eps[atom_type[i], atom_type[j]])
    if cutoff is not None:
        energy = energy * taper(r, cutoff)
        keep = keep & (r < cutoff)
    return jnp.sum(jnp.where(keep, energy, 0.0))


def long_range_coefficient(sig, eps, counts, cutoff):
    """
    Long-range correction times the volume (kJ/mol nm^3).

    The energy that the taper and the cutoff remove, for a uniform density
    of every type beyond ``0.9 cutoff``: ``2 pi sum_ab N_a N_b int e_ab(r)
    (1 - taper(r)) r^2 dr``. The integral is done with the midpoint rule on
    OpenMM's grid, so the value is the one OpenMM adds, not the exact integral.

    ``sig`` and ``eps`` are ``(t, t)`` tables and ``counts`` the number of
    atoms of each of the ``t`` types.
    """
    start = TAPER_FRACTION * cutoff
    nsteps = int(LRC_STEPS_PER_NM * (LRC_RANGE - start))
    step = (LRC_RANGE - start) / nsteps
    r = start + (jnp.arange(1, nsteps + 1) - 0.5) * step
    removed = (1.0 - taper(r, cutoff)) * r * r
    energy = buffered_14_7(r[None, None, :], sig[:, :, None], eps[:, :, None])
    integral = jnp.sum(energy * removed[None, None, :], axis=-1) * step
    return 2.0 * jnp.pi * jnp.sum(counts[:, None] * counts[None, :] * integral)
