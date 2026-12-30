"""
Smooth particle-mesh Ewald for atomic multipoles (charge, dipole,
quadrupole) in JAX.

The reciprocal-space energy is computed the way ``openmm.AmoebaMultipoleForce``
does it (which follows Tinker): fifth-order B-splines, the multipoles spread
on the grid through the derivatives of the splines, and B-spline moduli with
Tinker's "zeta" correction. With the same Ewald coefficient and grid the
energy therefore equals OpenMM's to rounding, not just to the accuracy of
the mesh. DMFF's own reciprocal code uses sixth-order splines and differs
from OpenMM by the mesh error (0.01 kJ/mol for 40 atoms at OpenMM's default
tolerance), which is too much for reweighting.

Units: nm and elementary charges; energies are returned in ``e^2/nm`` and
have to be multiplied by the electric constant. Quadrupoles follow OpenMM
and Tinker: ``Q = Theta / 3`` with ``Theta`` the traceless quadrupole, so
that the charge density of a site is ``(c + d . grad + Q : grad grad) delta``.
"""

import jax.numpy as jnp
import numpy as np

#: Order of the B-splines of OpenMM's AMOEBA PME.
PME_ORDER = 5


def bspline_moduli(size, order=PME_ORDER):
    """
    Squared modulus of the discrete Fourier transform of the B-spline along
    one grid dimension, with the corrections OpenMM and Tinker apply: a small
    modulus is replaced by the mean of its neighbours, and every modulus is
    multiplied by the square of the "zeta" factor that removes the leading
    aliasing error. Returns a numpy array of length ``size``.
    """
    # Values of the cardinal B-spline at the integers 1 .. order-1.
    values = np.array([float(cardinal_bspline(np.array(float(k)), order)) for k in range(1, order)])
    index = np.arange(size)
    phase = 2.0 * np.pi * np.outer(index, np.arange(order - 1)) / size
    modulus = (values * np.cos(phase)).sum(axis=1) ** 2 + (values * np.sin(phase)).sum(axis=1) ** 2

    eps = 1.0e-7
    fixed = modulus.copy()
    if fixed[0] < eps:
        fixed[0] = 0.5 * fixed[1]
    for i in range(1, size - 1):
        if fixed[i] < eps:
            fixed[i] = 0.5 * (fixed[i - 1] + fixed[i + 1])
    if fixed[size - 1] < eps:
        fixed[size - 1] = 0.5 * fixed[size - 2]

    k = np.where(index + 1 > size // 2, index - size, index)
    zeta = np.ones(size)
    j = np.arange(1, 51)
    for i in range(size):
        if k[i] == 0:
            continue
        factor = np.pi * k[i] / size
        args = np.concatenate([factor / (factor + np.pi * j), factor / (factor - np.pi * j)])
        zeta[i] = (1.0 + np.sum(args ** (2 * order))) / (1.0 + np.sum(args**order))
    return fixed * zeta * zeta


def cardinal_bspline(x, order):
    """Cardinal B-spline ``M_order(x)``, non-zero on ``0 < x < order``."""
    if order == 1:
        return jnp.where((x >= 0.0) & (x < 1.0), 1.0, 0.0)
    return (
        x * cardinal_bspline(x, order - 1) + (order - x) * cardinal_bspline(x - 1.0, order - 1)
    ) / (order - 1)


def bspline_weights(frac, order=PME_ORDER):
    """
    Values and first and second derivatives of the B-spline at the grid
    points an atom is spread on.

    ``frac`` (any shape) is the position of the atom in grid units past the
    grid point below it. The result has shape ``frac.shape + (3, order)``:
    row 0 the values at ``frac + t`` for ``t = 0 .. order-1`` (grid point
    ``floor - t``), rows 1 and 2 the derivatives with respect to the position.
    """
    x = frac[..., None] + jnp.arange(order)
    value = cardinal_bspline(x, order)
    lower = cardinal_bspline(x, order - 1)
    first = lower - cardinal_bspline(x - 1.0, order - 1)
    second = (
        cardinal_bspline(x, order - 2)
        - 2.0 * cardinal_bspline(x - 1.0, order - 2)
        + cardinal_bspline(x - 2.0, order - 2)
    )
    return jnp.stack([value, first, second], axis=-2)


def spread(positions, box, charge, dipole, quadrupole, grid, order=PME_ORDER):
    """
    Multipoles on the mesh: the grid of shape ``grid`` whose discrete Fourier
    transform approximates the structure factor.

    ``box`` holds the cell vectors in its rows; ``dipole`` is ``(n, 3)`` and
    ``quadrupole`` ``(n, 3, 3)``, both in the lab frame.
    """
    size = jnp.array(grid)
    inv_box = jnp.linalg.inv(box)
    # Position in grid units, counted from half a cell below the origin as in
    # OpenMM. The shift is half a grid spacing when the grid size is odd, and
    # the mesh energy is not invariant under such a shift, so it has to be the
    # same here for the energies to agree.
    fractional = positions @ inv_box
    scaled = (fractional - jnp.floor(fractional + 0.5) + 0.5) * size
    base = jnp.floor(scaled)
    weights = bspline_weights(scaled - base, order)          # (n, 3 dims, 3 derivatives, order)
    points = (base[..., None].astype(int) - jnp.arange(order)) % size[:, None]      # (n, 3, order)

    # d/dx = sum_a (K_a a*_a) d/du_a: multipoles in the basis of the grid coordinates.
    to_grid = inv_box.T * size[:, None]                      # [a, x]
    dipole_g = dipole @ to_grid.T
    quadrupole_g = jnp.einsum("ax,nxy,by->nab", to_grid, quadrupole, to_grid)

    # coeff[n, p, q, r] multiplies (d/du_1)^p (d/du_2)^q (d/du_3)^r of the weight.
    n = positions.shape[0]
    coeff = jnp.zeros((n, 3, 3, 3))
    coeff = coeff.at[:, 0, 0, 0].set(charge)
    coeff = coeff.at[:, 1, 0, 0].set(dipole_g[:, 0])
    coeff = coeff.at[:, 0, 1, 0].set(dipole_g[:, 1])
    coeff = coeff.at[:, 0, 0, 1].set(dipole_g[:, 2])
    coeff = coeff.at[:, 2, 0, 0].set(quadrupole_g[:, 0, 0])
    coeff = coeff.at[:, 0, 2, 0].set(quadrupole_g[:, 1, 1])
    coeff = coeff.at[:, 0, 0, 2].set(quadrupole_g[:, 2, 2])
    coeff = coeff.at[:, 1, 1, 0].set(2.0 * quadrupole_g[:, 0, 1])
    coeff = coeff.at[:, 1, 0, 1].set(2.0 * quadrupole_g[:, 0, 2])
    coeff = coeff.at[:, 0, 1, 1].set(2.0 * quadrupole_g[:, 1, 2])
    values = jnp.einsum(
        "npqr,npi,nqj,nrk->nijk", coeff, weights[:, 0], weights[:, 1], weights[:, 2]
    )
    flat = (
        (points[:, 0, :, None, None] * grid[1] + points[:, 1, None, :, None]) * grid[2]
        + points[:, 2, None, None, :]
    )
    mesh = jnp.zeros(grid[0] * grid[1] * grid[2]).at[flat.reshape(-1)].add(values.reshape(-1))
    return mesh.reshape(grid)


def reciprocal_energy(positions, box, charge, dipole, quadrupole, alpha, grid, moduli,
                      order=PME_ORDER):
    """
    Reciprocal-space Ewald energy of the multipoles, in ``e^2/nm``.

    Parameters
    ----------
    alpha : float
        Ewald coefficient, 1/nm.
    grid : tuple of 3 int
        Mesh size.
    moduli : tuple of 3 arrays
        :func:`bspline_moduli` of the three dimensions.
    """
    mesh = spread(positions, box, charge, dipole, quadrupole, grid, order)
    structure = jnp.fft.fftn(mesh)
    power = structure.real**2 + structure.imag**2

    inv_box = jnp.linalg.inv(box)
    waves = [np.where(np.arange(k) < (k + 1) // 2, np.arange(k), np.arange(k) - k) for k in grid]
    m1, m2, m3 = np.meshgrid(*waves, indexing="ij")
    integer = jnp.array(np.stack([m1, m2, m3], axis=-1), dtype=float)
    wave = integer @ inv_box.T                               # reciprocal vector, 1/nm
    m_squared = jnp.sum(wave * wave, axis=-1)
    not_origin = jnp.array((m1 != 0) | (m2 != 0) | (m3 != 0))
    safe = jnp.where(not_origin, m_squared, 1.0)
    denominator = (
        jnp.array(moduli[0])[:, None, None] * jnp.array(moduli[1])[None, :, None]
        * jnp.array(moduli[2])[None, None, :]
    )
    volume = jnp.abs(jnp.linalg.det(box))
    influence = jnp.exp(-(jnp.pi**2) * safe / alpha**2) / (jnp.pi * volume * safe * denominator)
    return 0.5 * jnp.sum(jnp.where(not_origin, influence * power, 0.0))


def background_energy(charge, box, alpha):
    """
    Energy of the uniform background that neutralises a cell with a net
    charge, in ``e^2/nm``. Zero for a neutral cell.
    """
    total = jnp.sum(charge)
    return -jnp.pi * total * total / (2.0 * jnp.abs(jnp.linalg.det(box)) * alpha * alpha)


def self_energy(charge, dipole, quadrupole, alpha):
    """Ewald self energy of the multipoles, in ``e^2/nm``."""
    cc = jnp.sum(charge * charge)
    dd = jnp.sum(dipole * dipole)
    qq = jnp.sum(quadrupole * quadrupole)
    term = 2.0 * alpha * alpha
    return -alpha / jnp.sqrt(jnp.pi) * (cc + term * (dd / 3.0 + 2.0 * term * qq / 5.0))
