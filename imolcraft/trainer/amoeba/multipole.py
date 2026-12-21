"""
AMOEBA electrostatics in JAX: permanent atomic multipoles and induced
dipoles, as in ``openmm.AmoebaMultipoleForce``.

Every atom carries a charge, a dipole and a quadrupole given in a local
frame built from its neighbours, and an isotropic polarizability. The energy
is the interaction of the permanent multipoles plus the polarization energy
``-1/2 mu . E``: the induced dipoles ``mu`` respond to the field of the
permanent multipoles and (mutual polarization) to each other, with Thole
damping at short range.

AMOEBA uses two fields that differ in which neighbours are left out. The
dipoles are induced by the "direct" field (atoms of the same polarization
group excluded), and the energy is taken with the "polar" field (1-2 and 1-3
neighbours excluded, 1-4 within a group halved).

Units are those of OpenMM: nm, elementary charges, kJ/mol. Quadrupoles are
``Theta / 3`` with ``Theta`` the traceless quadrupole. Without a cutoff all
pairs interact directly; with a cutoff the interaction is an Ewald sum whose
reciprocal part is in :mod:`imolcraft.trainer.amoeba.pme`.
"""

import jax
import jax.numpy as jnp
import openmm as mm

from . import pme
from .vdw import minimum_image

#: Electric constant of OpenMM (``ONE_4PI_EPS0``), kJ nm / (mol e^2).
ELECTRIC = 138.93545764438198

#: Scale of the permanent-multipole interaction by the number of bonds
#: between the atoms (index 0: not bonded within five bonds).
M_SCALE = (1.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0)
#: Scale of the polar field: other polarization group, same group.
P_SCALE = ((1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), (1.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0))

_AXIS = mm.AmoebaMultipoleForce


def _power(x, exponent):
    """``x ** exponent`` for ``x >= 0`` with a zero (instead of infinite) derivative at 0."""
    positive = x > 0.0
    return jnp.where(positive, jnp.where(positive, x, 1.0) ** exponent, 0.0)


def _unit(v):
    return v / jnp.sqrt(jnp.maximum(jnp.sum(v * v, axis=-1, keepdims=True), 1e-30))


def lab_frame(positions, dipole, quadrupole, axis_type, z_atom, x_atom, y_atom):
    """
    Dipoles ``(n, 3)`` and quadrupoles ``(n, 3, 3)`` rotated from the local
    frame of each atom to the lab frame.

    ``axis_type`` holds the ``openmm.AmoebaMultipoleForce`` axis types and
    ``z_atom``, ``x_atom``, ``y_atom`` the atoms that define the frame (-1
    where a frame does not use one). Like OpenMM, the frames use the
    positions as given, so molecules have to be whole.
    """
    index = jnp.arange(positions.shape[0])

    def towards(atom):
        return _unit(positions[jnp.where(atom < 0, index, atom)] - positions)

    uz, ux, uy = towards(z_atom), towards(x_atom), towards(y_atom)
    kind = axis_type[:, None]

    z_axis = jnp.where(kind == _AXIS.Bisector, _unit(uz + ux), uz)
    z_axis = jnp.where(kind == _AXIS.ThreeFold, _unit(uz + ux + uy), z_axis)
    # A z-only frame has no x atom: any direction away from z serves.
    arbitrary = jnp.where(
        jnp.abs(z_axis[:, :1]) < 0.866, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])
    )
    x_ref = jnp.where(kind == _AXIS.ZOnly, arbitrary, ux)
    x_ref = jnp.where(kind == _AXIS.ZBisect, _unit(ux + uy), x_ref)
    x_axis = _unit(x_ref - z_axis * jnp.sum(z_axis * x_ref, axis=-1, keepdims=True))
    y_axis = jnp.cross(z_axis, x_axis)
    rotation = jnp.stack([x_axis, y_axis, z_axis], axis=1)          # rows are the local axes
    rotation = jnp.where(kind[:, :, None] == _AXIS.NoAxisType, jnp.eye(3), rotation)

    # A z-then-x frame with a y atom is chiral: for the mirror image the
    # y components change sign.
    chiral = (axis_type == _AXIS.ZThenX) & (y_atom >= 0)
    origin = positions[jnp.where(y_atom < 0, index, y_atom)]
    volume = jnp.sum(
        (positions - origin)
        * jnp.cross(positions[jnp.where(z_atom < 0, index, z_atom)] - origin,
                    positions[jnp.where(x_atom < 0, index, x_atom)] - origin),
        axis=-1,
    )
    flip = jnp.where(chiral & (volume < 0.0), -1.0, 1.0)
    sign = jnp.stack([jnp.ones_like(flip), flip, jnp.ones_like(flip)], axis=-1)
    dipole = dipole * sign
    quadrupole = quadrupole * sign[:, :, None] * sign[:, None, :]

    return (
        jnp.einsum("nj,nji->ni", dipole, rotation),
        jnp.einsum("nai,nab,nbj->nij", rotation, quadrupole, rotation),
    )


# ---------------------------------------------------------------------------
# Pair interactions
# ---------------------------------------------------------------------------

def radial_functions(r, alpha):
    """
    ``(ewald, bare)``: the radial factors of the multipole interaction of
    ranks 0 to 4, each of shape ``(5, n_pairs)``.

    ``bare[n]`` is ``(2n-1)!! / r^(2n+1)`` and ``ewald[n]`` its screened
    form in the real-space part of an Ewald sum with coefficient ``alpha``
    (``alpha = 0`` gives ``ewald = bare``).
    """
    r2 = r * r
    bare = [1.0 / r]
    for n in range(1, 5):
        bare.append((2 * n - 1) * bare[-1] / r2)
    bare = jnp.stack(bare)
    if alpha == 0.0:
        return bare, bare
    gauss = jnp.exp(-(alpha * r) ** 2)
    ewald = [jax.scipy.special.erfc(alpha * r) / r]
    factor = 1.0 / (jnp.sqrt(jnp.pi) * alpha)
    for n in range(1, 5):
        factor = factor * 2.0 * alpha * alpha
        ewald.append(((2 * n - 1) * ewald[-1] + factor * gauss) / r2)
    return jnp.stack(ewald), bare


def thole_factors(r, damping_i, damping_j, thole_i, thole_j):
    """
    Thole damping of the ranks 1, 2 and 3 (the ``1/r^3``, ``1/r^5`` and
    ``1/r^7`` terms) of an interaction that involves an induced dipole.

    ``damping`` is ``polarizability^(1/6)`` of an atom (0 switches the
    damping off) and the smaller ``thole`` of the two atoms is used.
    """
    damp = damping_i * damping_j
    on = damp != 0.0
    ratio = r / jnp.where(on, damp, 1.0)
    a = jnp.minimum(thole_i, thole_j) * ratio**3
    a = jnp.minimum(a, 50.0)
    e = jnp.where(on, jnp.exp(-a), 0.0)
    return 1.0 - e, 1.0 - (1.0 + a) * e, 1.0 - (1.0 + a + 0.6 * a * a) * e


def permanent_terms(ci, di, qi, ck, dk, qk, r):
    """
    Coefficients of the five radial functions in the interaction energy of
    two multipole sites, ``r`` pointing from site ``i`` to site ``k``.
    """
    dri = jnp.sum(di * r, axis=-1)
    drk = jnp.sum(dk * r, axis=-1)
    qri = jnp.einsum("nab,nb->na", qi, r)
    qrk = jnp.einsum("nab,nb->na", qk, r)
    qrri = jnp.sum(qri * r, axis=-1)
    qrrk = jnp.sum(qrk * r, axis=-1)
    t1 = ci * ck
    t2 = ck * dri - ci * drk + jnp.sum(di * dk, axis=-1)
    t3 = (
        ci * qrrk + ck * qrri - dri * drk
        + 2.0 * (jnp.sum(dk * qri, axis=-1) - jnp.sum(di * qrk, axis=-1) + jnp.sum(qi * qk, axis=(-2, -1)))
    )
    t4 = dri * qrrk - drk * qrri - 4.0 * jnp.sum(qri * qrk, axis=-1)
    t5 = qrri * qrrk
    return t1, t2, t3, t4, t5


def induced_permanent_terms(ui, uk, ci, di, qi, ck, dk, qk, r):
    """
    Coefficients of the radial functions of ranks 1 to 3 in the interaction
    of the dipoles ``ui`` and ``uk`` with the permanent multipoles of the
    other site (:func:`permanent_terms` with ``ui`` as the only moment of
    site ``i``, plus the same for ``uk``).
    """
    uri = jnp.sum(ui * r, axis=-1)
    urk = jnp.sum(uk * r, axis=-1)
    qri = jnp.einsum("nab,nb->na", qi, r)
    qrk = jnp.einsum("nab,nb->na", qk, r)
    t2 = ck * uri + jnp.sum(ui * dk, axis=-1) - ci * urk + jnp.sum(di * uk, axis=-1)
    t3 = (
        -uri * jnp.sum(dk * r, axis=-1) - 2.0 * jnp.sum(ui * qrk, axis=-1)
        - jnp.sum(di * r, axis=-1) * urk + 2.0 * jnp.sum(uk * qri, axis=-1)
    )
    t4 = uri * jnp.sum(qrk * r, axis=-1) - urk * jnp.sum(qri * r, axis=-1)
    return t2, t3, t4


def induced_induced_terms(ui, uk, r):
    """Coefficients of the radial functions of ranks 1 and 2 for two dipoles."""
    return jnp.sum(ui * uk, axis=-1), -jnp.sum(ui * r, axis=-1) * jnp.sum(uk * r, axis=-1)


# ---------------------------------------------------------------------------
# The energy
# ---------------------------------------------------------------------------

def energy(positions, box, pairs, charge, dipole, quadrupole, polarizability, thole,
           frames, group, settings):
    """
    Permanent and polarization energy in kJ/mol, as ``(permanent, polarization)``.

    Parameters
    ----------
    positions : (n, 3) array, nm
    box : (3, 3) array, nm, rows are the cell vectors (used with a cutoff only)
    pairs : (m, 3) int array
        DMFF pair list ``[i, j, bonds between i and j]``; rows with ``i >= j``
        are padding. With a cutoff it has to hold every pair within the cutoff.
    charge : (n,) array
    dipole : (n, 3) array, in the local frame
    quadrupole : (n, 3, 3) array, in the local frame
    polarizability : (n,) array, nm^3
    thole : (n,) array
    frames : tuple
        ``(axis_type, z_atom, x_atom, y_atom)`` int arrays, see :func:`lab_frame`.
    group : (n,) int array
        Polarization group of every atom.
    settings : dict
        ``cutoff`` (nm, None for no cutoff), ``alpha`` (1/nm), ``grid`` (three
        ints), ``moduli`` (three arrays from
        :func:`~imolcraft.trainer.amoeba.pme.bspline_moduli`),
        ``polarization`` (``"mutual"`` or ``"direct"``), ``tolerance``
        (relative residual of the induced dipoles) and ``max_iterations``.
    """
    cutoff = settings["cutoff"]
    periodic = cutoff is not None
    alpha = settings["alpha"] if periodic else 0.0
    n = positions.shape[0]

    dipole, quadrupole = lab_frame(positions, dipole, quadrupole, *frames)

    i = jnp.clip(pairs[:, 0], 0, n - 1)
    j = jnp.clip(pairs[:, 1], 0, n - 1)
    bonds = jnp.clip(pairs[:, 2], 0, len(M_SCALE) - 1)
    keep = (pairs[:, 0] < pairs[:, 1]) & (pairs[:, 1] < n)
    r_vec = positions[j] - positions[i]
    if periodic:
        r_vec = minimum_image(r_vec, box, jnp.linalg.inv(box))
    r = jnp.sqrt(jnp.maximum(jnp.sum(r_vec * r_vec, axis=-1), 1e-30))
    if periodic:
        keep = keep & (r < cutoff)
    # Padding rows have r = 0; give them a harmless distance.
    r = jnp.where(keep, r, 1.0)
    r_vec = jnp.where(keep[:, None], r_vec, jnp.array([1.0, 0.0, 0.0]))

    ewald, bare = radial_functions(r, alpha)
    same = (group[i] == group[j]).astype(int)
    m_scale = jnp.array(M_SCALE)[bonds]
    p_scale = jnp.array(P_SCALE)[same, bonds]
    d_scale = jnp.where(same == 1, 0.0, 1.0)
    damping = jnp.where(thole == 0.0, 0.0, _power(polarizability, 1.0 / 6.0))
    lam3, lam5, lam7 = thole_factors(r, damping[i], damping[j], thole[i], thole[j])

    def radial(rank, scale):
        """Screened radial function with the excluded part of the bare one removed."""
        return ewald[rank] - (1.0 - scale) * bare[rank]

    ci, ck = charge[i], charge[j]
    di, dk = dipole[i], dipole[j]
    qi, qk = quadrupole[i], quadrupole[j]

    # --- permanent multipoles -------------------------------------------------
    t = permanent_terms(ci, di, qi, ck, dk, qk, r_vec)
    pair = sum(t[rank] * radial(rank, m_scale) for rank in range(5))
    permanent = jnp.sum(jnp.where(keep, pair, 0.0))
    if periodic:
        grid, moduli = settings["grid"], settings["moduli"]
        permanent = (
            permanent
            + pme.reciprocal_energy(positions, box, charge, dipole, quadrupole, alpha, grid, moduli)
            + pme.self_energy(charge, dipole, quadrupole, alpha)
            + pme.background_energy(charge, box, alpha)
        )

    # --- field of the permanent multipoles at the atoms -------------------------
    # The interaction energy of trial dipoles u with the permanent multipoles is
    # -sum u . E, so the field is minus its derivative with respect to u.
    zero = jnp.zeros((n, 3))

    def trial_real(u, scale):
        t2, t3, t4 = induced_permanent_terms(u[i], u[j], ci, di, qi, ck, dk, qk, r_vec)
        pair = t2 * radial(1, scale * lam3) + t3 * radial(2, scale * lam5) + t4 * radial(3, scale * lam7)
        return jnp.sum(jnp.where(keep, pair, 0.0))

    field_direct = -jax.grad(trial_real)(zero, d_scale)
    field_polar = -jax.grad(trial_real)(zero, p_scale)
    if periodic:
        def trial_reciprocal(u):
            return (
                pme.reciprocal_energy(positions, box, charge, dipole + u, quadrupole, alpha, grid, moduli)
                + pme.self_energy(charge, dipole + u, quadrupole, alpha)
            )

        field_mesh = -jax.grad(trial_reciprocal)(zero)
        field_direct = field_direct + field_mesh
        field_polar = field_polar + field_mesh

    # --- induced dipoles --------------------------------------------------------
    if settings["polarization"] == "direct":
        induced = polarizability[:, None] * field_direct
    else:
        no_charge, no_quadrupole = jnp.zeros(n), jnp.zeros((n, 3, 3))

        def dipole_dipole(u):
            """Interaction energy of the dipoles u with each other."""
            t2, t3 = induced_induced_terms(u[i], u[j], r_vec)
            total = jnp.sum(jnp.where(keep, t2 * radial(1, lam3) + t3 * radial(2, lam5), 0.0))
            if periodic:
                total = (
                    total
                    + pme.reciprocal_energy(positions, box, no_charge, u, no_quadrupole, alpha, grid, moduli)
                    + pme.self_energy(no_charge, u, no_quadrupole, alpha)
                )
            return total

        # mu = alpha (E - T mu) with T mu = d(dipole_dipole)/du. In terms of
        # nu = mu / sqrt(alpha) the matrix is symmetric and well conditioned:
        # (1 + sqrt(alpha) T sqrt(alpha)) nu = sqrt(alpha) E.
        root = _power(polarizability, 0.5)[:, None]

        def matrix(nu):
            return nu + root * jax.grad(dipole_dipole)(root * nu)

        rhs = root * field_direct
        solution, _ = jax.scipy.sparse.linalg.cg(
            matrix, rhs, x0=rhs, tol=settings["tolerance"], maxiter=settings["max_iterations"]
        )
        induced = root * solution

    polarization = -0.5 * jnp.sum(induced * field_polar)
    return ELECTRIC * permanent, ELECTRIC * polarization
