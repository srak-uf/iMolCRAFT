"""
Valence energy terms of AMOEBA in JAX.

Each function is the energy expression OpenMM 8.5 puts into the System for
the term (``openmm.app.internal.amoebaforces``), written for arrays of terms.
Units are those of OpenMM: positions in nm, energies in kJ/mol, angles in
degrees inside the polynomials. Positions are used as given: like OpenMM, the
valence terms apply no periodic boundary conditions, so molecules have to be
whole.
"""

import jax.numpy as jnp

RAD2DEG = 180.0 / jnp.pi


def _norm(v):
    # sqrt has no finite derivative at 0; a collinear or planar geometry must
    # not turn the gradient with respect to the positions into NaN.
    return jnp.sqrt(jnp.maximum(jnp.sum(v * v, axis=-1), 1e-30))


def _angle_deg(a, b):
    """Angle between vectors ``a`` and ``b`` in degrees, stable near 0 and 180."""
    return RAD2DEG * jnp.arctan2(_norm(jnp.cross(a, b)), jnp.sum(a * b, axis=-1))


def _polynomial(d, coeffs):
    """``d^2 + c3 d^3 + c4 d^4 + ...`` for ``coeffs = (c3, c4, ...)``."""
    total, power = d * d, d * d
    for c in coeffs:
        power = power * d
        total = total + c * power
    return total


def _plane_projection(pos, p1, p2, p3, p4):
    """
    Projection of atom ``p2`` onto the plane through ``p1``, ``p3`` and ``p4``,
    and the signed distance of ``p2`` from that plane.
    """
    d1 = pos[p1] - pos[p4]
    d2 = pos[p3] - pos[p4]
    normal = jnp.cross(d1, d2)
    normal = normal / _norm(normal)[:, None]
    height = jnp.sum(normal * (pos[p2] - pos[p3]), axis=-1)
    return pos[p2] - normal * height[:, None], height


def bond_energy(pos, p1, p2, length, k, coeffs):
    """``k (d^2 + cubic d^3 + quartic d^4)`` with ``d = r - length``."""
    d = _norm(pos[p1] - pos[p2]) - length
    return jnp.sum(k * _polynomial(d, coeffs))


def angle_energy(pos, p1, p2, p3, theta0, k, coeffs):
    """Polynomial in ``d = angle(p1, p2, p3) - theta0`` (degrees)."""
    d = _angle_deg(pos[p1] - pos[p2], pos[p3] - pos[p2]) - theta0
    return jnp.sum(k * _polynomial(d, coeffs))


def in_plane_angle_energy(pos, p1, p2, p3, p4, theta0, k, coeffs):
    """
    Angle at a trigonal centre ``p2``, measured after projecting ``p2`` onto
    the plane of its three neighbours ``p1``, ``p3`` and ``p4``.
    """
    proj, _ = _plane_projection(pos, p1, p2, p3, p4)
    d = _angle_deg(pos[p1] - proj, pos[p3] - proj) - theta0
    return jnp.sum(k * _polynomial(d, coeffs))


def out_of_plane_bend_energy(pos, p1, p2, p3, p4, k, coeffs):
    """
    Allinger out-of-plane bend: the angle between the bond ``p4 -> p2`` and
    the plane through ``p1``, ``p3`` and ``p4`` (``p2`` is the central atom).

    OpenMM measures the angle at ``p4`` between ``p2`` and the projection of
    ``p2`` onto the plane. That is ``asin(height / |p2 - p4|)``, which is used
    here because it keeps a finite derivative at the planar geometry.
    """
    _, height = _plane_projection(pos, p1, p2, p3, p4)
    sine = jnp.abs(height) / _norm(pos[p2] - pos[p4])
    theta = RAD2DEG * jnp.arcsin(jnp.minimum(sine, 1.0))
    return jnp.sum(k * _polynomial(theta, coeffs))


def stretch_bend_energy(pos, p1, p2, p3, r12, r23, theta0, k1, k2):
    """``(k1 (d12 - r12) + k2 (d23 - r23)) (angle - theta0)``, angle in degrees."""
    v1 = pos[p1] - pos[p2]
    v3 = pos[p3] - pos[p2]
    stretch = k1 * (_norm(v1) - r12) + k2 * (_norm(v3) - r23)
    return jnp.sum(stretch * (_angle_deg(v1, v3) - theta0))


def pi_torsion_energy(pos, p1, p2, p3, p4, p5, p6, k):
    """
    ``2 k sin(phi)^2`` for the bond ``p3-p4`` between two trigonal atoms.

    ``phi`` is the dihedral between the normals of the two trigonal planes:
    ``c1 = (p1 - p4) x (p2 - p4)`` and ``c2 = (p5 - p3) x (p6 - p3)``, taken
    about the bond.
    """
    c1 = jnp.cross(pos[p1] - pos[p4], pos[p2] - pos[p4])
    c2 = jnp.cross(pos[p5] - pos[p3], pos[p6] - pos[p3])
    bond = pos[p4] - pos[p3]
    n1 = jnp.cross(-c1, bond)
    n2 = jnp.cross(bond, c2)
    cosine = jnp.sum(n1 * n2, axis=-1) / (_norm(n1) * _norm(n2))
    return jnp.sum(2.0 * k * (1.0 - cosine * cosine))
