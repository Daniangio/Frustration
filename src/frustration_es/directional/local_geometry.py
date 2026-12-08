"""Rigid-motion removal and mapping aligned vectors back to simulation coordinates."""

import numpy as np


def internal_projector(coordinates, masses=None):
    """Orthogonal projector in sqrt(m)-weighted coordinates onto internal motions."""
    x = np.asarray(coordinates, dtype=float)
    m = np.ones(len(x)) if masses is None else np.asarray(masses, dtype=float)
    if x.shape != (len(m), 3) or np.any(m <= 0) or not np.isfinite(x).all():
        raise ValueError("finite (n,3) positions and positive masses required")
    centered = x - np.average(x, axis=0, weights=m)
    rigid = []
    for axis in np.eye(3):
        rigid.append((np.broadcast_to(axis, x.shape) * np.sqrt(m[:, None])).ravel())
        rigid.append((np.cross(axis, centered) * np.sqrt(m[:, None])).ravel())
    basis, singular, _ = np.linalg.svd(np.array(rigid).T, full_matrices=False)
    basis = basis[:, singular > singular[0] * 1e-10]
    return np.eye(x.size) - basis @ basis.T


def normalize_internal(direction, coordinates):
    projected = internal_projector(coordinates) @ np.asarray(direction).ravel()
    norm = np.linalg.norm(projected)
    if not np.isfinite(norm) or norm < 1e-10:
        return None
    return projected / norm


def alignment_rotation(xyz, reference, fitting):
    """Row-vector Kabsch rotation; inverse maps an aligned direction into the MD box."""
    moving = xyz[fitting] - xyz[fitting].mean(axis=0)
    target = reference[fitting] - reference[fitting].mean(axis=0)
    u, _, vh = np.linalg.svd(moving.T @ target)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vh)
    return u @ correction @ vh


def velocity_kick(direction, positions, masses, energy):
    """Return an internal velocity impulse with 1/2 sum(m*dv^2)=energy in kJ/mol.

    Input is Cartesian, converted to sqrt(m) coordinates, projected, normalized,
    then mapped back. OpenMM subsequently projects full-system velocity constraints.
    """
    m = np.asarray(masses, dtype=float)
    q = (
        internal_projector(positions, m)
        @ (np.asarray(direction).reshape(-1, 3) * np.sqrt(m[:, None])).ravel()
    )
    norm = np.linalg.norm(q)
    if not np.isfinite(energy) or energy <= 0 or norm < 1e-12:
        raise ValueError("positive energy and non-rigid direction required")
    return (np.sqrt(2 * energy) * q / norm).reshape(-1, 3) / np.sqrt(m[:, None])
