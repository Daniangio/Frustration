"""Rigid alignment in row-vector convention."""

import numpy as np


def align_frames(xyz, reference_xyz, atom_indices=None):
    """Batched Kabsch alignment, disallowing improper rotations/reflections."""
    xyz = np.asarray(xyz, dtype=float)
    reference_xyz = np.asarray(reference_xyz, dtype=float)
    indices = np.arange(xyz.shape[1]) if atom_indices is None else np.asarray(atom_indices)
    if len(indices) < 3:
        raise ValueError("alignment requires at least three selected atoms")
    centers = xyz[:, indices].mean(axis=1, keepdims=True)
    target_center = reference_xyz[indices].mean(axis=0, keepdims=True)
    moving = xyz - centers
    target = reference_xyz - target_center
    covariance = np.einsum("tni,nj->tij", moving[:, indices], target[indices])
    u, _, vh = np.linalg.svd(covariance)
    correction = np.broadcast_to(np.eye(3), (len(xyz), 3, 3)).copy()
    correction[:, -1, -1] = np.linalg.det(u @ vh)
    return moving @ (u @ correction @ vh) + target_center
