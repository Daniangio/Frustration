"""Trajectory-level splits; no reference states, angles or committors enter this module."""

from dataclasses import dataclass

import numpy as np


@dataclass
class FrustrationDataset:
    features: np.ndarray
    targets: np.ndarray
    trajectory_ids: np.ndarray
    feature_metadata: dict

    def __post_init__(self):
        if not (len(self.features) == len(self.targets) == len(self.trajectory_ids)):
            raise ValueError("dataset arrays must have matching length")
        if not np.isfinite(self.features).all() or not np.isfinite(self.targets).all():
            raise ValueError("training data must be finite; handle undefined labels explicitly")

    def split_by_trajectory(self, seed=0):
        """Approximate 60/20/20 split by whole trajectories (at least one per set)."""
        ids = np.unique(self.trajectory_ids)
        if len(ids) < 3:
            raise ValueError(
                "train/validation/test require at least three independent trajectories"
            )
        order = np.random.default_rng(seed).permutation(ids)
        n_val = max(1, len(order) // 5)
        groups = {
            "validation": order[:n_val],
            "test": order[n_val : 2 * n_val],
            "train": order[2 * n_val :],
        }
        return {
            name: np.flatnonzero(np.isin(self.trajectory_ids, group))
            for name, group in groups.items()
        }


def fit_normalization(dataset: FrustrationDataset, train_indices):
    """Fit normalization on training trajectories only; reuse frozen stats elsewhere."""
    features = dataset.features[train_indices]
    return features.mean(axis=0), np.maximum(features.std(axis=0), 1e-8)
