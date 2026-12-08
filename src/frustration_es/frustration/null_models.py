"""Seeded surrogate controls; calibration must use a separate reference sample."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CorrelatedGaussianNull:
    """AR(1) Gaussian displacement null, integrated to positions.

    correlation=0 is a Gaussian random walk. This is a global isotropic control,
    not a local diffusion-calibrated physical model. Configuration specifies rho.
    """

    correlation: float = 0
    seed: int = 947

    def sample(self, n_samples, n_steps, dimension, scale=1.0):
        if not -1 < self.correlation < 1 or scale <= 0:
            raise ValueError("require |correlation| < 1 and positive scale")
        rng = np.random.default_rng(self.seed)
        delta = rng.normal(size=(n_samples, n_steps, dimension)) * scale
        for k in range(1, n_steps):
            delta[:, k] = (
                self.correlation * delta[:, k - 1] + np.sqrt(1 - self.correlation**2) * delta[:, k]
            )
        return np.concatenate(
            (np.zeros((n_samples, 1, dimension)), np.cumsum(delta, axis=1)), axis=1
        )

    def calibrate(self, metric, n_steps, dimension, n_samples=512):
        trajectories = self.sample(n_samples, n_steps, dimension)
        # Samples, rather than physical frames, are independent calibration replicates.
        values = np.array(
            [metric.compute(z, np.arange(n_steps + 1), n_steps)[0] for z in trajectories]
        )
        return float(np.mean(values)), float(np.std(values, ddof=1))


class CovarianceGaussianNull(CorrelatedGaussianNull):
    """Gaussian AR(1) increments fitted only on independent discovery trajectories.

    Preserves the global increment covariance and an estimated scalar lag-one
    correlation. It does not preserve the nonlinear molecular manifold, confinement
    or state-dependent diffusion; it is a sensitivity control, not a physical null.
    """

    def fit(self, trajectories):
        increments = [np.diff(np.asarray(z, dtype=float), axis=0) for z in trajectories]
        if not increments or any(len(delta) < 2 for delta in increments):
            raise ValueError("at least three frames per discovery trajectory are required")
        delta = np.concatenate(increments)
        if delta.ndim != 2 or not np.isfinite(delta).all():
            raise ValueError("finite discovery feature matrices are required")
        covariance = np.atleast_2d(np.cov(delta, rowvar=False))
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[-1] <= 1e-16:
            raise ValueError("discovery increments have no usable variance")
        cutoff = eigenvalues[-1] * 1e-10
        eigenvalues = np.where(eigenvalues > cutoff, eigenvalues, 0)
        self.root = eigenvectors * np.sqrt(eigenvalues)
        denominator = sum(np.sum(d[:-1] ** 2) for d in increments)
        numerator = sum(np.sum(d[:-1] * d[1:]) for d in increments)
        self.correlation = float(np.clip(numerator / denominator, -0.95, 0.95))
        self.rank = int(np.count_nonzero(eigenvalues))
        self.covariance = covariance
        return self

    def sample(self, n_samples, n_steps, dimension, scale=1.0):
        if not hasattr(self, "root"):
            raise ValueError("fit the covariance null on discovery trajectories first")
        if dimension != len(self.root):
            raise ValueError("feature dimension differs from fitted covariance null")
        return super().sample(n_samples, n_steps, dimension, scale) @ self.root.T


def null_zscore(values, mean, std, epsilon=1e-12):
    if not np.isfinite(std) or std <= epsilon:
        raise ValueError("degenerate null variance; cannot calibrate this horizon")
    return (np.asarray(values) - mean) / std


def ornstein_uhlenbeck(n_frames, dimension, *, theta=0.1, sigma=1.0, seed=0):
    """Discrete stationary OU coordinate null with exact unit-interval transition."""
    if theta <= 0 or sigma <= 0:
        raise ValueError("theta and sigma must be positive")
    rng = np.random.default_rng(seed)
    z = np.empty((n_frames, dimension))
    z[0] = rng.normal(size=dimension) * sigma / np.sqrt(2 * theta)
    rho = np.exp(-theta)
    noise = sigma * np.sqrt((1 - rho**2) / (2 * theta))
    for i in range(1, n_frames):
        z[i] = rho * z[i - 1] + noise * rng.normal(size=dimension)
    return z


def block_shuffle(features, block_size, seed=0):
    """Preserve within-block dynamics while randomizing block order."""
    if block_size < 1:
        raise ValueError("block size must be positive")
    blocks = [features[i : i + block_size] for i in range(0, len(features), block_size)]
    order = np.random.default_rng(seed).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])
