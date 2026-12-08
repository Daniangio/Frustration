"""Discovery-only kNN affine dynamics, shrinkage and explicit training support."""

import numpy as np
from scipy.spatial import cKDTree


class LocalDynamics:
    def __init__(self, settings, dt_ps):
        self.settings, self.dt = settings, dt_ps

    def fit(self, trajectories):
        if not trajectories or any(len(z) < 3 for z in trajectories):
            raise ValueError("discovery trajectories need at least three frames")
        # Form transitions BEFORE concatenating: no artificial cross-run increments.
        starts = np.concatenate([z[:-1] for z in trajectories])
        ends = np.concatenate([z[1:] for z in trajectories])
        if not np.isfinite(starts).all() or not np.isfinite(ends).all():
            raise ValueError("nonfinite discovery coordinates")
        rng = np.random.default_rng(self.settings.seed)
        indices = np.sort(
            rng.choice(len(starts), min(len(starts), self.settings.max_fit_frames), replace=False)
        )
        self.starts, self.ends = starts[indices], ends[indices]
        self.fit_indices = indices
        self.tree = cKDTree(self.starts)
        self.k = min(self.settings.neighbors, len(self.starts) - 1)
        if self.k < 3:
            raise ValueError("insufficient discovery support")
        radius = self.tree.query(self.starts, k=self.k + 1)[0][:, -1]
        self.radius99 = float(np.quantile(radius, 0.99))
        return self

    def at(self, position):
        distance, indices = self.tree.query(position, k=self.k)
        x, y = self.starts[indices], self.ends[indices]
        center, end_center = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - center, y - end_center
        covariance = xc.T @ xc / max(1, len(x) - 1)
        increments = y - x
        diffusion = np.atleast_2d(np.cov(increments, rowvar=False))

        def shrink(c):
            scale = max(float(np.trace(c) / len(c)), 1e-12)
            return (1 - self.settings.shrinkage) * c + self.settings.shrinkage * scale * np.eye(
                len(c)
            )

        covariance, diffusion = shrink(covariance), shrink(diffusion)
        ridge = self.settings.shrinkage * max(np.trace(xc.T @ xc) / x.shape[1], 1e-12)
        flow = np.linalg.solve(xc.T @ xc + ridge * np.eye(x.shape[1]), xc.T @ yc)
        drift = ((position - center) @ flow + end_center - position) / self.dt
        stability = (flow + flow.T - 2 * np.eye(len(flow))) / (2 * self.dt)
        return {
            "covariance": covariance,
            "diffusion": diffusion / self.dt,
            "stability": stability,
            "drift": drift,
            "radius": float(distance[-1]),
            "density": float(1 / max(distance[-1], 1e-12)),
            "outside_support": bool(distance[-1] > self.radius99),
        }

    def save(self, path):
        np.savez_compressed(
            path,
            starts=self.starts,
            ends=self.ends,
            fit_indices=self.fit_indices,
            support_radius99=self.radius99,
            dt_ps=self.dt,
        )
