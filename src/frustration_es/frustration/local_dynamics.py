"""Local mean-reverting Gaussian dynamics as a confinement sensitivity control."""

import numpy as np

from frustration_es.frustration.local_null import LocalCovarianceNull


class LocalGaussianDynamicsNull(LocalCovarianceNull):
    """Cluster-local affine AR(1) coordinates with fitted innovation covariance.

    Unlike a diffusion-only control, this includes local restoring drift. Fits use
    discovery transitions only and bootstrap initial positions from each discovery
    cluster. Spectral stabilization is explicit. It is still a linear surrogate,
    not exact constrained MD, and must not be mistaken for validated physics.
    """

    def fit(self, trajectories, *, grouping_trajectories=None, clustering=None):
        super().fit(
            trajectories, grouping_trajectories=grouping_trajectories, clustering=clustering
        )
        starts = np.concatenate([z[:-1] for z in trajectories])
        ends = np.concatenate([z[1:] for z in trajectories])
        assignment = self.assignments_
        self.flows, self.offsets, self.noise_roots, self.initial_positions = [], [], [], []
        self.stabilized, self.spectral_radii = [], []
        for cluster in range(self.n_clusters):
            selected = assignment == cluster
            center = self.centers_[cluster]
            if selected.sum() < 2:
                selected = np.ones(len(starts), dtype=bool)
                self.fallback[cluster] = True
            x, y = starts[selected] - center, ends[selected] - center
            offset = y.mean(axis=0)
            gram = x.T @ x
            ridge = max(np.trace(gram) / len(center), 1e-12) * 1e-6
            flow = np.linalg.solve(gram + ridge * np.eye(len(center)), x.T @ (y - offset))
            radius = float(np.max(np.abs(np.linalg.eigvals(flow))))
            stabilize = radius > 0.995
            if stabilize:
                flow *= 0.995 / radius
            residual = y - offset - x @ flow
            covariance = np.atleast_2d(np.cov(residual, rowvar=False))
            values, vectors = np.linalg.eigh(covariance)
            noise_root = vectors * np.sqrt(np.maximum(values, 0))
            self.flows.append(flow)
            self.offsets.append(offset)
            self.noise_roots.append(noise_root)
            self.initial_positions.append(starts[selected])
            self.stabilized.append(stabilize)
            self.spectral_radii.append(radius)
        self.cache.clear()
        return self

    def score(
        self,
        anchor_features,
        raw_scores,
        metric,
        horizon_steps,
        n_samples=256,
        *,
        grouping_features=None,
    ):
        if not hasattr(self, "flows"):
            raise ValueError("fit local dynamics on discovery trajectories first")
        features, raw = np.asarray(anchor_features), np.asarray(raw_scores)
        if len(features) != len(raw):
            raise ValueError("one score per anchor required")
        clusters = self.clustering.predict(
            features if grouping_features is None else grouping_features
        )
        z, means, stds = np.empty(len(raw)), np.empty(len(raw)), np.empty(len(raw))
        for cluster in np.unique(clusters):
            key = (int(cluster), metric.name, horizon_steps, n_samples)
            if key not in self.cache:
                rng = np.random.default_rng(self.seed + int(cluster))
                center = self.centers_[cluster]
                windows = np.empty((n_samples, horizon_steps + 1, features.shape[1]))
                pool = self.initial_positions[cluster]
                windows[:, 0] = pool[rng.integers(len(pool), size=n_samples)]
                for step in range(horizon_steps):
                    noise = (
                        rng.normal(size=(n_samples, features.shape[1]))
                        @ self.noise_roots[cluster].T
                    )
                    windows[:, step + 1] = (
                        center
                        + self.offsets[cluster]
                        + (windows[:, step] - center) @ self.flows[cluster]
                        + noise
                    )
                values = [
                    metric.compute(window, np.arange(horizon_steps + 1), horizon_steps)[0]
                    for window in windows
                ]
                self.cache[key] = float(np.mean(values)), float(np.std(values, ddof=1))
            mean, std = self.cache[key]
            if not np.isfinite(std) or std <= 1e-12:
                raise ValueError("degenerate local dynamics null variance")
            selected = clusters == cluster
            means[selected], stds[selected] = mean, std
            z[selected] = (raw[selected] - mean) / std
        distance = np.linalg.norm(features - self.centers_[clusters], axis=1)
        return {
            "z_score": z,
            "null_mean": means,
            "null_std": stds,
            "cluster": clusters,
            "outside_99pct_training_radius": distance > self.support_radii[clusters],
        }

    def metadata(self):
        return {
            **super().metadata(),
            "kind": "local_affine_coordinate_AR1",
            "unstabilized_spectral_radii": self.spectral_radii,
            "spectral_stabilization_applied": self.stabilized,
            "initialization": "bootstrap discovery cluster coordinates",
            "limitation": "Local linear drift/noise; exact molecular constraints and nonlinear boundaries absent.",
        }
