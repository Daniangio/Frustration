"""Geometry-conditioned Gaussian increment controls fitted on discovery only."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from frustration_es.frustration.null_models import CovarianceGaussianNull, null_zscore


class LocalCovarianceNull:
    """Cluster-conditional covariance/rho sensitivity model in target-free features.

    Cluster assignments never use angles, states, targets or validation increments.
    Linear Gaussian trajectories still leave the molecular manifold and do not
    preserve confining forces. This is a local diffusion control, not physical MD.
    """

    def __init__(self, n_clusters=8, min_increments=100, seed=719):
        self.n_clusters, self.min_increments, self.seed = n_clusters, min_increments, seed
        self.cache = {}

    def fit(self, trajectories):
        trajectories = [np.asarray(z, dtype=float) for z in trajectories]
        if not trajectories or any(len(z) < 3 or not np.isfinite(z).all() for z in trajectories):
            raise ValueError("finite discovery trajectories of at least three frames required")
        positions = np.concatenate([z[:-1] for z in trajectories])
        delta = np.concatenate([np.diff(z, axis=0) for z in trajectories])
        if self.n_clusters < 1 or len(positions) < self.n_clusters:
            raise ValueError("invalid number of local null clusters")
        with threadpool_limits(limits=1):
            self.clustering = KMeans(
                n_clusters=self.n_clusters, random_state=self.seed, n_init=10
            ).fit(positions)
        assignments = self.clustering.labels_
        self.models, self.support_radii, self.counts, self.fallback = [], [], [], []
        global_model = CovarianceGaussianNull(seed=self.seed).fit(trajectories)
        for cluster in range(self.n_clusters):
            mask = assignments == cluster
            self.counts.append(int(mask.sum()))
            distance = np.linalg.norm(
                positions[mask] - self.clustering.cluster_centers_[cluster], axis=1
            )
            self.support_radii.append(float(np.quantile(distance, 0.99)))
            if mask.sum() < self.min_increments:
                self.models.append(global_model)
                self.fallback.append(True)
                continue
            covariance = np.atleast_2d(np.cov(delta[mask], rowvar=False))
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.where(
                eigenvalues > max(eigenvalues[-1], 1e-16) * 1e-10, eigenvalues, 0
            )
            # rho uses adjacent increments from the same local cluster and source trajectory.
            numerator, denominator, start = 0.0, 0.0, 0
            for trajectory in trajectories:
                steps = np.diff(trajectory, axis=0)
                labels = assignments[start : start + len(steps)]
                local_pairs = (labels[:-1] == cluster) & (labels[1:] == cluster)
                numerator += np.sum(steps[:-1][local_pairs] * steps[1:][local_pairs])
                denominator += np.sum(steps[:-1][local_pairs] ** 2)
                start += len(steps)
            model = CovarianceGaussianNull(seed=self.seed + cluster)
            model.correlation = (
                float(np.clip(numerator / denominator, -0.95, 0.95)) if denominator > 0 else 0
            )
            model.root = eigenvectors * np.sqrt(eigenvalues)
            model.rank = int(np.count_nonzero(eigenvalues))
            model.covariance = covariance
            if not model.rank:
                model = global_model
            self.models.append(model)
            self.fallback.append(not bool(np.count_nonzero(eigenvalues)))
        self.support_radii = np.asarray(self.support_radii)
        self.cache.clear()
        return self

    def score(self, anchor_features, raw_scores, metric, horizon_steps, n_samples=256):
        if not hasattr(self, "models"):
            raise ValueError("fit local nulls on discovery data first")
        features = np.asarray(anchor_features)
        raw = np.asarray(raw_scores)
        if len(features) != len(raw):
            raise ValueError("one raw score per anchor is required")
        clusters = self.clustering.predict(features)
        means, stds = np.empty(len(raw)), np.empty(len(raw))
        for cluster in np.unique(clusters):
            key = (int(cluster), metric.name, horizon_steps, n_samples)
            if key not in self.cache:
                self.cache[key] = self.models[cluster].calibrate(
                    metric, horizon_steps, features.shape[1], n_samples
                )
            mean, std = self.cache[key]
            means[clusters == cluster], stds[clusters == cluster] = mean, std
        distance = np.linalg.norm(features - self.clustering.cluster_centers_[clusters], axis=1)
        z = np.empty(len(raw))
        for cluster in np.unique(clusters):
            mask = clusters == cluster
            z[mask] = null_zscore(raw[mask], means[mask], stds[mask][0])
        return {
            "z_score": z,
            "null_mean": means,
            "null_std": stds,
            "cluster": clusters,
            "outside_99pct_training_radius": distance > self.support_radii[clusters],
        }

    def metadata(self):
        return {
            "clusters": self.n_clusters,
            "seed": self.seed,
            "increment_counts": self.counts,
            "lag_one_correlations": [model.correlation for model in self.models],
            "covariance_ranks": [model.rank for model in self.models],
            "global_fallback": self.fallback,
            "support_radii_nm": self.support_radii.tolist(),
            "limitation": "Cluster-local linear Gaussian diffusion; molecular confinement is absent.",
        }
