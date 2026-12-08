"""Adapter for PHASE's DADAPy branch, with bounded discovery fitting."""

import json

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from frustration_es.config import ClusteringConfig


class DensityPeakModel:
    """Automatic density peaks (ADP), PAk density and 2NN intrinsic dimension.

    Validation points use DADAPy's density-aware out-of-sample predictor; exact
    training matches retain their original labels. Halo memberships are available
    for transition-path diagnostics, while full assignments define kinetic basins.
    """

    def __init__(self, settings=None):
        self.settings = settings or ClusteringConfig()

    def fit(self, coordinates):
        from dadapy import Data

        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("clustering needs a finite two-dimensional feature array")
        _, unique = np.unique(x, axis=0, return_index=True)
        indices = np.sort(unique)
        if len(indices) > self.settings.max_fit_frames:
            rng = np.random.default_rng(self.settings.seed)
            indices = np.sort(rng.choice(indices, self.settings.max_fit_frames, replace=False))
        if len(indices) < 20:
            raise ValueError("DADAPy needs at least 20 distinct discovery frames")
        self.fit_indices_ = indices
        self.x = np.ascontiguousarray(x[indices])
        self.maxk = min(self.settings.max_neighbors, len(indices) - 1)
        self.tree = cKDTree(self.x)
        distances, indices = self.tree.query(self.x, k=self.maxk + 1)
        self.data = Data(
            coordinates=self.x, distances=(distances, indices), maxk=self.maxk, n_jobs=1
        )
        with threadpool_limits(limits=1):
            self.data.compute_id_2NN()
            if not np.isfinite(self.data.intrinsic_dim) or self.data.intrinsic_dim <= 0:
                raise ValueError("DADAPy could not estimate a positive intrinsic dimension")
            self.data.compute_density_PAk()
            self.data.compute_clustering_ADP(Z=self.settings.z)
        self.n_clusters = int(self.data.N_clusters)
        self.cluster_centers_ = self.x[np.asarray(self.data.cluster_centers)]
        self.labels_, self.halo_labels_ = self.predict_all(x)
        return self

    def predict(self, coordinates, *, halo=False):
        return self.predict_all(coordinates)[1 if halo else 0]

    def predict_all(self, coordinates):
        if not hasattr(self, "data"):
            raise ValueError("fit density peaks on discovery data first")
        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.x.shape[1] or not np.isfinite(x).all():
            raise ValueError("clustering prediction dimensions or finite values differ")
        distance, nearest = self.tree.query(x)
        exact = distance == 0
        labels = np.asarray(self.data.cluster_assignment)[nearest].copy()
        halo_labels = np.asarray(self.data.cluster_assignment_halo)[nearest].copy()
        query = np.flatnonzero(~exact)
        with threadpool_limits(limits=1):
            for start in range(0, len(query), 1024):
                selected = query[start : start + 1024]
                prediction = self.data.predict_cluster_ADP(
                    np.ascontiguousarray(x[selected]), maxk=self.maxk, n_jobs=1
                )
                labels[selected], halo_labels[selected] = prediction[:2]
        return labels.astype(int), halo_labels.astype(int)

    def metadata(self):
        return {
            "algorithm": "DADAPy ADP / PAk / 2NN",
            "branch": "cluster_predict_develop",
            "settings": self.settings.model_dump(),
            "n_clusters": self.n_clusters,
            "fit_frames": len(self.x),
            "intrinsic_dimension": float(self.data.intrinsic_dim),
            "prediction": "DADAPy predict_cluster_ADP; exact matches retain fitted labels",
            "halo": "DADAPy density-based halo (-1); full clusters define basins",
        }

    def save(self, path):
        # Numerical archive, never an executable pickle. All prediction state is preserved.
        np.savez_compressed(
            path,
            settings_json=json.dumps(self.settings.model_dump()),
            coordinates=self.x,
            fit_indices=self.fit_indices_,
            distances=self.data.distances,
            neighbor_indices=self.data.dist_indices,
            labels=self.data.cluster_assignment,
            halo=self.data.cluster_assignment_halo,
            centers=self.data.cluster_centers,
            log_den=self.data.log_den,
            log_den_err=self.data.log_den_err,
            intrinsic_dimension=self.data.intrinsic_dim,
        )

    @classmethod
    def load(cls, path):
        """Restore the fixed basin model for future trajectories without refitting."""
        from dadapy import Data

        with np.load(path, allow_pickle=False) as archive:
            model = cls(ClusteringConfig.model_validate_json(str(archive["settings_json"])))
            model.x = archive["coordinates"]
            model.fit_indices_ = archive["fit_indices"]
            model.maxk = archive["distances"].shape[1] - 1
            model.data = Data(coordinates=model.x, maxk=model.maxk, n_jobs=1)
            for key, field in (
                ("distances", "distances"),
                ("neighbor_indices", "dist_indices"),
                ("labels", "cluster_assignment"),
                ("halo", "cluster_assignment_halo"),
                ("centers", "cluster_centers"),
                ("log_den", "log_den"),
                ("log_den_err", "log_den_err"),
            ):
                setattr(model.data, field, archive[key])
            model.data.intrinsic_dim = float(archive["intrinsic_dimension"])
        model.n_clusters = len(model.data.cluster_centers)
        model.data.N_clusters = model.n_clusters
        model.data.metric = "euclidean"
        model.cluster_centers_ = model.x[model.data.cluster_centers]
        model.tree = cKDTree(model.x)
        model.labels_ = model.data.cluster_assignment.copy()
        return model
