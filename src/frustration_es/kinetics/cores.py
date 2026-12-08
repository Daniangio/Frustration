"""Discovery-only periodic density cores and explicit last-visited assignments.

Core-set discretization can reduce boundary recrossing artifacts, but this simple
estimator still requires lag and Chapman–Kolmogorov checks before kinetic use.
It is evaluation-only; angles and core labels never enter a frustration encoder.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def angular_distance(first, second):
    delta = (np.asarray(first) - np.asarray(second) + np.pi) % (2 * np.pi) - np.pi
    return np.linalg.norm(delta, axis=-1)


@dataclass
class PeriodicCoreModel:
    bins: int = 36
    smoothing_bins: float = 1.0
    min_separation_deg: float = 60
    relative_peak_height: float = 0.05
    radius_deg: float = 25
    max_cores: int = 4

    def fit(self, angles):
        angles = np.asarray(angles, dtype=float)
        if angles.ndim != 2 or angles.shape[1] != 2 or not np.isfinite(angles).all():
            raise ValueError("finite phi/psi array with two columns required")
        if (
            self.bins < 4
            or self.smoothing_bins <= 0
            or self.max_cores < 1
            or not 0 < self.relative_peak_height <= 1
            or not 0 < 2 * self.radius_deg < self.min_separation_deg <= 180
        ):
            raise ValueError("invalid density-core resolution, separation or radius")
        wrapped = (angles + np.pi) % (2 * np.pi) - np.pi
        histogram, edges, _ = np.histogram2d(
            *wrapped.T, bins=self.bins, range=[[-np.pi, np.pi], [-np.pi, np.pi]]
        )
        density = gaussian_filter(histogram, self.smoothing_bins, mode="wrap")
        peaks = np.argwhere(
            (density == maximum_filter(density, size=5, mode="wrap"))
            & (density >= self.relative_peak_height * density.max())
        )
        heights = density[peaks[:, 0], peaks[:, 1]]
        selected = []
        for index in np.argsort(-heights, kind="stable"):
            center = np.array([edges[peaks[index, k]] + np.pi / self.bins for k in range(2)])
            if all(
                angular_distance(center, previous) >= np.radians(self.min_separation_deg)
                for previous in selected
            ):
                selected.append(center)
            if len(selected) == self.max_cores:
                break
        if not selected:
            raise ValueError("no occupied density cores found")
        self.centers = np.asarray(selected)
        self.density = density
        return self

    def assign(self, angles):
        if not hasattr(self, "centers"):
            raise ValueError("fit density cores on discovery trajectories first")
        distances = angular_distance(np.asarray(angles)[:, None, :], self.centers[None, :, :])
        nearest = np.argmin(distances, axis=1)
        return np.where(np.min(distances, axis=1) <= np.radians(self.radius_deg), nearest, -1)

    def metadata(self):
        return {
            "centers_degrees": np.degrees(self.centers).tolist(),
            "radius_degrees": self.radius_deg,
            "bins": self.bins,
            "smoothing_bins": self.smoothing_bins,
            "minimum_peak_separation_degrees": self.min_separation_deg,
            "relative_peak_height": self.relative_peak_height,
            "assignment": "-1 outside cores; separate last-visited process for MSM diagnostics",
        }


def last_visited_core(membership):
    """Forward-fill observed core visits; pre-first-visit frames stay unassigned."""
    membership = np.asarray(membership, dtype=int)
    indices = np.maximum.accumulate(np.where(membership >= 0, np.arange(len(membership)), -1))
    result = np.full(len(membership), -1, dtype=int)
    valid = indices >= 0
    result[valid] = membership[indices[valid]]
    return result


def core_transition_counts(trajectories, n_cores, lag):
    if lag < 1:
        raise ValueError("lag must be positive")
    counts = np.zeros((n_cores, n_cores), dtype=int)
    for states in trajectories:
        states = np.asarray(states)
        source, target = states[:-lag], states[lag:]
        valid = (source >= 0) & (target >= 0)
        np.add.at(counts, (source[valid], target[valid]), 1)
    return counts


def committed_transition_events(membership):
    """Count switches between distinct observed cores; skip unassigned excursions."""
    visited = np.asarray(membership)
    visited = visited[visited >= 0]
    if len(visited) < 2:
        return 0
    return int(np.count_nonzero(np.diff(visited)))


def transition_path_frames(membership):
    """Completed inter-core excursions only; tails without both core visits are censored.

    Positive frames are outside all cores between the last source-core frame and
    the first different target-core entry. Same-core excursions are eligible
    negatives. Intended exclusively for independent reference analysis.
    """
    membership = np.asarray(membership)
    positive, eligible = np.zeros(len(membership), bool), np.zeros(len(membership), bool)
    visits = np.flatnonzero(membership >= 0)
    if not len(visits):
        return positive, eligible
    eligible[visits[0] : visits[-1] + 1] = True
    previous = visits[0]
    for frame in visits[1:]:
        if membership[frame] != membership[previous]:
            positive[previous + 1 : frame] = True
        previous = frame
    return positive, eligible


def slow_core_partition(transition):
    """Exploratory split from the slowest nontrivial real right eigenvector.

    Split midway between its extremes and orient so core zero maps to basin zero.
    This transparent coarse-graining is not a validated metastability guarantee.
    """
    transition = np.asarray(transition)
    if not np.isfinite(transition).all() or not np.allclose(transition.sum(axis=1), 1):
        raise ValueError("finite row-stochastic matrix required")
    eigenvalues, vectors = np.linalg.eig(transition)
    indices = [
        i
        for i, value in enumerate(eigenvalues)
        if abs(value.imag) < 1e-8 and 0 < value.real < 1 - 1e-8
    ]
    if not indices:
        raise ValueError("no identifiable nontrivial slow mode")
    index = max(indices, key=lambda i: eigenvalues[i].real)
    vector = vectors[:, index].real
    partition = (vector > (vector.min() + vector.max()) / 2).astype(int)
    if partition[0] != 0:
        partition = 1 - partition
    return partition, float(eigenvalues[index].real)


def first_passages(membership, times_ps, source, target):
    """Nonoverlapping source-entry→target-entry durations with final right censoring.

    Starts are first core entries, not equilibrium-conditioned configurations;
    these samples do not by themselves identify equilibrium basin MFPTs.
    """
    membership, times = np.asarray(membership), np.asarray(times_ps)
    if source == target or len(times) != len(membership) or np.any(np.diff(times) <= 0):
        raise ValueError("disjoint cores and matching increasing times required")
    durations, observed = [], []
    cursor = 0
    while cursor < len(membership):
        starts = np.flatnonzero(membership[cursor:] == source)
        if not len(starts):
            break
        start = cursor + starts[0]
        targets = np.flatnonzero(membership[start + 1 :] == target)
        if not len(targets):
            durations.append(float(times[-1] - times[start]))
            observed.append(False)
            break
        stop = start + 1 + targets[0]
        durations.append(float(times[stop] - times[start]))
        observed.append(True)
        cursor = stop + 1
    return np.asarray(durations), np.asarray(observed, dtype=bool)


def restricted_mean_passage(durations, observed, cutoff_ps):
    """Kaplan–Meier survival area up to a fixed, data-supported cutoff.

    End-of-trajectory censorship is retained. This estimates a restricted mean,
    not an extrapolated full MFPT. Correlated passages require trajectory resampling.
    """
    durations, observed = np.asarray(durations, dtype=float), np.asarray(observed, dtype=bool)
    if (
        not len(durations)
        or len(durations) != len(observed)
        or not np.isfinite(durations).all()
        or np.any(durations < 0)
        or cutoff_ps <= 0
        or cutoff_ps > durations.max()
    ):
        raise ValueError("cutoff must be positive and within observed follow-up support")
    survival, area, previous = 1.0, 0.0, 0.0
    for time in np.unique(durations[durations <= cutoff_ps]):
        area += survival * (time - previous)
        at_risk = np.count_nonzero(durations >= time)
        events = np.count_nonzero((durations == time) & observed)
        survival *= 1 - events / at_risk
        previous = time
    return float(area + survival * (cutoff_ps - previous))
