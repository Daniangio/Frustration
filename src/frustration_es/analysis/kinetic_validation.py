"""Independent core-set kinetics and local-null checks, excluding held-out data."""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from frustration_es.analysis.pipeline import METRICS
from frustration_es.analysis.screening import safe_spearman
from frustration_es.config import load_config
from frustration_es.frustration.local_dynamics import LocalGaussianDynamicsNull
from frustration_es.frustration.local_null import LocalCovarianceNull
from frustration_es.kinetics.cores import (
    committed_transition_events,
    core_transition_counts,
    first_passages,
    restricted_mean_passage,
    transition_path_frames,
)
from frustration_es.kinetics.msm import estimate_msm, implied_timescales
from frustration_es.provenance import versions, write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KineticValidationConfig:
    lags_ps: tuple[float, ...] = (1, 5, 10, 20, 50, 100)
    passage_cutoff_ps: float = 200
    local_null_samples: int = 256
    screened_horizons_ps: tuple[float, ...] = (1, 2)
    evaluation_spacing_ps: float = 10
    minimum_reference_visits: int = 20
    seed: int = 719

    def __post_init__(self):
        if (
            not self.lags_ps
            or any(not np.isfinite(lag) or lag <= 0 for lag in self.lags_ps)
            or not self.screened_horizons_ps
            or any(not np.isfinite(h) or h <= 0 for h in self.screened_horizons_ps)
            or self.passage_cutoff_ps <= 0
            or self.evaluation_spacing_ps <= 0
            or self.local_null_samples < 32
            or self.minimum_reference_visits < 1
        ):
            raise ValueError("invalid validation lags, horizons, counts or null settings")


def _normalize(counts):
    result = np.full(counts.shape, np.nan, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    np.divide(counts, totals, out=result, where=totals > 0)
    return result


def _ck_error(predicted, observed_counts):
    observed = _normalize(observed_counts)
    valid = np.isfinite(observed).all(axis=1)
    weights = observed_counts.sum(axis=1)[valid]
    if not len(weights) or not weights.sum():
        return None
    return float(
        np.average(np.abs(predicted[valid] - observed[valid]).sum(axis=1), weights=weights)
    )


def validate_kinetics(campaign: Path, output: Path, settings=KineticValidationConfig()):
    groups = json.loads((campaign / "reference_campaign.json").read_text())["groups"]
    train = [Path(path).resolve() for path in groups["discovery"]]
    validation = [Path(path).resolve() for path in groups["validation"]]
    test = {Path(path).resolve() for path in groups["test"]}
    if (
        not train
        or not validation
        or set(train) & set(validation)
        or (set(train) | set(validation)) & test
    ):
        raise ValueError("disjoint, nonempty discovery/validation groups are required")
    relevant = train + validation
    configs = {run: load_config(run / "config.yaml") for run in relevant}
    reference_config = configs[train[0]]
    if any(
        h not in reference_config.frustration.horizons_ps for h in settings.screened_horizons_ps
    ):
        raise ValueError("requested horizons are missing from configured labels")
    for run, config in configs.items():
        if (
            config.system != reference_config.system
            or config.features != reference_config.features
            or config.frustration != reference_config.frustration
            or config.clustering != reference_config.clustering
            or config.alignment != reference_config.alignment
        ):
            raise ValueError(f"incompatible reference configurations in {run}")
        for field in ("temperature_K", "pressure_bar", "timestep_fs", "friction_per_ps"):
            if getattr(config.simulation, field) != getattr(reference_config.simulation, field):
                raise ValueError(f"incompatible physical parameter {field}")
    output.mkdir(parents=True, exist_ok=False)
    from frustration_es.kinetics.reference import campaign_basins

    basins, frames, clustering_features = campaign_basins(
        train, validation, reference_config, output
    )
    dt = float(np.median(np.diff(frames[train[0]].time_ps)))
    if any(not np.allclose(np.diff(table.time_ps), dt) for table in frames.values()):
        raise ValueError("matching uniform saved intervals required")
    if any(lag <= 0 or not np.isclose(lag / dt, round(lag / dt)) for lag in settings.lags_ps):
        raise ValueError("kinetic lags must be complete positive saved intervals")
    write_json(output / "config.json", asdict(settings))
    write_json(output / "software_versions.json", versions())
    # Full density-peak clusters define the kinetic basins. ADP halo is only
    # used to identify excursions between these same basins for path diagnostics.
    membership = {run: table.state.to_numpy() for run, table in frames.items()}
    core_membership = {run: table.core.to_numpy() for run, table in frames.items()}
    committed = membership
    n_cores = basins.n_clusters
    write_json(output / "core_model.json", {**basins.metadata(), "fit_runs": list(map(str, train))})
    rows, lag_rows = [], []
    for run in relevant:
        states = membership[run]
        rows.append(
            {
                "run": str(run),
                "role": "discovery" if run in train else "validation",
                "core_changes": committed_transition_events(states),
                "fraction_outside_cores": float(np.mean(states < 0)),
                "visited_cores": len(np.unique(states[states >= 0])),
                "counts": np.bincount(states[states >= 0], minlength=n_cores).tolist(),
            }
        )
    write_json(output / "core_coverage.json", rows)
    for lag_ps in settings.lags_ps:
        lag = round(lag_ps / dt)
        train_counts = core_transition_counts([committed[run] for run in train], n_cores, lag)
        row = {"lag_ps": lag_ps}
        try:
            active, transition = estimate_msm(train_counts)
        except ValueError as exc:
            lag_rows.append({**row, "unavailable": str(exc)})
            continue
        row["active_cores"] = active.tolist()
        row["implied_timescales_ps"] = implied_timescales(transition, lag_ps)
        doubled = core_transition_counts([committed[run] for run in train], n_cores, 2 * lag)
        row["discovery_ck_weighted_row_l1"] = _ck_error(
            transition @ transition, doubled[np.ix_(active, active)]
        )
        val_counts = core_transition_counts(
            [committed[run] for run in validation], n_cores, 2 * lag
        )
        row["validation_ck_weighted_row_l1"] = _ck_error(
            transition @ transition, val_counts[np.ix_(active, active)]
        )
        jackknife = []
        for excluded in train:
            kept = [committed[run] for run in train if run != excluded]
            try:
                _, reduced = estimate_msm(core_transition_counts(kept, n_cores, lag))
                times = implied_timescales(reduced, lag_ps)
                jackknife.append(times[0] if times else None)
            except ValueError:
                jackknife.append(None)
        row["leave_one_discovery_run_out_slowest_ps"] = jackknife
        lag_rows.append(row)
        np.savez(
            output / f"core_msm_lag_{lag_ps:g}ps.npz",
            counts=train_counts,
            active=active,
            transition=transition,
        )
    write_json(output / "lag_diagnostics.json", lag_rows)
    passages = []
    for source in range(n_cores):
        for target in range(n_cores):
            if source == target:
                continue
            durations, observed = [], []
            for run in train:
                d, e = first_passages(
                    membership[run], frames[run].time_ps.to_numpy(), source, target
                )
                durations.extend(d)
                observed.extend(e)
            row = {
                "source": source,
                "target": target,
                "observed_passages": int(np.sum(observed)),
                "right_censored_passages": int(len(observed) - np.sum(observed)),
                "cutoff_ps": settings.passage_cutoff_ps,
            }
            try:
                row["restricted_mean_passage_ps"] = restricted_mean_passage(
                    durations, observed, settings.passage_cutoff_ps
                )
            except ValueError:
                row["restricted_mean_passage_ps"] = None
            passages.append(row)
    write_json(output / "restricted_passages.json", passages)
    # Learn a high-dimensional neighborhood estimate of completed transition-path
    # occupancy. No angle grid, geometric radius, or extra macro-basin split.
    from scipy.spatial import cKDTree

    reference_x, reference_y = [], []
    for run in train:
        path, eligible = transition_path_frames(core_membership[run])
        reference_x.append(clustering_features[run][eligible])
        reference_y.append(path[eligible].astype(float))
    reference_x = np.concatenate(reference_x)
    reference_y = np.concatenate(reference_y)
    targets = {run: np.full(len(frames[run]), np.nan) for run in relevant}
    if (
        basins.n_clusters > 1
        and reference_y.sum() > 0
        and len(reference_x) >= settings.minimum_reference_visits
    ):
        tree = cKDTree(reference_x)
        k = min(max(20, settings.minimum_reference_visits), len(reference_x))
        for run in validation:
            _, neighbors = tree.query(clustering_features[run], k=k)
            targets[run] = reference_y[neighbors].mean(axis=1)
    np.savez(
        output / "independent_transition_path_reference.npz",
        coordinates=reference_x,
        path_indicator=reference_y,
    )
    write_json(
        output / "transition_path_reference.json",
        {
            "basins": "ADP clusters; ADP halo supplies between-basin excursions",
            "estimator": "mean path indicator of nearest discovery-only feature neighbors",
            "eligible_discovery_frames": len(reference_y),
            "transition_path_frames": int(reference_y.sum()),
            "limitation": "Undefined with insufficient eligible frames; a single cluster has no inter-basin path target.",
        },
    )
    features = {}
    for run in relevant:
        with h5py.File(run / "features.h5") as handle:
            features[run] = handle["features"][:]
    fitting = {
        "grouping_trajectories": [clustering_features[r] for r in train],
        "clustering": basins,
    }
    local_null = LocalCovarianceNull(seed=settings.seed).fit(
        [features[r] for r in train], **fitting
    )
    local_dynamics = LocalGaussianDynamicsNull(seed=settings.seed).fit(
        [features[r] for r in train], **fitting
    )
    write_json(
        output / "local_dynamics_null.json",
        {**local_dynamics.metadata(), "fit_runs": list(map(str, train))},
    )
    np.savez(
        output / "local_dynamics_coefficients.npz",
        centers=local_dynamics.centers_,
        flows=np.array(local_dynamics.flows),
        offsets=np.array(local_dynamics.offsets),
        noise_roots=np.array(local_dynamics.noise_roots),
    )
    write_json(
        output / "local_null.json", {**local_null.metadata(), "fit_runs": list(map(str, train))}
    )
    score_rows, samples = [], []
    for run in validation:
        labels = pd.read_parquet(run / "labels.parquet")
        for (name, horizon), group in labels.groupby(["metric", "horizon_ps"]):
            if horizon not in settings.screened_horizons_ps:
                continue
            sample = group.iloc[
                :: max(1, round(max(horizon, settings.evaluation_spacing_ps) / dt))
            ].copy()
            indices = sample.frame_index.to_numpy()
            result = local_null.score(
                features[run][indices],
                sample.raw_score.to_numpy(),
                METRICS[name](),
                round(horizon / dt),
                settings.local_null_samples,
                grouping_features=clustering_features[run][indices],
            )
            target = targets[run][indices]
            dynamics_result = local_dynamics.score(
                features[run][indices],
                sample.raw_score.to_numpy(),
                METRICS[name](),
                round(horizon / dt),
                settings.local_null_samples,
                grouping_features=clustering_features[run][indices],
            )
            sample["local_z_score"] = result["z_score"]
            sample["dynamics_z_score"] = dynamics_result["z_score"]
            sample["outside_training_support"] = result["outside_99pct_training_radius"]
            sample["independent_path_probability"] = target
            sample["run"] = str(run)
            samples.append(sample)
            score_rows.append(
                {
                    "run": str(run),
                    "metric": name,
                    "horizon_ps": horizon,
                    "anchors": len(sample),
                    "reference_coverage": float(np.isfinite(target).mean()),
                    "outside_training_support_fraction": float(
                        sample.outside_training_support.mean()
                    ),
                    "raw_rho_transition_path": safe_spearman(sample.raw_score, target),
                    "local_z_rho_transition_path": safe_spearman(sample.local_z_score, target),
                    "dynamics_z_rho_transition_path": safe_spearman(
                        sample.dynamics_z_score, target
                    ),
                    "local_z_rho_density": safe_spearman(
                        sample.local_z_score, sample.local_density
                    ),
                    "local_z_rho_path_length": safe_spearman(
                        sample.local_z_score, sample.path_length
                    ),
                    "mean_local_z_score": float(sample.local_z_score.mean()),
                    "mean_dynamics_z_score": float(sample.dynamics_z_score.mean()),
                }
            )
    pd.DataFrame(score_rows).to_csv(output / "local_null_validation.csv", index=False)
    from frustration_es.analysis.uncertainty import trajectory_mean_interval

    intervals = []
    score_table = pd.DataFrame(score_rows)
    for (metric, horizon), table in score_table.groupby(["metric", "horizon_ps"]):
        for field in (
            "raw_rho_transition_path",
            "local_z_rho_transition_path",
            "dynamics_z_rho_transition_path",
        ):
            values = table[field].to_numpy(dtype=float)
            if np.isfinite(values).all() and len(values) == len(validation):
                estimate = trajectory_mean_interval(values, seed=settings.seed)
            else:
                estimate = {
                    "interval": None,
                    "limitation": "At least one replica statistic is undefined; none discarded.",
                }
            intervals.append(
                {"metric": metric, "horizon_ps": horizon, "statistic": field, **estimate}
            )
    write_json(output / "trajectory_bootstrap.json", intervals)
    if samples:
        pd.concat(samples, ignore_index=True).to_parquet(
            output / "validation_anchors.parquet", index=False
        )
    write_json(
        output / "summary.json",
        {
            "discovery_runs": list(map(str, train)),
            "validation_runs": list(map(str, validation)),
            "excluded_test_runs": groups["test"],
            "n_cores": n_cores,
            "status": "diagnostic_only_no_automatic_scientific_gate",
            "limitations": [
                "Density cores and lag diagnostics need independent robustness checks.",
                "Core changes are not statistically independent transitions.",
                "Entry-conditioned restricted passages are not equilibrium MFPTs.",
                "Local Gaussian nulls do not preserve molecular confinement.",
                "Only a few independent trajectories; no precise confidence claim.",
            ],
        },
    )
    _plot_validation(basins, frames, train, lag_rows, score_rows, output)
    logger.info("Validated reference diagnostics in %s; held-out test data excluded", output)
    return output


def _plot_validation(basins, frames, train, lag_rows, score_rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from frustration_es.plotting.basins import plot_basin_projection

    plot_basin_projection(frames, output)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    labels = np.concatenate([frames[run].state.to_numpy() for run in train])
    counts = np.bincount(labels, minlength=basins.n_clusters)
    axes[0].bar(np.arange(len(counts)), counts / counts.sum())
    axes[0].set(
        xlabel="Density-peak basin",
        ylabel="Fraction of frames",
        title="Discovery-only high-dimensional clusters",
    )
    for mode in range(3):
        points = [
            (row["lag_ps"], row["implied_timescales_ps"][mode])
            for row in lag_rows
            if len(row.get("implied_timescales_ps", [])) > mode
        ]
        if points:
            axes[1].plot(*zip(*points), "o-", label=f"Mode {mode + 1}")
    axes[1].set(
        xlabel="Lag (ps)", ylabel="Implied timescale (ps)", title="Density-peak basin process"
    )
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend()
    for role in ("discovery", "validation"):
        points = [(row["lag_ps"], row.get(f"{role}_ck_weighted_row_l1")) for row in lag_rows]
        points = [(x, y) for x, y in points if y is not None]
        if points:
            axes[2].plot(*zip(*points), "o-", label=role)
    axes[2].set(
        xlabel="Base lag (ps)",
        ylabel="Weighted row L1 discrepancy",
        title="P(tau)^2 vs observed P(2 tau)",
    )
    if axes[2].get_legend_handles_labels()[0]:
        axes[2].legend()
    fig.savefig(output / "core_kinetic_diagnostics.png", dpi=160)
    plt.close(fig)
