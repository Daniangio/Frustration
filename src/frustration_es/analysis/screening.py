"""Exploratory validation across trajectories, with a permanently excluded test group.

Independent coarse-grid escape probabilities are diagnostics of local persistence,
not validated metastable MFPTs or transition-state labels. This module never
promotes a positive result to a scientific go/no-go pass automatically.
"""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from frustration_es.analysis.physical import physical_diagnostics
from frustration_es.kinetics.msm import estimate_msm, implied_timescales, transition_counts
from frustration_es.provenance import versions, write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScreeningConfig:
    primary_metric: str = "path"
    primary_horizon_ps: float = 1.0
    primary_reference_lag_ps: float = 10.0
    reference_lags_ps: tuple[float, ...] = (1.0, 5.0, 10.0)
    min_reference_anchors: int = 20
    min_reference_exits: int = 5
    conditional_shuffles: int = 500
    density_bins: int = 5
    seed: int = 719

    def __post_init__(self):
        if (
            self.primary_horizon_ps <= 0
            or self.primary_reference_lag_ps not in self.reference_lags_ps
            or not self.reference_lags_ps
            or any(not np.isfinite(lag) or lag <= 0 for lag in self.reference_lags_ps)
            or self.min_reference_anchors < 1
            or self.min_reference_exits < 1
            or self.conditional_shuffles < 1
            or self.density_bins < 1
        ):
            raise ValueError("invalid screening horizons, reference counts or shuffle settings")


def escape_reference(trajectories, n_states, lag_frames, min_anchors=20, min_exits=5):
    """Independent q_i=P(s[t+lag]!=i | s[t]=i), estimated within each run.

    lag/q_i is a geometric persistence proxy. Real MFPTs require validated
    metastable definitions and Markovianity; censored/unobserved states stay NaN.
    """
    counts = transition_counts(trajectories, n_states, lag_frames)
    anchors = counts.sum(axis=1)
    exits = anchors - np.diag(counts)
    valid = (anchors >= min_anchors) & (exits >= min_exits)
    probability = np.full(n_states, np.nan)
    np.divide(exits, anchors, out=probability, where=valid)
    return counts, probability


def safe_spearman(first, second):
    first, second = np.asarray(first), np.asarray(second)
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 5 or np.ptp(first[valid]) == 0 or np.ptp(second[valid]) == 0:
        return None
    result = float(spearmanr(first[valid], second[valid]).statistic)
    return result if np.isfinite(result) else None


def density_conditioned_shuffle(scores, target, density, *, bins=5, repeats=500, seed=0):
    """Descriptive conditional shuffle control; no independence-based p-value.

    Preserve within-density-bin score distributions. This destroys temporal
    structure, so its percentiles are NOT confidence intervals or significance tests.
    """
    scores, target, density = map(np.asarray, (scores, target, density))
    finite = np.isfinite(scores) & np.isfinite(target) & np.isfinite(density)
    scores, target, density = scores[finite], target[finite], density[finite]
    if len(scores) < 5:
        return {"shuffle_mean_rho": None, "shuffle_p05_rho": None, "shuffle_p95_rho": None}
    edges = np.unique(np.quantile(density, np.linspace(0, 1, bins + 1)))
    assignments = np.searchsorted(edges[1:-1], density, side="right")
    indices = [np.flatnonzero(assignments == value) for value in np.unique(assignments)]
    rng = np.random.default_rng(seed)
    correlations = []
    for _ in range(repeats):
        shuffled = scores.copy()
        for group in indices:
            shuffled[group] = rng.permutation(shuffled[group])
        correlation = safe_spearman(shuffled, target)
        if correlation is not None:
            correlations.append(correlation)
    return {
        "shuffle_mean_rho": float(np.mean(correlations)) if correlations else None,
        "shuffle_p05_rho": float(np.quantile(correlations, 0.05)) if correlations else None,
        "shuffle_p95_rho": float(np.quantile(correlations, 0.95)) if correlations else None,
    }


def assess_reference_campaign(campaign: Path, output: Path, settings=ScreeningConfig()):
    manifest = json.loads((campaign / "reference_campaign.json").read_text())
    groups = manifest["groups"]
    discovery = [Path(path).resolve() for path in groups["discovery"]]
    validation = [Path(path).resolve() for path in groups["validation"]]
    if set(discovery) & set(validation) or (set(discovery) | set(validation)) & {
        Path(path).resolve() for path in groups["test"]
    }:
        raise ValueError("reference campaign groups overlap")
    if not discovery or not validation:
        raise ValueError("nonempty discovery and validation groups required")
    # No test file is opened, including its labels, features or reference angles.
    relevant = discovery + validation
    references = {run: pd.read_parquet(run / "reference_frames.parquet") for run in relevant}
    configs = {run: json.loads((run / "system_metadata.json").read_text()) for run in relevant}
    if len({meta["topology_sha256"] for meta in configs.values()}) != 1:
        raise ValueError("screened trajectories must share one topology")
    from frustration_es.config import load_config

    experiment = load_config(discovery[0] / "config.yaml")
    n_states = experiment.kinetics.bins_per_angle**2
    dt = float(np.median(np.diff(references[discovery[0]].time_ps)))
    for run in relevant:
        other = load_config(run / "config.yaml")
        if (
            other.system != experiment.system
            or other.features != experiment.features
            or other.kinetics.bins_per_angle != experiment.kinetics.bins_per_angle
            or other.frustration != experiment.frustration
        ):
            raise ValueError("screened system/representation/null configurations differ")
        for field in ("temperature_K", "pressure_bar", "timestep_fs", "friction_per_ps"):
            if getattr(other.simulation, field) != getattr(experiment.simulation, field):
                raise ValueError(f"screened simulation parameter differs: {field}")
        intervals = np.diff(references[run].time_ps)
        if not np.allclose(intervals, dt):
            raise ValueError("screening requires a common uniform saved interval")
    if settings.primary_horizon_ps not in experiment.frustration.horizons_ps:
        raise ValueError("primary horizon is absent from configured labels")
    if settings.primary_metric not in experiment.frustration.metrics:
        raise ValueError("primary metric is absent from configured labels")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "screening_config.json", asdict(settings))
    write_json(output / "software_versions.json", versions())
    train_states = [references[run].state.to_numpy() for run in discovery]
    train_population = np.bincount(np.concatenate(train_states), minlength=n_states)
    train_population = train_population / train_population.sum()
    physical, population_rows = {}, []
    for run in relevant:
        physical[str(run)] = physical_diagnostics(run)
        states = references[run].state.to_numpy()
        population = np.bincount(states, minlength=n_states) / len(states)
        first, second = np.array_split(states, 2)
        halves = [np.bincount(part, minlength=n_states) / len(part) for part in (first, second)]
        population_rows.append(
            {
                "run": str(run),
                "role": "discovery" if run in discovery else "validation",
                "visited_grid_cells": int(np.count_nonzero(population)),
                "js_to_discovery_population": float(
                    jensenshannon(population, train_population) ** 2
                ),
                "js_between_halves": float(jensenshannon(*halves) ** 2),
            }
        )
    pd.DataFrame(population_rows).to_csv(output / "population_diagnostics.csv", index=False)
    write_json(output / "physical_metrics.json", physical)
    kinetic, records = {}, []
    labels = {run: pd.read_parquet(run / "labels.parquet") for run in validation}
    from frustration_es.analysis.pipeline import METRICS
    from frustration_es.frustration.null_models import CovarianceGaussianNull

    feature_trajectories = []
    for run in discovery:
        with h5py.File(run / "features.h5") as handle:
            feature_trajectories.append(handle["features"][:])
    covariance_null = CovarianceGaussianNull(seed=settings.seed).fit(feature_trajectories)
    write_json(
        output / "covariance_null.json",
        {
            "fit_runs": list(map(str, discovery)),
            "rank": covariance_null.rank,
            "lag_one_correlation": covariance_null.correlation,
            "covariance": covariance_null.covariance.tolist(),
            "limitation": "Global covariance control; not local diffusion or nonlinear-manifold calibrated.",
        },
    )
    null_rows = []
    for name in experiment.frustration.metrics:
        for horizon in experiment.frustration.horizons_ps:
            mean, std = covariance_null.calibrate(
                METRICS[name](),
                round(horizon / dt),
                len(covariance_null.root),
                experiment.frustration.null_samples,
            )
            for run in validation:
                group = labels[run][
                    (labels[run].metric == name) & (labels[run].horizon_ps == horizon)
                ]
                null_rows.append(
                    {
                        "run": str(run),
                        "metric": name,
                        "horizon_ps": horizon,
                        "isotropic_mean_z": float(group.z_score.mean()),
                        "covariance_mean_z": float(((group.raw_score - mean) / std).mean()),
                        "covariance_null_mean": mean,
                        "covariance_null_std": std,
                    }
                )
    pd.DataFrame(null_rows).to_csv(output / "null_sensitivity.csv", index=False)
    for lag_ps in settings.reference_lags_ps:
        ratio = lag_ps / dt
        if not np.isclose(ratio, round(ratio)) or round(ratio) < 1:
            raise ValueError("reference lag must be a positive integer saved interval")
        lag = round(ratio)
        counts, exit_probability = escape_reference(
            train_states,
            n_states,
            lag,
            settings.min_reference_anchors,
            settings.min_reference_exits,
        )
        persistence_proxy = lag_ps / exit_probability
        result = {"covered_reference_cells": int(np.isfinite(exit_probability).sum())}
        try:
            active, transition = estimate_msm(counts)
            result.update(
                active_states=active.tolist(),
                implied_timescales_ps=implied_timescales(transition, lag_ps)[:5],
            )
        except ValueError as exc:
            result["unavailable"] = str(exc)
        kinetic[str(lag_ps)] = result
        np.savez(
            output / f"discovery_reference_lag_{lag_ps:g}ps.npz",
            counts=counts,
            exit_probability=exit_probability,
            population=train_population,
        )
        for run in validation:
            table = labels[run].merge(references[run][["frame_index", "state"]], on="frame_index")
            for (metric, horizon), group in table.groupby(["metric", "horizon_ps"]):
                spacing = max(lag, round(horizon / dt))
                sample = group.iloc[::spacing].copy()
                target = persistence_proxy[sample.state.to_numpy()]
                finite = np.isfinite(target) & np.isfinite(sample.z_score.to_numpy())
                sample = sample.loc[finite]
                target = target[finite]
                rho = safe_spearman(sample.z_score, target)
                record = {
                    "run": str(run),
                    "metric": metric,
                    "horizon_ps": horizon,
                    "reference_lag_ps": lag_ps,
                    "anchors": len(sample),
                    "reference_coverage": float(finite.mean()) if len(finite) else 0,
                    "rho_persistence_proxy": rho,
                    "rho_path_length": safe_spearman(sample.raw_score, sample.path_length),
                    "rho_local_density": safe_spearman(sample.raw_score, sample.local_density),
                    "primary": metric == settings.primary_metric
                    and horizon == settings.primary_horizon_ps
                    and lag_ps == settings.primary_reference_lag_ps,
                }
                record.update(
                    density_conditioned_shuffle(
                        sample.z_score.to_numpy(),
                        target,
                        sample.local_density.to_numpy(),
                        bins=settings.density_bins,
                        repeats=settings.conditional_shuffles,
                        seed=settings.seed,
                    )
                )
                records.append(record)
    screening = pd.DataFrame(records)
    screening.to_csv(output / "validation_screening.csv", index=False)
    write_json(output / "kinetic_diagnostics.json", kinetic)
    summary = {
        "status": "exploratory_only",
        "discovery_runs": list(map(str, discovery)),
        "validation_runs": list(map(str, validation)),
        "excluded_test_runs": groups["test"],
        "primary": {
            "metric": settings.primary_metric,
            "horizon_ps": settings.primary_horizon_ps,
            "reference_lag_ps": settings.primary_reference_lag_ps,
        },
        "total_analyzed_production_ps": sum(item["duration_ps"] for item in physical.values()),
        "limitations": [
            "Coarse grid persistence is not a bottleneck or metastable MFPT.",
            "Shuffle percentiles are descriptive, not confidence intervals.",
            f"Validation seeds: {len(validation)}; no scientific gate passes automatically.",
        ],
    }
    write_json(output / "summary.json", summary)
    _plot_assessment(references, discovery, validation, screening, kinetic, output, settings)
    logger.info("Wrote independent screening to %s; test data excluded", output)
    return summary


def _plot_assessment(references, discovery, validation, screening, kinetic, output, settings):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total = len(discovery) + len(validation)
    columns = min(5, total)
    rows = (total + columns - 1) // columns
    fig, grid = plt.subplots(
        rows,
        columns,
        figsize=(3.2 * columns, 3.5 * rows),
        constrained_layout=True,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = grid.ravel()
    maximum = max(
        np.histogram2d(
            np.degrees(references[run].phi),
            np.degrees(references[run].psi),
            bins=36,
            range=[[-180, 180], [-180, 180]],
        )[0].max()
        / len(references[run])
        for run in discovery + validation
    )
    for axis, run in zip(axes, discovery + validation):
        table = references[run]
        histogram = axis.hist2d(
            np.degrees(table.phi),
            np.degrees(table.psi),
            bins=36,
            range=[[-180, 180], [-180, 180]],
            cmap="magma",
            weights=np.full(len(table), 1 / len(table)),
            vmin=0,
            vmax=maximum,
        )
        duration = table.time_ps.iloc[-1] - table.time_ps.iloc[0]
        axis.set(title=f"{run.name}\n{duration:g} ps", xlabel="phi (degrees)")
    for axis in axes[::columns]:
        axis.set_ylabel("psi (degrees)")
    for axis in axes[total:]:
        axis.set_visible(False)
    fig.colorbar(histogram[3], ax=list(axes[:total]), label="Fraction of saved frames per cell")
    fig.suptitle("Independent unbiased runs: empirical occupancy")
    fig.savefig(output / "occupancy.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for (run, metric), table in screening.groupby(["run", "metric"]):
        table = table[table.reference_lag_ps == settings.primary_reference_lag_ps]
        axes[0].plot(
            table.horizon_ps, table.rho_persistence_proxy, "o-", label=f"{Path(run).name}, {metric}"
        )
    axes[0].set(
        xscale="log",
        xlabel="Frustration horizon (ps)",
        ylabel="Spearman rho vs independent persistence proxy",
    )
    axes[0].axhline(0, color="black", lw=0.5)
    axes[0].legend(fontsize=7)
    for mode in range(3):
        points = [
            (float(lag), row["implied_timescales_ps"][mode])
            for lag, row in kinetic.items()
            if len(row.get("implied_timescales_ps", [])) > mode
        ]
        if points:
            axes[1].plot(*zip(*points), "o-", label=f"Mode {mode + 1}")
    axes[1].set(xlabel="Reference lag (ps)", ylabel="Pooled discovery implied timescale (ps)")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend()
    fig.savefig(output / "independent_screening.png", dpi=160)
    plt.close(fig)
