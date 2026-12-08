"""Frozen target-free proposals, followed by independent directional evaluation."""

import hashlib
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from frustration_es.analysis.committor_validation import pretransition_prefix
from frustration_es.analysis.route_analysis import direction_routes
from frustration_es.analysis.screening import safe_spearman
from frustration_es.analysis.uncertainty import trajectory_mean_interval
from frustration_es.config import load_config
from frustration_es.directional.candidates import GENERATORS
from frustration_es.directional.local_dynamics import LocalDynamics
from frustration_es.provenance import file_hash, versions, write_json

logger = logging.getLogger(__name__)


def campaign_inputs(campaign, config):
    groups = json.loads((campaign / "reference_campaign.json").read_text())["groups"]
    roles = {
        role: [Path(p).resolve() for p in groups[role]]
        for role in ("discovery", "validation", "test")
    }
    train, validation, test = map(set, roles.values())
    if not train or not validation or train & validation or (train | validation) & test:
        raise ValueError("nonempty disjoint discovery/validation groups required")
    if config.features.representation != "aligned_cartesian":
        raise ValueError("signed directions require aligned Cartesian metric features")
    values, times = {}, {}
    for run in roles["discovery"] + roles["validation"]:
        old = load_config(run / "config.yaml")
        if (
            old.features != config.features
            or old.alignment != config.alignment
            or old.system != config.system
        ):
            raise ValueError(f"incompatible directional representation/system: {run}")
        with h5py.File(run / "features.h5") as h:
            if h.attrs["representation"] != "aligned_cartesian":
                raise ValueError("distance-only cache cannot define signed Cartesian directions")
            values[run], times[run] = h["features"][:], h["time_ps"][:]
    dt = float(np.median(np.diff(times[roles["discovery"][0]])))
    if any(not np.allclose(np.diff(t), dt) for t in times.values()):
        raise ValueError("common uniform saved intervals required")
    return roles, values, times, dt


def reference_tables(reference, roles):
    meta = json.loads((reference / "density_peak_model.json").read_text())
    if (
        list(map(Path, meta["fit_runs"])) != roles["discovery"]
        or list(map(Path, meta["validation_runs"])) != roles["validation"]
    ):
        raise ValueError("independent reference runs differ from directional campaign")
    return {
        run: pd.read_parquet(reference / f"basin_frames_{i:03d}.parquet")
        for i, run in enumerate(roles["discovery"] + roles["validation"])
    }


def run_directional(campaign, reference, config, output, *, blind=False):
    """D1: proxies are retrospective directional benchmarks, never a committor claim."""
    if not config.directional.enabled:
        raise ValueError("enable directional analysis in the configuration")
    roles, values, times, dt = campaign_inputs(campaign, config)
    settings = config.directional
    for interval in [
        *settings.history_ps,
        settings.evaluation_horizon_ps,
        settings.anchor_spacing_ps,
    ]:
        if interval < dt or not np.isclose(interval / dt, round(interval / dt)):
            raise ValueError(
                "directional histories/horizons/spacing must be complete saved intervals"
            )
    output.mkdir(parents=True, exist_ok=False)
    # In blind mode, only the external split constructor sees discovery states.
    refs = reference_tables(reference, roles) if blind else None
    prefix = {
        r: pretransition_prefix(refs[r].state.to_numpy()) if blind else len(values[r])
        for r in roles["discovery"]
    }
    with threadpool_limits(limits=1):
        model = LocalDynamics(settings, dt).fit(
            [values[r][: prefix[r]] for r in roles["discovery"]]
        )
        model.save(output / "local_dynamics_models.npz")
        write_json(
            output / "local_dynamics_models.json",
            {
                "kind": "discovery kNN affine drift and shrinkage covariance/diffusion",
                "fit_runs": list(map(str, roles["discovery"])),
                "prefix_frames": {str(k): v for k, v in prefix.items()},
                "support_radius99_nm": model.radius99,
                "neighbors": model.k,
                "shrinkage": settings.shrinkage,
                "blind": blind,
                "split_policy": "before first ADP basin departure"
                if blind
                else "whole discovery trajectories",
            },
        )
        rows, vectors = [], []
        history = max(round(h / dt) for h in settings.history_ps)
        horizon = round(settings.evaluation_horizon_ps / dt)
        spacing = round(settings.anchor_spacing_ps / dt)
        for run in roles["validation"]:
            anchor_stop = min(
                len(values[run]) - horizon,
                pretransition_prefix(refs[run].state.to_numpy()) if blind else len(values[run]),
            )
            for index in range(history, anchor_stop, spacing):
                local = model.at(values[run][index])
                context = {
                    "run": str(run),
                    "position": values[run][index],
                    "local": local,
                    "settings": settings,
                    "dt": dt,
                    "horizon_ps": settings.evaluation_horizon_ps,
                }
                # Deliberate truncation makes future frames inaccessible to any strategy.
                available = values[run][: index + 1]
                for name in settings.generators:
                    for candidate in GENERATORS[name]().generate(available, index, context):
                        vector = candidate.direction.astype("<f8")
                        checksum = hashlib.sha256(vector.tobytes()).hexdigest()
                        cid = hashlib.sha256(
                            f"{run}:{index}:{name}:{len(rows)}:{checksum}".encode()
                        ).hexdigest()[:24]
                        rows.append(
                            {
                                "candidate_id": cid,
                                "vector_index": len(vectors),
                                "source_run": str(run),
                                "source_frame": index,
                                "source_time_ps": float(times[run][index]),
                                "generator": name,
                                "direction_sha256": checksum,
                                "normalization": "Euclidean unit internal Cartesian axis",
                                "local_cluster": -1,
                                "local_density": local["density"],
                                "neighbor_radius_nm": local["radius"],
                                "outside_training_support": local["outside_support"],
                                **candidate.metadata,
                            }
                        )
                        vectors.append(vector)
            logger.info("Generated directional candidates for %s", run.name)
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("no anchors cover the requested history and evaluation horizon")
    vectors = np.array(vectors)
    table.to_parquet(output / "directions.parquet", index=False)
    with h5py.File(output / "direction_candidates.h5", "x") as h:
        h.create_dataset("directions", data=vectors, compression="gzip")
        h.attrs["candidate_table_sha256"] = file_hash(output / "directions.parquet")
        h.attrs["direction_definition"] = (
            "fixed-reference aligned Cartesian; kinetic/oracle labels excluded"
        )
    direction_routes(table, vectors, settings.cosine_threshold).to_parquet(
        output / "route_clusters.parquet", index=False
    )
    write_json(
        output / "protocol.json",
        {
            "campaign": str(campaign.resolve()),
            "reference": str(reference.resolve()),
            "settings": settings.model_dump(),
            "config": config.model_dump(mode="json"),
            "blind": blind,
            "validation_prefix_frames": {
                str(r): pretransition_prefix(refs[r].state.to_numpy()) for r in roles["validation"]
            }
            if blind
            else None,
            "excluded_test_runs": list(map(str, roles["test"])),
            "software": versions(),
            "candidate_sha256": file_hash(output / "directions.parquet"),
            "reference_model_sha256": file_hash(reference / "density_peak_model.npz"),
            "source_sha256": {
                str(p): file_hash(p) for p in sorted(Path("src/frustration_es").rglob("*.py"))
            },
        },
    )
    # Candidate artifacts are now frozen. Evaluation may read independent kinetic labels.
    refs = refs or reference_tables(reference, roles)
    evaluation = table[
        ["candidate_id", "source_run", "source_frame", "generator", "passive_score", "vector_index"]
    ].copy()
    for run, indices in evaluation.groupby("source_run").groups.items():
        selected = evaluation.loc[indices]
        anchors = selected.source_frame.to_numpy()
        delta = values[Path(run)][anchors + horizon] - values[Path(run)][anchors]
        norm = np.linalg.norm(delta, axis=1)
        cosine = np.divide(
            np.sum(vectors[selected.vector_index] * delta, axis=1),
            norm,
            out=np.full(len(delta), np.nan),
            where=norm > 1e-12,
        )
        evaluation.loc[indices, "signed_future_cosine"] = cosine
        evaluation.loc[indices, "abs_future_cosine"] = np.abs(cosine)
        states = refs[Path(run)].state.to_numpy()
        evaluation.loc[indices, "future_basin_change"] = (
            states[anchors + horizon] != states[anchors]
        )
    evaluation["angular_error_degrees"] = np.degrees(
        np.arccos(np.clip(evaluation.abs_future_cosine, 0, 1))
    )
    evaluation.to_parquet(output / "directional_evaluation.parquet", index=False)
    summary_rows = []
    # Each family chooses its top candidate by PASSIVE score, before looking at outcomes.
    chosen = evaluation.sort_values("passive_score", ascending=False).drop_duplicates(
        ["source_run", "source_frame", "generator"]
    )
    for (run, family), group in chosen.groupby(["source_run", "generator"]):
        random = chosen[(chosen.source_run == run) & (chosen.generator == "random")]
        pair = group.merge(
            random[["source_frame", "abs_future_cosine"]],
            on="source_frame",
            suffixes=("", "_random"),
        )
        for condition, subset in [
            ("all", pair),
            ("basin_change", pair[pair.future_basin_change.astype(bool)]),
        ]:
            excess = subset.abs_future_cosine - subset.abs_future_cosine_random
            row = {
                "run": run,
                "generator": family,
                "condition": condition,
                "n_anchors": len(subset),
                "mean_cosine": float(subset.abs_future_cosine.mean()) if len(subset) else None,
                "mean_excess_over_random": float(excess.mean()) if len(subset) else None,
                "rank_correlation": safe_spearman(subset.passive_score, subset.abs_future_cosine),
            }
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "passive_directional_validation.csv", index=False)
    intervals = []
    for (family, condition), group in summary.groupby(["generator", "condition"]):
        data = group.mean_excess_over_random.to_numpy(dtype=float)
        result = (
            trajectory_mean_interval(
                data, repeats=settings.bootstrap_trajectories, seed=settings.seed
            )
            if np.isfinite(data).all()
            else {"interval": None, "limitation": "Undefined replica statistic retained."}
        )
        intervals.append({"generator": family, "condition": condition, **result})
    write_json(
        output / "directional_validation.json",
        {
            "status": "retrospective_proxy_only_D1_not_confirmed",
            "benchmark": "signed/absolute future displacement alignment, also conditioned on independent ADP basin change",
            "n_candidates": len(table),
            "n_anchors": len(table.drop_duplicates(["source_run", "source_frame"])),
            "intervals": intervals,
            "excluded_test_runs": list(map(str, roles["test"])),
            "limitations": [
                "Future displacement is not an independently shot committor gradient.",
                "Ordinary local anisotropy may explain alignment; no automatic gate passes.",
                "Random top score uses its configured candidate count; counts are recorded.",
                "Local direction clusters are axes, not demonstrated reactive pathways.",
            ],
        },
    )
    from frustration_es.analysis.directional_enrichment import summarize_passive_topk

    summarize_passive_topk(evaluation, output)
    return output
