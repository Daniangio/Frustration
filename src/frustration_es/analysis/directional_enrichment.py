"""Per-trajectory directional ranking and explicit insufficient-data outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd

from frustration_es.analysis.screening import safe_spearman
from frustration_es.analysis.uncertainty import trajectory_mean_interval
from frustration_es.provenance import write_json


def summarize_oracle(table, settings, output):
    table = table.copy()
    table["delta_q"] = pd.to_numeric(table.delta_q, errors="coerce")
    records = []
    for run, group in table.groupby("source_run"):
        for score in ("passive_score", "radius_asymmetry_nm", "projection_asymmetry_nm"):
            defined = group.delta_q.notna()
            subset = group[defined]
            record = {
                "run": run,
                "score": score,
                "n_directions": len(group),
                "resolved_directions": len(subset),
                "rank_correlation": safe_spearman(np.abs(subset[score]), np.abs(subset.delta_q)),
            }
            for fraction in (0.01, 0.05, 0.1, 0.2):
                top = group.reindex(group[score].abs().sort_values(ascending=False).index).head(
                    max(1, int(np.ceil(fraction * len(group))))
                )
                finite = top.delta_q.notna().all()
                record[f"top_{fraction:g}_mean_abs_delta_q"] = (
                    float(top.delta_q.abs().mean()) if finite else None
                )
            records.append(record)
    pd.DataFrame(records).to_csv(output / "directional_enrichment.csv", index=False)
    random = table[table.generator == "random"]
    nonrandom = table[table.generator != "random"]
    joined = nonrandom.merge(
        random[["source_run", "source_frame", "delta_q"]],
        on=["source_run", "source_frame"],
        suffixes=("", "_random"),
    )
    excess = (joined.delta_q.abs() - joined.delta_q_random.abs()).to_numpy(dtype=float)
    per_run = joined.assign(excess=excess).groupby("source_run").excess.mean()
    interval = (
        trajectory_mean_interval(
            per_run.to_numpy(), repeats=settings.bootstrap_trajectories, seed=settings.seed
        )
        if np.isfinite(excess).all() and len(per_run)
        else {
            "interval": None,
            "limitation": "Censored directional comparisons retained; no mean interval.",
        }
    )
    # Compare each family with the SAME state's mean random control, never the
    # oracle-best direction. Censoring is retained in the point-statistic coverage.
    family_rows = []
    random_by_state = random.groupby(["source_run", "source_frame"]).delta_q.agg(
        lambda q: float(q.abs().mean()) if q.notna().all() else np.nan
    )
    for (run, family), group in table.groupby(["source_run", "generator"]):
        state_excess = []
        for frame, local in group.groupby("source_frame"):
            control = random_by_state.loc[(run, frame)]
            value = float(local.delta_q.abs().mean()) if local.delta_q.notna().all() else np.nan
            state_excess.append(value - control)
        family_rows.append(
            {
                "run": run,
                "generator": family,
                "n_configurations": len(state_excess),
                "mean_abs_delta_q_excess": float(np.mean(state_excess))
                if np.isfinite(state_excess).all()
                else None,
            }
        )
    family_table = pd.DataFrame(family_rows)
    family_table.to_csv(output / "oracle_family_validation.csv", index=False)
    family_intervals = []
    for family, group in family_table.groupby("generator"):
        values = group.mean_abs_delta_q_excess.to_numpy(dtype=float)
        result = (
            trajectory_mean_interval(
                values, repeats=settings.bootstrap_trajectories, seed=settings.seed
            )
            if np.isfinite(values).all()
            else {"interval": None, "limitation": "Censored source comparison retained."}
        )
        family_intervals.append({"generator": family, **result})
    rankings = []
    for (run, frame), group in table.groupby(["source_run", "source_frame"]):
        for score in ("passive_score", "radius_asymmetry_nm", "projection_asymmetry_nm"):
            best = group.loc[group[score].abs().idxmax()]
            control = random_by_state.loc[(run, frame)]
            rankings.append(
                {
                    "run": run,
                    "frame": int(frame),
                    "score": score,
                    "selected_generator": best.generator,
                    "selected_candidate_id": best.candidate_id,
                    "abs_delta_q": float(abs(best.delta_q)) if pd.notna(best.delta_q) else None,
                    "excess_over_random": float(abs(best.delta_q) - control)
                    if pd.notna(best.delta_q) and np.isfinite(control)
                    else None,
                }
            )
    ranking_table = pd.DataFrame(rankings)
    ranking_table.to_csv(output / "active_vs_passive_top1.csv", index=False)
    ranking_intervals = []
    for score, group in ranking_table.groupby("score"):
        per_source = (
            group.groupby("run")
            .excess_over_random.agg(lambda v: float(v.mean()) if v.notna().all() else np.nan)
            .to_numpy(dtype=float)
        )
        result = (
            trajectory_mean_interval(
                per_source, repeats=settings.bootstrap_trajectories, seed=settings.seed
            )
            if np.isfinite(per_source).all()
            else {"interval": None, "limitation": "Censored source comparison retained."}
        )
        ranking_intervals.append({"score": score, **result})
    write_json(
        output / "directional_validation.json",
        {
            "status": "pilot_only_D1_D2_not_passed",
            "n_source_trajectories": table.source_run.nunique(),
            "n_configurations": len(table.drop_duplicates(["source_run", "source_frame"])),
            "resolved_directions": int(table.delta_q.notna().sum()),
            "total_directions": len(table),
            "trajectory_excess_interval": interval,
            "family_intervals": family_intervals,
            "within_state_top1_intervals": ranking_intervals,
            "paired_abs_delta_q_excess": [float(v) if np.isfinite(v) else None for v in excess],
            "limitations": [
                "Small evaluation-only interior sample; not a target-free frame-allocation experiment.",
                "Censored shots bound q; no exact committor or gradient claim.",
                "Sparse directions cannot reconstruct an oracle gradient or identify distinct mechanisms.",
                "Ranking correlations need at least five nonconstant points per trajectory.",
                "Source bootstrap conditions on finite-shot q estimates; it does not include Monte Carlo shot uncertainty.",
                "No adaptive, surrogate or OPES gate passes automatically.",
            ],
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for family, group in table.groupby("generator"):
        middle = (group.delta_q_lower + group.delta_q_upper) / 2
        axis.errorbar(
            group.radius_asymmetry_nm,
            middle,
            yerr=[middle - group.delta_q_lower, group.delta_q_upper - middle],
            fmt="o",
            label=family,
        )
    axis.set(
        xlabel="Independent short-probe radius asymmetry (nm)",
        ylabel="Directional q difference / censoring bounds",
        title="Independent shooting; bounds exclude binomial uncertainty",
    )
    axis.legend()
    fig.savefig(output / "probe_vs_oracle.png", dpi=180)
    plt.close(fig)


def summarize_passive_topk(evaluation, output):
    from frustration_es.plotting.directional import plot_passive
    from frustration_es.provenance import file_hash

    evaluation = evaluation.copy()
    evaluation["angular_error_degrees"] = np.degrees(
        np.arccos(np.clip(evaluation.abs_future_cosine, 0, 1))
    )
    evaluation.to_parquet(output / "directional_evaluation.parquet", index=False)
    chosen = evaluation.sort_values("passive_score", ascending=False).drop_duplicates(
        ["source_run", "source_frame", "generator"]
    )
    top_rows = []
    for (run, family), group in chosen.groupby(["source_run", "generator"]):
        random = chosen[(chosen.source_run == run) & (chosen.generator == "random")]
        for fraction in (0.01, 0.05, 0.10, 0.20):
            top = group.nlargest(max(1, int(np.ceil(fraction * len(group)))), "passive_score")
            paired = top.merge(
                random[["source_frame", "abs_future_cosine"]],
                on="source_frame",
                suffixes=("", "_random"),
            )
            top_rows.append(
                {
                    "run": run,
                    "generator": family,
                    "top_fraction": fraction,
                    "anchors": len(paired),
                    "mean_cosine": float(paired.abs_future_cosine.mean()),
                    "matched_random_mean_cosine": float(paired.abs_future_cosine_random.mean()),
                    "basin_change_fraction": float(paired.future_basin_change.mean()),
                }
            )
    pd.DataFrame(top_rows).to_csv(output / "directional_topk.csv", index=False)
    summary = pd.read_csv(output / "passive_directional_validation.csv")
    plot_passive(evaluation, summary, output)
    write_json(
        output / "evaluation_protocol.json",
        {
            "candidate_table_sha256": file_hash(output / "directions.parquet"),
            "summary_code_sha256": file_hash(Path(__file__)),
            "note": "Derived angular/top-k summaries from frozen candidate/evaluation tables; candidates unchanged.",
        },
    )


def summarize_probes(table, settings, output):
    """Failure is attempted excursion AND later return, not generic backtracking."""
    records = []
    for (run, family, energy), group in table.groupby(["source_run", "generator", "energy_kj_mol"]):
        record = {
            "run": run,
            "generator": family,
            "energy_kj_mol": float(energy),
            "n_pairs": len(group),
            "radius_asymmetry_nm": float(group.radius_asymmetry_nm.mean()),
            "projection_asymmetry_nm": float(group.signed_projection_asymmetry_nm.mean()),
            "positive_radius_excess_nm": float(group.plus_vs_control_radius_nm.mean()),
            "negative_radius_excess_nm": float(group.minus_vs_control_radius_nm.mean()),
        }
        for sign in ("plus", "minus"):
            for sigma in (1, 2, 3):
                attempts = int(group[f"{sign}_attempted_{sigma}sigma"].sum())
                failures = int(group[f"{sign}_failed_{sigma}sigma"].sum())
                record[f"{sign}_attempts_{sigma}sigma"] = attempts
                record[f"{sign}_failed_escape_{sigma}sigma"] = failures / len(group)
                record[f"{sign}_failure_given_attempt_{sigma}sigma"] = (
                    failures / attempts if attempts else None
                )
        records.append(record)
    summary = pd.DataFrame(records)
    summary.to_csv(output / "probe_response_summary.csv", index=False)
    intervals = []
    for (family, energy), group in summary.groupby(["generator", "energy_kj_mol"]):
        interval = trajectory_mean_interval(
            group.radius_asymmetry_nm.to_numpy(),
            repeats=settings.bootstrap_trajectories,
            seed=settings.seed,
        )
        intervals.append({"generator": family, "energy_kj_mol": float(energy), **interval})
    write_json(
        output / "probe_response_validation.json",
        {
            "status": "response_descriptive_only",
            "intervals": intervals,
            "failed_escape": "attempt above c*sigma_u followed by return within sigma_u; c=1,2,3",
            "energy_matching": (
                "actual total kinetic increase, with asymmetric impulse magnitudes"
                if settings.probe.energy_mode == "matched_total_energy"
                else "impulse norm, not the signed total kinetic change"
            ),
            "limitations": [
                "Intervals resample source trajectories, conditional on fixed directions and states.",
                "Single replicate per point in the pilot does not estimate per-state response uncertainty.",
                "No oracle labels enter these target-free response summaries.",
            ],
        },
    )
