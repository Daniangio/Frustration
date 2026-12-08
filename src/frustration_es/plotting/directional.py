"""Static scientific figures for directional proposals and paired interventions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_passive(evaluation, summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    names = list(summary.generator.unique())
    for j, condition in enumerate(("all", "basin_change")):
        for i, name in enumerate(names):
            sub = summary[(summary.generator == name) & (summary.condition == condition)]
            axes[j].scatter(np.full(len(sub), i), sub.mean_excess_over_random, alpha=0.7)
        axes[j].axhline(0, c="k", lw=0.6)
        axes[j].set_xticks(range(len(names)), names, rotation=25, ha="right")
        axes[j].set(ylabel="Mean |cosine| excess over random", title=condition.replace("_", " "))
    for family, group in evaluation.groupby("generator"):
        angles = np.degrees(np.arccos(np.clip(group.abs_future_cosine.to_numpy(), 0, 1)))
        axes[2].hist(angles, bins=18, range=(0, 90), density=True, histtype="step", label=family)
    axes[2].set(
        xlabel="Axis angle to future displacement (degrees)",
        ylabel="Density",
        title="Directional proxy; not committor gradient",
    )
    axes[2].legend(fontsize=7)
    fig.suptitle("Per-trajectory directional proxy; points are independent source trajectories")
    fig.savefig(output / "passive_directional_validation.png", dpi=180)
    plt.close(fig)


def plot_probes(table, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for family, group in table.groupby("generator"):
        for energy, sub in group.groupby("energy_kj_mol"):
            axes[0].scatter(
                energy,
                sub.radius_asymmetry_nm.mean(),
                label=family if energy == group.energy_kj_mol.min() else None,
            )
            axes[1].scatter(energy, sub.signed_projection_asymmetry_nm.mean())
    energy_label = (
        "Added total kinetic energy (kJ/mol)"
        if "energy_mode" in table and table.energy_mode.iloc[0] == "matched_total_energy"
        else "Impulse kinetic norm (kJ/mol)"
    )
    axes[0].set(xlabel=energy_label, ylabel="Mean (R+ - R-)/2 (nm)")
    axes[1].set(xlabel="Impulse kinetic norm (kJ/mol)", ylabel="Mean (P+ - P-)/2 (nm)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Paired interventions; descriptive means, not independent-frame intervals")
    fig.savefig(output / "probe_response.png", dpi=180)
    plt.close(fig)


def plot_probe_timecourse(directory):
    """Target-free impulse response over saved time; no oracle labels are read."""
    import json

    import h5py
    import pandas as pd

    manifest = json.loads((directory / "probe_manifest.json").read_text())
    source = Path(manifest["source_directions"])
    candidates = pd.read_parquet(source / "directions.parquet").set_index("candidate_id")
    pairs = pd.read_parquet(directory / "probe_results.parquet")
    records = []
    with (
        h5py.File(source / "direction_candidates.h5") as inputs,
        h5py.File(directory / "probe_trajectories.h5") as outputs,
    ):
        for row in pairs.itertuples():
            u = inputs["directions"][int(candidates.loc[row.candidate_id, "vector_index"])]
            plus = outputs[row.plus_key]["features"][:]
            minus = outputs[row.minus_key]["features"][:]
            times = outputs[row.plus_key]["time_ps"][:]
            response = 0.5 * ((plus - plus[0]) - (minus - minus[0])) @ u
            for t, value in zip(times, response):
                records.append(
                    {
                        "run": row.source_run,
                        "generator": row.generator,
                        "energy_kj_mol": row.energy_kj_mol,
                        "time_ps": float(t),
                        "projection_response_nm": float(value),
                    }
                )
    table = (
        pd.DataFrame(records)
        .groupby(["run", "generator", "energy_kj_mol", "time_ps"])
        .projection_response_nm.mean()
        .reset_index()
    )
    table.to_csv(directory / "probe_time_response.csv", index=False)
    energies = sorted(table.energy_kj_mol.unique())
    fig, grid = plt.subplots(
        1, len(energies), figsize=(4 * len(energies), 3.5), squeeze=False, constrained_layout=True
    )
    for axis, energy in zip(grid.ravel(), energies):
        for family, group in table[table.energy_kj_mol == energy].groupby("generator"):
            mean = group.groupby("time_ps").projection_response_nm.mean()
            axis.plot(mean.index, mean, label=family)
        axis.axhline(0, c="k", lw=0.5)
        axis.set(
            xlabel="Time (ps)",
            ylabel="Paired projection response (nm)",
            title=f"{energy:g} kJ/mol energy budget",
        )
    grid.ravel()[0].legend(fontsize=6)
    fig.suptitle("Paired impulse response: source-trajectory means; no kinetic interpretation")
    fig.savefig(directory / "probe_time_response.png", dpi=180)
    plt.close(fig)
