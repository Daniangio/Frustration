"""Interpretation plots; reference angles never flow into target-free features."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_diagnostics(run: Path):
    labels = pd.read_parquet(run / "labels.parquet")
    reference = pd.read_parquet(run / "reference_frames.parquet")
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    for name, table in labels.groupby("metric"):
        horizon = table.horizon_ps.min()
        subset = table[table.horizon_ps == horizon].merge(
            reference, on="frame_index", suffixes=("", "_ref")
        )
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        if {"phi", "psi"}.issubset(subset.columns):
            artist = axes[0].scatter(
                np.degrees(subset.phi), np.degrees(subset.psi), c=subset.state, s=8, cmap="tab20"
            )
            axes[0].set(
                xlabel="phi (degrees)",
                ylabel="psi (degrees)",
                xlim=(-180, 180),
                ylim=(-180, 180),
                title="Visualization only",
            )
            fig.colorbar(artist, ax=axes[0], label="Density-peak basin")
        else:
            axes[0].scatter(subset.time_ps, subset.state, c=subset.z_score, s=8)
            axes[0].set(xlabel="Time (ps)", ylabel="Density-peak basin")
        axes[1].scatter(subset.path_length, subset.raw_score, s=5, alpha=0.4)
        axes[1].set(xlabel="Feature path length (nm)", ylabel="Raw score")
        axes[2].scatter(subset.local_density, subset.raw_score, s=5, alpha=0.4)
        axes[2].set(xlabel="Inverse kNN radius (1/nm)", ylabel="Raw score")
        fig.suptitle(f"{run.name}: {name}, horizon={horizon:g} ps; exploratory diagnostics")
        fig.savefig(plots / f"{name}_diagnostics.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for name, table in labels.groupby("metric"):
        mean = table.groupby("horizon_ps")[["raw_score", "z_score"]].mean()
        axes[0].plot(mean.index, mean.raw_score, "o-", label=name)
        axes[1].plot(mean.index, mean.z_score, "o-", label=name)
    for axis, ylabel in zip(axes, ("Mean raw score", "Mean null-corrected score")):
        axis.set(xlabel="Horizon (ps)", ylabel=ylabel, xscale="log")
        axis.legend()
    fig.savefig(plots / "horizon_diagnostics.png", dpi=160)
    plt.close(fig)
    # Output-stride sensitivity on cached representations, fixed physical horizon.
    import h5py

    from frustration_es.analysis.pipeline import METRICS

    with h5py.File(run / "features.h5", "r") as handle:
        features, times = handle["features"][:], handle["time_ps"][:]
    horizon = float(labels.horizon_ps.max())
    fig, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for name in labels.metric.unique():
        strides, scores = [], []
        for stride in (1, 2, 5):
            try:
                score = METRICS[name]().compute(features[::stride], times[::stride], horizon)
            except ValueError:
                continue
            strides.append(stride)
            scores.append(np.nanmean(score))
        axis.plot(strides, scores, "o-", label=name)
    axis.set(
        xlabel="Output subsampling factor",
        ylabel="Mean raw score",
        title=f"Stride sensitivity at {horizon:g} ps",
    )
    axis.legend()
    fig.savefig(plots / "stride_diagnostics.png", dpi=160)
    plt.close(fig)
