"""Scientific diagnostic exports; ranges are explicitly distinct from intervals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_null_validation(output: Path):
    table = pd.read_csv(output / "local_null_validation.csv")
    keys = list(table.groupby(["metric", "horizon_ps"]).groups)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    groups = [
        table[(table.metric == name) & (table.horizon_ps == horizon)] for name, horizon in keys
    ]
    specifications = [
        [("mean_local_z_score", "Local diffusion"), ("mean_dynamics_z_score", "Local drift")],
        [
            ("raw_rho_slow_transition_path", "Raw"),
            ("local_z_rho_slow_transition_path", "Local diffusion"),
            ("dynamics_z_rho_slow_transition_path", "Local drift"),
        ],
    ]
    for axis, fields in zip(axes, specifications):
        for offset, (field, label) in enumerate(fields):
            means, lower, upper = [], [], []
            for group in groups:
                values = group[field].dropna()
                mean = values.mean()
                means.append(mean)
                lower.append(mean - values.min())
                upper.append(values.max() - mean)
            x = np.arange(len(keys)) + (offset - (len(fields) - 1) / 2) * 0.18
            axis.errorbar(x, means, yerr=[lower, upper], fmt="o", capsize=3, label=label)
        axis.axhline(0, c="black", lw=0.6)
        axis.set_xticks(np.arange(len(keys)), [f"{name}\n{horizon:g} ps" for name, horizon in keys])
        axis.legend(fontsize=8)
    axes[0].set(
        ylabel="Mean normalized score", title="Null sensitivity: mean and across-seed range"
    )
    axes[1].set(
        ylabel="Spearman rho", title="Independent slow-path association: mean and seed range"
    )
    fig.suptitle("Exploratory validation; displayed ranges are not confidence intervals")
    fig.savefig(output / "local_null_diagnostics.png", dpi=160)
    plt.close(fig)
