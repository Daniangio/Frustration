"""Time-resolved physical diagnostics exported for preparation and reference runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_physical(run: Path):
    table = pd.read_parquet(run / "physical_timeseries.parquet")
    time = table.time_ps - table.time_ps.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True)
    for axis, field, label in zip(
        axes,
        ("velocity_temperature_K", "mass_density_g_ml", "potential_energy_kJ_mol"),
        ("Velocity temperature (K)", "Density (g/mL)", "Potential energy (kJ/mol)"),
    ):
        axis.plot(time, table[field], lw=0.6, alpha=0.5)
        axis.plot(time, table[field].rolling(max(1, len(table) // 20), center=True).mean(), lw=1.5)
        axis.set(xlabel="Production time (ps)", ylabel=label)
    fig.suptitle(run.name)
    target = run / "plots"
    target.mkdir(exist_ok=True)
    fig.savefig(target / "physical_diagnostics.png", dpi=160)
    plt.close(fig)
