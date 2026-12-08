"""Optional Ala2 projection of independently fitted molecular cluster labels."""

from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def display_run_name(run):
    name = run.name
    if "_seed_" in name:
        return f"{name.split('_', 1)[0].capitalize()} seed {name.rsplit('_', 1)[-1]}"
    return fill(name, width=22)


def plot_basin_projection(frames, output):
    """Angles are read only here; this projection never defines a kinetic state."""
    if not frames or not all({"phi", "psi"}.issubset(table.columns) for table in frames.values()):
        return
    columns = min(5, len(frames))
    rows = (len(frames) + columns - 1) // columns
    fig, grid = plt.subplots(
        rows, columns, figsize=(3.2 * columns, 3.2 * rows), squeeze=False, constrained_layout=True
    )
    n_basins = max(int(table.state.max()) for table in frames.values()) + 1
    for axis, (run, table) in zip(grid.ravel(), frames.items()):
        artist = axis.scatter(
            np.degrees(table.phi),
            np.degrees(table.psi),
            c=table.state,
            cmap=plt.get_cmap("tab20", n_basins),
            vmin=-0.5,
            vmax=max(n_basins - 0.5, 0.5),
            s=2,
            alpha=0.4,
            rasterized=True,
        )
        axis.set(
            xlabel="phi (degrees)",
            ylabel="psi (degrees)",
            xlim=(-180, 180),
            ylim=(-180, 180),
            title=display_run_name(run),
        )
    for axis in grid.ravel()[len(frames) :]:
        axis.set_visible(False)
    fig.colorbar(
        artist,
        ax=list(grid.ravel()[: len(frames)]),
        ticks=np.arange(n_basins),
        label="Density-peak basin",
    )
    fig.suptitle("Ramachandran visualization only; colors are high-dimensional ADP basins")
    fig.savefig(output / "ramachandran_cluster_projection.png", dpi=160)
    plt.close(fig)
