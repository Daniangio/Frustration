"""Pressure-equilibrate an explicit solvent box before fixed-volume references."""

import json
from pathlib import Path

import h5py
import numpy as np
from openmm import app, unit

from frustration_es.analysis.physical import physical_diagnostics
from frustration_es.provenance import file_hash, write_json
from frustration_es.simulation.runner import run_simulation


def equilibrate_system(config, prepared_output: Path):
    if not config.system.periodic or config.simulation.pressure_bar is None:
        raise ValueError("density equilibration requires a periodic NPT configuration")
    if prepared_output.exists():
        raise FileExistsError(f"refusing to replace {prepared_output}")
    run = run_simulation(config)
    physical_diagnostics(run)
    return export_equilibrated_system(run, prepared_output)


def export_equilibrated_system(run: Path, prepared_output: Path, snapshot="mean_volume"):
    """Export a sampled configuration near the final-half mean volume, or the last.

    No coordinate rescaling is performed. The volume-based selection is preparation
    only; the resulting configuration is not a new equilibrium ensemble estimate.
    """
    from frustration_es.config import load_config

    config = load_config(run / "config.yaml")
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("export requires a completed NPT source run")
    if not config.system.periodic or config.simulation.pressure_bar is None:
        raise ValueError("export requires an NPT source run")
    if prepared_output.exists():
        raise FileExistsError(f"refusing to replace {prepared_output}")
    if snapshot not in {"mean_volume", "last"}:
        raise ValueError("snapshot must be mean_volume or last")
    topology = app.PDBFile(str(run / "topology.pdb")).topology
    with h5py.File(run / "trajectory.h5", "r") as handle:
        volumes = np.linalg.det(handle["box_vectors"][:])
        if not len(volumes) or not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError("source trajectory must have finite positive box volumes")
        start = len(volumes) // 2
        mean_volume = float(volumes[start:].mean())
        frame = (
            start + int(np.argmin(np.abs(volumes[start:] - mean_volume)))
            if snapshot == "mean_volume"
            else len(volumes) - 1
        )
        positions = handle["positions"][frame]
        box = handle["box_vectors"][frame]
        time_ps = float(handle["time_ps"][frame])
    topology.setPeriodicBoxVectors(box * unit.nanometer)
    prepared_output.parent.mkdir(parents=True, exist_ok=True)
    # A new file is created; original input geometry and box are preserved.
    with prepared_output.open("x") as handle:
        app.PDBFile.writeFile(topology, positions * unit.nanometer, handle)
    physical_path = run / "physical_metrics.json"
    write_json(
        prepared_output.with_suffix(".provenance.json"),
        {
            "source_run": str(run.resolve()),
            "source_trajectory_sha256": file_hash(run / "trajectory.h5"),
            "source_frame": frame,
            "source_time_ps": time_ps,
            "snapshot_policy": snapshot,
            "final_half_mean_volume_nm3": mean_volume,
            "selected_volume_nm3": float(volumes[frame]),
            "prepared_sha256": file_hash(prepared_output),
            "physical_metrics": json.loads(physical_path.read_text())
            if physical_path.exists()
            else None,
            "purpose": "Common pressure-equilibrated starting box for independent NVT replicas.",
            "limitation": "Inspect density history before calling preparation converged. PDB coordinates are rounded.",
        },
    )
    return prepared_output
