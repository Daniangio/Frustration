"""Evaluation-only phi/psi and lag diagnostics derived without frustration scores."""

from pathlib import Path

import h5py
import mdtraj as md
import numpy as np
import pandas as pd

from frustration_es.kinetics.msm import (
    assign_periodic_grid,
    committor,
    estimate_msm,
    implied_timescales,
    mfpt,
    transition_counts,
)
from frustration_es.provenance import write_json


def build_reference(run: Path, config):
    topology = md.load_topology(str(run / "topology.pdb"))
    solute_indices = topology.select(config.features.selection)
    # Dihedral evaluation needs hydrogens neither for phi nor psi; retain solute only.
    with h5py.File(run / "trajectory.h5", "r") as handle:
        xyz = handle["positions"][:, solute_indices, :]
        times = handle["time_ps"][:]
    trajectory = md.Trajectory(xyz, topology.subset(solute_indices))
    _, phi = md.compute_phi(trajectory, periodic=False)
    _, psi = md.compute_psi(trajectory, periodic=False)
    if phi.shape[1] != 1 or psi.shape[1] != 1:
        raise ValueError(
            "Ala2 reference expects exactly one phi and psi; provide a system-specific reference"
        )
    angles = np.column_stack((phi[:, 0], psi[:, 0]))
    states = assign_periodic_grid(angles, config.kinetics.bins_per_angle)
    table = pd.DataFrame(
        {
            "frame_index": np.arange(len(times)),
            "time_ps": times,
            "phi": angles[:, 0],
            "psi": angles[:, 1],
            "state": states,
        }
    )
    table.to_parquet(run / "reference_frames.parquet", index=False)
    diagnostics = {
        "warning": "Exploratory grid MSM; short trajectories do not validate kinetics.",
        "state_definition": "fixed periodic phi/psi grid, independent of frustration",
        "bins_per_angle": config.kinetics.bins_per_angle,
        "visited_states": len(np.unique(states)),
        "lags": {},
    }
    n_states = config.kinetics.bins_per_angle**2
    for lag in config.kinetics.lag_frames:
        if lag >= len(states):
            continue
        counts = transition_counts([states], n_states, lag)
        try:
            active, transition = estimate_msm(counts)
        except ValueError as exc:
            diagnostics["lags"][str(lag)] = {"unavailable": str(exc)}
            continue
        result = {
            "active_states": active.tolist(),
            "transition_count": int(counts.sum() - np.trace(counts)),
            "implied_timescales_ps": implied_timescales(transition, lag * (times[1] - times[0])),
        }
        a, b = config.kinetics.basin_a, config.kinetics.basin_b
        if a and b:
            if set(a + b).issubset(set(active)):
                a_local = [int(np.flatnonzero(active == s)[0]) for s in a]
                b_local = [int(np.flatnonzero(active == s)[0]) for s in b]
                result["committor"] = committor(transition, a_local, b_local).tolist()
                result["mfpt_to_b_ps"] = mfpt(
                    transition, b_local, lag * (times[1] - times[0])
                ).tolist()
            else:
                result["basin_warning"] = "configured basins not in connected observed component"
        np.savez(
            run / f"reference_msm_lag_{lag}.npz",
            counts=counts,
            active_states=active,
            transition=transition,
        )
        diagnostics["lags"][str(lag)] = result
    write_json(run / "reference_metrics.json", diagnostics)
    return table
