"""High-dimensional density-peak basin kinetics; optional Ala2 visualization."""

from pathlib import Path

import h5py
import mdtraj as md
import numpy as np
import pandas as pd

from frustration_es.kinetics.msm import (
    committor,
    estimate_msm,
    implied_timescales,
    mfpt,
    transition_counts,
)
from frustration_es.provenance import write_json


def build_reference(run: Path, config):
    from frustration_es.clustering import DensityPeakModel

    with h5py.File(run / "features.h5", "r") as handle:
        if "clustering_features" not in handle:
            raise ValueError("old feature cache: rerun analyze with MDAnalysis selections")
        coordinates = handle["clustering_features"][:]
        times = handle["time_ps"][:]
    model = DensityPeakModel(config.clustering).fit(coordinates)
    states = model.labels_
    table = pd.DataFrame(
        {
            "frame_index": np.arange(len(times)),
            "time_ps": times,
            "state": states,
            "core": model.halo_labels_,
        }
    )
    add_visualization_angles(run, table)
    table.to_parquet(run / "reference_frames.parquet", index=False)
    model.save(run / "density_peak_model.npz")
    write_json(run / "density_peak_model.json", model.metadata())
    diagnostics = {
        "warning": "Single-run exploratory ADP MSM; campaign evaluation refits discovery only.",
        "state_definition": "high-dimensional DADAPy density-peak clusters",
        "visited_states": len(np.unique(states)),
        "lags": {},
    }
    n_states = model.n_clusters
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


def add_visualization_angles(run, table):
    """Optional Ala2 phi/psi columns are never read by clustering or kinetics."""
    topology_path = run / "topology.pdb"
    if not topology_path.exists():
        return
    topology = md.load_topology(str(topology_path))
    solute = topology.select("not water")
    with h5py.File(run / "trajectory.h5", "r") as handle:
        xyz = handle["positions"][:, solute, :]
    trajectory = md.Trajectory(xyz, topology.subset(solute))
    _, phi = md.compute_phi(trajectory, periodic=False)
    _, psi = md.compute_psi(trajectory, periodic=False)
    if phi.shape[1] == 1 and psi.shape[1] == 1:
        table["phi"], table["psi"] = phi[:, 0], psi[:, 0]


def campaign_basins(discovery, validation, config, output):
    """One discovery-only basin definition, with no dependence on cached state labels."""
    import json

    from frustration_es.clustering import DensityPeakModel

    values, tables = {}, {}
    for run in discovery + validation:
        with h5py.File(run / "features.h5") as handle:
            if "clustering_features" not in handle:
                raise ValueError("old feature cache: use reanalyze-campaign to rebuild features")
            if json.loads(handle.attrs["alignment_config"]) != config.alignment.model_dump():
                raise ValueError("alignment cache differs; rebuild features")
            if (
                handle.attrs.get("selection") != config.features.selection
                or handle.attrs.get("representation") != config.features.representation
            ):
                raise ValueError("metric feature cache differs; rebuild labels and features")
            stored = json.loads(handle.attrs["clustering_config"])
            if any(
                stored[key] != getattr(config.clustering, key) for key in ("space", "selection")
            ):
                raise ValueError("clustering space cache differs; rebuild features")
            values[run] = handle["clustering_features"][:]
            times = handle["time_ps"][:]
        tables[run] = pd.DataFrame({"frame_index": np.arange(len(times)), "time_ps": times})
    model = DensityPeakModel(config.clustering).fit(np.concatenate([values[r] for r in discovery]))
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "density_peak_model.npz")
    write_json(
        output / "density_peak_model.json",
        {
            **model.metadata(),
            "fit_runs": list(map(str, discovery)),
            "validation_runs": list(map(str, validation)),
        },
    )
    start = 0
    for index, run in enumerate(discovery + validation):
        if run in discovery:
            stop = start + len(values[run])
            states, core = model.labels_[start:stop], model.halo_labels_[start:stop]
            start = stop
        else:
            states, core = model.predict_all(values[run])
        tables[run]["state"], tables[run]["core"] = states, core
        add_visualization_angles(run, tables[run])
        tables[run].to_parquet(output / f"basin_frames_{index:03d}.parquet", index=False)
    return model, tables, values
