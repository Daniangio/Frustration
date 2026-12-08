"""Chunked representation extraction, metric labels and null calibration."""

import logging
import time
from pathlib import Path

import h5py
import mdtraj as md
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from frustration_es.features.alignment import align_frames
from frustration_es.features.representation import DistanceEncoder
from frustration_es.features.selection import mode_selection, select_atoms
from frustration_es.frustration.metrics import (
    DirectionalReversalFrustration,
    PathEfficiencyFrustration,
    window_steps,
)
from frustration_es.frustration.null_models import CorrelatedGaussianNull, null_zscore
from frustration_es.provenance import versions, write_json

logger = logging.getLogger(__name__)
METRICS = {"path": PathEfficiencyFrustration, "reversal": DirectionalReversalFrustration}


def extract_features(run: Path, config):
    """Make each bonded molecule whole before solute selection and alignment.

    MDTraj uses molecular bonds to unwrap triclinic boxes. The fixed reference is
    stored alongside features so future inference can reuse the same transform.
    """
    topology = md.load_topology(str(run / "topology.pdb"))
    selection = select_atoms(run / "topology.pdb", config.features.selection)
    fitting = select_atoms(
        run / "topology.pdb", mode_selection(config.alignment.mode, config.alignment.selection)
    )
    cluster_selection = select_atoms(
        run / "topology.pdb", mode_selection(config.clustering.space, config.clustering.selection)
    )
    if len(fitting) < 3:
        raise ValueError("alignment requires at least three selected atoms")
    if config.clustering.space == "invariants" and len(cluster_selection) < 2:
        raise ValueError("distance invariants require at least two selected atoms")
    chunk = config.frustration.chunk_frames
    distance_atoms = []
    if config.features.representation == "distances":
        distance_atoms.append(len(selection))
    if config.clustering.space == "invariants":
        distance_atoms.append(len(cluster_selection))
    if distance_atoms:
        pairs = max(n * (n - 1) // 2 for n in distance_atoms)
        # Bound temporary pair-vector arrays to roughly 32 MiB.
        chunk = min(chunk, max(1, 32 * 1024**2 // max(1, pairs * 3 * 8)))
    reference_trajectory = md.load(str(config.system.topology))
    if config.system.periodic and reference_trajectory.unitcell_vectors is not None:
        reference_trajectory.make_molecules_whole(inplace=True)
    reference = reference_trajectory.xyz[0].copy()
    with (
        h5py.File(run / "trajectory.h5", "r") as source,
        h5py.File(run / "features.h5", "w") as out,
    ):
        for start in range(0, len(source["positions"]), chunk):
            trajectory = md.Trajectory(source["positions"][start : start + chunk], topology)
            if config.system.periodic:
                trajectory.unitcell_vectors = source["box_vectors"][start : start + chunk].astype(
                    np.float32
                )
                trajectory.make_molecules_whole(inplace=True)
            aligned = align_frames(trajectory.xyz, reference, fitting)
            xyz = aligned[:, selection]
            features = (
                xyz.reshape(len(xyz), -1)
                if config.features.representation == "aligned_cartesian"
                else DistanceEncoder().transform(xyz)
            )
            cluster_xyz = aligned[:, cluster_selection]
            clustering_features = (
                DistanceEncoder().transform(cluster_xyz)
                if config.clustering.space == "invariants"
                else cluster_xyz.reshape(len(xyz), -1)
            )
            if start == 0:
                out.create_dataset(
                    "features",
                    (len(source["positions"]), features.shape[1]),
                    dtype="f8",
                    chunks=True,
                    compression="gzip",
                )
                out.create_dataset(
                    "clustering_features",
                    (len(source["positions"]), clustering_features.shape[1]),
                    dtype="f8",
                    chunks=True,
                    compression="gzip",
                )
                out.create_dataset("reference", data=reference)
                out.create_dataset("alignment_atom_indices", data=fitting)
                out.create_dataset("clustering_atom_indices", data=cluster_selection)
                import json

                out.attrs["alignment_config"] = json.dumps(config.alignment.model_dump())
                out.attrs["clustering_config"] = json.dumps(config.clustering.model_dump())
                out.create_dataset("atom_indices", data=selection)
                out.create_dataset("time_ps", data=source["time_ps"][:])
                out.attrs["representation"] = config.features.representation
                out.attrs["selection"] = config.features.selection
            out["features"][start : start + len(features)] = features
            out["clustering_features"][start : start + len(features)] = clustering_features


def compute_labels(run: Path, config):
    started = time.perf_counter()
    extract_features(run, config)
    with h5py.File(run / "features.h5", "r") as handle:
        features = handle["features"][:]
        times = handle["time_ps"][:]
    # Final short output interval is allowed in storage but excluded from uniform-time diagnostics.
    if len(times) > 2 and not np.isclose(times[-1] - times[-2], times[1] - times[0]):
        features, times = features[:-1], times[:-1]
    null = CorrelatedGaussianNull(config.frustration.null_correlation, config.frustration.null_seed)
    distances = cKDTree(features).query(features, k=min(6, len(features)))[0]
    density = 1 / np.maximum(distances[:, -1], 1e-12)
    tables = []
    for horizon in config.frustration.horizons_ps:
        steps = window_steps(features, times, horizon)
        path_length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(features, axis=0), axis=1))]
        lengths = path_length[steps:] - path_length[:-steps]
        for name in config.frustration.metrics:
            metric = METRICS[name](config.frustration.epsilon)
            raw = metric.compute(features, times, horizon)
            mean, std = null.calibrate(
                metric, steps, features.shape[1], config.frustration.null_samples
            )
            count = len(raw)
            tables.append(
                pd.DataFrame(
                    {
                        "trajectory_id": run.name,
                        "frame_index": np.arange(count),
                        "time_ps": times[:count],
                        "horizon_ps": horizon,
                        "metric": name,
                        "raw_score": raw,
                        "null_mean": mean,
                        "null_std": std,
                        "z_score": null_zscore(raw, mean, std),
                        "representation_id": config.features.representation,
                        "local_density": density[:count],
                        "path_length": lengths,
                    }
                )
            )
    labels = pd.concat(tables, ignore_index=True)
    labels.to_parquet(run / "labels.parquet", index=False)
    rows = []
    for (metric, horizon), group in labels.groupby(["metric", "horizon_ps"]):
        clean = group.dropna(subset=["raw_score"])
        result = {
            "metric": metric,
            "horizon_ps": horizon,
            "frames": len(group),
            "undefined_frames": int(group.raw_score.isna().sum()),
        }
        for field in ("path_length", "local_density"):
            rho = float(spearmanr(clean.raw_score, clean[field]).statistic)
            result[f"spearman_{field}"] = rho if np.isfinite(rho) else None
        result["mean_z_score"] = float(clean.z_score.mean()) if len(clean) else None
        rows.append(result)
    write_json(
        run / "analysis_metrics.json",
        {
            "diagnostics": rows,
            "wall_seconds": time.perf_counter() - started,
            "null": {
                "kind": "isotropic_AR1_displacement",
                "correlation": null.correlation,
                "seed": null.seed,
                "samples": config.frustration.null_samples,
                "limitation": "Global isotropic control; not local diffusion calibrated.",
            },
            "density_note": "Within-trajectory kNN diagnostic only; never a held-out training feature.",
            "software_versions": versions(),
        },
    )
    logger.info("Wrote %d labels to %s", len(labels), run)
    return labels
