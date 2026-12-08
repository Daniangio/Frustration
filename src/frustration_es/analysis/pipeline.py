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

from frustration_es.features.representation import AlignedCartesianEncoder, DistanceEncoder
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
    selection = topology.select(config.features.selection)
    if len(selection) < 3:
        raise ValueError("feature selection must contain at least three atoms")
    chunk = config.frustration.chunk_frames
    reference_trajectory = md.load(str(config.system.topology))
    if config.system.periodic and reference_trajectory.unitcell_vectors is not None:
        reference_trajectory.make_molecules_whole(inplace=True)
    reference = reference_trajectory.xyz[0, selection].copy()
    encoder = (
        AlignedCartesianEncoder(reference)
        if config.features.representation == "aligned_cartesian"
        else DistanceEncoder()
    )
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
            xyz = trajectory.xyz[:, selection]
            features = encoder.transform(xyz)
            if start == 0:
                out.create_dataset(
                    "features",
                    (len(source["positions"]), features.shape[1]),
                    dtype="f8",
                    chunks=True,
                    compression="gzip",
                )
                out.create_dataset("reference", data=reference)
                out.create_dataset("atom_indices", data=selection)
                out.create_dataset("time_ps", data=source["time_ps"][:])
                out.attrs["representation"] = config.features.representation
                out.attrs["selection"] = config.features.selection
            out["features"][start : start + len(features)] = features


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
