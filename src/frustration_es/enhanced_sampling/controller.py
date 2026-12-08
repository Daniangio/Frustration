"""Adaptive branches use only completed history and independent velocity seeds."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import h5py
import mdtraj as md
import numpy as np
import pandas as pd

from frustration_es.analysis.pipeline import compute_labels
from frustration_es.config import load_config
from frustration_es.enhanced_sampling.selectors import SELECTORS, Candidate
from frustration_es.features.alignment import align_frames
from frustration_es.features.representation import DistanceEncoder
from frustration_es.provenance import file_hash, versions, write_json
from frustration_es.simulation.runner import run_simulation


def child_seed(seed, round_number, parent_number, child):
    return (
        int(
            np.random.SeedSequence([seed, round_number, parent_number, child]).generate_state(1)[0]
            % (2**31 - 1)
        )
        or 1
    )


def _launch(task):
    config, parent = task
    run = run_simulation(config, parent=parent)
    compute_labels(run, config)
    return str(run)


def endpoint_pool(runs, config):
    candidates = []
    # One fixed alignment reference across all candidate trajectories is essential.
    with h5py.File(Path(runs[0]) / "features.h5", "r") as handle:
        reference = handle["reference"][:]
        fitting = handle["alignment_atom_indices"][:]
        selected = handle["atom_indices"][:]
    for path in sorted(map(Path, runs)):
        labels = pd.read_parquet(path / "labels.parquet")
        table = labels[
            (labels.metric == config.frustration.metrics[0])
            & (labels.horizon_ps == config.frustration.horizons_ps[0])
        ]
        # Last complete forward label equals a trailing-history score at its window endpoint.
        row = table.iloc[-1]
        with h5py.File(path / "trajectory.h5", "r") as handle:
            times = handle["time_ps"][:]
            frame = int(row.frame_index + round(row.horizon_ps / (times[1] - times[0])))
            xyz = handle["positions"][frame : frame + 1]
            box = handle["box_vectors"][frame : frame + 1]
        topology = md.load_topology(str(path / "topology.pdb"))
        trajectory = md.Trajectory(xyz, topology)
        if config.system.periodic:
            trajectory.unitcell_vectors = box.astype(np.float32)
            trajectory.make_molecules_whole(inplace=True)
        aligned = align_frames(trajectory.xyz, reference, fitting)[:, selected]
        encoded = (
            aligned.reshape(len(aligned), -1)
            if config.features.representation == "aligned_cartesian"
            else DistanceEncoder().transform(aligned)
        )
        candidates.append(
            Candidate(
                str(path / "trajectory.h5"),
                frame,
                encoded[0],
                float(row.z_score),
            )
        )
    return candidates


def run_campaign(config, initial_runs):
    validate_initial_runs(config, initial_runs)
    destination = config.output.directory
    destination.mkdir(parents=True, exist_ok=False)
    import yaml

    (destination / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    write_json(destination / "software_versions.json", versions())
    previous = list(map(str, initial_runs))
    descendants = []
    for round_number in range(config.adaptive.rounds):
        candidates = endpoint_pool(previous, config)
        settings = config.adaptive
        weights = (
            {
                "frustration_weight": settings.frustration_weight,
                "novelty_weight": settings.novelty_weight,
            }
            if settings.strategy == "frustration_diversity"
            else {}
        )
        selector = SELECTORS[settings.strategy](
            seed=child_seed(config.simulation.seed, round_number, 0, 0),
            min_distance=settings.min_distance,
            max_per_trajectory=settings.max_per_trajectory,
            **weights,
        )
        selections = selector.select(candidates, settings.n_select, round_number)
        write_json(
            destination / f"round_{round_number:03d}_selection.json",
            [selection.to_dict() for selection in selections],
        )
        chosen_features = np.array(
            [
                next(
                    c.features
                    for c in candidates
                    if c.trajectory == s.source_trajectory and c.frame == s.source_frame
                )
                for s in selections
            ]
        )
        from scipy.spatial.distance import pdist

        distances = pdist(chosen_features)
        write_json(
            destination / f"round_{round_number:03d}_metrics.json",
            {
                "selected_trajectories": len({s.source_trajectory for s in selections}),
                "pairwise_distance_min_nm": float(distances.min()) if len(distances) else None,
                "pairwise_distance_mean_nm": float(distances.mean()) if len(distances) else None,
                "warning": "These are allocation diagnostics, not sampling efficiency claims.",
            },
        )
        tasks = []
        for i, selection in enumerate(selections):
            for child in range(settings.children_per_parent):
                branch = config.model_copy(deep=True)
                branch.output.directory = (
                    destination / f"round_{round_number:03d}_parent_{i:03d}_child_{child:03d}"
                )
                branch.simulation.seed = child_seed(config.simulation.seed, round_number, i, child)
                if settings.workers > 1 and config.simulation.platform in {"CUDA", "OpenCL", "HIP"}:
                    devices = config.simulation.device_index.split(",")
                    if len(devices) < settings.workers:
                        raise ValueError(
                            "parallel GPU campaigns need >=workers configured device indices"
                        )
                    branch.simulation.device_index = devices[len(tasks) % settings.workers]
                tasks.append(
                    (
                        branch,
                        {
                            "trajectory": selection.source_trajectory,
                            "frame": selection.source_frame,
                            "selection": selection.to_dict(),
                        },
                    )
                )
        if settings.workers == 1:
            previous = [_launch(task) for task in tasks]
        else:
            # map preserves launch/registration order regardless of completion order.
            previous = []
            with ProcessPoolExecutor(
                max_workers=settings.workers, mp_context=get_context("spawn")
            ) as executor:
                # Separate waves keep each configured GPU exclusive within this campaign.
                for start in range(0, len(tasks), settings.workers):
                    previous.extend(executor.map(_launch, tasks[start : start + settings.workers]))
        descendants.extend(previous)
        write_json(
            destination / "campaign_manifest.json",
            {
                "strategy": settings.strategy,
                "seed": config.simulation.seed,
                "completed_rounds": round_number + 1,
                "initial_runs": list(map(str, initial_runs)),
                "descendants": descendants,
                "selection_semantics": "completed trailing window at endpoint",
            },
        )
    from frustration_es.analysis.benchmark import summarize_runs

    summarize_runs(descendants, destination / "metrics.json")
    return descendants


def validate_initial_runs(config, runs):
    if len(runs) < config.adaptive.n_select:
        raise ValueError("need at least n_select initial trajectories")
    topology_hash = file_hash(config.system.topology)
    for run in map(Path, runs):
        manifest = json.loads((run / "run_manifest.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError(f"initial run is incomplete: {run}")
        metadata = json.loads((run / "system_metadata.json").read_text())
        if metadata["topology_sha256"] != topology_hash:
            raise ValueError(f"initial topology differs from campaign topology: {run}")
        parent = load_config(run / "config.yaml")
        if parent.system.model_dump() != config.system.model_dump():
            raise ValueError(f"initial forcefield/system differs from campaign: {run}")
        for field in ("temperature_K", "pressure_bar", "timestep_fs", "friction_per_ps"):
            if getattr(parent.simulation, field) != getattr(config.simulation, field):
                raise ValueError(f"initial {field} differs from campaign: {run}")
        if parent.features != config.features or parent.alignment != config.alignment:
            raise ValueError(f"initial feature representation differs from campaign: {run}")
        if parent.frustration != config.frustration:
            raise ValueError(f"initial frustration/null settings differ from campaign: {run}")
