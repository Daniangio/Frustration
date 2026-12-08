"""Independent unbiased replicas with explicit discovery/validation/test roles."""

import json
import logging
from pathlib import Path

import yaml

from frustration_es.provenance import versions, write_json
from frustration_es.simulation.runner import run_simulation

logger = logging.getLogger(__name__)


def run_reference_campaign(config, discovery_seeds, validation_seeds, test_seeds):
    groups = {"discovery": discovery_seeds, "validation": validation_seeds, "test": test_seeds}
    seeds = [seed for group in groups.values() for seed in group]
    if any(not group for group in groups.values()):
        raise ValueError("discovery, validation and test groups must all be nonempty")
    if len(set(seeds)) != len(seeds) or any(seed <= 0 or seed >= 2**31 for seed in seeds):
        raise ValueError("all replica seeds must be distinct positive integers below 2**31")
    root = config.output.directory
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    write_json(root / "software_versions.json", versions())
    manifest = {
        "status": "running",
        "seed_groups": {role: list(group) for role, group in groups.items()},
        "groups": {},
        "completed": [],
        "test_policy": "Raw simulation only. Excluded from exploratory screening.",
        "total_production_ps": len(seeds)
        * config.simulation.production_steps
        * config.simulation.timestep_fs
        / 1000,
    }
    for role, group in groups.items():
        manifest["groups"][role] = [str(root / f"{role}_seed_{seed}") for seed in group]
    write_json(root / "reference_campaign.json", manifest)
    try:
        for role, group in groups.items():
            for seed in group:
                replica = config.model_copy(deep=True)
                replica.simulation.seed = seed
                replica.output.directory = root / f"{role}_seed_{seed}"
                logger.info("Starting %s replica, seed %d", role, seed)
                run = run_simulation(replica)
                if role != "test":
                    from frustration_es.analysis.pipeline import compute_labels
                    from frustration_es.kinetics.reference import build_reference
                    from frustration_es.plotting.diagnostics import plot_diagnostics

                    compute_labels(run, replica)
                    build_reference(run, replica)
                    plot_diagnostics(run)
                manifest["completed"].append(str(run))
                write_json(root / "reference_campaign.json", manifest)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        write_json(root / "reference_campaign.json", manifest)
    return root


def augment_reference_campaign(campaign: Path, discovery_seeds=(), validation_seeds=()):
    """Add independent replicas without extending or replacing existing trajectories.

    The original held-out group and its raw artifacts are unchanged. This is an
    exploratory increase in sample size, not a new confirmatory test declaration.
    """
    from frustration_es.config import load_config

    root = campaign.resolve()
    path = root / "reference_campaign.json"
    manifest = json.loads(path.read_text())
    if manifest.get("kind") == "reanalysis":
        raise ValueError("reanalysis views cannot launch new replicas; use a simulation campaign")
    if manifest["status"] != "complete":
        raise ValueError("only a completed campaign can be augmented")
    additions = {"discovery": list(discovery_seeds), "validation": list(validation_seeds)}
    seeds = list(discovery_seeds) + list(validation_seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(seed <= 0 or seed >= 2**31 for seed in seeds)
    ):
        raise ValueError("new seeds must be distinct positive integers below 2**31")
    seed_groups = manifest.get(
        "seed_groups",
        {
            role: [int(Path(run).name.rsplit("_", 1)[1]) for run in runs]
            for role, runs in manifest["groups"].items()
        },
    )
    known = {seed for group in seed_groups.values() for seed in group}
    if known & set(seeds):
        raise ValueError("cannot reuse any existing replica seed")
    config = load_config(root / "config.yaml")
    lock = root / ".augmentation.lock"
    with lock.open("x") as handle:
        handle.write("Augmentation in progress\n")
    try:
        manifest["extensions"] = manifest.get("extensions", []) + [{"added_seed_groups": additions}]
        for role, group in additions.items():
            manifest["groups"][role].extend(str(root / f"{role}_seed_{seed}") for seed in group)
            seed_groups[role].extend(group)
        manifest["seed_groups"] = seed_groups
        manifest["total_production_ps"] += (
            len(seeds) * config.simulation.production_steps * config.simulation.timestep_fs / 1000
        )
        manifest["status"] = "running"
        write_json(path, manifest)
        for role, group in additions.items():
            for seed in group:
                replica = config.model_copy(deep=True)
                replica.simulation.seed = seed
                replica.output.directory = root / f"{role}_seed_{seed}"
                logger.info("Starting added %s replica, seed %d", role, seed)
                run = run_simulation(replica)
                from frustration_es.analysis.pipeline import compute_labels
                from frustration_es.kinetics.reference import build_reference
                from frustration_es.plotting.diagnostics import plot_diagnostics

                compute_labels(run, replica)
                build_reference(run, replica)
                plot_diagnostics(run)
                manifest["completed"].append(str(run))
                write_json(path, manifest)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        write_json(path, manifest)
        lock.unlink()
    return root
