"""Rebuild analysis in a new campaign directory, reusing immutable MD inputs."""

import json
from pathlib import Path

import yaml

from frustration_es.analysis.pipeline import compute_labels
from frustration_es.provenance import file_hash, write_json


def reanalyze_campaign(campaign: Path, output: Path, config):
    manifest = json.loads((campaign / "reference_campaign.json").read_text())
    groups = manifest["groups"]
    paths = {
        role: [Path(p).resolve() for p in groups[role]]
        for role in ("discovery", "validation", "test")
    }
    sets = [set(values) for values in paths.values()]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1 :]):
        raise ValueError("campaign groups overlap")
    # Compare physical inputs without loading any held-out test file.
    topology_hash = file_hash(config.system.topology)
    for source in paths["discovery"] + paths["validation"]:
        metadata = json.loads((source / "system_metadata.json").read_text())
        if metadata["topology_sha256"] != topology_hash:
            raise ValueError(f"reanalysis topology differs from simulation: {source}")
        old = yaml.safe_load((source / "config.yaml").read_text())
        for field in ("periodic", "forcefield", "cutoff_nm"):
            if old["system"][field] != getattr(config.system, field):
                raise ValueError(f"reanalysis system parameter differs: {field}")
        for field in ("temperature_K", "pressure_bar", "timestep_fs", "friction_per_ps"):
            if old["simulation"].get(field) != getattr(config.simulation, field):
                raise ValueError(f"reanalysis physical parameter differs: {field}")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    saved_config = config.model_copy(deep=True)
    saved_config.output.directory = output
    (output / "config.yaml").write_text(yaml.safe_dump(saved_config.model_dump(mode="json")))
    derived = {"discovery": [], "validation": [], "test": groups["test"]}
    for role in ("discovery", "validation"):
        for index, source in enumerate(paths[role]):
            destination = output / f"{role}_{index:03d}_{source.name}"
            destination.mkdir()
            old = yaml.safe_load((source / "config.yaml").read_text())
            analysis_config = config.model_copy(deep=True)
            # Preserve actual run duration, seed and output interval.
            for field in ("seed", "production_steps", "equilibration_steps"):
                setattr(analysis_config.simulation, field, old["simulation"][field])
            analysis_config.output.directory = destination
            analysis_config.output.trajectory_stride_steps = old["output"][
                "trajectory_stride_steps"
            ]
            analysis_config = type(config).model_validate(analysis_config.model_dump())
            for name in (
                "trajectory.h5",
                "topology.pdb",
                "system.xml",
                "system_metadata.json",
                "run_manifest.json",
            ):
                if (source / name).exists():
                    (destination / name).symlink_to(source / name)
            (destination / "config.yaml").write_text(
                yaml.safe_dump(analysis_config.model_dump(mode="json"))
            )
            write_json(destination / "analysis_source.json", {"original_run": str(source)})
            compute_labels(destination, analysis_config)
            derived[role].append(str(destination))
    write_json(
        output / "reference_campaign.json",
        {
            "status": "complete",
            "kind": "reanalysis",
            "source_campaign": str(campaign.resolve()),
            "groups": derived,
        },
    )
    return output
