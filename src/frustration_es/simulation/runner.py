"""Run lifecycle and provenance. Adaptive branches receive fresh Maxwell velocities."""

import logging
import time
from pathlib import Path

import numpy as np
from openmm import XmlSerializer, app, unit

from frustration_es.config import ExperimentConfig
from frustration_es.io import TrajectoryWriter, read_restart
from frustration_es.provenance import RunManifest, file_hash, versions, write_json
from frustration_es.simulation.factory import SimulationFactory

logger = logging.getLogger(__name__)


def run_simulation(
    config: ExperimentConfig, *, parent: dict | None = None, checkpoint: Path | None = None
) -> Path:
    directory = config.output.directory
    directory.mkdir(parents=True, exist_ok=False)
    manifest = RunManifest(directory.name, config.simulation.seed, parent=parent)
    manifest.save(directory)
    (directory / "config.yaml").write_text(
        __import__("yaml").safe_dump(config.model_dump(mode="json"), sort_keys=False)
    )
    write_json(directory / "software_versions.json", versions())
    write_json(
        directory / "seed.json",
        {"simulation": config.simulation.seed, "null": config.frustration.null_seed},
    )
    started = time.perf_counter()
    try:
        bundle = SimulationFactory(config).create()
        sim = bundle.simulation
        if parent is not None and checkpoint is not None:
            raise ValueError("choose a branch or a checkpoint restart")
        if checkpoint is not None:
            sim.loadCheckpoint(str(checkpoint))
        elif parent is not None:
            state = read_restart(Path(parent["trajectory"]), parent["frame"])
            if config.system.periodic:
                sim.context.setPeriodicBoxVectors(*(state["box_vectors"] * unit.nanometer))
            sim.context.setPositions(state["positions"] * unit.nanometer)
            sim.context.setVelocitiesToTemperature(
                config.simulation.temperature_K * unit.kelvin, config.simulation.seed
            )
        else:
            sim.minimizeEnergy(maxIterations=config.simulation.minimize_max_iterations)
            sim.context.setVelocitiesToTemperature(
                config.simulation.temperature_K * unit.kelvin, config.simulation.seed
            )
            sim.step(config.simulation.equilibration_steps)
        with (directory / "topology.pdb").open("w") as handle:
            state = sim.context.getState(getPositions=True)
            app.PDBFile.writeFile(bundle.topology, state.getPositions(), handle)
        (directory / "system.xml").write_text(XmlSerializer.serialize(bundle.system))
        (directory / "integrator.xml").write_text(XmlSerializer.serialize(bundle.integrator))
        write_json(
            directory / "system_metadata.json",
            {
                "topology_sha256": file_hash(config.system.topology),
                "forcefield": config.system.forcefield,
                "platform": sim.context.getPlatform().getName(),
                "properties": {
                    name: sim.context.getPlatform().getPropertyValue(sim.context, name)
                    for name in sim.context.getPlatform().getPropertyNames()
                },
                "periodic": config.system.periodic,
            },
        )
        stride = config.output.trajectory_stride_steps
        total = config.simulation.production_steps
        origin_step = sim.currentStep
        frames = 0
        next_checkpoint = config.output.checkpoint_stride_steps
        with TrajectoryWriter(directory / "trajectory.h5", bundle.topology.getNumAtoms()) as writer:
            completed = 0
            while True:
                state = sim.context.getState(
                    getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=False
                )
                positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                if not np.isfinite(positions).all() or not np.isfinite(energy):
                    raise RuntimeError("nonfinite state encountered")
                writer.append(
                    positions=positions,
                    velocities=state.getVelocities(asNumpy=True).value_in_unit(
                        unit.nanometer / unit.picosecond
                    ),
                    box_vectors=state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
                        unit.nanometer
                    ),
                    time_ps=state.getTime().value_in_unit(unit.picosecond),
                    step=sim.currentStep,
                    potential_energy=energy,
                )
                frames += 1
                if completed == total:
                    break
                increment = min(stride, total - completed)
                sim.step(increment)
                completed += increment
                if completed >= next_checkpoint:
                    sim.saveCheckpoint(str(directory / "checkpoint.chk"))
                    logger.info(
                        "%s: %d/%d production steps (%.1f%%)",
                        directory.name,
                        completed,
                        total,
                        100 * completed / total,
                    )
                    next_checkpoint += config.output.checkpoint_stride_steps
        sim.saveCheckpoint(str(directory / "checkpoint.chk"))
        sim.saveState(str(directory / "state.xml"))
        elapsed = time.perf_counter() - started
        write_json(
            directory / "trajectory_manifest.json",
            {
                "trajectory_id": directory.name,
                "frames": frames,
                "production_start_step": origin_step,
                "stride_steps": stride,
                "path": "trajectory.h5",
                "units": "nm, ps",
            },
        )
        write_json(
            directory / "metrics.json",
            {
                "production_steps": total,
                "equilibration_steps": config.simulation.equilibration_steps
                if not parent and not checkpoint
                else 0,
                "production_time_ps": total * config.simulation.timestep_fs / 1000,
                "wall_seconds": elapsed,
                "device_hours": elapsed / 3600,
                "device_kind": "GPU"
                if config.simulation.platform in {"CUDA", "OpenCL", "HIP"}
                else "CPU",
                "force_evaluations": None,
                "force_evaluations_note": "Not instrumented; integration steps are reported separately.",
            },
        )
        manifest.status = "complete"
        logger.info("Completed %s: %d steps in %.2f s", directory, total, elapsed)
    except Exception as exc:
        manifest.status = "failed"
        write_json(directory / "error.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        manifest.save(directory)
    return directory
