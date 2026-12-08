"""Factory pattern: construct OpenMM objects independently of orchestration."""

from dataclasses import dataclass

from openmm import (
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    OpenMMException,
    Platform,
    app,
    unit,
)

from frustration_es.config import ExperimentConfig


@dataclass
class OpenMMSimulationBundle:
    topology: object
    system: object
    integrator: object
    simulation: app.Simulation


class SimulationFactory:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def create(self, force_providers=()) -> OpenMMSimulationBundle:
        cfg = self.config
        pdb = app.PDBFile(str(cfg.system.topology))
        coordinates = app.PDBFile(str(cfg.system.coordinates or cfg.system.topology))
        if coordinates.topology.getNumAtoms() != pdb.topology.getNumAtoms():
            raise ValueError("topology and coordinates have different atom counts")
        if cfg.system.periodic and pdb.topology.getPeriodicBoxVectors() is None:
            raise ValueError("periodic simulation requires box vectors in the input PDB")
        ff = app.ForceField(*cfg.system.forcefield)
        kwargs = {
            "nonbondedMethod": app.PME if cfg.system.periodic else app.NoCutoff,
            "constraints": app.HBonds,
            "rigidWater": True,
        }
        if cfg.system.periodic:
            kwargs["nonbondedCutoff"] = cfg.system.cutoff_nm * unit.nanometer
        system = ff.createSystem(pdb.topology, **kwargs)
        # Optional bias adapters attach before Context creation; core has no PLUMED import.
        for provider in force_providers:
            provider.attach(system)
        settings = cfg.simulation
        if settings.pressure_bar is not None:
            barostat = MonteCarloBarostat(
                settings.pressure_bar * unit.bar, settings.temperature_K * unit.kelvin
            )
            barostat.setRandomNumberSeed(settings.seed)
            system.addForce(barostat)
        integrator = LangevinMiddleIntegrator(
            settings.temperature_K * unit.kelvin,
            settings.friction_per_ps / unit.picosecond,
            settings.timestep_fs * unit.femtosecond,
        )
        integrator.setRandomNumberSeed(settings.seed)
        try:
            platform = Platform.getPlatformByName(settings.platform)
        except Exception as exc:
            raise RuntimeError(
                f"OpenMM platform {settings.platform} unavailable; run "
                "frustration doctor or scripts/setup_env.sh --backend cuda12"
            ) from exc
        properties = {}
        supported = set(platform.getPropertyNames())
        for key, value in {
            "Precision": settings.precision,
            "DeviceIndex": settings.device_index,
            "Threads": str(settings.cpu_threads),
        }.items():
            if key in supported:
                properties[key] = value
        try:
            simulation = app.Simulation(pdb.topology, system, integrator, platform, properties)
        except OpenMMException as exc:
            raise RuntimeError(
                f"Cannot create OpenMM {settings.platform} context: {exc}. "
                "Check platform/driver compatibility; see README.md GPU setup."
            ) from exc
        simulation.context.setPositions(coordinates.positions)
        return OpenMMSimulationBundle(pdb.topology, system, integrator, simulation)
