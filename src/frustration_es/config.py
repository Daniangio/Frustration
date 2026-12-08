"""Strict, unit-explicit configuration; relative paths resolve from the YAML file."""

from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SystemConfig(StrictConfig):
    name: str = "ala2_water"
    topology: Path
    coordinates: Path | None = None
    forcefield: list[str] = ["amber14/protein.ff14SB.xml", "amber14/tip3pfb.xml"]
    periodic: bool = True
    cutoff_nm: float = Field(default=0.9, gt=0)


class SimulationConfig(StrictConfig):
    temperature_K: float = Field(default=300, gt=0)
    pressure_bar: float | None = Field(default=None, gt=0)
    timestep_fs: float = Field(default=2, gt=0, le=4)
    friction_per_ps: float = Field(default=1, gt=0)
    platform: Literal["CPU", "Reference", "CUDA", "OpenCL", "HIP"] = "CPU"
    precision: Literal["single", "mixed", "double"] = "mixed"
    device_index: str = "0"
    cpu_threads: int = Field(default=1, gt=0)
    seed: int = Field(default=12345, gt=0, lt=2**31)
    production_steps: int = Field(default=50000, gt=0)
    equilibration_steps: int = Field(default=5000, ge=0)
    minimize_max_iterations: int = Field(default=500, gt=0)


class OutputConfig(StrictConfig):
    directory: Path
    trajectory_stride_steps: int = Field(default=50, gt=0)
    checkpoint_stride_steps: int = Field(default=5000, gt=0)


class FeatureConfig(StrictConfig):
    representation: Literal["aligned_cartesian", "distances"] = "aligned_cartesian"
    selection: str = "not resname HOH WAT SOL and not element H"


class AlignmentConfig(StrictConfig):
    mode: Literal["all", "heavy", "selection"] = "heavy"
    selection: str = "not element H"


class ClusteringConfig(StrictConfig):
    space: Literal["all", "heavy", "invariants", "selection"] = "heavy"
    selection: str = "not element H"
    z: float = Field(default=3, gt=0)
    max_fit_frames: int = Field(default=5000, ge=20)
    max_neighbors: int = Field(default=100, ge=5)
    seed: int = Field(default=719, ge=0)


class FrustrationConfig(StrictConfig):
    horizons_ps: list[float] = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    metrics: list[Literal["path", "reversal"]] = ["path", "reversal"]
    epsilon: float = Field(default=1e-12, gt=0)
    null_samples: int = Field(default=512, ge=32)
    null_correlation: float = Field(default=0, gt=-1, lt=1)
    null_seed: int = Field(default=947, ge=0)
    chunk_frames: int = Field(default=4096, gt=1)


class KineticsConfig(StrictConfig):
    lag_frames: list[int] = [1, 2, 5, 10]
    basin_a: list[int] = []
    basin_b: list[int] = []


class AdaptiveConfig(StrictConfig):
    strategy: Literal["random", "novelty", "frustration", "frustration_diversity"] = "random"
    rounds: int = Field(default=2, gt=0)
    n_select: int = Field(default=2, gt=0)
    children_per_parent: int = Field(default=1, gt=0)
    workers: int = Field(default=1, gt=0)
    min_distance: float = Field(default=0, ge=0)
    max_per_trajectory: int = Field(default=1, gt=0)
    frustration_weight: float = Field(default=1, ge=0)
    novelty_weight: float = Field(default=1, ge=0)


class ExperimentConfig(StrictConfig):
    system: SystemConfig
    simulation: SimulationConfig = SimulationConfig()
    output: OutputConfig
    features: FeatureConfig = FeatureConfig()
    alignment: AlignmentConfig = AlignmentConfig()
    clustering: ClusteringConfig = ClusteringConfig()
    frustration: FrustrationConfig = FrustrationConfig()
    kinetics: KineticsConfig = KineticsConfig()
    adaptive: AdaptiveConfig = AdaptiveConfig()

    @model_validator(mode="after")
    def validate_science(self):
        dt = self.simulation.timestep_fs * self.output.trajectory_stride_steps / 1000
        for horizon in self.frustration.horizons_ps:
            ratio = horizon / dt
            if not np.isfinite(ratio) or not np.isclose(ratio, round(ratio)) or round(ratio) < 2:
                raise ValueError(
                    f"horizon {horizon} ps must be >=2 saved intervals ({dt} ps) "
                    "and an integer multiple of that interval"
                )
        if not self.frustration.horizons_ps or not self.frustration.metrics:
            raise ValueError("at least one horizon and metric are required")
        duration = self.simulation.production_steps * self.simulation.timestep_fs / 1000
        if max(self.frustration.horizons_ps) > duration:
            raise ValueError("production duration must cover every configured frustration horizon")
        if any(lag <= 0 for lag in self.kinetics.lag_frames):
            raise ValueError("kinetic lags must be positive")
        if self.simulation.pressure_bar is not None and not self.system.periodic:
            raise ValueError("pressure requires a periodic system")
        return self


def load_config(path: str | Path, *, require_inputs: bool = True) -> ExperimentConfig:
    path = Path(path).resolve()
    config = ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))
    for field in ("topology", "coordinates"):
        value = getattr(config.system, field)
        if value is not None:
            value = (path.parent / value).resolve()
            setattr(config.system, field, value)
            if require_inputs and not value.is_file():
                raise FileNotFoundError(f"{value}: prepare the system first (frustration prepare)")
    config.output.directory = (path.parent / config.output.directory).resolve()
    return config
