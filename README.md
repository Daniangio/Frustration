# Frustration-Guided Enhanced Sampling

A modular research prototype for testing whether failed persistent molecular motion
contains information about kinetic bottlenecks. OpenMM handles dynamics; Python
handles invariant representations, trajectory frustration, independent evaluation,
adaptive allocation, plotting and experiment provenance.

The implemented workflow is **explicit-water Ala2 → invariant features → path and
reversal scores → null correction → independent phi/psi diagnostics and plots**.
Adaptive controllers and matched-budget launch infrastructure are also available.
The scientific hypothesis is unvalidated. MLP/OPES/protein experiments remain later
milestones, as required by the project specifications.

The latest **11 ns pressure-equilibrated reference screen** found no reproducible
positive bottleneck association for the tested path/reversal definitions. This
does not justify learned biasing yet; see the
[results and diagnostic report](reports/milestone_1_equilibrated_reference.md).

## Quick start

Requires Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a
supported Python (the project selects 3.12). uv creates `.venv` and installs the
editable package and development tools from the committed `uv.lock`.

```bash
./scripts/setup_env.sh                         # CPU environment
./scripts/run_experiments.sh                   # interactive experiment menu
```

For NVIDIA GPU support:

```bash
./scripts/setup_env.sh --backend cuda12        # tested on this workstation
./scripts/setup_env.sh --backend cuda12 --verify
```

`cuda12` pins CUDA toolkit wheels to 12.8: newer cu12 wheels initially produced
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION` with this workstation's 570.169 driver.
`--backend cuda13` is available for compatible newer drivers and has not been
validated here. Install the GPU driver separately. The official
[OpenMM installation guide](https://docs.openmm.org/latest/userguide/application/01_getting_started.html)
documents platform requirements and installation verification. Unsupported platforms
fail explicitly; the code never silently switches an experiment to CPU.

`--learning` installs optional PyTorch for later surrogate work; training and OPES
are not part of this milestone. Run the setup script again to change extras.
The shell menu uses the existing `.venv` directly so selected extras remain installed.
If using uv yourself, preserve extras, e.g. `uv run --extra cuda12 frustration doctor`.
A plain `uv sync` can remove optional packages.

## Noninteractive commands

From the repository root, after setup:

```bash
.venv/bin/frustration prepare --config configs/ala2_reference.yaml
.venv/bin/frustration experiment --config configs/ala2_smoke.yaml

# Three independent seeds; change output directories on later invocations.
for seed in 12345 23456 34567; do
  .venv/bin/frustration experiment --config configs/ala2_cuda.yaml \
    --seed "$seed" --output "runs/reference_seed_$seed"
done
```

Preparation uses the vendored capped peptide and requires no downloads at runtime.
It adds explicit TIP3P-FB water, then simulations minimize and equilibrate with
Amber ff14SB, HBond constraints and `LangevinMiddleIntegrator`. Default production
is NVT at 300 K, 2 fs. Setting `pressure_bar` enables a seeded Monte Carlo barostat.
The short reference configs provide 100 ps per seed for initial exploration;
actual reference lengths must be chosen from observed convergence and transition
statistics. The 2 ps smoke config checks engineering only.

Each workflow stage can also run separately:

```bash
.venv/bin/frustration simulate --config configs/ala2_reference.yaml
.venv/bin/frustration analyze --config configs/ala2_reference.yaml
.venv/bin/frustration reference --config configs/ala2_reference.yaml
.venv/bin/frustration plot --config configs/ala2_reference.yaml
.venv/bin/frustration doctor
```

Every command supports `--help`. YAML input/output paths resolve relative to the
**configuration file**, while command-line `--output` resolves from the working
directory. Unknown YAML fields are errors. Horizons must span at least two complete
saved intervals; changing stride may require changing horizons. Existing run and
prepared-system paths are never overwritten. For reanalysis, point `output.directory`
at the existing run or use its saved `config.yaml`.

## Independent reference screening

Pressure-equilibrate the solvent before generating the next scientific reference
ensemble. The original `ala2_reference.yaml`, `ala2_cuda.yaml` and
`ala2_screening.yaml` preserve the initial low-density fixed-volume baseline for
comparison; use `ala2_equilibrated_reference.yaml` for new reference work.

```bash
.venv/bin/frustration equilibrate --config configs/ala2_density_equilibration.yaml \
  --prepared-output data/prepared/ala2_water_equilibrated.pdb
.venv/bin/frustration physical --run runs/ala2_density_equilibration_20261207
```

The `equilibrate` command runs NPT and exports a sampled configuration near the
final-half mean volume without rescaling its coordinates. The original input is
preserved. Density/temperature/energy time series and an export provenance sidecar
are saved. `export-prepared` can export another snapshot from an already completed
NPT run without repeating dynamics. New destinations are required for repeated runs.

```bash
.venv/bin/frustration reference-campaign --config configs/ala2_equilibrated_reference.yaml \
  --discovery-seeds 7101 7202 7303 --validation-seeds 7404 7505 --test-seeds 7606
```

This configuration starts with 1 ns per seed, not a claim of convergence. Increase
lengths only in response to coverage and kinetic lag diagnostics. The physical
preparation and the original screening results are documented in
[the screening report](reports/milestone_1_screening.md).

The next scientific step is an explicitly partitioned unbiased campaign. The
screening configuration provides six 500 ps trajectories with 100 ps equilibration
per trajectory. Check the configured GPU index and choose a new output directory
before launching another campaign.

```bash
.venv/bin/frustration reference-campaign --config configs/ala2_screening.yaml \
  --discovery-seeds 1101 2202 3303 --validation-seeds 4404 5505 --test-seeds 6606
.venv/bin/frustration assess --campaign runs/ala2_screening_20261207 \
  --output reports/screening_20261207
```

The discovery runs provide independent reference counts and a fitted Gaussian
increment-covariance null. Validation runs screen path/reversal associations with
coarse-grid persistence at 1, 5 and 10 ps reference lags. The predefined primary
diagnostic is path frustration at 1 ps with a 10 ps reference lag. Other
metric/horizon combinations are exploratory. Density-conditioned shuffles are
descriptive controls, not confidence intervals or significance tests.

The held-out test seed is simulated but not labeled, plotted or opened by
`assess`. Outputs include physical temperature/energy/density diagnostics,
cross-seed population comparisons, pooled lag diagnostics, null sensitivity and
validation correlations. These do not automatically pass a scientific gate;
coarse-grid persistence is not a validated kinetic bottleneck. Both workflows
are also available in the interactive shell menu, along with pressure preparation.

### Core kinetics and local controls

```bash
.venv/bin/frustration validate-kinetics --campaign runs/ala2_equilibrated_reference \
  --output reports/equilibrated_reference/kinetics
```

This independent evaluator fits periodic density cores on discovery angles only,
checks lag times and validation Chapman–Kolmogorov discrepancies, and reports
leave-one-discovery-run-out sensitivity. It separates fast core exchanges from a
two-basin split of the slow discovery mode. Completed transition-path probabilities
are estimated on discovery data, then compared with validation frustration labels.
Unfinished passages remain right-censored; restricted passage means are not
equilibrium MFPT estimates.

Target-free feature clusters supply local covariance controls and affine Gaussian
coordinate dynamics with restoring drift. The latter tests whether ordinary
confinement can explain high scores. These remain linear sensitivity models, not
exact constrained molecular dynamics. Model fit runs and coefficients are recorded.
Uncertainty resamples entire validation trajectories, conditional on the fixed
discovery model. The held-out test group remains unopened.

To increase independent replication without changing existing trajectories:

```bash
.venv/bin/frustration augment-reference --campaign runs/ala2_equilibrated_reference \
  --discovery-seeds 7707 7808 --validation-seeds 7909 8010 8111
```

Augmentation requires a completed campaign, distinct new seeds and matching saved
configuration. It preserves the held-out test group, records the exploratory sample
size increase and prevents simultaneous augmentations with an exclusive lock.
Assessment outputs use a new directory so earlier results remain available.

To restore a compatible binary checkpoint into a new run directory:

```bash
.venv/bin/frustration simulate --config configs/ala2_reference.yaml \
  --checkpoint runs/ala2_reference/checkpoint.chk --output runs/continued_reference
```

## Modules

```text
src/frustration_es/
  simulation/          preparation, factory, run lifecycle and restart state
  features/            periodic unwrapping, Kabsch alignment, distances
  frustration/         vectorized path/reversal metrics and seeded null models
  enhanced_sampling/   selectors, parallel adaptive controller, matched campaigns
  kinetics/            independent reference states, MSM, committor and MFPT
  analysis/            labels, diagnostic statistics, thermodynamics, costs
  plotting/            headless diagnostic figures
  learning/            trajectory-level dataset splits and normalization
  config.py            validated, unit-explicit schemas
  io.py                chunked HDF5 trajectory writer
  provenance.py        manifests, hashes, seeds and software versions
  cli.py               command dispatch
```

See [architecture and extension points](docs/architecture.md) for Factory/Strategy
patterns, protocols, dependency direction, storage conventions and limitations.
Reaction coordinates and kinetic references never enter the target-free feature
or learning modules. Raw history-dependent frustration is not an instantaneous CV.

## Adaptive controls and matched campaigns

Use these after reference evidence supports the relevant research milestones.
Completed initial runs must have labels and matching system/analysis settings.
The adaptive example's timestep and saved stride match the reference configs.

```bash
.venv/bin/frustration campaign --config configs/ala2_adaptive.yaml \
  --initial-runs runs/reference_seed_12345 runs/reference_seed_23456

# Separate output directory for a repeated comparison.
# Edit a copy of ala2_adaptive.yaml so output.directory is ../runs/comparison.
.venv/bin/frustration compare --config configs/comparison.yaml \
  --initial-runs runs/reference_seed_12345 runs/reference_seed_23456 \
  --seeds 101 202 303 404 505

.venv/bin/frustration benchmark \
  --runs runs/reference_seed_12345 runs/reference_seed_23456 \
  --output runs/reference_costs.json
```

Strategies are random, novelty, frustration and frustration plus diversity.
Diversity weights, minimum distance, ancestry limits, branching and workers are
configured explicitly. An uncertainty selector requires externally supplied model
uncertainties; there is no fabricated uncertainty baseline. Branches use completed
trailing history, record ancestry and draw fresh velocities with distinct seeds.

`compare` matches production integration steps and records actual device and
analysis time. Shared initialization costs must be counted equally. It does not
claim thermodynamic correctness or independent transition rates for adaptively
restarted samples. Force evaluations are explicitly marked uninstrumented rather
than equated with steps. CPU device-hours mean allocated execution wall-hours,
not measured core-hours; small smoke runtimes include startup and minimization.

## Outputs and validation

Each MD run includes `config.yaml`, `run_manifest.json`, `seed.json`,
`software_versions.json`, `system_metadata.json`, `trajectory_manifest.json`,
`metrics.json`, `topology.pdb`, `trajectory.h5`, XML system/integrator/state and a
binary checkpoint. Analysis adds `features.h5`, Parquet labels, reference frames,
MSM matrices/diagnostics, `analysis_metrics.json` and `plots/`.

Labels include anchor frame/time, horizon, representation, raw score, null mean,
null standard deviation and z-score. Stationary windows are undefined (NaN).
The configured isotropic Gaussian/AR(1) null is a control, **not** a locally
calibrated physical null. OU and block-shuffle utilities are available for further
sensitivity studies. Whole-trajectory train/validation/test splitting is enforced
by the dataset API. No MLP or TorchScript implementation is claimed yet.

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
bash -n scripts/setup_env.sh scripts/run_experiments.sh
```

Tests include analytical trajectories, rigid invariance, periodic reconstruction,
independent null samples, leakage-safe splits, deterministic constrained selection,
analytical kinetic models, HDF5 roundtrips, checkpoint restoration, full analysis
and parallel adaptive children. CPU CI is supplied in `.github/workflows/tests.yml`.
Actual explicit-water CPU/CUDA smoke runs and plot inspection are documented in
[the engineering milestone report](reports/milestone_1.md).

## Research documents

- [Scientific specification](00_project_specification.md)
- [Python/OpenMM implementation plan](01_python_openmm_implementation.md)
- [Experimental protocol and go/no-go criteria](02_experimental_plan.md)
- [Implementation contract](03_llm_implementation_instructions.md)
- [References](04_references.md)
- [Input provenance and license](data/inputs/SOURCES.md)

`graphify-out/graph.html`, `graph.json` and `GRAPH_REPORT.md` map the original six
research documents. They describe requirements, not implementation completion.
OPES is intentionally deferred and will use the maintained OpenMM-PLUMED interface;
see [the plugin project](https://github.com/openmm/openmm-plumed). It is not a core
dependency and no OPES engine is reimplemented here.
