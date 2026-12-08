# Frustration-Guided Enhanced Sampling

A modular research prototype for testing whether failed persistent molecular motion
contains information about kinetic bottlenecks. OpenMM handles dynamics; Python
handles invariant representations, trajectory frustration, independent evaluation,
adaptive allocation, plotting and experiment provenance.

The implemented workflow is **explicit-water Ala2 → invariant features → path and
reversal scores → null correction → high-dimensional density-peak basins and plots**.
Adaptive controllers and matched-budget launch infrastructure are also available.
The scientific hypothesis is unvalidated. MLP/OPES/protein experiments remain later
milestones, as required by the project specifications.

The earlier **11 ns pressure-equilibrated reference screen** used angle-based basin
references. Those results are historical and do not establish conclusions for the
current density-peak basin definition; see the
[historical diagnostic report](reports/milestone_1_equilibrated_reference.md).
Current kinetic basins are DADAPy clusters in the user-selected molecular space.
The [density-peak reanalysis report](reports/milestone_1_density_peaks.md) records
the updated implementation and results.

The next branch now implements **target-free direction proposals → paired velocity
micro-probes → independent ADP-basin shooting**, with a strict pre-transition split.
See [the directional workflow](docs/directional.md) and
[experiment results](reports/milestone_2_directional.md). The previous metrics and
reference experiments remain available; directional adaptive sampling, ML and OPES
await their scientific gates.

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

## Alignment and density-peak clustering

Choose settings interactively with menu **12**, then use the generated YAML for
experiments or reanalysis. Menu **13** rebuilds analysis from saved trajectories.

```bash
.venv/bin/frustration configure --config configs/ala2_equilibrated_reference.yaml \
  --output configs/custom_analysis.yaml
```

Alignment, frustration features and clustering features are independent choices:

```yaml
alignment:
  mode: heavy                 # all | heavy | selection
  selection: "protein and backbone"  # used only for mode: selection
features:
  representation: aligned_cartesian  # or distances
  selection: "not resname HOH WAT SOL and not element H"
clustering:
  space: heavy                # all | heavy | invariants | selection
  selection: "not element H"  # used for invariants or selection
  z: 3                        # ADP merging significance; no cluster count
  max_fit_frames: 5000         # seeded discovery subsample, not number of clusters
  max_neighbors: 100
  seed: 719
```

`all` means every topology atom; `heavy` means `not element H`. **Both include
solvent**. To fit or cluster only the capped Ala2 peptide, use `mode: selection`
and/or `space: selection` with `resname ACE ALA NME and not element H`.
[configs/ala2_density_peaks.yaml](configs/ala2_density_peaks.yaml) is this explicit
solute-only example. Default clustering remains all heavy atoms.

Every atom selection uses the [MDAnalysis selection language](https://docs.mdanalysis.org/stable/documentation_pages/selections.html).
Examples shown by the interactive runner:

| Selection | Atoms |
| --- | --- |
| `all` | Entire system |
| `not element H` | Heavy atoms, including solvent oxygen |
| `protein and backbone` | Recognized protein backbone atoms |
| `resname ACE ALA NME and not element H` | Capped Ala2 heavy atoms |
| `resid 1:10 and name N CA C O` | Named backbone atoms in residues 1–10 |
| `not resname HOH WAT SOL and not element H` | Heavy atoms excluding named water residues |

Selections are evaluated once on the PDB reference, in topology order; `resid`
uses PDB residue numbers and `index` is zero-based. Alignment requires at least
three selected atoms and transforms the entire frame using the fitted rotation
and translation. Clustering then uses its own atom set. `invariants` means all
pairwise interatomic distances on `clustering.selection`, removing rigid motions;
it requires at least two atoms and grows quadratically with atom count. Coordinate
spaces use aligned Cartesian coordinates. Molecules are made whole before these
transforms; different solvent molecules are not unwrapped into one global object.
Solvent identity, diffusion and imaging can dominate a whole-system clustering;
choose a molecular selection when investigating solute conformations.

DADAPy uses PAk density, a 2NN intrinsic-dimension estimate, and ADP clustering.
`z: 3` is the default; larger Z merges peaks more aggressively. Its exact branch is
[`cluster_predict_develop`](https://github.com/sissa-data-science/DADApy/tree/cluster_predict_develop),
matching [PHASE's dependency](https://github.com/limresgrp/PHASE/blob/master/requirements.txt).
`uv.lock` fixes commit `92ddab857f71c088cadac94fec759086e8a3f03d`. This branch
requires NumPy <2; compatible NumPy, MDTraj and PyArrow versions are locked.
Supported Python versions are 3.11 and 3.12. DADAPy is a core CPU dependency;
OpenMM GPU installation remains optional through `--backend cuda12|cuda13`.

The campaign evaluators (`assess`, `validate-kinetics`) fit one shared model using discovery trajectories only, with a seeded
maximum of 5,000 distinct fitting frames by default. Other frames use DADAPy's
`predict_cluster_ADP`, including its halo prediction. Full cluster labels define
basins for counts, MSMs and passage times. ADP's density-based halo only identifies
excursions between the same clusters for optional transition-path diagnostics.
Angles, frustration scores and requested cluster counts never define these basins.
Ramachandran plots are optional Ala2 visualizations colored by cluster labels.

Old saved configs/caches using `bins_per_angle` and MDTraj selection syntax must be
reanalyzed. Original trajectories and reports can be preserved with:

```bash
.venv/bin/frustration reanalyze-campaign \
  --campaign runs/ala2_equilibrated_reference \
  --config configs/ala2_density_peaks.yaml --output runs/ala2_density_peaks
.venv/bin/frustration assess --campaign runs/ala2_density_peaks \
  --output reports/ala2_density_peaks_screening
.venv/bin/frustration validate-kinetics --campaign runs/ala2_density_peaks \
  --output reports/ala2_density_peaks_kinetics
```

Use new output directories on repeat invocations. Reanalysis links the original
MD inputs, writes new feature/label files and preserves the original test group
without opening it. It does not run dynamics. Old reference state labels are
ignored; campaign evaluators fit their shared discovery-only ADP model afresh.
A standalone `reference` command (also used for per-run simulation plots) fits an
exploratory single-run model; its labels are ignored by campaign evaluators.
Saved numerical model archives support `DensityPeakModel.load` for prediction
without refitting.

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
.venv/bin/frustration assess --campaign runs/ala2_density_peaks \
  --output reports/screening_20261207
```

The discovery runs provide independent reference counts and a fitted Gaussian
increment-covariance null. Validation runs screen path/reversal associations with
density-peak basin persistence at 1, 5 and 10 ps reference lags. The predefined primary
diagnostic is path frustration at 1 ps with a 10 ps reference lag. Other
metric/horizon combinations are exploratory. Density-conditioned shuffles are
descriptive controls, not confidence intervals or significance tests.

The held-out test seed is simulated but not labeled, plotted or opened by
`assess`. Outputs include physical temperature/energy/density diagnostics,
cross-seed population comparisons, pooled lag diagnostics, null sensitivity and
validation correlations. These do not automatically pass a scientific gate;
density-peak basin persistence is not a validated kinetic bottleneck. Both workflows
are also available in the interactive shell menu, along with pressure preparation.

### Core kinetics and local controls

```bash
.venv/bin/frustration validate-kinetics --campaign runs/ala2_density_peaks \
  --output reports/equilibrated_reference/kinetics
```

This independent evaluator learns high-dimensional density-peak basins from
discovery data, checks lag times and validation Chapman–Kolmogorov discrepancies,
and reports leave-one-discovery-run-out sensitivity conditional on the fitted
clustering. Basin entry-to-entry passages retain right censoring; restricted means
are not equilibrium MFPT estimates. Completed inter-cluster excursions through
ADP halo points provide an exploratory transition-path indicator. Its probability
is estimated in the chosen clustering space from discovery neighbors, without an
angle grid or additional slow-mode basin split. Insufficient transitions or only
one discovered cluster leave associations undefined.

The same discovery density-peak clusters supply local covariance controls and affine Gaussian
coordinate dynamics with restoring drift. The latter tests whether ordinary
confinement can explain high scores. These remain linear sensitivity models, not
exact constrained molecular dynamics. Model fit runs and coefficients are recorded.
Uncertainty resamples entire validation trajectories, conditional on the fixed
discovery model. The held-out test group remains unopened.

To increase independent replication without changing existing trajectories:

```bash
.venv/bin/frustration augment-reference --campaign runs/new_reference_campaign \
  --discovery-seeds 8202 8303 --validation-seeds 8404 8505
```

Augmentation requires a completed campaign, distinct new seeds and matching saved
configuration. It preserves the held-out test group, records the exploratory sample
size increase and prevents simultaneous augmentations with an exclusive lock.
Assessment outputs use a new directory so earlier results remain available.
Reanalysis views cannot be augmented; use an MD campaign with the current config schema.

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
  clustering/          DADAPy adapter, held-out prediction and saved models
  kinetics/            cluster basin states, MSM, committor and MFPT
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

- [Current research roadmap](todo/README.md)
- [Python/OpenMM implementation plan](todo/01_python_openmm_implementation.md)
- [Experimental protocol and go/no-go criteria](todo/02_experimental_plan.md)
- [Implementation contract](todo/03_llm_implementation_instructions.md)
- [References](todo/04_references.md)
- [Directional escape and active probing](todo/05_directional_escape_and_active_probing.md)
- [Input provenance and license](data/inputs/SOURCES.md)

`graphify-out/graph.html`, `graph.json` and `GRAPH_REPORT.md` map the original six
research documents. They describe requirements, not implementation completion.
OPES is intentionally deferred and will use the maintained OpenMM-PLUMED interface;
see [the plugin project](https://github.com/openmm/openmm-plumed). It is not a core
dependency and no OPES engine is reimplemented here.
