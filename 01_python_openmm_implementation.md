# Python + OpenMM Implementation Specification

## 1. Goal

Implement a reproducible research codebase for frustration-guided enhanced sampling. The code must support:

1. OpenMM molecular dynamics;
2. trajectory storage and streaming analysis;
3. invariant feature extraction;
4. multiple frustration definitions;
5. independent kinetic-reference analysis;
6. supervised learning of a state-conditioned frustration surrogate;
7. frustration-guided adaptive sampling;
8. OPES integration through OpenMM-PLUMED;
9. baseline CV learning;
10. automated benchmark reporting.

The implementation should be modular enough that a future E(3)-GNN can replace the simple Phase-1 encoder without changing the simulation orchestration layer.

---

## 2. Recommended environment

Use Python 3.10 or another project-supported version with a pinned environment.

Suggested core packages:

```text
python
openmm
numpy
scipy
pandas
xarray
h5py
mdtraj
scikit-learn
pytorch
matplotlib
seaborn  # optional for analysis only; not required by the core library
pyyaml
pydantic
```

Optional enhanced-sampling integration:

```text
plumed
openmm-plumed
```

Optional later packages:

```text
deeptime
pyemma
mlcolvar
```

Use OpenMM's current LangevinMiddleIntegrator for the baseline thermostat unless a benchmark requires a different integrator. OpenMM currently documents LangevinMiddleIntegrator as a preferred Langevin discretization for configurational sampling.

---

## 3. OpenMM simulation layer

### 3.1 System preparation

Create a `SimulationFactory` that accepts:

```python
SimulationFactory(
    topology_file,
    coordinate_file,
    forcefield_files,
    temperature,
    pressure=None,
    timestep_fs=2.0,
    friction_per_ps=1.0,
    constraints="HBonds",
    platform_name="CUDA",
    precision="mixed",
)
```

The factory returns:

```python
OpenMMSimulationBundle(
    topology,
    system,
    integrator,
    simulation,
)
```

Do not hard-code atom indices inside scientific code. Store atom selections in the system configuration.

### 3.2 Baseline integrator

Recommended initial choice:

```python
integrator = openmm.LangevinMiddleIntegrator(
    temperature,
    friction,
    timestep,
)
```

Use explicit units.

For production tests, include deterministic seed control for the integrator when supported, but do not assume that identical seeds guarantee identical trajectories across all platforms; OpenMM documents that some platform algorithms can be nondeterministic.

### 3.3 Saving state

Save:

- PDB topology;
- coordinates;
- velocities when required for restart;
- periodic box vectors;
- random seed;
- force field identifier;
- integrator settings;
- analysis stride;
- frame index and physical time.

For long campaigns, prefer HDF5 or an established trajectory format rather than thousands of individual files.

---

## 4. Project repository layout

Use this structure:

```text
frustration-es/
├── README.md
├── pyproject.toml
├── environment.yml
├── configs/
│   ├── ala2_reference.yaml
│   ├── ala2_adaptive.yaml
│   ├── ala2_opes.yaml
│   └── ala10.yaml
├── frustration_es/
│   ├── __init__.py
│   ├── config.py
│   ├── units.py
│   ├── io.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── factory.py
│   │   ├── runner.py
│   │   └── restart.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── alignment.py
│   │   ├── internal_coords.py
│   │   ├── distances.py
│   │   └── representation.py
│   ├── frustration/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── path.py
│   │   ├── persistence.py
│   │   ├── return_probability.py
│   │   ├── predictive.py
│   │   └── null_models.py
│   ├── kinetics/
│   │   ├── __init__.py
│   │   ├── state_assignment.py
│   │   ├── msm.py
│   │   ├── committor.py
│   │   └── mfpt.py
│   ├── learning/
│   │   ├── __init__.py
│   │   ├── datasets.py
│   │   ├── mlp.py
│   │   ├── uncertainty.py
│   │   └── torchscript_export.py
│   ├── adaptive_sampling/
│   │   ├── __init__.py
│   │   ├── selectors.py
│   │   ├── launcher.py
│   │   ├── allocation.py
│   │   └── bookkeeping.py
│   ├── opes/
│   │   ├── __init__.py
│   │   ├── plumed.py
│   │   └── model_export.py
│   └── analysis/
│       ├── __init__.py
│       ├── pmf.py
│       ├── kinetics.py
│       ├── coverage.py
│       └── reports.py
├── scripts/
│   ├── run_unbiased.py
│   ├── compute_frustration.py
│   ├── build_reference.py
│   ├── train_frustration.py
│   ├── adaptive_round.py
│   ├── export_torchscript.py
│   ├── run_opes.py
│   └── benchmark.py
└── tests/
    ├── test_features.py
    ├── test_frustration.py
    ├── test_null_models.py
    ├── test_selection.py
    ├── test_io.py
    └── test_reproducibility.py
```

---

## 5. Configuration design

Use YAML to prevent scientific parameters from being buried in source code.

Example:

```yaml
system:
  name: ala2_water
  topology: data/ala2/ala2.pdb
  coordinates: data/ala2/ala2_equilibrated.pdb
  forcefield:
    - amber14/protein.ff14SB.xml
    - amber14/tip3pfb.xml

simulation:
  temperature_K: 300.0
  friction_per_ps: 1.0
  timestep_fs: 2.0
  ensemble: NVT
  platform: CUDA
  precision: mixed
  seed: 12345

output:
  trajectory_stride_steps: 500
  checkpoint_stride_steps: 50000
  state_stride_steps: 5000

frustration:
  representation: aligned_heavy_atoms
  horizons_ps: [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
  metric: path_efficiency
  epsilon: 1.0e-8
  normalize: null_model_zscore

learning:
  model: mlp
  hidden_dims: [256, 256]
  activation: silu
  dropout: 0.0
  batch_size: 1024
  learning_rate: 1.0e-3
  weight_decay: 1.0e-5
  epochs: 200
  early_stopping_patience: 20

adaptive_sampling:
  enabled: true
  round_length_ps: 50.0
  num_children: 32
  selection_strategy: diversity_weighted_frustration
  top_fraction: 0.1

opes:
  enabled: false
  cv_name: frustration
  bias_factor: 10.0
  sigma: 0.05
```

---

## 6. Feature extraction

### 6.1 Alignment

The trajectory representation should remove global translation/rotation from the solute before computing Cartesian displacement-based frustration.

Implement a Kabsch alignment function with:

```python
align_frames(
    xyz,
    reference_xyz,
    atom_indices,
) -> aligned_xyz
```

Do not use the target transition coordinate for alignment.

### 6.2 Dihedral representation

Implement periodic-safe encoding:

```python
[sin(phi_1), cos(phi_1), ..., sin(phi_n), cos(phi_n)]
```

Do not train regressors directly on raw angles unless the target representation explicitly handles periodicity.

### 6.3 Distance representation

For later systems, implement normalized pairwise distances among selected heavy atoms or a contact-map representation.

The feature API should always return a dense array with metadata identifying the selected atoms/features.

---

## 7. Frustration API

Define an abstract interface:

```python
class FrustrationMetric(Protocol):
    name: str

    def compute(
        self,
        features: np.ndarray,
        times: np.ndarray,
        horizon: float,
        **kwargs,
    ) -> np.ndarray:
        """Return one frustration value per eligible anchor frame."""
```

Implement:

- `PathEfficiencyFrustration`
- `DirectionalReversalFrustration`
- `ReturnFrustration`
- `PredictiveUncertaintyFrustration`
- `NullCorrectedFrustration`

All metrics must expose:

```python
metric.metadata
metric.required_history
metric.required_future
metric.normalization
```

---

## 8. Path-efficiency implementation

Given a batch of feature trajectories:

```python
path_length = np.sum(np.linalg.norm(np.diff(z_window, axis=0), axis=-1))

net_displacement = np.linalg.norm(z_window[-1] - z_window[0])

f = 1.0 - net_displacement / (path_length + eps)
```

Then clip only for numerical safety:

```python
f = np.clip(f, 0.0, 1.0)
```

Do not treat this raw value as physically calibrated. Perform null-model correction.

---

## 9. Null models

This component is essential.

A random diffusive trajectory can have low path efficiency even without any kinetic trap.

Implement at least:

1. independent Gaussian random walk;
2. correlated Ornstein-Uhlenbeck process;
3. trajectory phase randomization / block shuffling;
4. local diffusion-preserving surrogate if feasible.

For each metric, estimate a local null expectation and variance as a function of local step scale and horizon.

Then define a normalized score such as

`F_z = (F_raw - mean_null) / (std_null + eps)`.

The null model must not use future information from the physical trajectory beyond the data explicitly available for the test.

---

## 10. Frustration labels

For each anchor frame `t`, store:

```text
trajectory_id
frame_index
time_ps
horizon_ps
frustration_raw
frustration_normalized
representation_id
local_density
optional_state_label
optional_committor
```

Use a tabular Parquet file for labels and a separate array store for large feature tensors.

---

## 11. Data splitting

Never randomly split frames from a single highly correlated trajectory into train/test.

The primary split must be trajectory-based:

```text
train trajectories
validation trajectories
held-out test trajectories
```

For stronger tests, also use contiguous temporal blocks.

When multiple adaptive rounds exist, hold out an entire adaptive round if the goal is to test out-of-distribution generalization.

---

## 12. State-conditioned frustration model

Phase-1 model:

```python
MLP(
    input_dim=d,
    hidden_dims=[256, 256],
    activation=SiLU,
    output_dim=1,
)
```

Target:

```text
normalized frustration at one selected horizon
```

Use Huber loss or MSE initially.

Recommended training outputs:

- train loss;
- validation loss;
- test loss;
- calibration plot;
- residual vs local density;
- residual vs frustration;
- residual vs distance from reference transition region.

Do not use the known `(phi, psi)` values as input features in the main model.

---

## 13. Multi-horizon model

Extend to

```python
f_theta(x) -> [F_tau1, F_tau2, ..., F_tauK]
```

with a shared encoder and separate output heads.

A simple objective is

`L = sum_k lambda_k * loss(F_pred_k, F_target_k)`.

Use log-spaced or physically motivated horizons rather than hundreds of arbitrary values.

---

## 14. Frustration-guided adaptive sampling

This is the first actual enhanced-sampling controller.

### 14.1 Round structure

One adaptive round:

```text
1. Load a pool of current trajectory endpoints.
2. Compute frustration scores.
3. Rank candidates.
4. Enforce diversity constraints.
5. Select restart configurations.
6. Launch independent short OpenMM trajectories.
7. Save all descendants.
8. Recompute labels.
9. Retrain or update the frustration model if enabled.
10. Repeat.
```

### 14.2 Candidate score

Do not simply choose the top-N most frustrated points because this can cause mode collapse.

Use:

`selection_score = alpha * normalized_frustration + beta * novelty - gamma * local_overcrowding`

with explicit coefficients in the config.

The first baseline should include a pure-high-frustration strategy. The preferred method can then add diversity.

### 14.3 Diversity selection

Use greedy farthest-point sampling in feature space or clustering.

Selection should enforce:

- no two selected points closer than a configurable threshold;
- approximately balanced trajectory ancestry;
- optional maximum number of children per parent trajectory.

---

## 15. Adaptive sampling controls

Implement three selection strategies:

```text
uniform_random
novelty_only
frustration_only
frustration_plus_diversity
```

Later add:

```text
uncertainty_only
uncertainty_plus_diversity
```

This isolates whether the benefit comes from frustration or simply active exploration.

---

## 16. OPES integration

### 16.1 Do not implement OPES from scratch in Phase 1

Use the OpenMM-PLUMED plugin to connect an OpenMM simulation to PLUMED. This plugin exposes `PlumedForce`, allowing PLUMED control scripts to act as forces in an OpenMM `System`.

This is an engineering choice, not a conceptual dependence. The Python research code remains the source of the learned CV.

### 16.2 Static learned CV via TorchScript

PLUMED's PYTORCH module can load TorchScript models as collective variables. Therefore the intended path is:

```text
PyTorch model
   |
   v
TorchScript export
   |
   v
PLUMED PYTORCH_MODEL
   |
   v
OPES
   |
   v
OpenMM via openmm-plumed
```

The environment must be tested carefully because the PLUMED PYTORCH interface depends on LibTorch compatibility.

### 16.3 Phase-1 OPES experiment

Use a frozen frustration model trained on unbiased data.

Do not adapt the model during the same first OPES benchmark.

Compare:

```text
OPES(phi,psi)
OPES(slow_CV)
OPES(frustration_surrogate)
```

This isolates the effect of the CV.

### 16.4 Later online model updates

Only after the frozen-model experiment is stable:

```text
MD -> score -> retrain -> export -> restart OPES
```

Do not hot-swap a model inside a running biased simulation unless the bias continuity and reweighting implications are explicitly handled.

---

## 17. Recommended first OPES setup

The first OPES experiment should reproduce a conventional alanine-dipeptide benchmark with known `(phi, psi)` CVs.

This serves two purposes:

1. verify the OpenMM-PLUMED integration;
2. establish the biasing/reweighting pipeline before introducing the learned CV.

Only after this baseline works should the learned CV be inserted.

---

## 18. OpenMM custom force route

OpenMM's `CustomCVForce` can express an energy as a function of CVs implemented as Force objects. This is useful for simple analytic CVs and later for tabulated approximations.

For a neural-network CV, do not attempt to translate an arbitrary PyTorch model into a massive symbolic OpenMM expression.

Use one of:

1. PLUMED + TorchScript;
2. a purpose-built OpenMM plugin;
3. a tabulated surrogate only for low-dimensional debugging.

A custom OpenMM plugin is a later optimization, not a Phase-1 requirement.

---

## 19. Kinetic reference analysis

The reference analysis must remain independent of the learned frustration.

For alanine dipeptide:

1. calculate `(phi, psi)` for interpretation;
2. define metastable states from an independent reference trajectory;
3. construct an MSM or another validated kinetic estimator;
4. estimate the committor between selected basins;
5. estimate state-to-state MFPTs;
6. locate transition-rich / low-committor regions.

Then evaluate whether high frustration is enriched in these regions.

The reference pipeline may use `deeptime` or `PyEMMA` if available, but all state definitions and lag times must be documented.

---

## 20. No leakage rule

The following are forbidden as inputs to the main frustration model:

- known target states;
- committor values;
- transition labels;
- `(phi, psi)` if the scientific claim is coordinate-free;
- MSM state identities;
- future trajectory information during online control.

They may be used for **evaluation only**.

---

## 21. Unit tests

### Feature tests

- Kabsch alignment preserves distances.
- Periodic dihedral encoding is continuous at ±pi.
- pairwise distances are invariant to rigid rotation.

### Frustration tests

- straight-line trajectory gives low path frustration;
- perfectly reversing trajectory gives high reversal frustration;
- constant-position trajectory is handled without division-by-zero;
- path metric is invariant to global translation/rotation after alignment;
- null-model normalization is stable for short windows.

### Sampling tests

- selector never returns duplicate frame IDs;
- ancestry limits are respected;
- diversity threshold is respected;
- random strategy is reproducible with a fixed seed.

### ML tests

- saved model reload reproduces predictions;
- TorchScript predictions match Python model within tolerance;
- batched and unbatched inference agree.

### Simulation tests

- short OpenMM run completes;
- restart from checkpoint reproduces state within documented tolerance;
- OpenMM-PLUMED plugin loads when optional dependencies are installed;
- conventional OPES baseline produces a finite trajectory and expected COLVAR output.

---

## 22. Performance requirements

The frustration calculation must be vectorized. Avoid Python loops over frames.

For large trajectories:

- process in chunks;
- memory-map arrays where possible;
- cache representations;
- avoid repeatedly parsing topology;
- separate expensive feature extraction from cheap metric evaluation.

Model training should be performed on GPU when available, but report training cost separately from MD cost.

---

## 23. Reproducibility

Every run must write:

```text
config.yaml
software_versions.json
seed.json
system_metadata.json
trajectory_manifest.json
metrics.json
```

Record:

- OpenMM version;
- platform;
- CUDA/runtime information when available;
- PyTorch version;
- PLUMED/OpenMM-PLUMED version when used;
- git commit hash;
- hostname;
- all random seeds.

---

## 24. Minimum viable implementation order

### Phase A

1. project skeleton;
2. OpenMM alanine-dipeptide simulation;
3. trajectory output;
4. feature extraction;
5. frustration metrics;
6. null models.

### Phase B

7. long unbiased reference;
8. kinetics analysis;
9. frustration-vs-bottleneck plots;
10. correlation and enrichment tests.

### Phase C

11. adaptive sampling controller;
12. novelty and random controls;
13. computational efficiency benchmarks.

### Phase D

14. MLP frustration surrogate;
15. held-out trajectory evaluation;
16. TorchScript export.

### Phase E

17. conventional OPES through OpenMM-PLUMED;
18. learned frustration CV;
19. reweighting;
20. kinetics/thermodynamics benchmark.

### Phase F

21. Ala10;
22. small fast-folder;
23. E(3)-GNN encoder;
24. multi-horizon frustration model.
