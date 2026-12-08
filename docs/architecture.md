# Architecture and extension guide

The package lives under `src/frustration_es`. Configurations, scripts, tests,
reports and generated experiment artifacts have separate directories. The original
numbered research specifications remain at the repository root.

| Module | Responsibility | Extension point |
| --- | --- | --- |
| `config` | Strict YAML, units, path resolution | Pydantic models |
| `simulation` | Preparation, system factory, MD lifecycle, restarts | `SimulationFactory`, `OpenMMSimulationBundle` |
| `io`, `provenance` | HDF5 states, manifests, hashes, versions | Versioned trajectory schema |
| `features` | Unwrapping, alignment, invariant representations | `Encoder` protocol |
| `frustration` | Window metrics and null controls | `FrustrationMetric` protocol |
| `kinetics` | Independent evaluation coordinates and reference estimators | Per-system reference builder |
| `enhanced_sampling` | Selection, lineage, parallel campaigns, matched controls | `CandidateSelector`, `ForceProvider` protocols |
| `analysis` | Feature/label pipeline, thermodynamics, cost accounting | Reusable services |
| `plotting` | Headless diagnostic figure exports | Matplotlib functions |
| `learning` | Whole-trajectory splits and train-only normalization | `FrustrationDataset` |
| `cli` | Argument parsing and service composition | Installed executable |

Factory and Strategy patterns are used where implementations vary. Protocols make
encoders, metrics, selectors and optional force adapters replaceable. The CLI has
no scientific formulas. No service locator or generic plugin framework is needed.

```mermaid
flowchart TD
  CLI[CLI / shell menu] --> SIM[Simulation services]
  CLI --> ANA[Analysis services]
  CLI --> CTRL[Adaptive controller]
  SIM --> FACT[OpenMM factory]
  SIM --> STORE[Storage and provenance]
  ANA --> FEAT[Target-free encoders]
  ANA --> MET[Frustration metrics / null controls]
  CTRL --> STRAT[Selection strategies]
  CTRL --> SIM
  CTRL --> ANA
  CLI --> REF[Independent kinetic reference]
  CLI --> PLOT[Plotting saved artifacts]
```

`features`, `frustration` and `learning` never import `kinetics`. Known angles,
states and committors remain evaluation artifacts. History-dependent frustration
is never exposed as an instantaneous force CV. A future geometry-conditioned
surrogate requires separate validation.

## Storage and time conventions

Units are nm, ps, nm/ps and kJ/mol. Configuration fields carry unit suffixes.
HDF5 stores full coordinates, velocities, boxes, steps, times and potential energy.
Production start and end frames are included. A final partial output interval is
saved but excluded from uniform-time metric computation.

Feature extraction reads configurable HDF5 chunks, makes bonded molecules whole,
selects topology-defined atoms, then aligns to the configured topology's reference.
All runs sharing that topology share one reference. `features.h5` stores reference,
atom indices, selection, representation and times. Metric evaluation and kNN
density currently load the solute feature matrix into RAM. Streamed labels and
out-of-core density estimation are future work before protein-scale campaigns.

A label at index `i` and horizon `k` intervals describes `[i, i+k]`. No window
crosses trajectories. Adaptive allocation uses the last completed window at its
endpoint `i+k`: only past information is available when restarting. Undefined
stationary labels are NaN. Selectors fail on nonfinite scores rather than silently
discarding them. The AR(1) null is isotropic and configured independently, not
locally diffusion calibrated.

## Lifecycles and concurrency

Each MD run uses a new directory. A manifest records `running`, `complete` or
`failed`; failed runs preserve `error.json`. Serialized systems, integrators,
XML states and checkpoints support auditing. Checkpoints require compatible
OpenMM/platform/system versions. Seeds do not promise cross-platform identity.

Adaptive branches restore frame coordinates and boxes, redraw Maxwell velocities
with independent seeds, and skip minimization/equilibration. Selection records
source, frame, score, rank, strategy, round and seed. Initial runs must match the
topology hash, force field, temperature, friction, timestep, features and null.

Independent reference campaigns are a separate service from adaptive campaigns.
Their manifest declares discovery, validation and held-out test groups before any
run begins, with distinct seeds. Only discovery and validation get exploratory
analysis; the test group remains raw. The screening service fits reference counts
and a covariance-matched Gaussian null on discovery data, then evaluates validation
scores. It never opens test artifacts. `physical` checks stored masses, velocities,
energy and box volume in chunks. All statistical outputs remain exploratory.

Pressure preparation is also separate from scientific reference dynamics.
`equilibrate` runs a configured NPT trajectory, exports physical time series and
selects an actual sampled snapshot near the final-half mean volume for common NVT
initialization. It does not rescale coordinates or overwrite the original input.
The export records trajectory checksum, frame, time, selected volume and source
statistics. `export-prepared` reuses a completed NPT trajectory without rerunning it.

`kinetics.cores` fits periodic density cores on discovery-only evaluation angles.
It distinguishes last-visited core processes, completed transition paths and
right-censored entry-to-entry passages. A slow eigenvector partition is a separate
exploratory coarse-graining. `analysis.kinetic_validation` checks kinetics and
compares independent discovery path probabilities against validation scores.
`frustration.local_null` and `local_dynamics` receive only target-free feature
trajectories; they never import evaluation coordinates or states. The latter
fits local affine restoring drift, with explicit spectral stabilization and stored
coefficients. Whole-trajectory bootstrap intervals are conditional on fixed
discovery model definitions and are limited by the number of replicas.

`augment-reference` adds replicas to a completed campaign under an exclusive lock.
It preserves existing trajectories and the original held-out group. The manifest
records additional seed groups and the increased budget before launching them.

Spawned worker processes preserve registration order. Parallel GPU jobs run in
waves, one configured device per simultaneous task; provide at least `workers`
device indices. CPU jobs need capacity for `workers × cpu_threads`. The caller
manages resource ownership outside this campaign.

`compare` uses shared initial trajectories and equal integration-step budgets
across strategies and seeds. Actual time and analysis cost are recorded separately.
Charge initial-pool costs equally. Adaptive occupancies are not equilibrium
populations, and raw transition counts are not independent transition rates.

## Later milestones

MLP training/export, uncertainty fitting, slow-mode baselines, OPES/reweighting,
local diffusion calibration, confirmatory enrichment statistics and proteins
remain later work under the scientific gates in the research plan.

The `ForceProvider.attach(system)` interface lets a future OpenMM-PLUMED adapter
attach before Context creation. PLUMED stays outside core dependencies. A Python
`plumed` package alone does not provision the binary OpenMM plugin or compatible
LibTorch. Validate conventional CV OPES first, then a frozen learned model with
matching features and normalization. Do not hot-swap models in ongoing dynamics.
