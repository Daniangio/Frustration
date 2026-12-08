# Architecture and extension guide

The package lives under `src/frustration_es`. Configurations, scripts, tests,
reports and generated experiment artifacts have separate directories. The original
research specifications are in `todo/`; the directional roadmap supersedes older downstream ML/adaptive stages.

| Module | Responsibility | Extension point |
| --- | --- | --- |
| `config` | Strict YAML, units, path resolution | Pydantic models |
| `simulation` | Preparation, system factory, MD lifecycle, restarts | `SimulationFactory`, `OpenMMSimulationBundle` |
| `io`, `provenance` | HDF5 states, manifests, hashes, versions | Versioned trajectory schema |
| `features` | Unwrapping, alignment, invariant representations | `Encoder` protocol |
| `frustration` | Window metrics and null controls | `FrustrationMetric` protocol |
| `clustering` | Automatic basin discovery and held-out assignment | `DensityPeakModel` DADAPy adapter |
| `kinetics` | Cluster-basin reference estimators | Shared discovery-only reference builder |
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
fits the chosen MDAnalysis alignment atom set against the configured topology's reference,
transforms the full frame, then independently selects metric and clustering atoms.
All runs sharing that topology share one reference. `features.h5` stores reference,
metric/alignment/clustering atom indices, selections, representation, configurations
and times. A separate `clustering_features` dataset prevents feature-space coupling. Metric evaluation and kNN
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

`clustering.DensityPeakModel` wraps PHASE's DADAPy `cluster_predict_develop`
branch. It discovers ADP peaks with Z=3 by default, never a requested cluster count.
Fitting uses discovery-only coordinates and a seeded distinct-frame budget.
Validation uses DADAPy's density-aware prediction; numerical NPZ archives preserve
prediction state without executable pickle files. The full cluster assignments
are the kinetic basins. ADP halo memberships only identify between-basin excursions.
`kinetics.cores` supplies generic counts, completed paths and censored passages;
it contains no Ramachandran-based basin model. `kinetics.reference` optionally adds
Ala2 angles solely for visualization. Campaign references ignore old per-run state
labels and fit one shared model before evaluating validation trajectories.

`analysis.kinetic_validation` checks cluster kinetics and compares independent
completed-path probabilities in the chosen high-dimensional clustering space
against validation scores. It fits local covariance and affine restoring-drift
null controls using the same discovery density-peak grouping, even when metric
features and clustering coordinates have different dimensions. Coefficients are
stored in metric feature space. Whole-trajectory bootstrap intervals are
conditional on the fixed discovery model and limited by replica count.

`reanalyze-campaign` creates a new campaign view with symlinks to MD inputs and
newly computed feature/label artifacts; no test data is opened. This migrates
historical angle-grid workflows without replacing raw trajectories or old reports.
Use a new output directory for every analysis configuration.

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


## Directional branch

`directional` keeps signed proposals separate from scalar path/reversal metrics.
Its strategy protocol exposes recent-history, local covariance, restoring drift,
diffusion and random directions. Discovery-only local estimation and explicit
history truncation prevent target/future inputs. Numerical candidate archives are
frozen before `analysis.directional_validation` reads independent ADP labels.

`simulation.probing.ProbeRunner` restores complete stochastic checkpoints for
paired constrained velocity interventions. `directional.probes` measures target-free
responses; `directional.oracle` separately evaluates first hits under a fixed ADP
reference. Blind cutoffs live in the evaluation layer. Route clustering retains
multiple candidate axes without asserting multiple reactive mechanisms.

See [directional workflow and conventions](directional.md) for energy normalization,
censoring, source-trajectory resampling, default-disabled probes and later gates.
