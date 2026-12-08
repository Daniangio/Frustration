# Directional escape proof of concept

The implementation follows `todo/05_directional_escape_and_active_probing.md`.
It keeps the previous path/reversal experiments as negative controls and adds a
separate, non-neural directional branch. Adaptive directional allocation, learned
surrogates and OPES remain behind the specified scientific gates.

## Commands

Use new output paths on every invocation. Menu options 14–16 expose these commands.

```bash
# CPU analysis only: probes/oracle stay disabled in this configuration.
.venv/bin/frustration directional \
  --campaign runs/ala2_density_peaks \
  --reference reports/ala2_density_peaks_kinetics \
  --config configs/ala2_directional.yaml --output reports/directional_new

# Conservative blind split: discovery fitting and validation histories both stop
# before each source trajectory's first observed ADP basin departure.
.venv/bin/frustration directional \
  --campaign runs/ala2_density_peaks \
  --reference reports/ala2_density_peaks_kinetics \
  --config configs/ala2_directional.yaml --output reports/directional_blind_new --blind

# Explicitly enabled small GPU pilot; check simulation.device_index first.
.venv/bin/frustration probe-directions \
  --directions reports/directional_new \
  --reference reports/ala2_density_peaks_kinetics \
  --config configs/ala2_directional_pilot.yaml --output runs/probes_new

.venv/bin/frustration oracle-directions \
  --directions reports/directional_new \
  --reference reports/ala2_density_peaks_kinetics \
  --config configs/ala2_directional_oracle.yaml --output runs/oracle_new
```

`configs/ala2_directional.yaml` enables passive analysis while disabling MD probes
and oracle shooting. The pilot enables 20 configurations, eight directions per
configuration, four impulse energies (0.01, 0.05, 0.10, 0.25 kJ/mol), paired signs,
and one replicate with 1 ps responses. The eight directions are one each from
recent persistence, covariance, weak restoring drift and diffusion, plus four
random orthogonal controls. Increase `n_replicates` before estimating reliable
per-configuration response distributions.

Oracle defaults support eight directions per configuration, 32 shots per sign,
and a configurable horizon. The pilot explicitly selects only two directions
(the highest passive-scored nonrandom proposal and highest passive-scored random
control) on four ADP-interior configurations. `ala2_directional_oracle.yaml` uses
20 ps maximum shooting time and first-hit stopping. These are bounded pilots,
not the full 20-configuration × eight-direction committor benchmark.

## Architecture and data separation

| Module | Responsibility |
| --- | --- |
| `directional/candidates.py` | Deterministic candidate strategies and protocol |
| `directional/local_geometry.py` | Rigid-motion projection, mass weighting, alignment inversion |
| `directional/local_dynamics.py` | Discovery-only kNN covariance, diffusion and affine drift |
| `directional/direction_scores.py` | Neutral passive scores with explicit units |
| `directional/clustering.py` | Local projective cosine clustering of candidate axes |
| `directional/probes.py` | Paired micro-probe orchestration and target-free responses |
| `directional/oracle.py` | Independent first-hit shooting using frozen ADP basins |
| `simulation/probing.py` | Reusable constrained OpenMM Context and stochastic checkpoint restore |
| `analysis/directional_validation.py` | Candidate freezing followed by retrospective evaluation |
| `analysis/committor_validation.py` | External blind split, first hits and censored q statistics |
| `analysis/route_analysis.py` | Local direction family tables; no mechanism claim |
| `analysis/directional_enrichment.py` | Top-k rankings, per-source statistics and response summaries |
| `plotting/directional.py` | Static scientific figures |

The local estimator forms within-trajectory transition pairs before concatenating
or subsampling. It fits only discovery coordinates, uses covariance shrinkage and
ridge regression, and records a 99th-percentile training-neighborhood radius.
No basin IDs, angles, committors or transition labels reach candidate generators.
Each generator receives a history truncated at the anchor. The passive score is
the absolute projection of instantaneous local drift times the evaluation horizon;
this is a local linear diagnostic, not a calibrated long-horizon escape probability.

Candidate vectors have Euclidean unit norm after removing rigid motions in the
aligned feature frame. Covariance/drift/diffusion axes receive a deterministic sign;
recent-motion directions retain their sign. Probes always test both signs.
`n_directions` controls eigendirections per family, not basin cluster count.

Frozen `directions.parquet` and `direction_candidates.h5` contain checksums,
source/frame/time, generator, normalization, local support/density and passive
scores. `local_cluster=-1` indicates a continuous kNN estimator rather than a
categorical local partition. Oracle and future-outcome columns live in separate
files. Loading probes validates candidate checksums, declared validation sources,
representations, system/forcefield and the frozen reference model checksum.

## Probe mechanics

Directions are mapped back from the fixed aligned reference into the source MD
box. The velocity impulse is mass-weighted, stripped of rigid motion, projected
onto OpenMM's velocity constraints, stripped of center-of-mass motion and rescaled.
The numerical convention is

`E_impulse = 1/2 sum_i m_i |delta_v_i|^2`.

Both signs and random controls match this impulse norm. The **total** kinetic
change additionally contains `+/- sum_i m_i v_i·delta_v_i`; it is generally not
identical for the two signs. Both actual changes and effective full-system velocity
perturbations are recorded. Their pair-average equals the impulse energy. No
coordinate displacement, minimization or equilibration is inserted between signs.

Within a source/replicate, plus, minus and no-probe trajectories restore the same
complete OpenMM checkpoint, including stochastic state. Different replicates use
independent seeds. Source velocities are retained after center-of-mass and velocity
constraint projection. These are fixed-phase-space interventions, not equilibrium
velocity redraws. The current runner supports positive-mass fixed-volume NVT systems.

Target-free measurements include final radius, signed projection, no-probe radius
excess and paired asymmetries. Attempt thresholds are one, two and three local
projected fluctuation scales. A failed escape requires an actual threshold-crossing
excursion followed by a return within the local radius. The code reports both the
joint failed-excursion frequency and conditional failure probability given an
attempt; absent attempts remain undefined for the conditional quantity.

`probe_trajectories.h5` saves selected features, clustering coordinates, times,
potential energies and actual full-system impulses. `probe_results.parquet`,
`probe_response_summary.csv`, `probe_response_validation.json` and manifests
record responses, energies, seeds and costs. Raw probe populations are not used
as equilibrium thermodynamics or unbiased kinetic estimates.

## Evaluation and limits

The inexpensive passive benchmark measures direction alignment with future
Cartesian displacement, including windows with independent ADP basin changes.
It reports per-source excess over random, trajectory bootstrap intervals, angular
histograms and top-1/5/10/20-percent rankings. This tests directional structure;
ordinary anisotropy can explain it. It does not establish a committor gradient.

The strict blind split is constructed outside the generators using independent
ADP labels. It excludes every discovery increment and validation history at or
after the first basin departure. This is an offline evaluation split, not an
online controller that knows future departure times. A separate
`directional_pretransition_training_only` experiment cuts only discovery fitting;
it is not claimed as the strict blind result.

Oracle selection occurs only after candidates are frozen. Interior means outside
both configured full ADP basin sets. No angular grid or geometric Ramachandran
radius defines a basin. Oracle shots retain the source phase-space velocity and
vary Langevin noise, estimating `q_v(x, v +/- delta_v)`, not the configuration-only
Maxwell-averaged committor. Independent short-probe responses use different seeds
from oracle shooting to avoid response/outcome reuse within a shot.

A shot stops at its first detected A/B hit, checked at the output interval. Hits
between saved frames can be missed. A no-hit shot is censored. With `N_B` hits and
`N_C` censored among `N` shots, q is bounded by `N_B/N` and `(N_B+N_C)/N`.
A point estimate, binomial standard error and Wilson interval are emitted only
when all shots resolve. Directional differences propagate these censoring bounds.
The scatter figure's bounds explicitly exclude binomial uncertainty; read the
per-sign Wilson intervals before interpreting a resolved point.

Whole source trajectories are the replication units. Direction families and shots
from one source do not become independent campaigns. Sparse or undefined statistics
remain explicit; no scientific gate passes automatically. Two oracle directions
cannot reconstruct an oracle gradient or establish multiple reactive pathways.
Cosine clusters describe local candidate axes until independently verified routes
exist. Normal-mode controls, friction/NVE sensitivity, learned surrogates and OPES
are later work, not claimed by this implementation.

See the [directional experiment report](../reports/milestone_2_directional.md) for
commands, results, interrupted-run records and the next scientific decision.

## Exact-total-energy control

Run companion controls with `configs/ala2_directional_energy_control.yaml` and
`configs/ala2_directional_oracle_energy_control.yaml`. The latter currently uses
GPU 2; change the device explicitly for your workstation. The same command
interfaces accept these configurations.

`energy_mode: matched_total_energy` preserves the starting position and velocity,
then chooses positive amplitudes separately along +u and -u by solving
`E_impulse*a^2 +/- (sum m*v*dv)*a = E_requested`.
Both total kinetic increases then equal the requested energy. Actual impulses and
kinetic changes remain recorded. The magnitudes are generally different and can
leave the small symmetric-impulse regime; this control measures a different
intervention and must not be called an infinitesimal directional derivative.
Compare it with `energy_mode: symmetric_impulse` rather than silently replacing
that original definition.

The balanced family screen uses `configs/ala2_directional_oracle_screen.yaml`:
up to 20 configurations, eight directions, eight shots per sign and a 20 ps maximum
with first-hit stopping. Per-trajectory caps can yield fewer than the maximum.
Its family and within-state ranking summaries bootstrap source trajectories and
condition on finite-shot q estimates. They do not include Monte Carlo shot
uncertainty; use the per-sign Wilson intervals and increase shot counts before
making a confirmatory claim.

OpenMM's [Context API documentation](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.Context.html)
describes checkpoint restoration and velocity-constraint projection. The research
conventions above distinguish these mechanics from the interpretation of a
controlled intervention.
