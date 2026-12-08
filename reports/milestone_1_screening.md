# Independent reference screening — 2026-12-07

**Decision: H1 remains inconclusive. Improve the physical reference and kinetic
validation before running adaptive-method comparisons, training an MLP or adding
learned-CV OPES.** The investigation also exposed a preparation issue, which has
been addressed with a new pressure-equilibration workflow.

## Experiments actually run

Six independent explicit-water Ala2 replicas generated **3 ns production MD** on
GPU 1, which was idle at launch. Each replica used 100 ps equilibration followed by
500 ps production, Amber ff14SB/TIP3P-FB, 300 K, 2 fs, 1/ps friction, PME and mixed
CUDA precision. The other GPUs were occupied and were not used. Total MD lifecycle
wall time across these six runs was 303.19 seconds; analysis is additional.

| Role | Seeds | Production | Use |
| --- | --- | --- | --- |
| Discovery | 1101, 2202, 3303 | 1.5 ns | Independent kinetic diagnostics and covariance-null fit |
| Validation | 4404, 5505 | 1.0 ns | Exploratory metric/horizon screen |
| Held-out test | 6606 | 0.5 ns | Raw trajectory retained; no labels, plots or screening |

```bash
.venv/bin/frustration reference-campaign --config configs/ala2_screening.yaml \
  --discovery-seeds 1101 2202 3303 --validation-seeds 4404 5505 --test-seeds 6606
.venv/bin/frustration assess --campaign runs/ala2_screening_20261207 \
  --output reports/screening_20261207
```

The primary diagnostic was fixed before inspecting screening outputs: path
frustration at 1 ps against discovery-derived coarse-grid persistence at a 10 ps
reference lag. All other metric/horizon choices are exploratory. The test replica
is excluded from every screening file read; a regression test uses a nonexistent
test directory to verify this separation. Replicas share the initial solute/box,
but use independent stochastic seeds. This does not establish independence of
their initial configurations or equilibrium coverage.

## What the analysis says

![Independent occupancies](screening_20261207/occupancy.png)

The negative-phi region is sampled, with substantial seed-to-seed differences in
occupancy. Positive-phi coverage is very limited. The number of visited coarse grid
cells ranges from 24 to 48; these cells are not metastable states. The largest
first-half/second-half population JS divergence is 0.457 for validation seed 4404,
consistent with the visible change between dominant regions. This reference is
not population-converged.

![Independent screening and lag diagnostics](screening_20261207/independent_screening.png)

Reference transition counts use only discovery trajectories and never connect
trajectory boundaries. They estimate the probability of leaving a 30-degree
phi/psi grid cell after a fixed lag. `lag / exit_probability` is a geometric
persistence proxy, not a validated MFPT or a transition-state label.

| Validation seed | Primary rho | Retained nonoverlapping-window anchors | Density-shuffle descriptive 5–95% range |
| --- | --- | --- | --- |
| 4404 | 0.287 | 49 | −0.143 to 0.260 |
| 5505 | 0.233 | 50 | −0.108 to 0.282 |

One primary association lies within the density-conditioned shuffle range; the
other is only slightly above it. The shuffles destroy temporal structure and
therefore supply neither valid significance tests nor confidence intervals.
Spacing anchors by at least 10 ps avoids overlapping score windows, but it does
not make the anchors statistically independent.

The 2 ps path score is an exploratory candidate: correlations are approximately
0.389 and 0.580 across the two validation seeds. It was observed during screening,
so it cannot be called a confirmed or preselected improvement. Reversal scores
show weaker and less consistent associations at longer horizons.

The slowest pooled MSM timescale increases from approximately 79 ps at 1 ps lag to
152 ps at 5 ps and 194 ps at 10 ps. There is no convincing plateau. A coarse grid,
memory effects and limited rare transitions can all contribute. This model cannot
yet supply reliable kinetic ground truth for the frustration hypothesis.

## Null-model sensitivity

The discovery-fitted increment covariance has numerical rank 24; its estimated
scalar lag-one displacement correlation is −0.200. The fitted Gaussian null
preserves these global properties while remaining unconstrained by the nonlinear
molecular manifold. It is a sensitivity control, not a locally calibrated physical
null.

| Metric / horizon | Mean isotropic z-score across validation runs | Mean covariance-matched z-score |
| --- | --- | --- |
| Path, 1 ps | 4.46 | 1.66 |
| Reversal, 1 ps | 3.51 | 0.17 |
| Path, 10 ps | 6.66 | 2.54 |
| Reversal, 10 ps | 11.50 | 0.63 |

Much of the apparent excess, especially for reversal, is explained by changing
the null's geometry and short-time correlation. A large isotropic z-score is not
evidence of kinetic trapping. Within a fixed metric/horizon, either global
normalization is a positive affine transformation, so it does not change rankings
or Spearman correlations. State-dependent null calibration remains future work.

## Physical preparation issue and correction

Temperature estimates across the five analyzed screening replicas are
299.15–301.00 K. Their fixed-volume mass density is only **0.93269 g/mL**. This is
a valid fixed-volume simulation, but its density was imposed by initial solvation,
not equilibrated to the intended ambient pressure. It is retained as a low-density
baseline rather than treated as the final physical reference.

A separate NPT preparation was then run at 1 bar/300 K with 100 ps equilibration
and 500 ps saved dynamics. It yielded a mean density of **0.99771 g/mL** and mean
velocity temperature of 300.76 K. Five density block means were 0.99841, 0.99910,
0.99693, 0.99544 and 0.99864 g/mL. The Monte Carlo barostat changes box volume at
constant pressure; this follows the documented
[OpenMM pressure-control mechanism](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.MonteCarloBarostat.html).

![NPT physical diagnostics](screening_20261207/npt_physical_diagnostics.png)

```bash
.venv/bin/frustration equilibrate --config configs/ala2_density_equilibration.yaml \
  --prepared-output data/prepared/ala2_water_npt.pdb
.venv/bin/frustration export-prepared --run runs/ala2_density_equilibration_20261207 \
  --prepared-output data/prepared/ala2_water_equilibrated.pdb
.venv/bin/frustration physical --run runs/ala2_density_equilibration_20261207
```

The first export used the final snapshot. The export service was then improved to
select a sampled configuration near the final-half mean volume. The representative
export is frame 291 (391 ps including the initial equilibration), volume
12.93007 nm³. It uses the actual coordinates and box from that frame, with no
coordinate scaling. Future `equilibrate` calls use this representative-volume
policy by default. The original input and final-snapshot export are preserved.

A further 100 ps NVT engineering check from the representative export completed
successfully, generated all analysis/plot artifacts, and gave density
**0.99719 g/mL** and mean temperature **299.52 K**. This confirms compatibility of
the exported box with reference workflows, not kinetic or thermodynamic convergence.

```bash
.venv/bin/frustration experiment --config configs/ala2_equilibrated_smoke.yaml
.venv/bin/frustration physical --run runs/ala2_equilibrated_smoke_20261207
```

## Software delivered and verification

New services/commands: independent reference campaigns with explicit roles,
cross-trajectory assessment, covariance-matched null calibration, physical
diagnostics/plots, NPT preparation and representative snapshot export. The shell
menu includes the new workflows. Configuration matching, disjoint seed groups,
completed-source checks and no-overwrite behavior protect provenance.

**29 tests pass.** Added tests cover null anisotropy/correlation, independent
reference counts, density confounding, temperature units, test-data exclusion,
replica roles, duplicate seed rejection, representative-volume export and NVT/NPT
preparation separation. Ruff, shell syntax and lockfile checks pass. No dependencies
were added. No MLP, adaptive scientific comparison or OPES run was made.

## Next steps, in order

1. Generate longer independent NVT replicas from the pressure-equilibrated box
   using `configs/ala2_equilibrated_reference.yaml` (1 ns per seed initial budget).
   Keep the old low-density ensemble separate; do not pool their reference counts.
2. Improve independent kinetic state/core definitions and increase sampling until
   populations and implied timescales are stable across seeds and reasonable lags.
   Add campaign-level uncertainty and local, geometry-matched null controls.
3. Freeze a metric/horizon using discovery/validation evidence, then evaluate it
   once on fresh held-out trajectories from the corrected physical ensemble.
4. Only if that supports H1, run the existing matched-budget adaptive controls.
   Surrogate training and conventional-CV OPES validation follow those results.

Machine-readable evidence, plots, exact input snapshots and preparation diagnostics
are preserved under [screening_20261207/](screening_20261207/). Large trajectories
remain in `runs/` and are excluded from source control.
