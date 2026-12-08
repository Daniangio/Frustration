# Pressure-equilibrated reference and kinetic validation — 2026-12-07

**Decision: do not advance the current path/reversal definitions to adaptive
efficacy comparisons, MLP training or learned-CV OPES.** They do not show a
reproducible positive association with the independent slow-transition reference.
This is an informative negative screen, not a universal falsification of dynamical
frustration. Rare-event statistics and global reference convergence remain limited.

## What was run

Eleven independent explicit-water Ala2 trajectories generated **11 ns production
MD** from the pressure-equilibrated common box. Each trajectory had 100 ps of
independent equilibration followed by 1 ns production, saving every 0.1 ps. The
setup was NVT, 300 K, 2 fs Langevin-middle integration, 1/ps friction, Amber
ff14SB/TIP3P-FB, HBond constraints and PME. All work used GPU 1; the other GPUs
were occupied. MD lifecycle time summed to **1,056.87 seconds (0.294 GPU-hours)**,
including setup/equilibration/output and excluding analysis.

| Role | Seeds | Production | Treatment |
| --- | --- | --- | --- |
| Discovery | 7101, 7202, 7303, 7707, 7808 | 5 ns | Fit references, core definitions and null controls |
| Validation | 7404, 7505, 7909, 8010, 8111 | 5 ns | Exploratory evaluation |
| Held-out test | 7606 | 1 ns | Raw data only; not labeled, featurized, plotted or assessed |

The initial six-replica campaign was enlarged with two discovery and three
validation replicas after initial inspection showed that two validation seeds
were inadequate for uncertainty estimates. Existing trajectories were retained.
The three added validation datasets were not assessed before saving the
[exploratory protocol and implementation checksums](equilibrated_reference_protocol.json).
This is not a formal preregistration; method development used the initial cohort.

```bash
.venv/bin/frustration reference-campaign --config configs/ala2_equilibrated_reference.yaml \
  --discovery-seeds 7101 7202 7303 --validation-seeds 7404 7505 --test-seeds 7606
.venv/bin/frustration augment-reference --campaign runs/ala2_equilibrated_reference \
  --discovery-seeds 7707 7808 --validation-seeds 7909 8010 8111
.venv/bin/frustration assess --campaign runs/ala2_equilibrated_reference \
  --output reports/equilibrated_reference_20261207
.venv/bin/frustration validate-kinetics --campaign runs/ala2_equilibrated_reference \
  --output reports/equilibrated_reference_20261207/kinetics
```

The earlier intermediate outputs are preserved in
`reports/equilibrated_reference_initial/`. Repeated commands require new output
paths. No old low-density trajectories were pooled with this ensemble.

## Physical sanity and coverage

Across the ten analyzed replicas, mean velocity-temperature estimates range from
**299.90 to 300.65 K**. Density is **0.99719 g/mL**, fixed by the common NVT box.
Coordinates, energies and volumes were finite. These are physical sanity checks,
not complete thermostat-distribution or thermodynamic-convergence tests.

![Independent empirical occupancies](equilibrated_reference_20261207/occupancy.png)

The population plots use a common color scale across replicas. Negative-phi
regions dominate; positive-phi sampling is very limited. Some trajectories remain
in one region for long intervals. The largest first-half/second-half population
JS divergence is approximately 0.453. Therefore, the ensemble is not accepted as
a globally converged equilibrium reference.

## Independent kinetic reference

Discovery-only smoothed periodic densities identified cores near
`(-65°,155°)`, `(-75°,-15°)` and `(-145°,155°)`, using 25° radii. Core 0 and core 2
exchange rapidly. A split of the slowest discovery eigenvector at 10 ps groups
them together against core 1. Both all-core and slow-basin path references are
retained, so frequent local exchanges cannot substitute for slow transitions.

![Core-set lag and validation diagnostics](equilibrated_reference_20261207/kinetics/core_kinetic_diagnostics.png)

| Lag | Slowest discovery timescale | Validation CK weighted row L1 discrepancy |
| --- | --- | --- |
| 1 ps | 162.6 ps | 0.045 |
| 5 ps | 160.1 ps | 0.045 |
| 10 ps | 157.5 ps | 0.051 |
| 20 ps | 149.3 ps | 0.077 |
| 50 ps | 140.7 ps | 0.215 |
| 100 ps | 148.8 ps | 0.339 |

Shorter-lag core diagnostics improve on the original fine-grid results. However,
validation discrepancies rise at longer lags. At 10 ps lag, leaving out one
discovery trajectory moves the slowest timescale across approximately 142–176 ps.
The initial three-discovery estimate was about 212 ps, showing why more replicas
were necessary. An apparent lag plateau alone is insufficient validation.

Only **eight forward and six reverse** completed slow-basin passages occur in
discovery data. Validation has six forward and two reverse passages. Unfinished
passages are right-censored. Entry-conditioned restricted passage means are
reported where their fixed 200 ps cutoff has data support; they are not treated
as equilibrium MFPTs. Core changes are not assumed statistically independent.

The estimator is a transparent diagnostic inspired by
[core-set MSM analysis](https://doi.org/10.1063/1.3590108), not a claim to reproduce
the full milestoning formalism. The restricted-mean calculation integrates a
Kaplan–Meier survival estimate over a finite supported horizon; see
[restricted mean survival methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC5114026/).

## Does frustration identify the slow transition regions?

Completed discovery excursions supply a periodic-cell transition-path probability.
Only validation scores are correlated with this independent reference. Evaluation
angles, core identities and path labels never enter the frustration encoder or
local null fits. Anchors are spaced by at least 10 ps; they remain temporally
correlated, so uncertainty resamples whole validation trajectories.

| Path score, 1 ps | Mean per-trajectory Spearman rho | Exploratory 95% bootstrap interval |
| --- | --- | --- |
| Raw | −0.009 | −0.114 to 0.093 |
| Local diffusion correction | 0.031 | −0.067 to 0.140 |
| Local restoring-drift correction | 0.031 | −0.057 to 0.118 |

These results do not support a reproducible positive association. The intervals
condition on the discovery reference and its fixed core definitions. They do not
include uncertainty in reference-state selection, and five independent validation
replicas remain a small sample.

On the three added validation replicas alone, mean correlations for the 1 ps path
score are −0.017 raw, 0.013 with local diffusion correction and 0.048 with local
drift correction. Each corrected version has mixed signs across those seeds.
The failure to reproduce a positive association is therefore not confined to the
two initially inspected validation runs.

The 2 ps raw path score is negatively associated with the slow-path reference in
all five validation runs: mean rho approximately −0.112. After restoring-drift
correction, its mean rho is approximately 0.016, with an interval spanning zero.
Reversal scores also lack a reproducible positive association. These exploratory
negative associations do not establish an optimally selected alternative score or
a formal multiple-testing-corrected falsification.

The original coarse-grid persistence screen remains weak as well: its primary
correlations are generally within the descriptive density-conditioned shuffle
range; one sits only marginally above its upper boundary. Persistence within a
grid cell is not accepted as an independent bottleneck label.

## What the stronger null controls reveal

![Null sensitivity and slow-path association](equilibrated_reference_20261207/kinetics/local_null_diagnostics.png)

Eight target-free feature clusters fit local increment covariance/correlation.
A separate affine Gaussian coordinate model includes local restoring drift and
innovation covariance, fitted only on discovery trajectories. Initial positions
are bootstrapped from discovery cluster coordinates. One of eight drift models
required the documented spectral-radius stabilization; fitted matrices and flags
are stored with the report.

| Metric / horizon | Mean local diffusion z-score | Mean local restoring-drift z-score |
| --- | --- | --- |
| Path, 1 ps | 1.561 | 0.280 |
| Path, 2 ps | 1.957 | 0.156 |
| Reversal, 1 ps | −0.027 | −0.886 |
| Reversal, 2 ps | −0.077 | −1.263 |

Ordinary confinement accounts for much of the apparent path-score excess under
diffusion-only controls. Because the null means and standard deviations differ,
these values are not an explained-variance percentage. Negative reversal scores
also show that the fitted linear model is not exact molecular dynamics.

The local models preserve neither exact molecular constraints nor nonlinear
barrier geometry. Their z-scores remain sensitivity diagnostics, not calibrated
physical observables. Approximately 1–3% of validation anchors lie outside the
99th-percentile training-cluster radius. Those anchors were flagged and retained;
no unfavorable outliers were removed.

## Software and verification

Added independent core definitions, last-visited processes, completed/censored
excursion accounting, slow-mode coarse-graining, validation CK checks, discovery
jackknife sensitivity, local covariance and drift controls, whole-trajectory
bootstrap uncertainty, replica augmentation and exportable diagnostics. New
workflows are available through the CLI and interactive shell menu.

**40 tests pass**, including analytical two-state kinetics, periodic seam handling,
censored passage integration, trajectory-boundary protection, slow/fast core
separation, local anisotropy, extrapolation flags, a confined OU null calibration,
seed-safe augmentation and full assessment with a nonexistent held-out dataset.
Ruff, shell syntax and uv lock checks pass. The directly imported `threadpoolctl`
is now explicitly declared; it was already installed through scikit-learn.

The full installed environment, cost accounting, exact prepared PDB, simulation
configuration, protocol, per-seed metrics, coefficients and figures are saved in
[equilibrated_reference_20261207/](equilibrated_reference_20261207/). Large raw
trajectories remain under `runs/ala2_equilibrated_reference/`. The held-out test
trajectory has no feature, label, angle-reference or screening artifacts.

## Next scientific decision

The present path/reversal branch has not passed Go/No-Go 1. Following the research
contract, no adaptive efficacy campaign, MLP training or OPES experiment was run.
Further compute on the same unmodified scores is not the first priority.

The next methodological test should distinguish genuine failed escape attempts
from ordinary confined fluctuations—for example, an excursion-conditioned return
statistic tested against a drift-aware null. It should first be evaluated on the
existing discovery/validation data. Kinetic reference uncertainty should be reduced
with longer trajectories or independent shooting where needed, and core/radius
sensitivity should be checked before drawing a stronger conclusion. A revised
definition must be frozen before using the untouched test data. Protein scaling
and learned-CV biasing remain later, evidence-dependent work.
