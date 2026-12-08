# Experimental Plan and Benchmark Protocol

## 1. Objective

The experimental program is designed to answer one scientific question at a time and to stop early if the central hypothesis fails.

The sequence is:

```text
Experiment 0: implementation sanity
Experiment 1: is frustration kinetically meaningful?
Experiment 2: is it different from uncertainty/novelty?
Experiment 3: can it guide adaptive sampling?
Experiment 4: can a model predict it from structure?
Experiment 5: can it act as a CV?
Experiment 6: does the principle scale?
```

---

## 2. Experiment 0 — Simulation and analysis sanity

### Goal

Verify the physical simulation and all analysis code before testing the hypothesis.

### System

Alanine dipeptide in explicit water.

### Controls

- 3–5 independent unbiased seeds;
- conventional `(phi, psi)` trajectory analysis;
- independent trajectory chunks.

### Required outputs

- Ramachandran occupancy;
- transition counts;
- approximate metastable state populations;
- autocorrelation / implied timescale analysis;
- trajectory reproducibility metadata.

### Pass criterion

The simulation should show the expected metastable conformational structure and nontrivial transitions at the chosen sampling budget.

Do not proceed if the baseline is not physically sensible.

---

## 3. Experiment 1 — Does frustration predict kinetic bottlenecks?

### Hypothesis

H1: high dynamical frustration is enriched around kinetically difficult regions.

### Procedure

1. Generate a long unbiased reference trajectory.
2. Hold out independent trajectories for validation.
3. Compute frustration at horizons:

```text
0.2 ps
0.5 ps
1 ps
2 ps
5 ps
10 ps
20 ps
```

4. Compute independent kinetic references.
5. Map frustration values onto `(phi, psi)` only for visualization.
6. Compare frustration to:

- local transition density;
- committor;
- local escape time;
- local diffusion estimates;
- MSM-derived kinetic frustration;
- state occupancy.

### Primary tests

#### Rank correlation

Compute Spearman correlation between frustration and an independent kinetic difficulty score.

#### Enrichment

Compare the fraction of top-5%, top-10%, and top-20% frustration frames lying near the transition region against a matched random baseline.

#### Mutual information

Estimate `I(F; q)` where appropriate.

### Critical control

Shuffle frustration labels within local density bins and recompute enrichment. This tests whether the result is driven simply by geometric density.

### Desired result

Frustration should preferentially identify difficult regions even after controlling for occupancy/density.

---

## 4. Experiment 1A — Timescale spectroscopy

### Question

Does the frustration signal have a characteristic timescale?

### Procedure

For each point in configuration space, calculate `F(x, tau)` over a grid of horizons.

Plot:

```text
horizon tau  --->
frustration intensity
```

for representative basins, transition regions, and random regions.

### Interpretation

A useful signal should not be explained solely by the trivial increase in path tortuosity with increasing time window.

Compare against the null models in `01_python_openmm_implementation.md`.

### Stronger analysis

Define

`DeltaF(x, tau) = F_physical(x, tau) - F_null(x, tau)`

and examine the location of maxima in `tau`.

---

## 5. Experiment 2 — Is frustration different from uncertainty?

### Hypothesis

H3: frustration captures failed progress that generic predictive uncertainty does not.

### Matched controls

Build three scores:

1. path/reversal frustration;
2. predictive uncertainty;
3. novelty / inverse density.

Use the same feature representation and approximately equal model capacity.

### Evaluation

Measure each score against:

- committor uncertainty;
- transition density;
- state discovery probability;
- local escape time.

### Key plot

A 2D scatter:

```text
uncertainty
    ^
    |
    |       uncertain + frustrated
    |
    |----------------------------> frustration
    |
    +
```

The interesting population is not simply “high/high”. Examine regions where the scores disagree.

For example:

- high uncertainty + low frustration = novel but not kinetically trapped;
- low uncertainty + high frustration = predictable but kinetically obstructed;
- high/high = difficult and poorly modeled;
- low/low = ordinary dynamics.

The second category is especially important because it is the cleanest evidence that the concepts differ.

---

## 6. Experiment 3 — Frustration-guided adaptive sampling

### Hypothesis

H4: targeting frustrated configurations produces more useful trajectory branching than random or generic novelty-based allocation.

### Protocol

Use a fixed total trajectory budget.

Example conceptual campaign:

```text
32 trajectories x 50 ps
       |
       v
compute scores
       |
select 16 restart states
       |
launch 32 new trajectories
       |
repeat 10 rounds
```

All methods must receive the same total simulation time.

### Methods

#### M0 — random restart

Uniformly sample eligible endpoints.

#### M1 — novelty

Select low-density points.

#### M2 — uncertainty

Select highest model uncertainty.

#### M3 — frustration

Select highest frustration.

#### M4 — frustration + diversity

Select highly frustrated but mutually diverse points.

### Metrics

At each round:

- number of unique metastable states;
- number of unique transitions;
- transition count;
- reference-space coverage;
- estimate of slowest implied timescales;
- effective sample size.

### Statistical requirement

Repeat each adaptive strategy over at least 5 independent campaigns when computationally feasible.

Report mean and confidence intervals over campaigns.

---

## 7. Experiment 3A — Does frustration cause mode collapse?

A likely failure mode is that the selector repeatedly samples a tiny region with the largest score.

Test:

- selected-state entropy;
- pairwise feature distances among selected frames;
- trajectory ancestry diversity;
- number of unique local neighborhoods selected.

Compare pure frustration against frustration+diversity.

---

## 8. Experiment 4 — Can frustration be predicted from structure?

### Hypothesis

H5a: a state-conditioned model can predict short-horizon frustration from the current geometry.

### Dataset

Use only unbiased trajectories for the first test.

Input:

```text
aligned heavy-atom coordinates
```

Output:

```text
F(x, tau)
```

### Splits

Use trajectory-level splits:

```text
60% train
20% validation
20% test
```

Also run a temporal block split.

### Baselines

- constant mean predictor;
- k-nearest-neighbor regression;
- linear regression;
- MLP.

### Metrics

- MAE;
- RMSE;
- R²;
- Spearman rank correlation;
- calibration of predicted high-frustration quantiles.

Do not focus only on RMSE. The eventual application needs **ranking** of high-frustration states.

---

## 9. Experiment 4A — Out-of-distribution prediction

Train on a subset of conformational space and test on underrepresented regions.

Questions:

1. Does the model merely interpolate within known basins?
2. Can it identify frustrated states in a new trajectory?
3. Does error increase exactly where the method would later apply bias?

Add a model uncertainty estimate.

---

## 10. Experiment 5 — Learned frustration CV + OPES

### Hypothesis

H5b: a geometry-conditioned frustration surrogate is a useful enhanced-sampling coordinate.

### Step 1 — verify OPES infrastructure

Before using the learned model, reproduce a conventional alanine-dipeptide OPES benchmark with known CVs.

### Step 2 — freeze the frustration model

Train the surrogate only on unbiased data.

Export to TorchScript.

### Step 3 — run OPES on frustration surrogate

Do not adapt the neural model during the first experiment.

### Step 4 — compare

```text
unbiased MD
OPES(phi,psi)
OPES(slow learned CV)
OPES(frustration)
```

### Questions

1. Does frustration accelerate transition discovery?
2. Does it recover the correct stationary distribution after reweighting?
3. Does it oversample irrelevant frustrated regions?
4. Does it miss the correct transition direction because frustration is orthogonal to the reaction coordinate?

---

## 11. Experiment 5A — Is frustration a bottleneck detector or a reaction coordinate?

This distinction should be explicitly tested.

### Case A — high bottleneck correlation, poor CV

If `F(x)` peaks near barriers but changes little along the direction of the actual transition coordinate, it is better used as a **sampling trigger** than a CV.

### Case B — good monotonic relation with committor

If `F(x)` approximately orders states along the reaction pathway, it may be a useful one-dimensional CV.

### Case C — nonmonotonic but informative

This may motivate learning a second coordinate that uses frustration as a target.

This experiment determines the eventual algorithmic direction.

---

## 12. Experiment 5B — Adaptive retraining under bias

Only after the frozen-model experiment is stable.

Loop:

```text
1. Train frustration model on current data.
2. Run short OPES segments.
3. Detect high uncertainty / extrapolation.
4. Add safe configurations to training data.
5. Retrain.
6. Restart bias from a controlled checkpoint.
```

Do not change the model inside a continuous trajectory without a formal treatment of the effect on the bias and statistical weights.

---

## 13. Experiment 6 — Alanine dipeptide robustness

Repeat the strongest experiments across:

- multiple random seeds;
- several thermostat/friction settings if feasible;
- at least two reference trajectory lengths;
- different trajectory output strides;
- one alternative force-field setup if resources permit.

The objective is to determine whether frustration is a robust dynamical phenomenon or an artifact of one discretization/thermostat/force field.

---

## 14. Experiment 7 — Deca-alanine

### Purpose

Test whether frustration remains predictive when the slow transition is collective and no obvious 2D picture exists.

### Evaluation

Use:

- end-to-end distance only as an evaluation variable if appropriate;
- secondary-structure metrics;
- contact-map features;
- learned slow modes;
- MSM or VAMP/KTICA references.

The method should not use the reference variable directly during training.

---

## 15. Experiment 8 — Fast-folding protein

Select one system with:

- established public benchmark data;
- published folding timescale;
- reproducible force-field setup;
- enough reference data for independent validation.

Evaluate:

- folding/unfolding transition discovery;
- intermediate-state discovery;
- pathway diversity;
- residue-level frustration attribution.

This is where compare/contrast against energetic frustration becomes scientifically interesting.

---

## 16. Energetic frustration comparison

For protein systems, compute an energetic frustration map using an existing tool instead of reproducing the entire method.

Ask:

```text
energetically frustrated residues
        vs
kinetically/dynamically frustrated residues
```

Compare:

- spatial overlap;
- overlap near transition-state ensembles;
- overlap around known functional regions;
- persistence over time.

Possible outcomes:

### High overlap

Energetic frustration may be a physical origin of kinetic frustration.

### Low overlap

This is potentially more interesting: dynamic frustration may contain information not visible in static energetic frustration.

---

## 17. Statistical protocol

### Independent campaigns

Every main adaptive result should use multiple independent runs.

### Confidence intervals

Bootstrap over trajectory campaigns, not individual highly correlated frames.

### Effective sample sizes

When estimating equilibrium distributions from correlated data, report ESS.

### Multiple testing

If many frustration metrics and horizons are screened, clearly distinguish exploratory selection from confirmatory evaluation.

Choose the final metric/horizon on a validation set and evaluate once on the final held-out test set.

---

## 18. Reporting standard

Every main figure should specify:

- total simulation time;
- number of independent seeds;
- system and force field;
- temperature;
- timestep;
- trajectory stride;
- metric/horizon;
- whether the score was normalized;
- whether data were reweighted;
- computational cost.

Avoid reporting only the number of transitions. More transitions can come from artificially distorting kinetics.

---

## 19. Figures to generate

### Figure 1 — Conceptual schematic

```text
local motion -> failed persistent progress -> frustration
                                        |
                                        v
                              adaptive sampling / CV
```

### Figure 2 — Frustration landscape

Ramachandran plot colored by frustration, with known transition pathways overlaid only for interpretation.

### Figure 3 — Frustration spectrum

`F(x, tau)` over multiple horizons.

### Figure 4 — Frustration vs committor

Color-code by density and compare with uncertainty.

### Figure 5 — Adaptive sampling efficiency

Transitions or discovered states versus GPU-hours.

### Figure 6 — Baseline comparison

Unbiased / novelty / uncertainty / KTICA / frustration.

### Figure 7 — OPES reweighted PMF

Compare reference and all learned-CV methods.

### Figure 8 — protein residue attribution

Residues ranked by contribution to frustration prediction.

---

## 20. Final go/no-go decision

Proceed to protein scale only if all three are true:

1. frustration is predictive of an independent kinetic observable;
2. frustration-guided allocation beats at least one strong adaptive-sampling baseline at matched cost;
3. the effect survives independent seeds and held-out trajectories.

Proceed to learned-CV OPES only if the first two are true and the learned frustration surrogate has demonstrated stable held-out prediction.

---

## 21. Suggested minimum computational budget

For the initial POC, prioritize many independent short simulations over one enormous trajectory.

Example hierarchy:

```text
reference:
    several independent runs

adaptive experiments:
    5+ independent campaigns / strategy

model training:
    3+ random model seeds

OPES:
    multiple independent biased runs
```

Exact simulation lengths should be determined from observed transition statistics rather than imposed in advance.
