# Project Specification: Frustration-Guided Enhanced Sampling

## 1. Executive summary

### Working title

**Frustration-Guided Enhanced Sampling: Learning Where Molecular Dynamics Fails to Make Persistent Progress**

### Core idea

Conventional enhanced sampling usually assumes that the slow degrees of freedom can be represented by one or a few predefined collective variables (CVs). Modern methods increasingly learn CVs from trajectory data or attempt CV-free exploration. The proposed project asks a different question:

> Can we identify kinetically frustrated configurations directly from short trajectory segments, then use that signal to discover or accelerate the important transition directions without specifying the reaction coordinate beforehand?

The project deliberately separates three concepts:

1. **Frustration detection:** detect local dynamical behavior that looks like repeated unsuccessful motion.
2. **Frustration prediction:** learn a state-dependent surrogate `f_theta(x)` from trajectory-derived frustration labels.
3. **Sampling control:** use the frustration signal either to allocate new trajectories or as a learned CV for enhanced sampling.

The first implementation should be deliberately simple. The goal of the alanine-dipeptide proof of concept is to establish whether the scientific signal exists before investing in sophisticated E(3)-GNNs or a new biasing engine.

---

## 2. Scientific background

### 2.1 Classical energetic frustration

Protein-frustration theory asks whether native interactions are energetically favorable relative to suitable decoys. Tools such as Frustratometer/FrustratometeR operationalize this idea and have been applied to MD trajectories. This is a structural/energetic concept and should be treated as a related comparator, not as the primary definition here.

### 2.2 Kinetic frustration

Kinetic frustration concerns conformational features that inhibit transitions or slow folding. Savol and Chennubhotla quantified kinetic frustration from Markov-state representations of folding simulations and connected non-native contacts and non-native secondary structure to folding inhibition. This is close conceptually to the proposed project, but their analysis is retrospective and requires an inferred state-transition network.

### 2.3 Modern CV discovery and enhanced sampling

The project must benchmark itself against established and recent approaches:

- well-tempered metadynamics;
- OPES / OPES exploration;
- VAMP/TICA/SRV-style slow-mode learning;
- past-future information bottleneck methods;
- adaptive sampling + KTICA + OPES;
- uncertainty-driven CVs;
- information-content CVs;
- direct committor learning.

The proposal therefore cannot claim novelty merely because the CV is learned from data. The novelty must be tied to **dynamical frustration / failed progress as the learning signal**.

---

## 3. Central hypotheses

### H1 — Frustration-bottleneck hypothesis

There exists a target-free, short-time dynamical statistic `F(x)` whose high values correlate with kinetic bottleneck regions and/or low local escape probabilities.

**Falsifier:** if high-frustration configurations are unrelated to committor, escape time, transition-state density, or local kinetic slowdown, the core concept should be considered unsupported.

### H2 — Timescale hypothesis

Frustration is not a single scalar property but a timescale-dependent quantity:

`F(x, tau)`.

Different dynamical mechanisms should generate different frustration signatures over prediction horizons.

**Prediction:** a physically meaningful bottleneck should have a reproducible characteristic timescale rather than simply monotonically increasing frustration as the window grows.

### H3 — Generic-exploration hypothesis

Frustration contains information that differs from generic novelty or uncertainty. Specifically, it should preferentially detect configurations where motion is locally active but globally unsuccessful, rather than simply configurations that are rare or poorly predicted.

**Control:** compare against a generic uncertainty/surprise score constructed with a matched model class and training budget.

### H4 — Sampling-control hypothesis

Allocating additional trajectories to high-frustration regions should increase the rate of discovery of distinct metastable states and transitions per unit of simulation cost.

### H5 — Learned-CV hypothesis

A model trained to predict local dynamical frustration from the current molecular configuration can produce a differentiable scalar that is useful as a CV for OPES or related biasing methods.

This hypothesis is stronger and should only be tested after H1–H4 are supported.

### H6 — Transfer hypothesis

A frustration model or representation trained without explicit knowledge of the final reaction coordinate should generalize from the simplest benchmark to systems with more collective and solvent-coupled transitions.

The expectation is not that a single universal model will transfer perfectly. The test is whether the *principle* transfers.

---

## 4. Operational definition of dynamical frustration

The project should treat “frustration” as a family of candidate statistics rather than prematurely locking into one formula.

### 4.1 Trajectory representation

For each frame `x_t`, construct an invariant molecular representation `z_t`.

Phase-1 options:

- aligned solute Cartesian coordinates;
- internal coordinates such as backbone dihedrals;
- pairwise distances among selected heavy atoms;
- a low-dimensional PCA representation learned from unbiased data, used only for analysis.

The primary benchmark representation should be aligned solute Cartesian coordinates because it avoids using the known reaction coordinate as the primary signal. Periodic wrapping must be removed consistently before alignment.

### 4.2 Candidate A: path inefficiency / tortuosity

For a window of length `tau`, define the path length

`L(t,tau) = sum_k ||z_{k+1} - z_k||`

and net displacement

`D(t,tau) = ||z_{t+tau} - z_t||`.

A first candidate is

`F_path = 1 - D / (L + epsilon)`.

Interpretation:

- near 0: persistent displacement;
- near 1: repeated local exploration with little net displacement.

### 4.3 Candidate B: directional persistence / reversal

Let the short-time displacement directions be

`u_k = (z_{k+1}-z_k) / (||z_{k+1}-z_k|| + epsilon)`.

Define

`P = mean_k(u_k dot u_{k+1})`.

A reversal score can be

`F_rev = 0.5 * (1 - P)`

or the fraction of successive steps with negative dot product.

This candidate is sensitive to repeated reversals and is less dependent on absolute path length.

### 4.4 Candidate C: local return / failed escape

Construct local neighborhoods in representation space. For each frame, estimate whether a short excursion returns to the same neighborhood.

For example:

`F_return(x_t) = P(z_{t+tau} in N(x_t) | excursion left N(x_t))`.

This is more expensive and less directly differentiable but provides an important analysis-only kinetic reference.

### 4.5 Candidate D: predictive frustration

Train an ensemble or conditional density model to predict short-horizon dynamics. Define a predictive loss or dispersion score.

This is intentionally a *control* as well as a candidate measure, because high prediction error could be caused by generic stochasticity and is therefore not sufficient evidence for kinetic frustration.

### 4.6 Candidate E: interaction/force conflict

Calculate competing force contributions where a physically meaningful decomposition is available. A simple diagnostic can quantify cancellation of force contributions.

This should remain an exploratory control because force decomposition is force-field dependent and can be difficult to interpret.

---

## 5. The most important conceptual distinction

A critical technical point is that raw trajectory frustration is **history dependent**.

`F_t = F(x_{t-k:t+tau})` is not generally a state function of the current coordinates `x_t`.

Therefore it cannot automatically be used as a standard instantaneous CV for force-based biasing.

The project must explicitly separate:

```text
history-dependent observed frustration
                |
                v
trajectory labels F_t
                |
                v
learn state-conditioned surrogate f_theta(x)
                |
                v
instantaneous differentiable CV
```

This distinction is essential. Any implementation that directly inserts a history-dependent scalar into an instantaneous bias without deriving an extended-state or delayed-dynamics formalism is scientifically invalid.

---

## 6. Proposed methods hierarchy

### Method 0 — unbiased MD

Reference dynamics and ground truth.

### Method 1 — frustration-guided adaptive sampling

Run many short trajectories, score frames by frustration, select restart points, and launch new short trajectories from selected configurations.

This is the recommended first enhanced-sampling experiment because it does not require differentiating the frustration signal or implementing online bias forces.

### Method 2 — frustration surrogate + OPES

Train `f_theta(x)` to predict trajectory-derived frustration. Use it as a CV in OPES through PLUMED/OpenMM integration.

### Method 3 — learned frustration-aware CV

Instead of simply predicting frustration, learn `s_theta(x)` using frustration as the training objective while regularizing the representation so that it captures persistent transition directions.

### Method 4 — frustration as a multi-timescale field

Learn `f_theta(x, tau)` across several horizons. Use the resulting spectrum to identify bottleneck timescales or choose which CV scale is most useful.

---

## 7. Target systems

### Stage 1 — alanine dipeptide

Use this as the falsification benchmark, not merely a demonstration.

Requirements:

- explicit-solvent primary benchmark;
- 300 K initial target;
- multiple independent seeds;
- long unbiased reference trajectory or multiple independent trajectories sufficient to estimate kinetics robustly;
- reference analyses in `(phi, psi)` only for evaluation, not as input to the learned method.

Alanine dipeptide is an established benchmark for slow-mode learning and enhanced sampling.

### Stage 2 — deca-alanine

Ala10 tests whether the signal survives a larger conformational space and many degrees of freedom.

### Stage 3 — fast folders / small proteins

Candidate classes:

- chignolin;
- villin headpiece fragment or another established fast folder;
- small beta-hairpin systems.

The exact protein should be selected only after verifying that reference simulations and force fields are available and reproducible.

---

## 8. Required controls

Every experiment must include relevant subsets of:

1. unbiased MD;
2. conventional hand-designed CV + OPES;
3. VAMP/TICA/SRV-derived slow CV + OPES;
4. generic uncertainty/surprise exploration;
5. frustration-guided adaptive sampling;
6. frustration surrogate + OPES;
7. if feasible, information-content CV as a modern CV-free control;
8. committor prediction as an analysis-only near-optimal reference where feasible.

Do not compare methods using different simulation budgets without explicitly normalizing for total force evaluations, wall time, and number of independent trajectories.

---

## 9. Metrics

### Thermodynamics

- PMF error against an independent long-reference calculation;
- integrated absolute PMF error;
- KL/JS divergence between state populations;
- convergence versus computational budget;
- effective sample size after reweighting.

### Kinetics

- forward and backward MFPT;
- transition count;
- rate constants where appropriate;
- committor calibration;
- transition-path ensemble overlap.

### Exploration

- number of distinct metastable states discovered;
- state discovery time;
- transition discovery rate;
- coverage of reference state space;
- recovery of rare intermediate states.

### Efficiency

Always report:

- simulation time generated;
- wall-clock time;
- GPU hours or CPU hours;
- number of force evaluations;
- number of trajectories;
- analysis/model-training cost.

A useful primary efficiency metric is

`effective independent samples / GPU-hour`.

For kinetics, separately report

`number of statistically independent transitions / GPU-hour`.

---

## 10. Scientific failure modes

### Failure mode A — frustration is just a proxy for distance traveled

Check correlation with path length. Normalize and compare against a matched random-walk null model.

### Failure mode B — frustration is just uncertainty

Match model capacity and compare predictive uncertainty, ensemble disagreement, and frustration.

### Failure mode C — frustration only finds metastable wells

A useful kinetic signal should be enriched near barriers or unsuccessful transition regions, not merely in low-density basins.

### Failure mode D — online surrogate extrapolates under bias

A model trained on unbiased data may be queried in states that are out of distribution once biasing starts.

Required safeguards:

- uncertainty monitoring;
- conservative bias activation;
- out-of-distribution detection;
- periodic retraining;
- trust-region or wall constraints.

### Failure mode E — history dependence breaks state-space interpretation

Explicitly evaluate whether two geometrically similar configurations can have systematically different frustration because of different incoming trajectories. If yes, report this as a possible sign that an extended-state model is needed.

### Failure mode F — force-field artifacts

Repeat important conclusions under at least one alternative force-field setup before claiming general physical validity.

---

## 11. Go/no-go milestones

### Go/No-Go 1

Does at least one target-free frustration statistic show reproducible enrichment near kinetic bottlenecks in alanine dipeptide?

### Go/No-Go 2

Does frustration-guided trajectory allocation improve state/transition discovery per unit cost relative to unbiased adaptive sampling with a generic novelty score?

### Go/No-Go 3

Can a geometry-only model predict frustration on held-out trajectories without simply memorizing the known reaction coordinate?

### Go/No-Go 4

Does the learned frustration CV produce better or complementary sampling than a strong slow-mode baseline?

### Go/No-Go 5

Does the qualitative mechanism survive on Ala10 and at least one small protein?

---

## 12. Expected scientific outcomes

The project has three legitimate outcomes:

### Outcome A — negative but useful

Frustration is found to be strongly representation dependent and not predictive of bottlenecks. The project yields a careful characterization of why intuitive notions of “failed motion” are insufficient.

### Outcome B — methodological

Frustration is useful for adaptive sampling but not as a differentiable CV.

### Outcome C — strong result

Frustration predicts bottlenecks, guides sampling efficiently, and can be converted into a useful geometry-conditioned CV for OPES. This would motivate scaling to protein folding and all-atom E(3)-GNNs.

---

## 13. Research philosophy

The first objective is **not** to create a complicated neural network.

The first objective is to prove that the proposed physical/dynamical quantity contains information that existing generic exploration measures do not.

Therefore:

- use simple models first;
- use alanine dipeptide aggressively as a falsification test;
- keep reaction coordinates hidden during training;
- use `(phi, psi)` only as an evaluation coordinate;
- preserve independent test trajectories;
- report negative results and failed definitions;
- add neural complexity only when the scientific signal is already established.
