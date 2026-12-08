# LLM Implementation Contract

## 1. Role of the coding agent

You are implementing a research codebase for the project:

**Frustration-Guided Enhanced Sampling**

The objective is to test whether a target-free dynamical measure of failed persistent conformational progress can identify kinetically difficult molecular configurations and use them to guide simulation.

You must prioritize scientific correctness and reproducibility over architectural complexity.

The implementation is a research prototype. It must remain easy to inspect, modify, and benchmark.

---

## 2. Non-negotiable scientific constraints

### Constraint 1
Do not use `(phi, psi)`, committor, transition labels, or MSM states as inputs to the main frustration model when claiming coordinate-free learning.

They may be used for evaluation.

### Constraint 2
Do not call prediction error “frustration” without comparing it to explicit path/reversal metrics.

### Constraint 3
Do not assume that a high frustration value is automatically a transition state.

Test it.

### Constraint 4
Do not implement OPES from scratch for the first prototype.

First use OpenMM for dynamics and OpenMM-PLUMED for a validated OPES baseline. The project-specific code should focus on the frustration signal and adaptive controller.

### Constraint 5
Do not split correlated frames randomly into train and test for the main scientific result.

### Constraint 6
Do not judge success using transition count alone.

Always report thermodynamic correctness, kinetics where relevant, and computational cost.

### Constraint 7
Do not silently remove or hide failed metrics. Record failed definitions in an experiment log.

---

## 3. Implementation priority

Implement in this order:

```text
1. OpenMM simulation
2. trajectory IO
3. invariant feature extraction
4. frustration metrics
5. null models
6. reference kinetics
7. adaptive sampling
8. baseline ML surrogate
9. OPES integration
10. multi-horizon model
11. protein-scale extensions
```

Do not jump directly to an E(3)-GNN.

---

## 4. Required commands

The final repository should provide commands of the form:

```bash
python scripts/run_unbiased.py --config configs/ala2_reference.yaml
python scripts/compute_frustration.py --config configs/ala2_reference.yaml
python scripts/build_reference.py --config configs/ala2_reference.yaml
python scripts/adaptive_round.py --config configs/ala2_adaptive.yaml --round 0
python scripts/train_frustration.py --config configs/ala2_adaptive.yaml
python scripts/export_torchscript.py --config configs/ala2_adaptive.yaml
python scripts/run_opes.py --config configs/ala2_opes.yaml
python scripts/benchmark.py --config configs/ala2_opes.yaml
```

Every command must support `--help`.

---

## 5. Required software behavior

### Simulation script

The simulation script must:

1. load a configured system;
2. initialize OpenMM;
3. configure platform and precision;
4. minimize;
5. equilibrate;
6. run production;
7. save trajectory/checkpoints;
8. save a run manifest.

### Analysis script

The frustration analysis script must:

1. load trajectories;
2. compute configured representations;
3. compute all requested horizons;
4. calculate raw frustration;
5. apply null correction;
6. write labels and metadata;
7. generate a compact diagnostic report.

---

## 6. Required data classes

Implement at least:

```python
@dataclass
class SimulationConfig: ...


@dataclass
class FeatureConfig: ...


@dataclass
class FrustrationConfig: ...


@dataclass
class RunManifest: ...


@dataclass
class FrustrationDataset: ...
```

Configuration parsing should validate units, positive temperatures, valid horizons, and file existence.

---

## 7. Frustration metric interface

Implement:

```python
class BaseFrustrationMetric(ABC):
    @abstractmethod
    def compute(
        self,
        features: np.ndarray,
        times_ps: np.ndarray,
        horizon_ps: float,
    ) -> np.ndarray: ...
```

Metrics:

```text
PathEfficiencyFrustration
DirectionalReversalFrustration
ReturnFrustration
PredictiveUncertaintyFrustration
```

All metrics must be deterministic given the same input arrays.

---

## 8. Path-efficiency metric

Use:

```python
L = np.sum(np.linalg.norm(np.diff(window, axis=0), axis=-1))
D = np.linalg.norm(window[-1] - window[0])
F = 1.0 - D / (L + eps)
```

Document the fact that this is a geometric diagnostic, not yet a physical observable.

Implement vectorized window extraction.

---

## 9. Null correction

Implement a null-model class:

```python
class NullModel(Protocol):
    def fit(self, reference_features, times_ps): ...
    def expected(self, horizon_ps, scale): ...
    def std(self, horizon_ps, scale): ...
```

At minimum support a correlated Gaussian surrogate.

The analysis must output:

```text
raw_score
null_mean
null_std
z_score
```

---

## 10. Reference kinetics

For alanine dipeptide, provide a separate module that computes:

- phi/psi;
- metastable clusters;
- transition counts;
- lag-time diagnostics;
- approximate MSM;
- committor where feasible.

The module must not be imported by the frustration model during training.

This architectural separation is deliberate.

---

## 11. Adaptive sampler API

Implement:

```python
class CandidateSelector(Protocol):
    def score(self, candidates) -> np.ndarray: ...
    def select(self, candidates, n_select): ...
```

Implement selectors:

```text
RandomSelector
NoveltySelector
UncertaintySelector
FrustrationSelector
FrustrationDiversitySelector
```

Each selection result must record:

- source trajectory;
- source frame;
- score;
- rank;
- selection strategy;
- round number.

---

## 12. Adaptive round algorithm

Pseudo-code:

```python
for round_id in range(n_rounds):
    pool = load_current_endpoints()

    features = featurize(pool)
    frustration = score_frustration(features)

    candidates = build_candidates(pool, frustration, novelty)
    selected = selector.select(candidates, n_select)

    child_runs = []
    for state in selected:
        for child_id in range(num_children):
            child_runs.append(
                launch_openmm_run(
                    initial_state=state,
                    seed=child_seed(round_id, state, child_id),
                )
            )

    register_runs(child_runs)
```

Do not launch subprocesses serially if the computational campaign supports parallel execution. However, the controller must remain deterministic in selection order.

---

## 13. Model training API

Implement:

```python
train_frustration_model(
    train_dataset,
    val_dataset,
    config,
) -> TrainingResult
```

`TrainingResult` must save:

- model weights;
- normalization parameters;
- feature metadata;
- training config;
- metrics;
- random seed.

Use `state_dict` for normal PyTorch storage.

---

## 14. TorchScript export

The exported model must receive the same normalized feature vector used during training.

Required validation:

```python
python_output = model(x)
torchscript_output = scripted(x)
assert_allclose(python_output, torchscript_output)
```

Tolerance must be documented.

---

## 15. OPES integration

### Environment

Use the OpenMM-PLUMED plugin when available.

The coding agent must detect its availability and produce a clear error if the OPES environment is unavailable.

### First target

Reproduce a standard 1D/2D OPES benchmark on alanine dipeptide using manually defined CVs.

### Second target

Use a frozen TorchScript frustration surrogate as a PLUMED CV.

Do not attempt online model updates during this first learned-CV experiment.

---

## 16. Optional fallback if PLUMED is unavailable

The scientific project must remain runnable without OPES.

The fallback implementation is:

```text
OpenMM + frustration analysis + adaptive sampling
```

The code must therefore not make `plumed` a hard dependency of the core package.

Use an optional dependency group such as:

```text
pip install -e '.[opes]'
```

or a corresponding conda environment.

---

## 17. Testing contract

The LLM must add tests before claiming completion.

### Test A

A synthetic straight-line trajectory has low path frustration.

### Test B

A synthetic back-and-forth trajectory has high reversal/path frustration.

### Test C

A rigidly rotated/transposed trajectory yields the same frustration after alignment.

### Test D

A random-walk null model has approximately zero mean z-scored frustration by construction.

### Test E

The adaptive selector returns the same results with a fixed seed.

### Test F

A toy neural network exports correctly to TorchScript.

### Test G

A 100–1000 step OpenMM simulation completes on the configured platform.

### Test H

If OpenMM-PLUMED is installed, a minimal PLUMED calculation attaches to an OpenMM System and produces a COLVAR file.

### Test I

If OPES is installed, the conventional CV benchmark reaches the expected configuration-space regions on a toy test.

---

## 18. Logging and provenance

Every script must use Python `logging` rather than ad hoc `print` calls for diagnostic information.

Each run writes:

```text
run_manifest.json
config.yaml
metrics.json
software_versions.json
```

Any random selection must record its seed.

---

## 19. Scientific sanity checks the LLM must perform

Before delivering code, inspect plots for:

1. correlation between frustration and path length;
2. correlation between frustration and local density;
3. dependence of frustration on output stride;
4. trivial horizon scaling;
5. model extrapolation outside training support;
6. selection mode collapse.

If a result looks too good, investigate whether it is caused by leakage or an implementation artifact.

---

## 20. Forbidden shortcuts

Do not:

- hard-code the known Ramachandran barrier as the frustration target;
- train on the complete trajectory and report training performance as prediction;
- select the best horizon using the final held-out test set;
- compare methods at unequal total simulation budgets without correction;
- equate “more transitions” with “better sampling”;
- call a history-dependent label an instantaneous CV;
- remove outliers solely because they hurt the hypothesis;
- silently change the force field between controls.

---

## 21. Required first deliverable

The first implementation milestone should contain only:

```text
Ala2 OpenMM reference simulation
+ feature extraction
+ path frustration
+ reversal frustration
+ null correction
+ plots vs phi/psi for interpretation
+ independent kinetic reference
+ tests
```

Do not implement OPES yet at this stage.

The first milestone is complete when one can answer:

> Does a simple, target-free dynamical frustration score contain nontrivial information about the kinetic bottleneck of alanine dipeptide?

If the answer is no, stop and write a diagnostic report rather than adding a more complicated neural network.

---

## 22. Second deliverable

If milestone 1 succeeds:

```text
adaptive sampling controller
+ random/novelty/uncertainty controls
+ matched-budget benchmark
+ repeated campaigns
```

The output must include cost-normalized sampling efficiency.

---

## 23. Third deliverable

If milestone 2 succeeds:

```text
MLP frustration surrogate
+ held-out trajectory test
+ TorchScript export
+ conventional OPES validation
```

Only then run:

```text
OPES(frustration)
```

---

## 24. Fourth deliverable

After the learned-CV experiment is stable:

```text
Ala10
multi-horizon frustration
E(3)-equivariant encoder
protein benchmark
```

At this point the code should expose a clean encoder interface:

```python
representation = encoder(coordinates, topology)
frustration = predictor(representation)
```

The simulation/controller layer must not care whether `encoder` is an MLP, distance-based model, or E(3)-GNN.

---

## 25. Suggested LLM workflow

The coding agent should work in small increments.

For each increment:

1. inspect the existing repository;
2. implement one module;
3. add unit tests;
4. run tests;
5. run one short physical sanity simulation;
6. inspect outputs;
7. only then proceed.

When modifying scientific formulas, add a short docstring explaining the mathematical definition and its assumptions.

At the end of every milestone, create:

```text
reports/milestone_N.md
```

containing:

- exact command used;
- configuration;
- software versions;
- outputs generated;
- plots;
- failures;
- interpretation;
- recommendation for the next milestone.

---

## 26. Definition of completion

The implementation is complete for the initial POC only when:

- OpenMM reference simulations run reproducibly;
- frustration metrics pass synthetic tests;
- trajectory-level train/test separation is enforced;
- independent kinetic reference analysis is available;
- random/novelty/frustration adaptive controls exist;
- matched-budget benchmarks can be launched;
- all results include provenance;
- OPES integration can be added as an optional dependency without changing the core package.

The scientific project is **not** considered validated merely because the code runs.
