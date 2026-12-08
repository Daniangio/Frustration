# Milestone 1 engineering report — 2026-12-07

**Status: software smoke validation passed; scientific milestone remains open.**
The implementation can generate and analyze explicit-water Ala2 trajectories.
The available 2 ps smoke trajectories cannot establish kinetic frustration,
reference convergence, or a sampling advantage. No learned CV or OPES run was made.

## Configuration and commands

Prepared system: ACE–ALA–NME in explicit TIP3P-FB water, 1,291 atoms, Amber ff14SB,
300 K NVT, 2 fs Langevin-middle integration, 1/ps friction, HBond constraints,
0.9 nm PME cutoff. Preparation used 1.2 nm padding. Each physical smoke run used
seed 12345, up to 300 minimization iterations, 100 equilibration steps and 1,000
production steps (2 ps), saving every 10 steps (0.02 ps), yielding 101 frames.

```bash
./scripts/setup_env.sh
.venv/bin/frustration prepare --config configs/ala2_smoke.yaml
.venv/bin/frustration experiment --config configs/ala2_smoke.yaml
./scripts/setup_env.sh --backend cuda12
```

The first CPU experiment completed dynamics, then exposed an MDTraj box-array
precision error. After fixing box conversion, the remaining stages were rerun:

```bash
.venv/bin/frustration analyze --config configs/ala2_smoke.yaml
.venv/bin/frustration reference --config configs/ala2_smoke.yaml
.venv/bin/frustration plot --config configs/ala2_smoke.yaml
```

The successful CUDA smoke experiment was run through the same Python services:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from frustration_es.config import load_config
from frustration_es.simulation.runner import run_simulation
from frustration_es.analysis.pipeline import compute_labels
from frustration_es.kinetics.reference import build_reference
from frustration_es.plotting.diagnostics import plot_diagnostics
c = load_config('configs/ala2_smoke.yaml')
c.simulation.platform = 'CUDA'
c.output.directory = Path('runs/ala2_smoke_cuda128').resolve()
run_simulation(c)
compute_labels(c.output.directory, c)
build_reference(c.output.directory, c)
plot_diagnostics(c.output.directory)
PY
```

The alignment pipeline was subsequently standardized to the configured topology's
reference across trajectories, and CPU labels/plots were recomputed. This changes
only the global reference used for Kabsch alignment, not the underlying MD run.

## Verification and outputs

```bash
.venv/bin/pytest -q                              # 20 passed
.venv/bin/ruff check .                           # passed
.venv/bin/ruff format --check .                  # passed
uv lock --check --quiet                          # passed
bash -n scripts/setup_env.sh scripts/run_experiments.sh
```

Tests cover straight/reversing/stationary trajectories, vectorized formula
agreement, independent null samples, rigid-frame invariance, periodic
reconstruction, fixed-seed constrained selection, train-only normalization,
trajectory-level splits, analytic committor/MFPT, disconnected MSM components,
HDF5 units/roundtrip, checkpoint restoration, analysis/plot generation and a real
parallel adaptive round with two distinct child seeds and recorded ancestry.
A launcher test verifies equal production-step budgets across all four strategies
and independent campaign seeds. CI uses a short vacuum peptide for fast engineering
checks; the physical explicit-water smoke runs are separate evidence.

| Run | Platform | Production | MD lifecycle wall time | Labels |
| --- | --- | --- | --- | --- |
| `runs/ala2_smoke` | CPU, two threads | 1,000 steps / 2 ps | 19.79 s | 436 |
| `runs/ala2_smoke_cuda128` | CUDA mixed, RTX A6000 | 1,000 steps / 2 ps | 9.59 s | 436 |

These timings include construction/minimization/equilibration/output and exclude
analysis. They are not production throughput benchmarks. Device-hours are allocated
wall-hours, not measured CPU core-hours. Force evaluations are uninstrumented and
explicitly stored as null rather than inferred from integration steps.

Both pipelines produced HDF5 trajectories/features, Parquet labels/reference
frames, independent grid MSM diagnostics, checkpoints, serialized state/system,
provenance and four diagnostic figures. The working trajectory artifacts are under
`runs/` and excluded from source control. Durable configuration, version and metric
snapshots are in [evidence/](evidence/); selected exported figures are below.

Versions: Python 3.12.12, OpenMM 8.6.1, NumPy 2.5.5, MDTraj 1.11.2, HDF5 Python
binding 3.16.0. NVIDIA driver 570.169. `uv.lock` records full resolved versions.
There was no Git repository metadata in the supplied directory, so the recorded
commit is null. Torch and OpenMM-PLUMED were not installed for this milestone.

## Diagnostics and interpretation

![Path diagnostics](figures/path_diagnostics.png)

![Reversal diagnostics](figures/reversal_diagnostics.png)

![Horizon diagnostics](figures/horizon_diagnostics.png)

![Stride diagnostics](figures/stride_diagnostics.png)

Plots were inspected directly. Scores vary substantially with horizon and output
stride. In the GPU smoke sample, path-score Spearman correlations with inverse kNN
radius range approximately 0.57–0.66; reversal-score correlation with path length
reaches approximately 0.90 at 1 ps. These correlated, tiny samples cannot support
significance claims. They demonstrate why density, path length and discretization
must remain explicit confounders. The scores are not accepted as bottleneck labels.

The raw path score increases with horizon. Null correction changes that trend,
while the reversal z-score remains increasingly negative. The null is a configured
global isotropic Gaussian/AR(1) displacement control, not a local diffusion model
or an estimate of the solute manifold. Nonzero z-scores are not evidence of traps.
No stationary windows occurred in these runs; synthetic stationary tests explicitly
check the NaN convention.

The periodic phi/psi grid is independent of frustration but is not a validated
metastable-state model. Its lag diagnostics are unstable in these short samples.
Crossing a grid cell or wrapping ±pi is not a metastable transition. No committor
is fabricated when independent basin definitions and adequate connected sampling
are unavailable.

## Failures and fixes

- MDTraj unwrapping rejected float64 unit-cell arrays. The pipeline now converts
  boxes to float32, and a periodic-reconstruction regression test covers this path.
- Newest CUDA 12 compiler/runtime wheels produced `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
  The CUDA 12 extra now pins compatible 12.8 toolkit packages; the physical GPU
  smoke test passed with that environment. The earlier failed run is preserved at
  `runs/ala2_smoke_cuda` with failed status. No host drivers were changed.
- Floating-point accumulation made an exact two-frame horizon evaluate slightly
  below two. Horizon validation now checks the rounded interval count with a
  numerical tolerance; the full integration test covers this case.

## Next scientific step

Generate independent, substantially longer unbiased reference trajectories and
assess physical convergence before testing H1. Choose basins and kinetic lag times
using independent reference evidence; screen metric/horizon choices only on
training/validation campaigns. Add local diffusion-preserving null calibration,
density-conditioned shuffles, campaign-level confidence intervals and enrichment
against independently estimated escape/committor observables. Preserve a final
held-out test set. Only evidence from those checks can justify adaptive-method
comparisons or a trained surrogate. The present result is **inconclusive for H1**,
not a scientific pass or falsification.
