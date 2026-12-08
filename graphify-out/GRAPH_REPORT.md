# Graph Report - .  (2026-12-07)

## Corpus Check
- Corpus is ~9,342 words - fits in a single context window. You may not need a graph.

## Summary
- 53 nodes · 115 edges · 8 communities
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 2 edges (avg confidence: 0.8)
- Token cost: unavailable; this tool session exposes no measured model token usage. Extraction JSON zero fields are schema placeholders only.

## Community Hubs (Navigation)
- Frustration hypotheses and metrics
- Milestones and optional OPES
- Reproducible simulation campaigns
- Invariant molecular representations
- Null-model calibration
- State-conditioned surrogate learning
- Independent scientific validation
- Adaptive selection controls

## God Nodes (most connected - your core abstractions)
1. `Target-free dynamical frustration` - 12 edges
2. `First Ala2 implementation milestone` - 9 edges
3. `FrustrationMetric protocol` - 8 edges
4. `State-conditioned frustration surrogate` - 7 edges
5. `Null-model correction` - 6 edges
6. `CandidateSelector strategy` - 6 edges
7. `Optional OpenMM-PLUMED OPES adapter` - 6 edges
8. `Frustration-guided adaptive sampling` - 5 edges
9. `SimulationFactory` - 5 edges
10. `Invariant feature interface` - 5 edges

## Surprising Connections (you probably didn't know these)
- `Target-free dynamical frustration` --must_distinguish_from--> `Slow-mode / information / committor comparators`  [EXTRACTED]
  00_project_specification.md → 04_references.md
- `Independent kinetic references` --validates--> `Target-free dynamical frustration`  [EXTRACTED]
  01_python_openmm_implementation.md → 00_project_specification.md
- `Diagnostic / publication plots` --visualizes--> `Target-free dynamical frustration`  [EXTRACTED]
  02_experimental_plan.md → 00_project_specification.md
- `First Ala2 implementation milestone` --requires--> `Path-efficiency frustration`  [EXTRACTED]
  03_llm_implementation_instructions.md → 00_project_specification.md
- `First Ala2 implementation milestone` --requires--> `Directional reversal frustration`  [EXTRACTED]
  03_llm_implementation_instructions.md → 00_project_specification.md

## Communities (8 total, 0 thin omitted)

### Community 0 - "Frustration hypotheses and metrics"
Cohesion: 0.31
Nodes (12): Deca-alanine scaling, Explicit-water alanine dipeptide, Force conflict control, Target-free dynamical frustration, Scientific go/no-go milestones, Multi-horizon frustration, FrustrationMetric protocol, Path-efficiency frustration (+4 more)

### Community 1 - "Milestones and optional OPES"
Cohesion: 0.24
Nodes (8): Slow-mode / information / committor comparators, First Ala2 implementation milestone, Optional OpenMM-PLUMED OPES adapter, Diagnostic / publication plots, PLUMED PYTORCH module, Reweighted PMF correctness, Synthetic and physical acceptance tests, Frozen TorchScript model

### Community 2 - "Reproducible simulation campaigns"
Cohesion: 0.25
Nodes (9): Frustration-guided adaptive sampling, Independent-campaign bootstrap, Matched-cost campaign benchmarking, Validated YAML configuration, SimulationFactory, LangevinMiddleIntegrator, Run provenance manifests, Trajectory-level train/validation/test split (+1 more)

### Community 3 - "Invariant molecular representations"
Cohesion: 0.70
Nodes (4): Kabsch solute alignment, Pairwise-distance features, Invariant feature interface, Periodic-safe dihedral encoding

### Community 4 - "Null-model calibration"
Cohesion: 0.50
Nodes (4): Gaussian random walk null, Null-model correction, Correlated Ornstein-Uhlenbeck null, Block-shuffled surrogate

### Community 5 - "State-conditioned surrogate learning"
Cohesion: 0.50
Nodes (4): History-dependent observed frustration, Frustration label table, MLP frustration predictor, State-conditioned frustration surrogate

### Community 6 - "Independent scientific validation"
Cohesion: 0.67
Nodes (3): Diversity / ancestry constraints, Independent kinetic references, Evaluation / training separation

### Community 7 - "Adaptive selection controls"
Cohesion: 0.67
Nodes (3): Novelty adaptive control, Uniform-random adaptive control, CandidateSelector strategy

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Target-free dynamical frustration` connect `Frustration hypotheses and metrics` to `Milestones and optional OPES`, `Reproducible simulation campaigns`, `State-conditioned surrogate learning`, `Independent scientific validation`?**
  _High betweenness centrality (0.098) - this node is a cross-community bridge._
- **Why does `Optional OpenMM-PLUMED OPES adapter` connect `Milestones and optional OPES` to `Frustration hypotheses and metrics`, `Invariant molecular representations`, `State-conditioned surrogate learning`?**
  _High betweenness centrality (0.075) - this node is a cross-community bridge._
- **Why does `First Ala2 implementation milestone` connect `Milestones and optional OPES` to `Frustration hypotheses and metrics`, `Null-model calibration`, `Independent scientific validation`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._

## Scope and interpretation

This graph maps the six original project specification Markdown files. Nodes describe research requirements, not implemented or scientifically validated capabilities. EXTRACTED edges quote explicit requirements; INFERRED edges represent architectural interpretation. Scientific validation requires independent physical campaigns and cannot be established by software tests alone.

## Benchmark limitation

The optional token-reduction benchmark ran but returned "No matching nodes found for sample questions." No token-reduction claim is made for this graph.
