# Research Charter

## Mission

Develop and test a native general-intelligence system that can run fully locally on a personal computer. The long-term objective is broad, transferable competence: learning new tasks, building and revising internal models, causal and logical reasoning, planning, long-term knowledge retention, and evidence-driven self-improvement.

The project does not assume that current language-model architectures are sufficient, nor does it assume that a novel architecture is automatically better.

## Non-negotiable engineering targets

- End-to-end time to first generated token: at most 2.0 seconds under a published workload.
- Sustained single-request generation: at least 200 accepted output tokens/second under a published workload.
- Local operation: core inference and cognition work without cloud APIs.
- Intelligence comparison: DeepSeek V4 is the stated target, but a specific checkpoint/release, access method, task suite, and evaluation date must be fixed before making comparative claims.
- Efficiency: report capability against compute, memory, energy, and latency budgets.

Targets are aspirational until measured. Do not weaken capability tests to meet speed targets, or weaken speed definitions to make throughput look higher.

## Falsifiable hypotheses

1. Structured representations of entities, attributes, relations, and state changes can improve compositional generalization on selected tasks.
2. Parallel construction and evaluation of non-adjacent combinations can reduce serial reasoning bottlenecks on suitable workloads.
3. Adaptive computation can allocate more resources to uncertain or difficult problems while preserving fast paths for simple tasks.
4. Separating durable knowledge, episodic experience, and transient working state can improve continual learning and retrieval efficiency.
5. A closed-loop system of hypothesis, experiment, measurement, and selective update can improve capability more reliably than unconstrained self-modification.

Each hypothesis must have: operational definition, baseline, ablation, task suite, success threshold, failure criteria, and replication instructions.

## Architecture neutrality

CPG-EI, class-like/analogy-based cognition, graph or tensor representations, neural networks, symbolic methods, state-space models, and hybrid designs are candidate mechanisms. They remain replaceable. Use the simplest mechanism that passes the experiment and retain alternatives when evidence is inconclusive.

## Research discipline

- Separate observations, interpretations, hypotheses, and decisions.
- Record negative results and failed replications.
- Avoid benchmark contamination and train/test leakage.
- Use matched compute and data budgets when comparing systems.
- Keep model-generated evaluations separate from independently scored evaluations.
- Require regression tests and rollback paths for self-modifying components.
- Never describe a capability as autonomous learning unless the system demonstrably updates from experience and retains the improvement on held-out tasks.

## Milestones

### M0 — Reproducible foundation
Repository structure, typed experiment records, deterministic tests, benchmark definitions, and baseline profiling.

### M1 — Cognitive primitives
Inspectable concept/relation/state representations and compositional operators, evaluated against simple baselines.

### M2 — Learning and memory
Experience ingestion, retrieval, consolidation, continual-learning tests, and forgetting measurements.

### M3 — Integrated reasoning loop
Goal interpretation, world-state construction, candidate generation, reasoning, action planning, and outcome verification.

### M4 — Local runtime
Offline-capable packaging, hardware-aware inference, latency/throughput instrumentation, and resource budgets.

### M5 — Generalization and self-improvement
Cross-domain transfer, novel task acquisition, long-horizon autonomy, controlled architecture changes, and independent evaluation.

Milestones are evidence gates, not calendar promises.
