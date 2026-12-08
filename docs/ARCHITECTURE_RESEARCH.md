# Architecture Research: A Falsifiable Native-Cognition Program

Status: research proposal, not a validated architecture.

## Executive conclusion

Do not choose between "Transformer" and "non-Transformer" by ideology. The primary design objective is to maximize transferable capability under a fixed local compute, memory, latency, and energy budget.

The leading candidate is a **hybrid cognitive system** with:
- learned distributed representations for perception and semantic generalization;
- explicit relational/state representations where inspectability and exact constraints matter;
- a learned world model for prediction and counterfactual simulation;
- adaptive compute allocation;
- multiple candidate generation paths, with verification and selective commitment;
- layered memory with consolidation and forgetting controls;
- a language interface that is not assumed to be the entirety of cognition.

Every component is replaceable. A monolithic neural model remains a valid baseline and may outperform the hybrid design.

## 1. System-level hypothesis

A general problem-solving cycle can be represented as:

1. **Encode:** convert input and context into a task state.
2. **Ground:** identify entities, concepts, constraints, goals, and uncertainty.
3. **Retrieve:** fetch relevant episodic, semantic, and procedural memories.
4. **Predict:** construct candidate explanations or future states.
5. **Compose:** combine reusable substructures, including non-adjacent combinations where dependencies permit.
6. **Evaluate:** score candidates against evidence, constraints, predicted consequences, and uncertainty.
7. **Act or answer:** select a response/action or request additional information.
8. **Observe:** compare predicted and actual outcomes.
9. **Learn:** update memory and, only under controlled conditions, learned parameters or policies.

This is a research decomposition, not a claim that cognition literally follows nine serial software stages. Implementations should overlap, skip, reorder, or parallelize stages when experiments support doing so.

## 2. Candidate architecture families

### A. Dense autoregressive neural baseline

Strengths:
- strong token-level dependency modeling;
- mature training and inference ecosystems;
- predictable decoding semantics.

Weaknesses:
- sequential output dependency;
- repeated weight reads during single-stream decoding;
- language-token likelihood is an imperfect proxy for grounded reasoning and learning.

Role: mandatory baseline, not presumed final architecture.

### B. Diffusion / masked parallel generation

Strengths:
- arbitrary-order and multi-position updates;
- potential parallel hardware utilization;
- natural generate-then-edit workflow.

Weaknesses:
- parallel probabilistic modeling can weaken token dependencies;
- iterative denoising may still require many synchronization rounds;
- reported parallelism does not guarantee high end-to-end throughput or equal reasoning quality.

Role: test on tasks with partially independent outputs, constraint satisfaction, structured plans, and revision. Retain autoregressive fallback for strongly dependent sequences.

### C. Sparse and adaptive computation

Strengths:
- conditional capacity and variable compute per input;
- potentially better quality/compute trade-offs.

Weaknesses:
- router overhead, load imbalance, expert communication, and cache locality;
- reducing active experts can shift activation distributions and harm quality;
- sparse parameter count does not automatically mean low memory traffic.

Role: test learned compute allocation, variable expert width, early exit, and calibrated routing against fixed-compute baselines.

### D. Recurrent state and learned memory

Strengths:
- compact persistent state;
- potentially lower cost than repeatedly attending over long histories;
- natural separation of working context and accumulated experience.

Weaknesses:
- compression can discard details;
- memory updates can overwrite or reinforce errors;
- retrieval success does not prove understanding or continual learning.

Role: compare recurrent state, external episodic memory, learned neural memory, and hybrid retrieval/consolidation.

### E. Hybrid cognitive substrate

Candidate combination:
- neural encoders and learned latent representations;
- typed concepts, relations, constraints, and state transitions;
- neural or probabilistic world model;
- search/planning over candidate states;
- learned controller allocating compute;
- verifier checking consistency and outcomes.

Main risk: interface and orchestration overhead can exceed any benefit; explicit structures can become brittle or merely mirror training labels.

Role: experimental hypothesis. It must beat simpler baselines under matched budgets before becoming the main architecture.

## 3. Core design decisions and counterarguments

| Proposal | Why it might work | Strongest counterargument | Required test |
|---|---|---|---|
| Class/analogy-based representations | Reuse relational structure across domains | Similarity can be superficial; analogy may propagate false correspondences | Adversarial near-neighbor and relation-reversal tasks |
| Non-adjacent composition | Recombine distant reusable elements | Search space grows combinatorially; dependencies may be hidden | OOD composition under fixed search budget |
| Generate-then-edit | Parallel draft followed by dependency-aware correction | Editing may erase speed gains or fail to repair global constraints | Quality-latency frontier vs AR and diffusion baselines |
| Dynamic compute | Spend more only on hard/uncertain cases | Confidence may be miscalibrated; routing adds overhead | Calibration, regret, and compute-quality curves |
| Layered memory | Preserve different kinds of experience | Duplication, inconsistency, privacy, and forgetting | Continual learning with retrieval and interference tests |
| World model | Predict consequences before acting | Model error compounds over long horizons | Multi-step prediction calibration and closed-loop planning |
| Self-improvement | Turn failures into targeted experiments | Self-evaluation can reward hacks and regressions | Held-out tests, external scoring, rollback and ablation |

## 4. CPG: precise operational definition

"Combination-parallel generation" must not mean merely generating many candidates simultaneously.

For an experiment, define:
- **unit:** the smallest independently representable element (e.g. concept, relation, action, subgoal, or output span);
- **dependency graph:** directed edges representing required information flow;
- **parallel set:** units with no unresolved dependency under the current graph;
- **candidate composition:** a structured assembly of units;
- **verification:** checks for local validity and global consistency;
- **commit rule:** only validated units or compositions are accepted.

Measure:
- dependency graph accuracy;
- parallel width and critical-path length;
- candidate count and search cost;
- accepted-unit accuracy;
- repair iterations;
- end-to-end wall-clock latency;
- final task quality.

Ablations must distinguish gains from more sampling, more FLOPs, test-time search, and better data.

## 5. Local performance model

The 2-second TTFT and 200 accepted tokens/s targets are end-to-end constraints, not model-only metrics.

Potential bottlenecks:
- cold start and model loading;
- prompt prefill;
- host-to-device transfer;
- memory bandwidth and capacity;
- kernel launch and synchronization;
- expert routing and cache misses;
- decode dependency depth;
- detokenization and runtime overhead;
- thermal and power throttling.

For a weight-streaming approximation, a model with A active parameters and b bytes per parameter can require roughly A*b bytes of weight traffic per token. At R tokens/s, nominal traffic is A*b*R bytes/s. This is not a complete hardware model: caching, fused kernels, quantization metadata, MoE routing, and reuse change actual traffic. It is a warning against equating low active parameter count with effortless 200-token/s local decoding.

The architecture must therefore optimize both:
1. **algorithmic work:** how much useful computation is required per answer;
2. **data movement:** how much information must move through memory per answer.

## 6. Benchmark protocol requirements

Every architecture comparison must use:
- identical task instances and scoring;
- pinned baseline model/checkpoint and quantization;
- matched hardware and power mode;
- matched context and output budgets;
- both quality and latency measurements;
- p50/p95 TTFT and sustained single-request accepted tokens/s;
- memory, energy/power, and thermal measurements when available;
- multiple seeds and confidence intervals;
- ablations and negative results.

DeepSeek-V4-Pro is the primary stated intelligence reference. DeepSeek-V4-Flash is a separate efficiency reference, not a substitute for Pro. Pin exact checkpoint/release identifiers before any parity claim. Do not infer that matching one benchmark means matching general intelligence.

## 7. Kill criteria

Reject or redesign a mechanism if:
- it fails to outperform a simpler baseline under matched compute;
- gains disappear on held-out compositional or adversarial tests;
- it only improves a proxy metric;
- its memory/latency overhead erases its quality gain;
- its behavior cannot be reproduced;
- it depends on hand-coded task-specific exceptions that do not transfer.

## 8. Initial implementation boundary

The first code primitive is a transparent typed relational state graph. It exists to make representations inspectable and to create deterministic tests. It is not the final cognitive representation, not a neural model, and not evidence of AGI. The next research step is to compare this substrate with learned embeddings and neural relational representations on controlled compositional tasks.
