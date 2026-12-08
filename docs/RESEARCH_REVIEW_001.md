# Research Review 001 — Assumptions, Evidence, and Self-Critique

Date: 2026-12-08

## Executive decision

The project should pursue a hardware-aware hybrid research program, but should not freeze a final architecture. The most defensible near-term work is to create reproducible baselines and test small, falsifiable cognitive primitives before scaling.

## Evidence reviewed

### DeepSeek V4 model card

Official model documentation describes a Mixture-of-Experts series with hybrid Compressed Sparse Attention / Heavily Compressed Attention, DeepSeek Sparse Attention, Manifold-Constrained Hyper-Connections, and the Muon optimizer. It lists 1M context, V4-Pro at 1.6T total / 49B active parameters, and V4-Flash at 285B total / 13B active parameters.

Source: https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf

Implication: the stated intelligence reference is not a small dense model. Local parity requires a substantial algorithmic and systems advantage, not merely parameter quantization.

### DeepSeek V4.1-Flash official announcement

The official announcement describes an asymmetric causal encoder-decoder design and reports 552B total parameters, with 8B active for input and 16B active for output.

Source: https://deepseek.com/en/news/deepseek-v4-1-flash/

Implication: input processing and output generation need not use identical compute paths. AGI-AI should investigate asymmetric perception/encoding and generation, but should not copy this design without controlled evidence.

### Parallel diffusion language models

Findings of ACL 2026 evaluates eight masked diffusion language models, up to 100B parameters, across 58 benchmarks. The paper reports that these models lag comparable autoregressive models overall, in part because parallel probabilistic modeling weakens inter-token dependencies. It also finds adaptive generation order and highlights generate-then-edit as a promising design direction.

Source: https://aclanthology.org/2026.findings-acl.357/

ICLR 2026 Learn2PD proposes a learned filter for deciding which token positions are safe to finalize in parallel. Its abstract reports up to 22.58x speedup on the LLaDA benchmark without performance loss, and up to 57.51x combined with KV cache. These are paper-specific results, not a guarantee of equivalent end-to-end speedups on arbitrary hardware or tasks.

Source: https://proceedings.iclr.cc/paper_files/paper/2026/hash/86b1472b3eb0e1111cb9e496bdb3baf3-Abstract-Conference.html

Implication: parallelism should be dependency-aware and learned; fixed confidence thresholds and indiscriminate simultaneous prediction are weak assumptions.

### Adaptive sparse compute

MoSE (ICML 2026) proposes slimmable experts, varying both which experts are selected and how wide each selected expert executes.

Source: https://proceedings.mlr.press/v306/tastan26a.html

Findings of EMNLP 2026 on dynamic sparse MoE inference report representation distribution shifts when active expert counts are reduced, and propose layer-wise distribution alignment.

Source: https://aclanthology.org/2026.findings-emnlp.2320/

Implication: adaptive compute requires calibration and quality-preserving routing. "Fewer active parameters" is not a sufficient objective.

### Learned long-term memory

Titans (NeurIPS 2025) introduces a neural long-term memory module that learns to memorize historical context and combines it with attention. The authors report parallelizable training and experiments extending beyond 2M context on needle-in-haystack tasks.

Source: https://research.google/pubs/titans-learning-to-memorize-at-test-time/

Implication: memory should be a first-class research area, but long-context retrieval must not be confused with durable, accurate, continual learning.

## Self-critique: what could be wrong with our current direction?

### Objection 1 — A hybrid architecture may be worse than a single strong neural model

Explicit graphs, planners, verifiers, memory stores, and routers introduce interfaces and latency. They may create brittle symbolic bottlenecks.

Response: keep a strong monolithic neural baseline and compare under equal budgets. The hybrid design survives only if it improves held-out capability, reliability, or efficiency.

### Objection 2 — Class/analogy-based cognition may simply be a hand-authored ontology

If humans must define the categories and relations, the system may not discover useful concepts or generalize beyond the ontology.

Response: separate the representation format from concept acquisition. Test whether the system can induce, revise, merge, and reject concepts from raw examples. Include adversarial examples where surface similarity conflicts with causal or relational structure.

### Objection 3 — Parallel composition may explode combinatorially

For n candidate units, unrestricted combinations can grow exponentially. Parallel hardware does not make an unbounded search tractable.

Response: require dependency constraints, learned proposal distributions, pruning, and calibrated verification. Report search budget and recall of the correct composition.

### Objection 4 — DeepSeek parity on a personal computer may be physically unrealistic with conventional decoding

At 200 tokens/s, weight movement can dominate. A rough lower-bound estimate for 13B active parameters at 4-bit is about 6.5 GB per token, or 1.3 TB/s at 200 tokens/s, if active weights must be streamed each token. Real traffic depends on architecture, caching, quantization, routing, and kernels.

Response: do not promise the target from current hardware. Investigate reducing serial compute and memory movement per useful reasoning step, and benchmark on a named hardware tier.

### Objection 5 — "AGI" is not operationally defined

A model may score well on a finite benchmark while failing at open-ended learning, robustness, or transfer.

Response: report a capability profile, not a single AGI score. Require novel task acquisition, cross-domain transfer, long-horizon planning, calibration, and continual-learning retention.

### Objection 6 — Self-improvement can optimize the evaluator rather than intelligence

An agent that edits its own code may exploit benchmark leakage, overfit tests, or remove difficult cases.

Response: freeze hidden evaluation sets, use independent scoring, require ablations, preserve immutable experiment records, and retain rollback capability. Self-modification is not a milestone unless held-out performance improves.

## Decisions

1. Keep architecture neutrality.
2. Treat CPG as a testable hypothesis, not an axiom.
3. Treat analogy/class-like representations as candidate inductive biases, not a complete theory of intelligence.
4. Prioritize dependency-aware composition, adaptive compute, learned memory, and world-model evaluation.
5. Establish a transparent symbolic relational baseline before neural complexity.
6. Measure local TTFT and single-request decode speed independently from intelligence.
7. Do not claim DeepSeek V4 parity until the exact baseline and protocol are pinned and tested.

## Immediate experiments

- E001: typed relational state graph invariants and deterministic query tests.
- E002: synthetic compositional generalization benchmark with seen primitives and held-out combinations.
- E003: compare serial composition, exhaustive parallel composition, and dependency-pruned composition under the same candidate budget.
- E004: test analogy transfer with adversarial surface-similarity distractors.
- E005: measure retrieval precision, memory interference, and retention after sequential learning tasks.

Each experiment needs a baseline, ablation, pre-registered pass threshold, and reproducible seed.
