# AGI-AI

Research and engineering project for a **personal-computer, fully local, general-purpose intelligence system**.

The objective is not to repackage an existing chat model as AGI. The project investigates native cognitive and computational architectures that can learn, reason, plan, generalize, retain knowledge, and improve through measurable experiments.

## Target constraints

| Dimension | Target |
|---|---|
| Deployment | Fully local on a personal computer; core inference must not require a cloud API |
| Time to first token | <= 2 seconds, measured end-to-end |
| Generation throughput | >= 200 tokens/second for a sustained single request |
| Intelligence | DeepSeek V4 is the stated comparison target; exact model/version and evaluation protocol must be pinned before claiming parity |
| Generality | Learning, reasoning, planning, transfer, long-horizon memory, and autonomous improvement |
| Efficiency | Maximize intelligence per unit of compute, memory, energy, and latency |
| Architecture | No fixed parameter-count ceiling; no mandatory commitment to Transformer or autoregressive decoding |

These are engineering targets, not achieved results. Performance and intelligence must be evaluated independently and reported with reproducible hardware, workload, and software configurations.

## Research principles

1. **Capability before appearance:** a fluent conversation is not evidence of general intelligence.
2. **Evidence over architecture loyalty:** every architectural hypothesis is falsifiable and can be replaced.
3. **Efficiency per compute:** optimize useful capability under a fixed resource budget, not parameter count in isolation.
4. **Local-first:** cloud services may assist development, but the target system's core runtime must operate offline.
5. **Reproducibility:** every reported result records code revision, model/configuration, dataset/task version, hardware, seeds, and measurement method.
6. **No metric substitution:** batch aggregate throughput is not single-request throughput; prompt prefill is not decode speed; speculative draft speed is not accepted-token speed.

## Research tracks

- **Cognitive representations:** concepts, attributes, relations, structures, similarity, state, and change.
- **Compositional and parallel computation (CPG):** non-adjacent composition, parallel candidate construction, and structured generation.
- **Causal and logical reasoning:** constraints, causal models, deduction, induction, abduction, counterfactuals, and verification.
- **World models:** state estimation, prediction, simulation, and correction from observations.
- **Learning and memory:** continual learning, retrieval, consolidation, and transfer without catastrophic forgetting.
- **Planning and agency:** goal decomposition, action selection, tool use, and outcome evaluation.
- **Self-improvement:** proposing changes, running controlled experiments, and accepting changes only when evidence supports them.
- **Efficient inference:** sparse/dynamic compute, adaptive depth, caching, parallel decoding, and hardware-aware scheduling.

These tracks are hypotheses and workstreams, not a claim that any one design is already proven to produce AGI.

## Development stages

1. **Foundation:** define task suites, measurement contracts, experiment records, and reproducible baselines.
2. **Cognitive primitives:** implement small, inspectable representations and reasoning operators with unit tests.
3. **Learning loop:** add data/experience ingestion, memory, evaluation, and controlled updates.
4. **Integrated prototype:** connect perception/input, representations, reasoning, planning, and language interfaces.
5. **Efficiency research:** profile end-to-end latency and sustained single-request generation on named personal-computer configurations.
6. **Capability expansion:** evaluate transfer, open-ended task learning, long-horizon performance, and autonomous improvement.

Each stage requires evidence before promotion. Do not label a prototype AGI.

## Repository layout

```
docs/                 Research hypotheses, architecture decisions, evaluation protocol
src/agi_ai/           Experimental implementation
tests/                Deterministic unit and contract tests
experiments/           Reproducible experiment configurations and result records
```

## Getting started

Python 3.11+ is required.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

## Result reporting

A result is only valid when it includes:
- exact commit SHA and dependency versions;
- hardware model, RAM, accelerator, VRAM, power mode, and OS;
- model/checkpoint and quantization, if applicable;
- prompt/input length, output length, batch size, concurrency, and context length;
- TTFT definition and measured distribution (p50/p95);
- sustained single-request decode tokens/s, excluding prefill and excluding aggregate batching;
- task-suite version, score breakdown, and baseline comparison.

## Status

This repository contains research and engineering baselines. No AGI capability, DeepSeek V4 parity, <=2 s TTFT, or >=200 tokens/s result is claimed.

## Current research status (2026-12-08)

Implemented:
- architecture research and critical-review documents;
- multi-axis AGI evaluation matrix and measurement protocol;
- typed cognitive-state and relational-composition primitives;
- deterministic STRIPS-like simulator with hand-authored conditional effects and bounded planning;
- three-valued symbolic belief state distinguishing known true, known false, and unknown facts;
- provenance-aware transition observations;
- invariant/variable effect induction and contrastive precondition candidates;
- E017 single-literal conditional-effect candidate induction;
- E018 environment-held-out evaluation of conditional-effect hypotheses against invariant-only and no-change baselines, including a hidden-confounder falsification case;
- matched single-fact intervention pairs;
- E014 environment-held-out state prediction and action-applicability benchmarks;
- E015 held-out planning benchmark comparing induced planning, a fair one-step reactive baseline using the same learned action model, and oracle search.
- E020 deterministic single-probe selection by predictive disagreement;
- E021 structured search outcomes separating no-plan from bounded-search cutoffs;
- E022 noisy Bayesian sequential experiment design with cost-aware information gain and posterior updates;
- E023 environment-level reachability, intervention, and counterfactual queries from partial observations, with environment-identity and topology-family split guards.

Belief states currently provide three-valued fact status and guard evaluation only; they are not yet connected to a belief-space planner, Bayesian state estimator, or probabilistic transition model. E017/E018 candidate rules are observational hypotheses, not causal conclusions. Synthetic fixtures validate benchmark mechanics and known failure modes, not real-world generalization or AGI.

The latest implementation is version 0.14.0. GitHub Actions must pass for the exact resulting commit before this increment is considered validated. E022 uses supplied likelihood models and a greedy information-per-cost policy; it does not yet learn likelihoods, estimate statistical power, or solve optimal multi-step stopping. E023 is a deterministic grid-world benchmark slice, not a reproduction of AutumnBench. It exposes partial observations to predictors and retains complete environment state only for evaluator labels. The benchmark does not yet include learned symbolic or latent models, stochastic dynamics, or active exploration policies.

Belief states remain disconnected from a belief-space planner. Conditional-effect induction remains observational and cannot establish causality without valid interventions. Synthetic fixtures and toy grids validate mechanics and known failure modes, not real-world generalization or AGI. E025 adds a Dirichlet-smoothed empirical categorical transition learner with environment-identity holdout, negative log-likelihood, Brier score, confidence-based coverage/selective accuracy, and explicit unseen-target accounting. It is a tabular baseline with exact state-action lookup and a global-frequency fallback; it does not establish compositional OOD generalization, causal identification, or learned latent dynamics. E026 adds a factorized logistic transition learner that predicts next-state facts from current fact indicators and action identity, with a held-out compositional-combination probe. This is a narrow additive-rule test; interaction effects, broad OOD transfer, and mechanism-shift robustness remain unvalidated. No DeepSeek V4 parity, <=2 s TTFT, or >=200 tokens/s result is claimed.
