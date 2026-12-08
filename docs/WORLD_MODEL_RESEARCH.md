# World Model Research

Status: deterministic symbolic baseline implemented; learned dynamics are not implemented.

## Why this workstream matters

A system that plans only in language space may fail to maintain persistent state, predict consequences, or recover from prediction errors. A candidate AGI system should be able to construct and revise internal models of environments, test possible actions against those models, and compare predicted outcomes with observations.

The ARC Prize 2026 results highlighted agents using programmatic memory, symbolic state descriptions, and agent-written emulators to test plans before acting. These are useful research signals, not proof that a manually authored simulator is a general solution.

Reference: https://arcprize.org/blog/arc-prize-2026-results-analysis

## Current implementation

The package currently contains a small STRIPS-like deterministic transition system:
- WorldState: a fully observed set of symbolic facts.
- ActionSchema: manually supplied preconditions, add effects, and delete effects.
- simulate: applies an action sequence and returns the full state trace.
- find_plan: bounded breadth-first search for a shortest unit-cost plan.

This implementation is a transparent planning baseline. It does not infer concepts, learn action schemas, model stochasticity, handle partial observability, or acquire a world model from experience.

## Main hypothesis

An agent that induces a compact, executable transition model from interaction traces and validates it on held-out interventions can plan more efficiently than an otherwise identical agent that only reacts to observations.

## Strongest counterarguments

1. The induced simulator may merely interpolate observed transitions and fail on unseen states.
2. Errors compound during long rollouts, making simulated plans misleading.
3. Simulator construction and validation may cost more than direct interaction.
4. Symbolic facts may omit continuous, probabilistic, or relational state.
5. A learned latent world model may outperform explicit executable rules while using less memory.

## Required experiments

Compare four conditions under matched interaction and compute budgets:
- no explicit world model;
- manually supplied symbolic transition model (current baseline);
- learned executable transition model;
- learned latent/neural transition model.

Measure:
- one-step and multi-step prediction accuracy;
- intervention accuracy on held-out state/action pairs;
- calibration and uncertainty under distribution shift;
- planning success and regret;
- model construction and update cost;
- number of real environment interactions;
- memory footprint and inference latency.

A learned model must be tested on held-out interventions before it is allowed to control the real environment. When uncertainty is high, the agent should gather information or fall back to a conservative policy rather than trust an unverified rollout.

## Promotion rule

Do not promote a world-model method because its simulated rollouts look plausible. Promote it only if it improves real held-out task outcomes, sample efficiency, or planning cost without unacceptable safety or calibration regressions.
