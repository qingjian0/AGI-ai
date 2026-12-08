# E023 — Environment-Level Query Benchmark

## Motivation

Trajectory prediction and reward on familiar rollouts do not establish that a
model has learned the environment's global structure. WorldTest formalizes
environment-level queries such as reachability and intervention consequences;
its AutumnBench evaluation reports a substantial human/model gap associated
with exploration and belief updating (Warrier et al., ICML 2026).

## Implemented slice

`agi_ai.environment_queries` introduces a small, representation-agnostic
grid-world query protocol:

- Complete `GridEnvironment` state is retained by the evaluator.
- `GridObservation` exposes only explicitly observed open/blocked cells;
  all other cells remain unknown.
- Query families cover global reachability, intervention outcomes, and
  counterfactual changes in reachability.
- `make_benchmark_case` computes labels from the complete environment, while
  `evaluate_environment_queries` passes only the partial observation and query
  to the predictor.
- `predict_observed_only` is a conservative baseline that treats unknown cells
  as blocked. It is intentionally not presented as a learned world model.
- `split_cases_by_environment` enforces disjoint train/validation/test environment
  identities and exact coverage, preventing queries from one map leaking across splits.
- `split_cases_by_topology_family` additionally keeps related topology families
  disjoint, making structural transfer tests stricter than random query splits.

## Falsification boundary

This is a minimal protocol and baseline, not a reproduction of AutumnBench.
It currently uses static deterministic grids, binary outcomes, one-cell
interventions, and a manually supplied observation mask. It does not yet model
stochastic dynamics, multi-step exploration policies, changing rules,
uncertainty-calibrated answers, or learned latent representations.

A correct answer on one environment does not establish generalization.
Benchmark reports must split by environment identity and, for structural
transfer claims, by topology/rule family—not randomly split queries from the
same map. Both split helpers require disjoint identities and exact coverage.
The evaluator records environment count so query-level scores cannot silently
hide a tiny number of repeated environments.

## Next required experiment

Create train/validation/test environment families with disjoint topology
templates and hidden rule parameters. Compare conservative partial-map
inference, a learned symbolic model, a latent model, and an oracle upper bound.
Report per-family accuracy, calibration, exploration cost, counterfactual
consistency, and transfer under topology/rule shifts.
