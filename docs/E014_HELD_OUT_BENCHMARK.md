# E014 — Held-out transition prediction baseline

Status: first executable baseline implemented; results are synthetic unit-test fixtures, not empirical claims about real environments.

## Split discipline

Each observation is wrapped in an EnvironmentSample with a stable environment_id. The caller must explicitly provide disjoint train and test environment sets. Every supplied environment must belong to exactly one split. Individual rows from the same environment cannot cross the split.

## Predictors

1. Invariant-effect induction: infer only effects present in every accepted direct training transition for an action.
2. No-change baseline: predict the state remains unchanged.
3. Majority-effect baseline: apply effects whose empirical training frequency reaches the configured threshold.

The induced predictor intentionally ignores variable effects. This trades recall for conservatism and prevents one-off effects from being promoted to universal rules.

## Metrics

For accepted, direct, fully observed test transitions:
- exact-state accuracy;
- aggregate fact precision and recall;
- true-positive, false-positive and false-negative fact counts.

The benchmark excludes inferred test records and does not currently score rejected-action applicability, stochastic outcomes, calibration, partial observability, or multi-step rollout drift. Those are subsequent extensions, not silently treated as solved.

## Interpretation

A score above no-change and majority-effect baselines is necessary evidence that induction captures transferable regularities, but not sufficient evidence of a useful world model. Tests must include unseen action contexts, hidden preconditions, conditional effects, irrelevant-fact shifts, observation dropout, and multi-step prediction. Environment-level splitting is required to avoid optimistic leakage.

## Next experiment

Build a generated family of environments with controlled ground-truth action schemas. Hold out entire environment seeds and state/action combinations. Include confounded and conditional effects; compare all three predictors, then add applicability/outcome metrics and multi-step rollouts. Report per-family results rather than a single aggregate score.
