# E014 — Held-out transition and applicability prediction

Status: first executable baselines implemented; unit fixtures test mechanics and falsification cases, not real-world generalization.

## Split discipline

Each observation is wrapped in an EnvironmentSample with a stable environment_id. The caller must explicitly provide disjoint train and test environment sets. Every supplied environment must belong to exactly one split. Individual rows from the same environment cannot cross the split.

## State-transition predictors

1. Invariant-effect induction: infer only effects present in every accepted direct training transition for an action.
2. No-change baseline: predict the state remains unchanged.
3. Majority-effect baseline: apply effects whose empirical training frequency reaches the configured threshold.

The induced predictor intentionally ignores variable effects. This trades recall for conservatism and prevents one-off effects from being promoted to universal rules.

For accepted, direct, fully observed test transitions, report exact-state accuracy and aggregate fact precision/recall, plus true-positive, false-positive and false-negative fact counts.

## Action-applicability predictors

A second task predicts whether an action is accepted or rejected in held-out states.

- The induced predictor derives contrastive precondition candidates from accepted and rejected direct training observations, then predicts accepted when every candidate fact is present.
- The baseline predicts the majority training outcome for that action.

Report accuracy, precision, recall, false-applicable and false-inapplicable counts. A candidate fact is only a hypothesis: a false-applicable result may reveal an unobserved constraint, while a false-inapplicable result may reveal an exception or alternate route.

## Self-falsification case

Training observations can associate has_key with success and its absence with rejection. In a held-out environment, a jammed door can still reject an action even when has_key is present; an emergency override can permit the action without has_key. The candidate model then makes both false-applicable and false-inapplicable predictions. This is not a bug to hide: it exposes the limits of a flat necessary-condition representation and motivates conditional rules, latent state, and uncertainty-aware prediction.

## Exclusions and next work

This baseline does not yet score stochastic outcomes, calibrated probabilities, partial observability, conditional transition effects, multi-step rollout drift, or planning utility. Environment-level splitting is necessary but not sufficient: future tests must hold out action families and causal contexts, not just environment IDs.

A candidate model must not be used for planning merely because it fits training traces. Compare against manually authored schemas and reactive policies under matched real interaction budgets.
