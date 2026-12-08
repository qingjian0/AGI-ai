# Induction Baseline 001: Evidence Before Causality

Status: implemented baseline; causal identification and held-out prediction remain open.

## Scope

This increment adds immutable transition observations and two conservative symbolic analyses:

- accepted transitions yield observed add/delete deltas;
- intersections across accepted examples yield invariant effects;
- effects seen in only a subset remain variable effects;
- accepted/rejected context contrast yields candidate preconditions, never causal claims.

Each record stores the pre-action state, action name, outcome status, optional post-action state, provenance, timezone-aware observation time, confidence, and whether the state is direct or inferred. Induction excludes inferred records by default and supports an explicit minimum observation-confidence threshold. Confidence measures record reliability, not the correctness probability of a transition hypothesis.

## What the implementation can establish

For a fully observed propositional state and a recorded accepted transition, the observed delta is exact relative to the representation:

- additions = post-state facts minus pre-state facts;
- deletions = pre-state facts minus post-state facts.

Across multiple accepted examples of the same action, the intersection is a candidate invariant effect. The union minus the intersection is reported as variable. This is a statement about the recorded sample, not a guarantee about unobserved contexts.

## What it cannot establish

Positive examples do not identify necessary preconditions. If every successful example contains has_key, the data do not distinguish:
- has_key is necessary;
- has_key is incidental;
- has_key is correlated with another hidden enabling condition.

Rejected examples improve contrast, but still do not prove causality. A rejection can be caused by an unrecorded jammed-door state, a safety rule, a timeout, an unavailable resource, or a perception error. The current candidate function is deliberately named contrastive evidence and returns support counts, not ActionSchema objects.

The current schema records provenance and outcome but does not yet encode a formal randomized/paired intervention design. E013 is therefore a first diagnostic baseline, not completed causal identification.

## Minimal counterexample

Suppose all positive examples contain has_key and all rejected examples omit it. The candidate function reports has_key. Yet a hidden variable door_jammed may be the actual cause of rejection, and the dataset may have sampled the two variables in a correlated way. A model that promotes has_key directly to a hard precondition can reject valid future actions or plan incorrectly.

The required next experiment is a controlled contrast: hold the rest of the state fixed, toggle only the candidate fact, repeat across multiple contexts, and observe the action outcome. Where that intervention is unsafe or impossible, preserve the condition as uncertain rather than inventing causality.

## E014: held-out outcome prediction protocol

1. Generate several independent environment instances with different hidden seeds and state layouts.
2. Split by environment instance and state/action family, not random rows.
3. Fit candidate effects only on training environments.
4. Freeze the model before test evaluation.
5. Predict the complete post-state for held-out accepted actions and predict applicability/outcome for held-out rejected actions.
6. Report exact-state accuracy, per-fact precision/recall, false-applicable rate, false-inapplicable rate, and calibration where probabilities exist.
7. Compare against majority-effect, no-change, and manually authored schema baselines.
8. Include distribution shifts: new irrelevant facts, missing observations, reordered action contexts, and conditional effects.

No model may be used for planning merely because it fits training traces.

## E015: planning value protocol

Compare under identical interaction and compute budgets:

- reactive policy with no learned simulator;
- manually authored symbolic planner;
- induced-effects planner with conservative applicability;
- uncertainty-aware planner that requests observations or falls back when the model is unsupported.

Measure task success, regret, real interaction count, unsafe/invalid action rate, rollout prediction error, planning latency, and total wall-clock cost. A learned simulator is useful only if it improves real held-out outcomes, not just simulated success.

## Promotion gates

A candidate transition model may be promoted only after:
- held-out state/action prediction exceeds simple baselines;
- controlled interventions reject plausible confounders;
- multi-step rollout error is measured and bounded;
- confidence degrades under distribution shift rather than remaining falsely high;
- model-guided planning improves real task outcomes under matched budgets.

## Self-critique

The current implementation is intentionally small and symbolic. It does not learn continuous dynamics, partial observability, stochastic outcomes, or latent representations. It does not yet perform active exploration, paired interventions, model versioning, or automatic rollback. Those are explicit research gaps, not hidden capabilities.
