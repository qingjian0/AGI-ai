# Induction Baseline 001: Evidence Before Causality

Status: implemented transition/effect induction and matched single-fact intervention baseline; held-out prediction and planning evaluation remain open.

## Scope

This increment adds immutable transition observations and conservative symbolic analyses:

- accepted transitions yield observed add/delete deltas;
- intersections across accepted examples yield invariant effects;
- effects seen in only a subset remain variable effects;
- accepted/rejected context contrast yields candidate preconditions, never causal claims;
- matched intervention pairs test whether toggling one fact changes action acceptance while every other represented fact is held fixed.

Each observation stores the pre-action state, action name, outcome status, optional post-action state, provenance, timezone-aware observation time, confidence, and whether the state is direct or inferred. Induction excludes inferred records by default and supports an explicit minimum observation-confidence threshold. Confidence measures record reliability, not the correctness probability of a transition hypothesis.

## What the implementation can establish

For a fully observed propositional state and a recorded accepted transition, the observed delta is exact relative to the representation:

- additions = post-state facts minus pre-state facts;
- deletions = pre-state facts minus post-state facts.

Across multiple accepted examples of the same action, the intersection is a candidate invariant effect. The union minus the intersection is reported as variable. This is a statement about the recorded sample, not a guarantee about unobserved contexts.

## Positive-only and negative-only identifiability

Positive examples do not identify necessary preconditions. If every successful example contains has_key, the data do not distinguish necessity from coincidence or correlation with a hidden enabling condition.

Rejected examples improve contrast, but still do not prove causality. A rejection can be caused by an unrecorded jammed-door state, a safety rule, a timeout, an unavailable resource, or a perception error. Contrastive candidates therefore remain evidence objects, not ActionSchema objects.

## Matched intervention protocol

An InterventionPair contains two direct observations for the same action. Their symbolic pre-states must differ by exactly one target fact. The evaluator counts:
- supporting trials: with-fact accepted, without-fact rejected;
- contradicting trials: with-fact rejected, without-fact accepted;
- inconclusive trials: all other outcome combinations.

A contradicting trial falsifies the simple necessary-precondition hypothesis in that tested context. All supporting trials yield only local support in the supplied contexts. They do not establish universal necessity in hidden or untested states. The protocol also assumes that the state representation captures all relevant variables; hidden confounding remains possible.

The current implementation validates matched symbolic contexts, but does not randomize interventions, execute them in a real environment, or prove that the state representation is complete. Those are experimental requirements, not implementation claims.

## E014: held-out outcome prediction protocol

1. Generate independent environment instances with different hidden seeds and state layouts.
2. Split by environment instance and state/action family, not random rows.
3. Fit candidate effects only on training environments.
4. Freeze the model before test evaluation.
5. Predict complete post-states for held-out accepted actions and applicability/outcome for held-out rejected actions.
6. Report exact-state accuracy, per-fact precision/recall, false-applicable rate, false-inapplicable rate, and calibration where probabilities exist.
7. Compare against majority-effect, no-change, and manually authored schema baselines.
8. Include shifts: new irrelevant facts, missing observations, reordered action contexts, and conditional effects.

No model may be used for planning merely because it fits training traces.

## E015: planning value protocol

Compare under identical interaction and compute budgets:
- reactive policy with no learned simulator;
- manually authored symbolic planner;
- induced-effects planner with conservative applicability;
- uncertainty-aware planner that requests observations or falls back when unsupported.

Measure task success, regret, real interaction count, unsafe/invalid action rate, rollout prediction error, planning latency, and total wall-clock cost. A learned simulator is useful only if it improves real held-out outcomes, not just simulated success.

## Promotion gates

Promote a transition model only after held-out prediction exceeds simple baselines, controlled interventions reject plausible confounders, multi-step rollout error is bounded, confidence degrades under distribution shift, and model-guided planning improves real outcomes under matched budgets.

## Self-critique

The current implementation remains symbolic. It does not learn continuous dynamics, partial observability, stochastic outcomes, or latent representations. It does not yet perform active exploration, randomized interventions, model versioning, or automatic rollback. These are explicit research gaps.
