# E017 — Observational induction of conditional-effect hypotheses

Status: single-literal candidate induction implemented; no causal or held-out generalization claim.

## Method

For one action, collect accepted, direct, sufficiently reliable transition records. For each state fact that is added or deleted in some but not all examples:

1. Split examples into effect-present and effect-absent groups.
2. Inspect each pre-action fact as a possible single-literal guard.
3. Emit a positive guard if the fact is present in every effect-present example and absent in every effect-absent example.
4. Emit a negative guard for the converse pattern.

Both groups must be non-empty. Inferred observations are excluded. Candidate support counts are retained.

## Interpretation

A perfect separator is not proof of causation. It may reflect a hidden confounder, environment identity, selection bias, or a feature correlated with the actual control variable. Multiple candidates may be equivalent explanations. The current method does not infer conjunctions, thresholds, temporal guards, latent variables, or stochastic effects.

## Falsification requirements

Before using a candidate as a planning rule:
- split by independent environment, not transition row;
- test candidate guards on unseen environments;
- run matched interventions that vary the candidate while holding other factors fixed;
- compare against invariant-only, majority-effect, and no-change baselines;
- count invalid predictions and report calibration/coverage rather than only accuracy.

A failed held-out test should reject or narrow the hypothesis, not be patched by adding a one-off exception.
