# E026 — Factorized Transition Learning and Compositional Holdout

Date: 2026-12-08

## Hypothesis

An exact state-action frequency table cannot generalize to unseen combinations
of known state features. A factorized learner that estimates each next-state
fact from the current fact indicators and action identity may generalize across
combinations, provided the transition rule is approximately additive in those
features.

## Model

For each candidate output fact \(f\), learn a logistic model:

\[
P(f_{t+1}=1\mid s_t,a_t)
=\sigma\left(b_f+\sum_i w_{fi}x_i+\sum_j u_{fj}A_j\right)
\]

Weights are learned from transition examples using deterministic stochastic
gradient descent and L2 regularization. The predicted next state contains
output facts whose probabilities exceed a fixed threshold.

The learner receives current-state fact indicators and action identity. It does
not receive the target next state at prediction time. The train/test split is
performed by environment identity before fitting.

## Initial controlled probe

The test suite includes a compositional holdout:
- Training observes individual features and some pairwise combinations.
- The test environment presents a three-feature combination absent from
  training.
- The target transition follows a simple rule: the output fact `powered`
  appears exactly when the input fact `red` is present.
- The held-out combination and its negative counterpart are evaluated without
  adding new feature dimensions.

This is a narrow controlled probe, not broad OOD evidence. The rule is
deliberately simple and should not be confused with general causal reasoning.

## Falsification conditions

The factorized model should be rejected as a useful compositional learner if it:
- fails the held-out combination despite all component features being observed;
- achieves accuracy only by memorizing environment IDs or sample order;
- has worse held-out proper scoring rules than the tabular baseline under
  matched training data;
- becomes confidently wrong under interaction effects or mechanism shifts.

## Boundaries

This model has no learned latent representation, relational binding, explicit
causal graph, or interaction terms. It cannot represent XOR-like dependencies
without engineered feature interactions. It is a bridge experiment between
exact-state lookup and more expressive relational/latent dynamics models.

## Status

Implementation and deterministic unit tests are present. CI is required for
the exact current commit. No generalization claim should be made from the unit
fixture alone; the next step is a multi-seed synthetic suite with additive,
interaction, and mechanism-shift regimes, comparing E025 tabular lookup,
E026 factorized logistic learning, and an oracle.
