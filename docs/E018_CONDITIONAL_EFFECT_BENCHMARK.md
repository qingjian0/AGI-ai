# E018 — Held-out evaluation of conditional-effect hypotheses

Status: executable synthetic benchmark implemented; no real-environment result claimed.

## Protocol

1. Split by independent environment IDs. Train and test environment sets must be disjoint and exactly cover the supplied sample environments.
2. Fit invariant add/delete effects and single-literal conditional-effect candidates using accepted, direct, sufficiently confident training transitions only.
3. Evaluate on accepted, direct transitions from held-out environments.
4. Compare:
   - conditional model: invariant effects plus induced single-literal guard hypotheses;
   - invariant-only model: only effects shared by every training transition;
   - no-change baseline.
5. Report exact-state accuracy, fact precision/recall, false-positive/false-negative fact counts, candidate count, and invalid conditional predictions.

Invalid predictions caused by conflicting active rules are counted separately and excluded from conditional-model scoring. Baseline metrics are computed over all eligible test examples.

## Falsification cases

- A guard that separates training environments should generalize to a new environment where the same mechanism holds.
- A hidden interlock in a held-out environment should defeat a spurious guard correlated with the effect in training. The benchmark must report the resulting false-positive effect instead of hiding it.

## Limitations

This is a small synthetic, fully observed, deterministic propositional benchmark. It does not establish causal direction, learn conjunctions or continuous thresholds, model stochastic effects, or support partially observed state. The invariant-only baseline may be conservative and the no-change baseline may be competitive on sparse-effect tasks. Results must be interpreted with all baselines and split metadata, not one headline accuracy.
