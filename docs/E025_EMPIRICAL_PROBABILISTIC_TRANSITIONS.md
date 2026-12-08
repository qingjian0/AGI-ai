# E025 — Empirical Probabilistic Transition Learning

Date: 2026-12-08

## Question

Can a model learn a calibrated distribution over next states from transition
experience, and how does it behave when evaluated on entirely held-out
environment instances?

## Baseline

`EmpiricalTransitionModel` estimates a Dirichlet-smoothed categorical
conditional distribution:

\[
P(s_{t+1}\mid s_t,a_t)
=
\frac{N(s_t,a_t,s_{t+1})+\alpha}
{N(s_t,a_t)+\alpha |\mathcal{V}|}
\]

where the outcome vocabulary \(\mathcal{V}\) contains next states observed
in the training environments. For a state-action pair absent from training,
the model falls back to the global empirical next-state frequency.

This is an intentionally transparent tabular baseline. It learns from samples;
it does not encode transition rules by hand. It is also deliberately limited:
exact-state lookup does not generalize compositionally to unseen states,
continuous observations, or new action semantics.

## Leakage contract

- Split by environment identity before fitting, never by individual rows.
- Train and test environment IDs must be disjoint and exactly cover the data.
- The model receives only state-before and action at prediction time.
- State-after is used only as a training target or held-out evaluation label.
- Test-only next states are not added to the model's vocabulary.

## Metrics

- Exact next-state accuracy.
- Mean categorical negative log-likelihood.
- Multiclass Brier score, with an explicit unknown-outcome bucket.
- Coverage and selective accuracy at a caller-specified confidence threshold.
- Unseen target-state rate.

The confidence threshold is a reject/abstain policy, not proof of calibration.
Calibration must be measured on held-out data; this baseline currently reports
proper scoring rules but does not yet provide reliability diagrams or ECE.

## Required comparisons and next experiments

1. Compare against no-change, global-frequency, and majority-per-state baselines
   under identical environment splits and data budgets.
2. Add repeated stochastic transitions and verify proper scoring rules improve
   with more samples when the data-generating distribution is stationary.
3. Add action interventions and compare observational-only training with
   intervention-aware training; do not interpret action conditioning alone as
   causal identification.
4. Add factored/relational state encoders and test compositional OOD transfer.
5. Compare uncertainty calibration and selective risk under mechanism shift.

## Status and interpretation

The first empirical learner is implemented with unit tests. It is a small
categorical frequency model, not a neural latent world model, causal learner,
planner, or AGI. Environment-held-out evaluation is implemented, but no
large-scale empirical generalization result is claimed yet. A successful CI
run validates software contracts only, not the scientific hypothesis.
