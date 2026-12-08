# E022 — Sequential Bayesian Experiment Design

## Research question

Can the agent choose interventions that efficiently distinguish competing
world-model hypotheses when observations are noisy, experiments have unequal
costs, and evidence arrives sequentially?

## Implemented baseline

`agi_ai.sequential_experiment` adds:

- A hypothesis-conditional likelihood matrix (P(o mid h,e)), with explicit
  outcome labels and per-experiment costs.
- Expected information gain (I(H;O mid e)) in bits, computed from the
  predictive outcome distribution and conditional outcome entropy.
- Bayesian posterior updates after each observed outcome.
- Greedy selection by expected information gain per unit cost under a
  remaining-budget constraint.
- A configurable posterior-confidence stopping threshold and a no-informative-
  affordable-probe stopping condition.

The prior passed to each selection/update call is the current posterior from
the previous step. This makes the policy sequential and adaptive; the next
choice can change after every observation.

## Falsification and limitations

1. **Noise model misspecification:** likelihood rows are supplied, not learned.
   Miscalibrated likelihoods produce confidently wrong posteriors.
2. **Conditional dependence:** the current model treats each experiment using
   its supplied likelihood independently of prior experiment history given the
   hypothesis. Correlated tests require a history-conditioned likelihood model.
3. **Greedy myopia:** information gain per cost is a one-step heuristic. It can
   miss experiment sequences whose first test has low immediate gain but enables
   a highly informative later test.
4. **Stopping is not optimal:** a posterior threshold is interpretable but
   myopic. Optimal stopping requires comparing terminal decision utility with
   expected continuation value over future experiments.
5. **Causality is not inferred from likelihood alone:** experiments must encode
   valid interventions, with confounders and intervention assignment controlled
   by the environment. Observational associations remain observational.
6. **No power guarantee:** this finite-hypothesis likelihood interface does not
   estimate sample size, confidence intervals, or statistical power from raw
   repeated measurements.

## Required next evaluations

Compare random affordable selection, current entropy-per-cost greedy selection,
a myopic maximum-EIG policy without cost normalization, and an oracle finite-
horizon policy on small enumerable tasks. Report posterior log loss, true-
hypothesis identification rate, calibration, cumulative cost, regret to oracle,
and false-confident stopping rate across multiple noise levels and seeds.

The current implementation is a testable Bayesian baseline, not a claim of
optimal experiment design or general causal discovery.
