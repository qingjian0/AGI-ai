# E019 — Three-valued belief state for partial observability

Status: symbolic belief representation and guard evaluation implemented; no belief-space planning yet.

## Motivation

A closed-world symbolic state treats every absent fact as false. That assumption fails when an agent has incomplete observations: not seeing a key is not evidence that no key exists. Planning with false certainty can make unsafe or invalid decisions.

## Representation

`BeliefState` stores two disjoint sets:
- `known_true`: directly established facts;
- `known_false`: directly established negations;
- all unlisted facts are `unknown`.

A direct observation updates the relevant set. Passing `None` withdraws prior knowledge and returns a fact to unknown. Contradictory known values are rejected.

Conditional guards can be evaluated against a belief state using three-valued logic:
- TRUE: every guard is known to hold;
- FALSE: at least one guard is known not to hold;
- UNKNOWN: no guard is false, but at least one remains unobserved.

An UNKNOWN guard must not be silently treated as active or inactive.

## Limitations and next work

This is not a probabilistic belief distribution. It has no observation model, Bayesian update, confidence calibration, state estimator, or belief-space planner. The next step is to represent transition uncertainty and observation likelihoods, then compare expected-utility planning with conservative and information-gathering policies.
