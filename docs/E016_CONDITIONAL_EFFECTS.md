# E016 — Conditional effects in a deterministic symbolic world model

Status: simulator support implemented; learning and causal identification remain open.

## Motivation

A flat STRIPS action schema assumes an action has the same add/delete effects in every state where its preconditions hold. Many real actions violate this assumption: a command can have different consequences depending on a context variable, safety interlock, resource state, or environment mode.

## Representation

- `FactCondition(fact, expected=True)` tests a positive or negative fact against the pre-action state.
- `ConditionalEffect` activates when every guard condition matches.
- `ActionSchema` retains unconditional effects and can carry multiple conditional effects.

All conditional guards are evaluated against the same pre-action snapshot. The simulator then combines active effects and rejects any state/action combination that simultaneously adds and deletes the same fact. This avoids order-dependent updates.

## Falsification and tests

Tests cover:
- a condition that must be evaluated before unconditional effects;
- negative guards;
- overlapping active rules that conflict;
- contradictory guards;
- compatibility with the original unconditional action interface and planner.

## Critical limitations

This is a hand-authored rule representation. It does not infer conditional rules, infer causal direction, represent unknown facts, or model stochastic outcomes. A condition correlated with an effect is not necessarily a causal condition. Any future learner must compare hypotheses on held-out environments and use interventions to distinguish correlated variables.

## Next experiment

Build E017: infer candidate single-literal guards for variable effects from accepted transitions, label them as observational hypotheses, and evaluate them on held-out environments with explicit false-positive/false-negative counts. Then introduce belief states to represent true, false, and unknown facts rather than treating absence as proof of falsity.
