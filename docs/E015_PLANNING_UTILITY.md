# E015 — Held-out planning utility baseline

Status: executable toy-domain baseline implemented; no real-environment utility claim.

## Learned planner

The benchmark induces one STRIPS-like ActionSchema per action from direct training observations:
- candidate preconditions come from accepted/rejected context contrasts;
- add/delete effects are restricted to effects invariant across accepted examples;
- actions with no accepted direct examples are not induced.

The resulting schemas are passed to the existing bounded BFS planner.

## Comparison

For each held-out task, compare:
1. Oracle planner: BFS with ground-truth action schemas. This estimates whether the task is solvable under the benchmark's symbolic world.
2. Induced planner: BFS with experience-induced schemas.
3. Reactive baseline: one-step greedy controller that only chooses actions with immediate goal-fact gain and does not search through setup actions.

An induced plan is not counted as success merely because the learned simulator reaches the goal. The exact action names are mapped to the held-out ground-truth schemas and the candidate plan is executed there. Missing actions or violated real preconditions count as invalid plans.

## Metrics

Report task count, oracle-solvable count, induced plans found, induced plans that execute successfully, reactive successes, invalid induced plans, and mean induced plan length.

## Falsification fixtures

- A two-step task requires a setup action that creates no immediate goal progress. The induced planner should solve it while the one-step reactive baseline stalls.
- A hidden door-clear requirement is omitted from training contrast data. The induced model may plan an unlock action in a jammed state; execution against ground truth must catch and count the invalid plan.

These fixtures validate the evaluation mechanics and expose a known failure mode. They are not a benchmark score for AGI or evidence of robust planning.

## Limitations

The action model assumes fully observed propositional facts, deterministic effects, known action names, and a small finite search space. The reactive baseline is intentionally weak. Next steps are conditional effects, partial observability, stochastic outcomes, uncertainty-aware replanning, multiple reactive baselines, and matched real interaction/compute budgets.
