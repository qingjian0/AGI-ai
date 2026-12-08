# Research Review 002 — Interactive Intelligence, Programmatic Models, and Output Metrics

Date: 2026-12-08

## New evidence: ARC Prize 2026

The official ARC Prize 2026 results provide a useful update to the project's benchmark strategy.

- ARC-AGI-2 private evaluation: Yi-Chia Chen @ Fields Model reached 91.3%; several teams exceeded 85%.
- ARC-AGI-3 private evaluation: Tufa Labs reached 72.56%, followed by Yi-Chia Chen @ Fields Model at 71.16%.
- The ARC-AGI-3 Grand Prize for 100% human-relative performance remained unclaimed.
- The official analysis highlights programmatic memory, symbolic state descriptions, agent-written emulators, and testing plans in an internally constructed environment model.

Official results and analysis: https://arcprize.org/blog/arc-prize-2026-results-analysis

The ARC Prize results are benchmark-specific. They do not establish that a winning agent is AGI, and the competition score is not directly comparable to unrelated benchmarks.

## Architectural signal

The strongest signal is not "symbolic AI beats neural AI." It is that an agent can benefit from a model-building loop around a capable base model:

1. preserve observations and action history;
2. infer a compact state representation;
3. construct or revise a programmatic model of environment dynamics;
4. simulate candidate actions inside that model;
5. compare predicted and observed outcomes;
6. update the model when prediction fails;
7. use the improved model to plan later actions.

This is a concrete experimental direction for AGI-AI. It is not yet evidence that a hand-written simulator generalizes to arbitrary environments.

## Second-round self-critique

### Claim A — Explicit symbolic state is a better representation

Counterargument: explicit state can be lossy, expensive to construct, and biased by the agent's ontology. A latent neural representation may preserve information that a symbolic schema omits.

Required experiment: compare latent-only, symbolic-only, and hybrid state on identical partially observed tasks. Measure downstream action success, prediction calibration, update cost, and recovery after state-model errors.

### Claim B — Agent-written simulators improve planning

Counterargument: the agent may write a simulator that reproduces observed transitions but fails on unobserved states, interventions, or stochastic effects. Planning inside a wrong simulator can be worse than reactive action.

Required experiment: evaluate simulator prediction on held-out states and actions before permitting it to control the agent. Use uncertainty-aware fallback to real interaction. Report model error and regret.

### Claim C — Programmatic memory improves long-horizon reasoning

Counterargument: storing all history does not guarantee retrieval of the relevant evidence. Search can select misleading episodes, and stale observations can be treated as current facts.

Required experiment: compare raw transcript storage, structured episodic records, indexed code/search memory, and no memory. Measure retrieval precision, stale-fact rate, task success, and memory growth.

### Claim D — Faster output means faster intelligence

Counterargument: output decoding speed is not the same as reasoning speed. A system can emit 200 low-value tokens per second while taking a long time to solve the task.

Required experiment: separately report first substantive output, time to correct completion, accepted output tokens/s, and task success. A speed result counts only when the fixed quality threshold is met.

### Claim E — A benchmark win indicates general intelligence

Counterargument: benchmark-specific tools, search procedures, and task priors can produce high scores without broad transfer.

Required experiment: retain private held-out task families, change surface forms and dynamics, and test transfer to domains not used during system development.

## Updated architecture hypothesis

Investigate a **model-building agent loop** as a first-class candidate alongside the relational substrate:

- observation history with timestamps and provenance;
- state estimator that can express uncertainty and unknown fields;
- program synthesis or model induction for environment dynamics;
- executable simulator with explicit preconditions and effects;
- counterfactual rollout and candidate-action comparison;
- prediction-error-driven model revision;
- safety/validity gate before acting in the real environment.

The simulator must be treated as a fallible hypothesis, never as ground truth. It must be calibrated against held-out observations and interventions.

## Updated CPG interpretation

CPG should operate over dependency-bearing cognitive units, not only output tokens. Candidate units include:
- entities and relations;
- hypotheses and evidence;
- causal mechanisms;
- subgoals and action preconditions;
- predicted state changes;
- answer sections or output spans.

The system may generate independent units in parallel, then resolve dependencies and globally verify the assembled structure. Strongly dependent units remain sequential when parallelization would reduce correctness.

## Metric corrections

The original TTFT metric can be gamed by emitting a filler token or a placeholder such as "Thinking". For AGI-AI, report both:
- raw TTFT: request submission to first user-visible token;
- time to first substantive content: request submission to the first non-placeholder content that contributes to the task.

Also report time to correct completion. The 200 tokens/s target must be measured only on tasks that pass a predeclared quality threshold. This creates a quality-constrained throughput metric rather than rewarding high-speed filler.

## Decisions

1. Add model induction and executable world simulation to the research program.
2. Treat programmatic memory as a candidate mechanism; compare it against neural and retrieval-only memory.
3. Keep symbolic state and latent state as competing/hybrid candidates.
4. Evaluate prediction on held-out interventions before using a learned simulator for planning.
5. Add substantive-response latency and quality-constrained throughput.
6. Do not use ARC-AGI scores as a stand-alone AGI verdict.

## Next experiments

- E006: induce a compact transition model from partial interaction traces; test prediction on held-out state/action pairs.
- E007: compare direct planning, generated-simulator planning, and uncertainty-aware hybrid planning.
- E008: compare raw history, structured episodic memory, and indexed programmatic memory under a fixed memory budget.
- E009: test CPG over causal and action-precondition graphs, with a fixed candidate and compute budget.
- E010: measure raw TTFT, substantive TTFT, correct-completion latency, and quality-constrained decode throughput.
