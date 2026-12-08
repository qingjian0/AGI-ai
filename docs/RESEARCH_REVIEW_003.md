# Research Review 003 — From passive model induction to active world discovery

Date: 2026-12-08

## New evidence

### WorldTest / AutumnBench (ICML 2026)

Warrier et al., Benchmarking World-Model Learning with Environment-Level Queries, PMLR 306 (2026), proposes evaluating whether a learned world model supports diverse queries about an environment rather than only next-step prediction or reward on observed rollouts. AutumnBench contains 43 interactive grid-world environments and 129 tasks across three environment-query families. The reported human-versus-model gap is associated with exploration and belief updating.

Source: https://proceedings.mlr.press/v306/warrier26a.html

Implication: transition prediction and short-horizon planning are necessary but insufficient. A model can predict familiar transitions yet fail to answer global questions about reachability, interventions, and counterfactual environment structure. Add environment-level query evaluation as a separate axis.

### Causal-Discovery-Bench (October 2026 preprint)

Liu et al., Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments? (arXiv:2611.09934), evaluates sequential observation/intervention design under resource budgets. Across 3,802 episodes and 13 models, the authors attribute 94.5% of analyzed errors to experimental design rather than inference. Their diagnostics emphasize controlled contrasts, candidate coverage, sample-size/power allocation, and resolving conflicting evidence. More budget alone often increases exploration without ensuring controlled comparisons.

Source: https://arxiv.org/abs/2611.09934

Implication: interpreting supplied evidence and acquiring identifying evidence are different capabilities. The closed loop must enumerate competing hypotheses, identify divergent predictions, choose controlled interventions, allocate adequate samples, update beliefs with uncertainty, and stop only when evidence or budget justifies it.

## Self-critique of the current implementation

1. Symbolic closed-world bias: WorldState treats absent facts as false. E019 introduces three-valued beliefs, but planning still consumes fully observed states.
2. Conditional-rule overfitting: E017 finds perfect single-literal separators. Correlation, environment identity, and hidden interlocks can create false rules. E018 tests a held-out confounder and demonstrates this failure.
3. Passive benchmark bias: E014/E018 score predictions on supplied transitions. They do not yet score which observations or interventions the agent chooses.
4. Narrow planning: E015 is a small deterministic propositional BFS benchmark. It does not measure global environment queries, stochastic rollout drift, or resource-aware exploration.
5. Oracle asymmetry fixed: the E015 reactive baseline now uses the same induced action model as the induced planner; ground-truth schemas are reserved for oracle search and post-hoc execution validation.

## Falsifiable hypotheses

- H1: disagreement-guided intervention should identify causal/action conditions more efficiently than random or fixed-order probing.
- H2: information gain without a noise/sample-size model can select underpowered experiments; expected gain must account for observation noise, intervention cost, and statistical power.
- H3: representing unknown separately from false should reduce invalid action selection under partial observability, but may increase abstention or exploration cost.
- H4: a useful world model should answer held-out environment-level queries such as reachability, intervention outcomes, and counterfactuals, not just next-state prediction.

## Immediate experiment direction

E020 implements a narrow first step: choose one affordable symbolic probe by entropy over deterministic predictions from competing action hypotheses. It does not yet generate interventions, estimate statistical power, model noisy outcomes, or conduct sequential adaptive experimentation.

## Architecture decision

Do not promote the current symbolic model to the final cognitive architecture. Keep it as an interpretable falsification harness. Compare symbolic state/action models, learned latent dynamics with explicit uncertainty, hybrid latent-symbolic models, and model-free/reactive baselines under identical observation, action, compute, and held-out query budgets. Prefer the representation that best supports prediction, intervention, planning, transfer, and calibrated abstention.
