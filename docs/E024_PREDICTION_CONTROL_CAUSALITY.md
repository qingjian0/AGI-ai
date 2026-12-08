# E024 — Separate predictive, control, and causal claims in learned world models

Status: protocol plus deterministic confounding, selection-bias, and policy-equivalence fixtures implemented; learned causal inference, probabilistic dynamics, neural latent models, and empirical generalization results remain pending. These fixtures are evaluators, not learned causal models.

## Research question

When does a learned internal model merely predict observations, when is it sufficient to choose actions, and when does it identify intervention-relevant causal structure?

These are distinct capabilities. A model may predict observational transitions accurately and support a narrow policy while representing the wrong causal mechanism. Conversely, a control-sufficient representation may intentionally discard causal details irrelevant to a particular reward or task. Therefore, prediction accuracy, control utility, and causal identifiability must not be collapsed into one score.

## Hypotheses

- H1 — Observational prediction does not, by itself, identify intervention effects under hidden confounding.
- H2 — Models trained with valid, adequately powered interventions should improve held-out intervention prediction when the intervention changes a causal parent and relevant assumptions hold.
- H3 — A representation can achieve low task regret while failing causal queries; task success is not evidence of causal recovery.
- H4 — Explicit uncertainty and abstention should reduce confidently wrong intervention claims under distribution shift, at a measurable coverage cost.
- H5 — When observational data are compatible with multiple causal models, the evaluator should score the equivalence class or query identifiability, not demand an unjustified unique graph.

## Claim levels and required evidence

| Claim | Minimum evidence | What it does not establish |
|---|---|---|
| Predictive sufficiency | Held-out observational next-state and multi-step prediction | Intervention validity or causal structure |
| Control sufficiency | Improved held-out task return/regret under matched interaction and compute budgets | Recovery of the true causal mechanism |
| Intervention sufficiency | Calibrated predictions under randomized or otherwise justified interventions | Unique identification of all latent causes |
| Causal identifiability | Correct recovery of identifiable causal queries under stated assumptions, with ambiguity reported where identification is impossible | Universal causal discovery without assumptions |

Every model report must name the highest claim level actually tested. Action conditioning alone is not sufficient evidence for intervention sufficiency.

## Benchmark design

Construct procedurally generated structural causal environments with known ground-truth mechanisms. Keep the simulator and evaluator private from the predictor API. Expose only the observation history, actions, intervention metadata legitimately available to the agent, and declared query.

Vary these factors independently:

1. **Confounding:** no hidden confounder, observed confounder, and latent confounder.
2. **Intervention quality:** randomized, targeted but selection-biased, weak/underpowered, and unavailable.
3. **Dynamics:** stationary, abrupt mechanism shift, and gradual drift.
4. **Observability:** fully observed, partially observed, noisy, and delayed.
5. **Structure:** discrete variables, continuous variables, thresholds, interactions, and temporal dependencies.
6. **Generalization:** held-out environment identities, causal graph families, variable combinations, and intervention targets.
7. **Feedback:** passive observations, fixed interventions, and agent-selected sequential interventions.

Use separate train, validation, and test generators/seeds. Do not allow rows from one generated environment or causal mechanism family to leak across splits.

## Required comparison systems

- Observational transition learner: trained only on passive traces.
- Intervention-aware learner: receives valid intervention records and their assignment mechanism.
- Hand-authored symbolic oracle: upper-bound/debugging reference, never counted as a learned system.
- Latent predictive model: predicts future representations or observations from history and actions.
- Model-free/reactive policy: measures whether a world model adds decision value.
- Hybrid latent-symbolic model: optional candidate, not a presumed winner.

All learned systems receive matched data, interaction, parameter/compute, and tuning budgets where technically meaningful. Report unavoidable differences rather than pretending unlike systems are perfectly matched.

## Query families and metrics

### A. Observational prediction

- one-step and multi-step state prediction;
- log loss/Brier score for probabilistic outcomes;
- calibration error and coverage;
- rollout error as a function of horizon;
- performance on held-out environments and graph families.

### B. Intervention prediction

For query do(X=x), predict the outcome distribution under the intervention, not merely the conditional observational distribution P(Y | X=x).

Measure:
- interventional distribution error;
- average treatment/effect error where defined;
- sign and ranking accuracy of effects;
- calibration and abstention;
- error under confounding and selection bias.

### C. Counterfactual prediction

Evaluate unit-level counterfactual queries only when the data-generating assumptions and cross-world semantics are explicitly defined. Score counterfactual outcome error and consistency with observed factual outcomes. Do not treat a plausible narrative as a correct counterfactual.

### D. Decision utility

- held-out task return and regret;
- invalid/unsafe action rate;
- real interaction count to target competence;
- robustness under mechanism shifts;
- model exploitation rate: frequency with which the planner selects actions that look good in the learned model but fail in the real evaluator.

### E. Epistemic behavior

- selective risk versus coverage;
- confidence calibration under OOD shift;
- rate of unsupported causal claims;
- value of information of chosen experiments;
- abstention quality when queries are not identifiable from available evidence.

## Mandatory falsification fixtures

1. **Confounded correlation:** passive data show X and Y correlated because of hidden Z; intervening on X does not produce the observationally suggested effect.
2. **Selection bias:** action/measurement selection creates a spurious association; randomization or correct adjustment changes the answer.
3. **Equivalent observational models:** two causal structures fit the same passive distribution but disagree on an intervention. The model must report non-identifiability rather than guess with false certainty.
4. **Policy-equivalent, causally different models:** two models achieve similar task return but disagree on causal queries, proving that control success alone cannot establish causal recovery.
5. **Mechanism shift:** a previously stable relation changes; measure detection delay, recovery, and stale-model overconfidence.
6. **Intervention leakage:** intervention labels or future evaluator state accidentally enter model inputs; tests must fail if the predictor receives hidden ground truth.

## Assumptions and limits

Causal identification is conditional on assumptions, not a generic consequence of more data or a larger network. Each benchmark family must state which assumptions hold: consistency, positivity/overlap, treatment assignment mechanism, relevant confounder sufficiency, temporal ordering, and any structural restrictions. If assumptions fail or observationally equivalent models disagree on a query, mark the query non-identifiable under the supplied evidence.

Do not use the word causal as a synonym for action-conditioned. Do not infer that latent variables correspond to real-world causal factors merely because they improve prediction. Do not treat synthetic benchmark success as evidence of real-world causal competence.

## Promotion and kill criteria

Promote a method only if it improves at least one predeclared target capability on held-out mechanisms, preserves calibration/coverage, and survives the relevant falsification fixtures under matched budgets.

Reject or narrow a claim if:
- observational accuracy improves but interventional accuracy does not;
- gains disappear under held-out graph families;
- confidence remains high under hidden confounding or mechanism shift;
- planner utility rises only because the model is exploited;
- a causal graph is reported where the query is not identifiable;
- compute, data, or interaction costs erase the measured benefit.

Report negative results and per-family breakdowns. No single aggregate accuracy can substitute for these diagnostics.

## Relationship to existing experiments

- E011–E018 provide symbolic transition/effect induction and held-out falsification foundations.
- E019 provides three-valued symbolic belief state, but it is not a probabilistic latent-state estimator.
- E020–E022 provide limited probe selection and noisy Bayesian experiment design; they do not yet learn intervention assignment models or estimate statistical power.
- E023 provides partial-observation environment queries in deterministic grids; it is not a causal world-model benchmark.

E024 adds executable falsification fixtures for three distinct failure modes. First, observationally equivalent direct-effect and hidden-confounder mechanisms have identical passive distributions but different interventional effects. Second, X and Y are independent in the population, while conditioning on a collider-like selection variable creates a spurious association. Third, two mechanisms have identical value under a restricted behavior policy but disagree on an untried action's intervention effect. These fixtures establish that passive fit, selected-sample association, and policy return each leave causal ambiguity. They do not yet test a learned predictor. Next: implement and compare a learned probabilistic transition baseline with strict train/test environment separation, calibration, and abstention.

## Research references

- Hafner et al., *Mastering diverse control tasks through world models*, Nature (2025): https://www.nature.com/articles/s41586-025-08744-2
- Kirchner et al., *A survey of world models for physical AI with uncertainty representation and control* (2026): https://link.springer.com/article/10.1007/s44163-026-02122-1
- Ng et al., *Predicting representations, modeling worlds, recovering causes: A critical review of JEPA, world models, and causal representation learning* (2026): https://www.sciencedirect.com/science/article/pii/S0925231226026779
- Yang, *Toward Causal Foundation World Models: From Representation to Decision-Making*, AAAI-26: https://ojs.aaai.org/index.php/AAAI/article/download/41360/45321
- Cui et al., *A Generalization Theory for JEPA-Based World Models* (2026): https://arxiv.org/abs/2606.27014
