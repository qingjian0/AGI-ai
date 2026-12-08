# Learning World Models from Experience

Status: research specification. No transition-model learner is implemented yet.

## 1. Problem definition

Given observations of an environment, infer a model that predicts the consequences of actions in states that were not used to construct the model.

A transition sample is:

- observed state before action: s
- action: a
- observed state after action: s'
- observation confidence / provenance
- whether the action was accepted, rejected, interrupted, or had an uncertain outcome

The current STRIPS-like simulator accepts manually authored action schemas. The research problem is to infer and revise those schemas, or learn a more expressive latent/probabilistic transition model, from experience.

## 2. Identifiability warning

For successful deterministic transitions with fully observed propositional states, one can calculate:

- observed additions: s' minus s
- observed deletions: s minus s'

Across examples for the same action, the intersection of observed additions/deletions gives candidate invariant effects.

This does **not** identify action preconditions. If every successful training example happens to contain a fact such as has_key, that fact may be necessary, incidental, or correlated with an unobserved condition. All three hypotheses can fit the same positive examples.

Therefore:
- positive transitions alone are insufficient to identify preconditions in general;
- failed actions, controlled interventions, and varied contexts are required;
- hidden state can make an apparently deterministic action look stochastic;
- effects may be conditional on context, time, or other variables;
- an agent-written simulator can reproduce observations while being wrong off-distribution.

Do not convert correlations into causal preconditions without intervention evidence.

## 3. Candidate model families

### A. Deterministic symbolic action schemas

Represent explicit preconditions and add/delete effects. Advantages include interpretability, exact simulation, and cheap planning. Limitations include discrete state assumptions, manual schema design, and brittleness under uncertainty.

### B. Probabilistic transition models

Represent distributions over next states or effects. They can model stochastic outcomes but require calibration, enough coverage, and careful handling of rare events.

### C. Latent neural world models

Learn compact state and transition representations from observations. They may handle high-dimensional and partially observed environments, but their internal states and errors can be difficult to inspect.

### D. Hybrid model

Use learned perception/state estimation with explicit constraints or executable components where confidence is high. Preserve uncertainty and fall back to observation or conservative policies when the model is unreliable.

No family is selected in advance.

## 4. Learning protocol

1. Collect transition observations with provenance and timestamps.
2. Separate direct observations from inferred state variables.
3. Generate candidate preconditions and effects.
4. Seek counterexamples through controlled interventions or safe active exploration.
5. Fit or update a model with explicit uncertainty.
6. Validate on held-out states, actions, and environment variants.
7. Permit simulated planning only within the model's validated support.
8. Compare predicted and actual outcomes after every real action.
9. Revise the model when prediction error is systematic.
10. Preserve prior versions so model updates can be rolled back.

## 5. Active exploration

An agent should not simply maximize immediate reward while learning. It may need to choose actions that distinguish competing models.

For candidate models M1...Mk, an exploratory action can be scored by expected information gain, balanced against:
- task reward;
- action cost;
- risk and irreversibility;
- observation quality;
- model uncertainty;
- the value of delaying commitment.

The information-gain estimate itself must be calibrated. An agent must not perform unsafe actions merely to reduce uncertainty.

## 6. Required evaluation

Compare:
- manually authored symbolic model;
- positive-example-only effect induction;
- induction with failed-action and intervention data;
- probabilistic transition model;
- latent neural world model;
- hybrid model.

Evaluate:
- held-out one-step prediction;
- multi-step rollout error;
- intervention and counterfactual accuracy;
- precondition precision/recall;
- calibration under distribution shift;
- planning success and regret;
- number and cost of real interactions;
- update stability and catastrophic model drift.

Split data by environment and state/action combinations, not only random transition rows. Random row splits can leak nearly identical states into train and test.

## 7. Falsification criteria

Reject claims of learned world understanding if:
- performance collapses on held-out interventions;
- the model only memorizes observed transitions;
- confidence remains high when prediction error rises;
- simulator-guided planning is worse than a reactive baseline;
- improvements require unsafe exploration;
- model revisions erase previously validated dynamics.

## 8. Immediate research tasks

- E011: implement a transition-observation schema with explicit provenance and outcome status.
- E012: derive invariant add/delete effects from positive examples and document ambiguity.
- E013: add negative-action and intervention examples to test precondition identifiability.
- E014: compare learned model prediction with held-out action outcomes.
- E015: evaluate model-guided planning against reactive and manually specified baselines.

The goal is not to build a simulator that looks plausible. The goal is to build a model that predicts unseen consequences accurately enough to improve real decisions.
