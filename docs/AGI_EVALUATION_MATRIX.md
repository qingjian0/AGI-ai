# AGI Evaluation Matrix

Status: evaluation design. External benchmark inclusion is conditional on license, task access, reproducibility, and contamination review.

## Why a portfolio is required

No single benchmark establishes AGI. Static knowledge tests, interactive adaptation, continual learning, world-model prediction, and long-horizon planning measure different capabilities. Every result must state its target, protocol, metric, and data source.

A 2026 survey of world-model benchmarks identifies seven evaluation targets: visual/temporal quality, spatial/state consistency, long-horizon memory/persistence, physical plausibility, causal/counterfactual reasoning, control fidelity/interactive dynamics, and functional utility. It also distinguishes open-loop from closed-loop protocols and prediction-level from downstream-outcome metrics.

Source: https://world-model-benchmarks.github.io/

## Capability matrix

| Capability | Primary evaluation | Required internal benchmark | What it does not prove |
|---|---|---|---|
| Abstract rule discovery | ARC-AGI-2; held-out ARC-like tasks | Procedural transformations with unseen rule combinations | Broad knowledge or autonomous agency |
| Interactive adaptation | ARC-AGI-3 | Novel grid-world tasks with hidden goals and sparse feedback | Real-world physical competence |
| Continual learning | CL-Bench; Continual-ARC; CLE; SkillLearnBench | Sequential task stream with dormant task recurrence | General intelligence by itself |
| World-model learning | AutumnBench / WorldTest; selected world-model suites | Environment dynamics, intervention, reachability, state persistence | Long-horizon planning unless closed-loop |
| Long-horizon planning | DEEPPLANNING and constrained planning tasks | Multi-step goals with budgets, dependencies, and delayed effects | Learning from experience |
| Causal/counterfactual reasoning | Causal intervention and counterfactual suites | Synthetic SCM tasks with distribution shifts | Grounded action competence |
| Compositional generalization | Held-out relation/operator combinations | Seen primitives, unseen compositions, adversarial distractors | Concept acquisition unless concepts are learned |
| Tool/action reliability | Terminal and interactive task suites | Tool errors, partial observability, recovery, verification | Generality outside tool domain |
| Calibration | Brier score, ECE, selective prediction | Confidence vs actual success under shift | Correctness when confidence is high |
| Self-improvement | Hidden post-update tasks and regression suites | Controlled before/after learning stream | Recursive self-improvement from self-reported scores |

## External benchmark candidates

### ARC-AGI-3

Interactive reasoning environments requiring exploration, goal inference, internal dynamics models, and continuous adaptation without natural-language instructions. This is a high-priority test for fluid learning and action efficiency.

Official page: https://arcprize.org/arc-agi/3

### Continual learning

- CL-Bench: stateful tasks across multiple domains where useful latent structure must be discovered and reused.
  https://arxiv.org/abs/2606.05661
- Continual-ARC: recurring ARC tasks across a lifelong stream, allowing comparison of memory-based and parameter-based learning.
  https://continual-arc.unify.ai/
- Continual Learning Exam (CLE): multi-level professional tasks with accumulated experience and diagnostic feedback.
  https://arxiv.org/abs/2610.33956
- SkillLearnBench: reusable skill learning evaluated at skill, trajectory, and outcome levels.
  https://cxcscmu.github.io/SkillLearnBench/

Critical note: these benchmarks differ in task type, interaction budget, and evaluation design. Scores must not be merged into one leaderboard without normalization.

### World models and planning

- AutumnBench / WorldTest: environment-level queries about reachability and intervention effects across interactive grid-world tasks.
  https://proceedings.mlr.press/v306/warrier26a.html
- PlayWorld: long-horizon objectives for evaluating geometry consistency, interaction fidelity, and persistent world evolution.
  https://arxiv.org/abs/2608.13552
- DEEPPLANNING: multi-day planning tasks with information gathering and global resource constraints.
  https://aclanthology.org/2026.acl-long.335/

## Internal benchmark design

External tests alone are insufficient: they may be too costly, have limited diagnostic value, or be contaminated by training data. Maintain deterministic generated tasks.

### Composition suite

- Define a vocabulary of primitive entities, attributes, and relation operators.
- Train/develop on a subset of relation/operator combinations.
- Hold out combinations, graph topologies, and compositional depths.
- Include adversarial examples where surface similarity conflicts with relational structure.
- Vary the number of distractors and the amount of evidence.
- Score exact answer, explanation consistency, calibration, search cost, and latency.
- Compare direct-edge baseline, symbolic path composition, learned relational model, and hybrid model.

### Continual-learning suite

- Present a sequence of tasks with shared latent structure.
- Insert dormant intervals and return to earlier task families with new instances.
- Compare no-memory, retrieval-only, parameter-update-only, and hybrid memory.
- Measure forward transfer, backward transfer, retention, interference, and compute cost.
- Keep a final hidden stream that is not used for tuning.

### World-model suite

- Provide partial observations and actions.
- Ask both prediction questions and intervention questions.
- Include hidden state, delayed effects, irreversible actions, and distribution shifts.
- Evaluate open-loop prediction and closed-loop task outcomes separately.
- Measure calibration and error accumulation over horizon.

## Metrics and reporting

For every task family report:
- success / exact-match rate and confidence interval;
- learning efficiency: performance gain per observation, action, or feedback unit;
- generalization gap: in-distribution vs held-out composition/domain;
- retention: prior task performance after later learning;
- calibration: Brier score and expected calibration error where applicable;
- planning: success, action count, regret, and constraint violations;
- cost: TTFT, accepted single-request tokens/s, wall time, memory, energy, and compute;
- robustness: performance under distractors, missing evidence, and distribution shift.

## Anti-gaming protocol

1. Separate development, public test, and hidden evaluation streams.
2. Hash and version task generators and seeds.
3. Prevent benchmark answers from entering retrieval memory or training corpora.
4. Freeze evaluation criteria before each experiment.
5. Use external scoring for open-ended tasks.
6. Report failures and confidence intervals.
7. Never claim AGI from a single score or leaderboard position.
