"""Held-out environment evaluation for induced conditional-effect hypotheses."""
from __future__ import annotations

from dataclasses import dataclass

from agi_ai.benchmark import EnvironmentSample
from agi_ai.model_induction import (
    induce_conditional_effect_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, ObservationKind
from agi_ai.world_model import (
    ActionSchema,
    ConditionalEffect,
    WorldState,
)


@dataclass(frozen=True, slots=True)
class EffectPredictionMetrics:
    samples: int
    exact_state_accuracy: float
    fact_precision: float
    fact_recall: float
    true_positive_facts: int
    false_positive_facts: int
    false_negative_facts: int


@dataclass(frozen=True, slots=True)
class ConditionalEffectBenchmarkResult:
    train_environments: tuple[str, ...]
    test_environments: tuple[str, ...]
    candidate_count: int
    invalid_predictions: int
    conditional: EffectPredictionMetrics
    invariant_only: EffectPredictionMetrics
    no_change: EffectPredictionMetrics


def _score(
    predictions: tuple[WorldState, ...],
    targets: tuple[WorldState, ...],
) -> EffectPredictionMetrics:
    if not predictions:
        return EffectPredictionMetrics(0, 0.0, 0.0, 0.0, 0, 0, 0)
    tp = fp = fn = exact = 0
    for predicted, target in zip(predictions, targets, strict=True):
        tp += len(predicted.facts & target.facts)
        fp += len(predicted.facts - target.facts)
        fn += len(target.facts - predicted.facts)
        exact += predicted.facts == target.facts
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return EffectPredictionMetrics(
        len(predictions), exact / len(predictions), precision, recall, tp, fp, fn
    )


def evaluate_conditional_effect_generalization(
    samples: tuple[EnvironmentSample, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
    min_confidence: float = 0.0,
) -> ConditionalEffectBenchmarkResult:
    """Compare learned conditional effects with invariant-only and no-change.

    Splits are by environment ID. Only accepted, direct, sufficiently confident
    transitions are used for fitting and scoring. Candidate guards are converted
    to simulator rules, but invalid/conflicting predictions are counted
    separately and excluded from conditional-model accuracy.
    """
    if not train_environments or not test_environments:
        raise ValueError("train and test environment sets must be non-empty")
    if train_environments & test_environments:
        raise ValueError("train and test environments must be disjoint")
    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, (int, float))
        or not 0.0 <= min_confidence <= 1.0
    ):
        raise ValueError("min_confidence must be between 0 and 1")
    observed_ids = {sample.environment_id for sample in samples}
    if observed_ids != train_environments | test_environments:
        raise ValueError("sample environments must match the declared train/test split")

    train = tuple(
        sample.observation for sample in samples
        if sample.environment_id in train_environments
        and sample.observation.kind is ObservationKind.DIRECT
        and sample.observation.outcome is ActionOutcome.ACCEPTED
        and sample.observation.state_after is not None
        and sample.observation.confidence >= min_confidence
    )
    test = tuple(
        sample.observation for sample in samples
        if sample.environment_id in test_environments
        and sample.observation.kind is ObservationKind.DIRECT
        and sample.observation.outcome is ActionOutcome.ACCEPTED
        and sample.observation.state_after is not None
        and sample.observation.confidence >= min_confidence
    )
    if not train:
        raise ValueError("training split must contain eligible accepted direct transitions")
    if not test:
        raise ValueError("test split must contain eligible accepted direct transitions")

    actions = sorted({item.action for item in test})
    learned_models: dict[str, ActionSchema] = {}
    invariant_models: dict[str, ActionSchema] = {}
    candidate_count = 0
    for action in actions:
        effects = induce_effects(train, action, min_confidence=min_confidence)
        candidates = induce_conditional_effect_candidates(
            train, action, min_confidence=min_confidence
        )
        candidate_count += len(candidates)
        conditional_rules = tuple(
            ConditionalEffect(
                conditions=(candidate.condition,),
                add_effects=(
                    frozenset({candidate.effect_fact})
                    if candidate.effect_kind == "add" else frozenset()
                ),
                delete_effects=(
                    frozenset({candidate.effect_fact})
                    if candidate.effect_kind == "delete" else frozenset()
                ),
            )
            for candidate in candidates
        )
        invariant_models[action] = ActionSchema(
            action,
            add_effects=effects.invariant_additions,
            delete_effects=effects.invariant_deletions,
        )
        learned_models[action] = ActionSchema(
            action,
            add_effects=effects.invariant_additions,
            delete_effects=effects.invariant_deletions,
            conditional_effects=conditional_rules,
        )

    conditional_predictions: list[WorldState] = []
    invariant_predictions: list[WorldState] = []
    unchanged_predictions: list[WorldState] = []
    targets: list[WorldState] = []
    invalid_predictions = 0
    for item in test:
        try:
            conditional_predictions.append(
                learned_models.get(item.action, ActionSchema(item.action)).apply(
                    item.state_before
                )
            )
            targets.append(item.state_after)
        except ValueError:
            invalid_predictions += 1
        invariant_predictions.append(
            invariant_models.get(item.action, ActionSchema(item.action)).apply(
                item.state_before
            )
        )
        unchanged_predictions.append(item.state_before)

    return ConditionalEffectBenchmarkResult(
        train_environments=tuple(sorted(train_environments)),
        test_environments=tuple(sorted(test_environments)),
        candidate_count=candidate_count,
        invalid_predictions=invalid_predictions,
        conditional=_score(tuple(conditional_predictions), tuple(targets)),
        invariant_only=_score(tuple(invariant_predictions), tuple(item.state_after for item in test)),
        no_change=_score(tuple(unchanged_predictions), tuple(item.state_after for item in test)),
    )
