"""Leakage-resistant held-out transition and applicability benchmarks."""
from __future__ import annotations

from dataclasses import dataclass

from agi_ai.model_induction import (
    identify_contrastive_precondition_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation
from agi_ai.world_model import WorldState


@dataclass(frozen=True, slots=True)
class EnvironmentSample:
    """A transition tagged with its independent environment instance."""

    environment_id: str
    observation: TransitionObservation

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise ValueError("environment_id must not be empty")
        if not isinstance(self.observation, TransitionObservation):
            raise TypeError("observation must be a TransitionObservation")


@dataclass(frozen=True, slots=True)
class PredictionMetrics:
    samples: int
    exact_state_accuracy: float
    fact_precision: float
    fact_recall: float
    true_positive_facts: int
    false_positive_facts: int
    false_negative_facts: int


@dataclass(frozen=True, slots=True)
class ApplicabilityMetrics:
    samples: int
    accuracy: float
    precision: float
    recall: float
    true_applicable: int
    false_applicable: int
    false_inapplicable: int
    true_inapplicable: int


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    train_environments: tuple[str, ...]
    test_environments: tuple[str, ...]
    induced: PredictionMetrics
    no_change: PredictionMetrics
    majority_effect: PredictionMetrics
    induced_applicability: ApplicabilityMetrics
    majority_applicability: ApplicabilityMetrics


def _metrics(
    predictions: tuple[WorldState, ...],
    targets: tuple[WorldState, ...],
) -> PredictionMetrics:
    if not predictions:
        return PredictionMetrics(0, 0.0, 0.0, 0.0, 0, 0, 0)
    tp = fp = fn = exact = 0
    for predicted, target in zip(predictions, targets, strict=True):
        tp += len(predicted.facts & target.facts)
        fp += len(predicted.facts - target.facts)
        fn += len(target.facts - predicted.facts)
        exact += predicted.facts == target.facts
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return PredictionMetrics(
        len(predictions), exact / len(predictions), precision, recall, tp, fp, fn
    )


def _applicability_metrics(
    predictions: tuple[bool, ...],
    targets: tuple[bool, ...],
) -> ApplicabilityMetrics:
    if not predictions:
        return ApplicabilityMetrics(0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
    tp = fp = fn = tn = 0
    for predicted, target in zip(predictions, targets, strict=True):
        if predicted and target:
            tp += 1
        elif predicted:
            fp += 1
        elif target:
            fn += 1
        else:
            tn += 1
    total = len(predictions)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return ApplicabilityMetrics(
        total, (tp + tn) / total, precision, recall, tp, fp, fn, tn
    )


def evaluate_held_out_transitions(
    samples: tuple[EnvironmentSample, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
    majority_threshold: float = 0.5,
) -> BenchmarkResult:
    """Fit on complete environment instances and evaluate only unseen instances.

    Environment IDs, not individual rows, define the split. The state predictor
    scores accepted, direct, deterministic transitions. The applicability
    predictor treats contrastive precondition candidates as hypotheses and
    evaluates them against held-out accepted/rejected action outcomes.
    """
    if not train_environments or not test_environments:
        raise ValueError("train and test environment sets must be non-empty")
    if train_environments & test_environments:
        raise ValueError("train and test environments must be disjoint")
    if (
        isinstance(majority_threshold, bool)
        or not isinstance(majority_threshold, (int, float))
        or not 0.0 < majority_threshold <= 1.0
    ):
        raise ValueError("majority_threshold must be in (0, 1]")

    observed_ids = {sample.environment_id for sample in samples}
    if not train_environments <= observed_ids or not test_environments <= observed_ids:
        raise ValueError("every declared environment must have at least one sample")
    if observed_ids - train_environments - test_environments:
        raise ValueError("every sample environment must belong to exactly one split")

    train = tuple(
        sample.observation for sample in samples
        if sample.environment_id in train_environments
        and sample.observation.kind is ObservationKind.DIRECT
    )
    test_direct = tuple(
        sample.observation for sample in samples
        if sample.environment_id in test_environments
        and sample.observation.kind is ObservationKind.DIRECT
    )
    state_test = tuple(
        item for item in test_direct
        if item.outcome is ActionOutcome.ACCEPTED and item.state_after is not None
    )
    outcome_test = tuple(
        item for item in test_direct
        if item.outcome in (ActionOutcome.ACCEPTED, ActionOutcome.REJECTED)
    )
    if not state_test:
        raise ValueError("test split must contain accepted direct transitions")
    if not outcome_test:
        raise ValueError("test split must contain accepted or rejected direct outcomes")

    actions = sorted({item.action for item in state_test} | {item.action for item in outcome_test})
    models = {
        action: induce_effects(train, action, include_inferred=False)
        for action in actions
    }
    candidates = {
        action: identify_contrastive_precondition_candidates(train, action)
        for action in actions
    }
    majority_effects: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    majority_outcomes: dict[str, bool] = {}
    for action in actions:
        accepted = tuple(
            item for item in train
            if item.action == action
            and item.outcome is ActionOutcome.ACCEPTED
            and item.state_after is not None
        )
        add_counts: dict[str, int] = {}
        delete_counts: dict[str, int] = {}
        for item in accepted:
            for fact in item.state_after.facts - item.state_before.facts:
                add_counts[fact] = add_counts.get(fact, 0) + 1
            for fact in item.state_before.facts - item.state_after.facts:
                delete_counts[fact] = delete_counts.get(fact, 0) + 1
        n = len(accepted)
        majority_effects[action] = (
            frozenset(fact for fact, count in add_counts.items()
                      if n and count / n >= majority_threshold),
            frozenset(fact for fact, count in delete_counts.items()
                      if n and count / n >= majority_threshold),
        )
        positive = sum(
            item.action == action and item.outcome is ActionOutcome.ACCEPTED
            for item in train
        )
        negative = sum(
            item.action == action and item.outcome is ActionOutcome.REJECTED
            for item in train
        )
        majority_outcomes[action] = positive > 0 and positive >= negative

    induced_predictions: list[WorldState] = []
    unchanged_predictions: list[WorldState] = []
    majority_predictions: list[WorldState] = []
    state_targets: list[WorldState] = []
    for item in state_test:
        model = models[item.action]
        induced_predictions.append(
            WorldState(
                (item.state_before.facts - model.invariant_deletions)
                | model.invariant_additions
            )
        )
        unchanged_predictions.append(item.state_before)
        additions, deletions = majority_effects[item.action]
        majority_predictions.append(
            WorldState((item.state_before.facts - deletions) | additions)
        )
        state_targets.append(item.state_after)

    induced_outcomes = tuple(
        all(candidate.fact in item.state_before.facts for candidate in candidates[item.action])
        for item in outcome_test
    )
    majority_outcome_predictions = tuple(
        majority_outcomes[item.action] for item in outcome_test
    )
    outcome_targets = tuple(
        item.outcome is ActionOutcome.ACCEPTED for item in outcome_test
    )

    return BenchmarkResult(
        train_environments=tuple(sorted(train_environments)),
        test_environments=tuple(sorted(test_environments)),
        induced=_metrics(tuple(induced_predictions), tuple(state_targets)),
        no_change=_metrics(tuple(unchanged_predictions), tuple(state_targets)),
        majority_effect=_metrics(tuple(majority_predictions), tuple(state_targets)),
        induced_applicability=_applicability_metrics(induced_outcomes, outcome_targets),
        majority_applicability=_applicability_metrics(
            majority_outcome_predictions, outcome_targets
        ),
    )
