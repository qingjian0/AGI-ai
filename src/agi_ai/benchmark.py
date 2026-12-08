"""Leakage-resistant held-out transition prediction benchmarks."""
from __future__ import annotations

from dataclasses import dataclass

from agi_ai.model_induction import induce_effects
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
class BenchmarkResult:
    train_environments: tuple[str, ...]
    test_environments: tuple[str, ...]
    induced: PredictionMetrics
    no_change: PredictionMetrics
    majority_effect: PredictionMetrics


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


def evaluate_held_out_transitions(
    samples: tuple[EnvironmentSample, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
    majority_threshold: float = 0.5,
) -> BenchmarkResult:
    """Fit on complete environment instances and evaluate only unseen instances.

    This first E014 baseline scores accepted, directly observed deterministic
    transitions. Environment IDs, not individual rows, define the split.
    The learned model predicts only invariant effects; it never promotes
    variable effects or contrastive candidates into guaranteed rules.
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
    )
    test = tuple(
        sample.observation for sample in samples
        if sample.environment_id in test_environments
        and sample.observation.outcome is ActionOutcome.ACCEPTED
        and sample.observation.state_after is not None
        and sample.observation.kind is ObservationKind.DIRECT
    )
    if not test:
        raise ValueError("test split must contain accepted direct transitions")

    actions = sorted({item.action for item in test})
    models = {
        action: induce_effects(train, action, include_inferred=False)
        for action in actions
    }
    majority_effects: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    for action in actions:
        accepted = tuple(
            item for item in train
            if item.action == action
            and item.outcome is ActionOutcome.ACCEPTED
            and item.state_after is not None
            and item.kind is ObservationKind.DIRECT
        )
        if not accepted:
            majority_effects[action] = (frozenset(), frozenset())
            continue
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
                      if count / n >= majority_threshold),
            frozenset(fact for fact, count in delete_counts.items()
                      if count / n >= majority_threshold),
        )

    induced_predictions: list[WorldState] = []
    unchanged_predictions: list[WorldState] = []
    majority_predictions: list[WorldState] = []
    targets: list[WorldState] = []
    for item in test:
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
        targets.append(item.state_after)

    return BenchmarkResult(
        train_environments=tuple(sorted(train_environments)),
        test_environments=tuple(sorted(test_environments)),
        induced=_metrics(tuple(induced_predictions), tuple(targets)),
        no_change=_metrics(tuple(unchanged_predictions), tuple(targets)),
        majority_effect=_metrics(tuple(majority_predictions), tuple(targets)),
    )
