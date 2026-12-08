"""Budget-aware experiment selection for distinguishing world-model hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log2

from agi_ai.world_model import ActionSchema, WorldState


@dataclass(frozen=True, slots=True)
class ExperimentCandidate:
    """A proposed controlled probe represented by its resulting test state."""

    experiment_id: str
    action: str
    state: WorldState
    cost: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must not be empty")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("action must not be empty")
        if not isinstance(self.state, WorldState):
            raise TypeError("state must be a WorldState")
        if isinstance(self.cost, bool) or not isinstance(self.cost, (int, float)):
            raise TypeError("cost must be numeric")
        if not isfinite(self.cost) or self.cost <= 0:
            raise ValueError("cost must be finite and positive")


@dataclass(frozen=True, slots=True)
class ExperimentSelection:
    experiment_id: str
    action: str
    cost: float
    expected_information_gain_bits: float
    outcome_count: int
    partition_sizes: tuple[int, ...]


def _outcome_signature(
    hypothesis: ActionSchema,
    state: WorldState,
) -> tuple[str, tuple[str, ...]]:
    if not hypothesis.applicable(state):
        return "not_applicable", ()
    try:
        next_state = hypothesis.apply(state)
    except ValueError:
        return "conflict", ()
    return "state", tuple(sorted(next_state.facts))


def _entropy(probabilities: tuple[float, ...]) -> float:
    return -sum(
        probability * log2(probability)
        for probability in probabilities
        if probability > 0
    )


def select_discriminating_experiment(
    hypotheses: tuple[ActionSchema, ...],
    candidates: tuple[ExperimentCandidate, ...],
    *,
    budget: float,
    prior_weights: tuple[float, ...] | None = None,
) -> ExperimentSelection | None:
    """Select the affordable probe with greatest information gain per cost.

    The model assumes mutually exclusive hypotheses and deterministic,
    unambiguous outcomes. Entropy over predicted outcomes is then the expected
    information gain about hypothesis identity. This is a design baseline,
    not a causal oracle or a noisy statistical experiment planner.
    """
    if not hypotheses:
        raise ValueError("at least one hypothesis is required")
    action_names = {hypothesis.name for hypothesis in hypotheses}
    if len(action_names) != 1:
        raise ValueError("all hypotheses must describe the same action")
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise TypeError("budget must be numeric")
    if not isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and non-negative")
    if prior_weights is None:
        weights = tuple(1.0 / len(hypotheses) for _ in hypotheses)
    else:
        if len(prior_weights) != len(hypotheses):
            raise ValueError("prior_weights must match the hypothesis count")
        if any(
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or weight < 0
            for weight in prior_weights
        ):
            raise ValueError("prior weights must be finite and non-negative")
        total_weight = sum(prior_weights)
        if total_weight <= 0:
            raise ValueError("prior weights must have positive total weight")
        weights = tuple(weight / total_weight for weight in prior_weights)

    action = next(iter(action_names))
    best: ExperimentSelection | None = None
    best_ratio = -1.0
    for candidate in candidates:
        if candidate.action != action:
            raise ValueError("candidate action must match hypothesis action")
        if candidate.cost > budget:
            continue
        partitions: dict[tuple[str, tuple[str, ...]], float] = {}
        partition_sizes: dict[tuple[str, tuple[str, ...]], int] = {}
        for hypothesis, weight in zip(hypotheses, weights, strict=True):
            signature = _outcome_signature(hypothesis, candidate.state)
            partitions[signature] = partitions.get(signature, 0.0) + weight
            partition_sizes[signature] = partition_sizes.get(signature, 0) + 1
        gain = _entropy(tuple(partitions.values()))
        ratio = gain / candidate.cost
        sizes = tuple(sorted(partition_sizes.values(), reverse=True))
        selection = ExperimentSelection(
            candidate.experiment_id, action, candidate.cost, gain,
            len(partitions), sizes,
        )
        if (
            best is None
            or ratio > best_ratio
            or (
                ratio == best_ratio
                and (gain, -candidate.cost, candidate.experiment_id)
                > (best.expected_information_gain_bits, -best.cost, best.experiment_id)
            )
        ):
            best = selection
            best_ratio = ratio
    return best
