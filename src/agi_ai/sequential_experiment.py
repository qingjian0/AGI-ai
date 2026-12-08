"""Bayesian sequential experiment design with noisy observations.

This module models likelihoods explicitly instead of assuming deterministic
hypothesis predictions. It provides a greedy information-per-cost policy and
Bayesian posterior updates; it is not an optimal multi-step stopping solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite, log2


def _normalise(weights: tuple[float, ...]) -> tuple[float, ...]:
    if not weights:
        raise ValueError("at least one hypothesis weight is required")
    if any(
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not isfinite(weight)
        or weight < 0
        for weight in weights
    ):
        raise ValueError("weights must be finite, numeric, and non-negative")
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights must have positive total weight")
    return tuple(weight / total for weight in weights)


def _entropy(probabilities: tuple[float, ...]) -> float:
    return -sum(p * log2(p) for p in probabilities if p > 0)


@dataclass(frozen=True, slots=True)
class NoisyExperiment:
    """A candidate experiment with P(outcome | hypothesis) likelihoods.

    likelihoods is a hypothesis-major matrix: each row corresponds to one
    hypothesis and each column to outcome_labels. Every row must sum to one.
    """

    experiment_id: str
    action: str
    outcome_labels: tuple[str, ...]
    likelihoods: tuple[tuple[float, ...], ...]
    cost: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must not be empty")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("action must not be empty")
        if not self.outcome_labels or any(
            not isinstance(label, str) or not label.strip()
            for label in self.outcome_labels
        ):
            raise ValueError("outcome_labels must contain non-empty strings")
        if len(set(self.outcome_labels)) != len(self.outcome_labels):
            raise ValueError("outcome_labels must be unique")
        if not self.likelihoods:
            raise ValueError("likelihoods must contain one row per hypothesis")
        for row in self.likelihoods:
            if len(row) != len(self.outcome_labels):
                raise ValueError("each likelihood row must match outcome_labels")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
                or value > 1
                for value in row
            ):
                raise ValueError("likelihoods must be finite probabilities in [0, 1]")
            if not isclose(sum(row), 1.0, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("each likelihood row must sum to one")
        if (
            isinstance(self.cost, bool)
            or not isinstance(self.cost, (int, float))
            or not isfinite(self.cost)
            or self.cost <= 0
        ):
            raise ValueError("cost must be finite and positive")


@dataclass(frozen=True, slots=True)
class SequentialExperimentSelection:
    experiment_id: str
    action: str
    cost: float
    expected_information_gain_bits: float
    information_gain_per_cost: float
    outcome_probabilities: tuple[float, ...]


def expected_information_gain(
    prior_weights: tuple[float, ...],
    experiment: NoisyExperiment,
) -> tuple[float, tuple[float, ...]]:
    """Return mutual information I(H; O | e) in bits and predictive outcome mass."""
    prior = _normalise(prior_weights)
    if len(prior) != len(experiment.likelihoods):
        raise ValueError("prior_weights must match the experiment hypothesis count")
    outcome_mass = tuple(
        sum(prior[h] * experiment.likelihoods[h][o] for h in range(len(prior)))
        for o in range(len(experiment.outcome_labels))
    )
    conditional_entropy = sum(
        prior[h] * _entropy(experiment.likelihoods[h])
        for h in range(len(prior))
    )
    gain = _entropy(outcome_mass) - conditional_entropy
    # Floating-point roundoff can produce a tiny negative mutual information.
    return max(0.0, gain), outcome_mass


def update_posterior(
    prior_weights: tuple[float, ...],
    experiment: NoisyExperiment,
    observed_outcome: str,
) -> tuple[float, ...]:
    """Apply Bayes' rule after one observed outcome."""
    prior = _normalise(prior_weights)
    if len(prior) != len(experiment.likelihoods):
        raise ValueError("prior_weights must match the experiment hypothesis count")
    try:
        outcome_index = experiment.outcome_labels.index(observed_outcome)
    except ValueError as exc:
        raise ValueError("observed_outcome is not a declared experiment outcome") from exc
    unnormalised = tuple(
        prior[h] * experiment.likelihoods[h][outcome_index]
        for h in range(len(prior))
    )
    evidence = sum(unnormalised)
    if evidence <= 0:
        raise ValueError("observed outcome has zero probability under the current prior")
    return tuple(value / evidence for value in unnormalised)


def select_next_experiment(
    prior_weights: tuple[float, ...],
    candidates: tuple[NoisyExperiment, ...],
    *,
    budget: float,
    confidence_threshold: float | None = 0.99,
    min_information_gain_bits: float = 1e-12,
) -> SequentialExperimentSelection | None:
    """Greedily select affordable information gain per cost under current belief.

    The confidence threshold is a transparent heuristic stopping rule. It is
    not globally optimal: optimal stopping must compare terminal decision value
    with the expected value of future experiments.
    """
    prior = _normalise(prior_weights)
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise TypeError("budget must be numeric")
    if not isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and non-negative")
    if (
        isinstance(min_information_gain_bits, bool)
        or not isinstance(min_information_gain_bits, (int, float))
        or not isfinite(min_information_gain_bits)
        or min_information_gain_bits < 0
    ):
        raise ValueError("min_information_gain_bits must be finite and non-negative")
    if confidence_threshold is not None and (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, (int, float))
        or not 0.0 < confidence_threshold <= 1.0
    ):
        raise ValueError("confidence_threshold must be None or in (0, 1]")
    if confidence_threshold is not None and max(prior) >= confidence_threshold:
        return None

    ids: set[str] = set()
    best: SequentialExperimentSelection | None = None
    for candidate in candidates:
        if candidate.experiment_id in ids:
            raise ValueError("experiment_id values must be unique")
        ids.add(candidate.experiment_id)
        if len(candidate.likelihoods) != len(prior):
            raise ValueError("all candidates must match the hypothesis count")
        if candidate.cost > budget:
            continue
        gain, outcome_mass = expected_information_gain(prior, candidate)
        if gain <= min_information_gain_bits:
            continue
        ratio = gain / candidate.cost
        selection = SequentialExperimentSelection(
            candidate.experiment_id, candidate.action, candidate.cost,
            gain, ratio, outcome_mass,
        )
        if best is None or (ratio, gain, -candidate.cost, candidate.experiment_id) > (
            best.information_gain_per_cost,
            best.expected_information_gain_bits,
            -best.cost,
            best.experiment_id,
        ):
            best = selection
    return best
