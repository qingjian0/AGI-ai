"""Empirical categorical transition learner and leakage-resistant evaluation.

This is a deliberately small tabular baseline. It learns transition frequencies
from experience; it does not infer causal structure or generalize to unseen
state-action representations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log


@dataclass(frozen=True, slots=True)
class TransitionSample:
    environment_id: str
    state_before: tuple[str, ...]
    action: str
    state_after: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise ValueError("environment_id must not be empty")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("action must not be empty")
        for name in ("state_before", "state_after"):
            values = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"{name} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{name} cannot contain duplicate facts")
            object.__setattr__(self, name, tuple(sorted(values)))


@dataclass(frozen=True, slots=True)
class TransitionPrediction:
    probabilities: tuple[tuple[tuple[str, ...], float], ...]

    @property
    def most_likely_state(self) -> tuple[str, ...]:
        if not self.probabilities:
            raise ValueError("prediction has no outcomes")
        return max(self.probabilities, key=lambda item: item[1])[0]

    @property
    def confidence(self) -> float:
        if not self.probabilities:
            return 0.0
        return max(probability for _, probability in self.probabilities)


@dataclass(frozen=True, slots=True)
class TransitionMetrics:
    samples: int
    exact_accuracy: float
    mean_log_loss: float
    mean_brier_score: float
    coverage: float
    selective_accuracy: float
    unseen_target_rate: float


class EmpiricalTransitionModel:
    """Dirichlet-smoothed P(next_state | exact_state, action) frequency model."""

    def __init__(self, *, alpha: float = 1.0) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ValueError("alpha must be a positive number")
        self.alpha = float(alpha)
        self._counts: dict[
            tuple[tuple[str, ...], str], Counter[tuple[str, ...]]
        ] = {}
        self._global_counts: Counter[tuple[str, ...]] = Counter()
        self._vocabulary: tuple[tuple[str, ...], ...] = ()
        self._fitted = False

    def fit(self, samples: tuple[TransitionSample, ...]) -> EmpiricalTransitionModel:
        if not samples:
            raise ValueError("training samples cannot be empty")
        counts: dict[
            tuple[tuple[str, ...], str], Counter[tuple[str, ...]]
        ] = defaultdict(Counter)
        global_counts: Counter[tuple[str, ...]] = Counter()
        for sample in samples:
            key = (sample.state_before, sample.action)
            counts[key][sample.state_after] += 1
            global_counts[sample.state_after] += 1
        self._counts = dict(counts)
        self._global_counts = global_counts
        self._vocabulary = tuple(sorted(global_counts))
        self._fitted = True
        return self

    def predict(
        self, state_before: tuple[str, ...], action: str
    ) -> TransitionPrediction:
        if not self._fitted:
            raise RuntimeError("model must be fitted before prediction")
        key = (tuple(sorted(state_before)), action)
        counts = self._counts.get(key)
        if counts is None:
            counts = self._global_counts
        denominator = sum(counts.values()) + self.alpha * len(self._vocabulary)
        probabilities = tuple(
            (
                state,
                (counts.get(state, 0) + self.alpha) / denominator,
            )
            for state in self._vocabulary
        )
        return TransitionPrediction(probabilities)


def evaluate_transition_model(
    model: EmpiricalTransitionModel,
    samples: tuple[TransitionSample, ...],
    *,
    confidence_threshold: float = 0.0,
) -> TransitionMetrics:
    if not samples:
        raise ValueError("evaluation samples cannot be empty")
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, (int, float))
        or not 0.0 <= confidence_threshold <= 1.0
    ):
        raise ValueError("confidence_threshold must be in [0, 1]")
    correct = covered = selective_correct = unseen = 0
    log_loss = brier = 0.0
    vocabulary = set(model._vocabulary)
    for sample in samples:
        prediction = model.predict(sample.state_before, sample.action)
        probabilities = dict(prediction.probabilities)
        target_probability = probabilities.get(sample.state_after, 0.0)
        unseen += sample.state_after not in vocabulary
        log_loss -= log(max(target_probability, 1e-15))
        brier += sum(
            (probability - float(state == sample.state_after)) ** 2
            for state, probability in probabilities.items()
        )
        brier += float(sample.state_after not in vocabulary)
        is_correct = prediction.most_likely_state == sample.state_after
        correct += is_correct
        if prediction.confidence >= confidence_threshold:
            covered += 1
            selective_correct += is_correct
    total = len(samples)
    return TransitionMetrics(
        samples=total,
        exact_accuracy=correct / total,
        mean_log_loss=log_loss / total,
        mean_brier_score=brier / total,
        coverage=covered / total,
        selective_accuracy=selective_correct / covered if covered else 0.0,
        unseen_target_rate=unseen / total,
    )


@dataclass(frozen=True, slots=True)
class TransitionBenchmarkResult:
    train_environments: tuple[str, ...]
    test_environments: tuple[str, ...]
    metrics: TransitionMetrics


def run_transition_benchmark(
    samples: tuple[TransitionSample, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
    alpha: float = 1.0,
    confidence_threshold: float = 0.0,
) -> TransitionBenchmarkResult:
    """Split by environment identity before fitting; never split individual rows."""
    if not train_environments or not test_environments:
        raise ValueError("train and test environment sets must be non-empty")
    if train_environments & test_environments:
        raise ValueError("train and test environments must be disjoint")
    observed = {sample.environment_id for sample in samples}
    assigned = train_environments | test_environments
    if observed != assigned:
        raise ValueError("train/test environments must exactly cover sample environments")
    train = tuple(sample for sample in samples if sample.environment_id in train_environments)
    test = tuple(sample for sample in samples if sample.environment_id in test_environments)
    model = EmpiricalTransitionModel(alpha=alpha).fit(train)
    return TransitionBenchmarkResult(
        tuple(sorted(train_environments)),
        tuple(sorted(test_environments)),
        evaluate_transition_model(
            model, test, confidence_threshold=confidence_threshold
        ),
    )
