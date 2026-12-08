"""Factorized linear transition learner for compositional generalization probes.

Each next-state fact is predicted by a learned logistic model over current facts
and action identity. This is a small interpretable learner, not a latent model.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, log

from agi_ai.probabilistic_world_model import TransitionSample


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-min(value, 60.0)))
    exp_value = exp(max(value, -60.0))
    return exp_value / (1.0 + exp_value)


@dataclass(frozen=True, slots=True)
class FactorizedMetrics:
    samples: int
    exact_state_accuracy: float
    mean_fact_brier: float
    mean_fact_log_loss: float
    unseen_target_fact_rate: float


class FactorizedTransitionModel:
    """Learn P(fact in next_state | current facts, action) with logistic SGD."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        epochs: int = 300,
        l2: float = 0.001,
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not 0.0 <= l2 <= 1.0:
            raise ValueError("l2 must be in [0, 1]")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.threshold = threshold
        self.state_facts: tuple[str, ...] = ()
        self.actions: tuple[str, ...] = ()
        self.output_facts: tuple[str, ...] = ()
        self.weights: dict[str, list[float]] = {}
        self._fitted = False

    def _features(self, state: tuple[str, ...], action: str) -> list[float]:
        present = set(state)
        return [1.0] + [
            float(fact in present) for fact in self.state_facts
        ] + [
            float(candidate == action) for candidate in self.actions
        ]

    def fit(self, samples: tuple[TransitionSample, ...]) -> FactorizedTransitionModel:
        if not samples:
            raise ValueError("training samples cannot be empty")
        self.state_facts = tuple(sorted({
            fact for sample in samples for fact in sample.state_before
        }))
        self.actions = tuple(sorted({sample.action for sample in samples}))
        self.output_facts = tuple(sorted({
            fact for sample in samples for fact in sample.state_after
        }))
        dimension = 1 + len(self.state_facts) + len(self.actions)
        self.weights = {fact: [0.0] * dimension for fact in self.output_facts}
        encoded = tuple(
            (self._features(sample.state_before, sample.action), set(sample.state_after))
            for sample in samples
        )
        for _ in range(self.epochs):
            for features, target in encoded:
                for fact in self.output_facts:
                    weights = self.weights[fact]
                    probability = _sigmoid(sum(
                        weight * value for weight, value in zip(weights, features, strict=True)
                    ))
                    label = float(fact in target)
                    error = probability - label
                    for index, value in enumerate(features):
                        penalty = 0.0 if index == 0 else self.l2 * weights[index]
                        weights[index] -= self.learning_rate * (
                            error * value + penalty
                        )
        self._fitted = True
        return self

    def predict_probabilities(
        self, state: tuple[str, ...], action: str
    ) -> tuple[tuple[str, float], ...]:
        if not self._fitted:
            raise RuntimeError("model must be fitted before prediction")
        features = self._features(state, action)
        return tuple(
            (
                fact,
                _sigmoid(sum(
                    weight * value
                    for weight, value in zip(self.weights[fact], features, strict=True)
                )),
            )
            for fact in self.output_facts
        )

    def predict(self, state: tuple[str, ...], action: str) -> tuple[str, ...]:
        return tuple(
            fact for fact, probability in self.predict_probabilities(state, action)
            if probability >= self.threshold
        )


def evaluate_factorized_model(
    model: FactorizedTransitionModel,
    samples: tuple[TransitionSample, ...],
) -> FactorizedMetrics:
    if not samples:
        raise ValueError("evaluation samples cannot be empty")
    correct = unseen = 0
    brier = log_loss = 0.0
    output_vocab = set(model.output_facts)
    for sample in samples:
        probabilities = dict(model.predict_probabilities(sample.state_before, sample.action))
        target = set(sample.state_after)
        unseen += len(target - output_vocab)
        correct += set(model.predict(sample.state_before, sample.action)) == target
        for fact, probability in probabilities.items():
            label = float(fact in target)
            brier += (probability - label) ** 2
            clipped = min(max(probability, 1e-15), 1.0 - 1e-15)
            log_loss -= label * log(clipped) + (1.0 - label) * log(1.0 - clipped)
        brier += len(target - output_vocab)
        log_loss += len(target - output_vocab) * -log(1e-15)
    total = len(samples)
    dimensions = max(len(output_vocab), 1) * total
    return FactorizedMetrics(
        samples=total,
        exact_state_accuracy=correct / total,
        mean_fact_brier=brier / dimensions,
        mean_fact_log_loss=log_loss / dimensions,
        unseen_target_fact_rate=unseen / sum(
            max(len(sample.state_after), 1) for sample in samples
        ),
    )


@dataclass(frozen=True, slots=True)
class FactorizedBenchmarkResult:
    train_environments: tuple[str, ...]
    test_environments: tuple[str, ...]
    metrics: FactorizedMetrics


def run_factorized_benchmark(
    samples: tuple[TransitionSample, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
    learning_rate: float = 0.1,
    epochs: int = 300,
    l2: float = 0.001,
) -> FactorizedBenchmarkResult:
    if not train_environments or not test_environments:
        raise ValueError("train and test environment sets must be non-empty")
    if train_environments & test_environments:
        raise ValueError("train and test environments must be disjoint")
    observed = {sample.environment_id for sample in samples}
    if observed != train_environments | test_environments:
        raise ValueError("train/test environments must exactly cover sample environments")
    train = tuple(sample for sample in samples if sample.environment_id in train_environments)
    test = tuple(sample for sample in samples if sample.environment_id in test_environments)
    model = FactorizedTransitionModel(
        learning_rate=learning_rate, epochs=epochs, l2=l2
    ).fit(train)
    return FactorizedBenchmarkResult(
        tuple(sorted(train_environments)),
        tuple(sorted(test_environments)),
        evaluate_factorized_model(model, test),
    )
