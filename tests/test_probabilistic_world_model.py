import pytest

from agi_ai.probabilistic_world_model import (
    EmpiricalTransitionModel,
    TransitionSample,
    evaluate_transition_model,
    run_transition_benchmark,
)


def sample(
    environment: str,
    before: tuple[str, ...],
    action: str,
    after: tuple[str, ...],
) -> TransitionSample:
    return TransitionSample(environment, before, action, after)


def test_empirical_model_learns_repeated_state_action_transitions() -> None:
    training = (
        sample("train-a", ("ready",), "activate", ("ready", "on")),
        sample("train-b", ("ready",), "activate", ("ready", "on")),
        sample("train-c", ("ready",), "activate", ("ready", "off")),
    )
    model = EmpiricalTransitionModel(alpha=1.0).fit(training)
    prediction = model.predict(("ready",), "activate")
    probabilities = dict(prediction.probabilities)
    assert prediction.most_likely_state == ("on", "ready")
    assert probabilities[("on", "ready")] == pytest.approx(3 / 4)
    assert probabilities[("off", "ready")] == pytest.approx(1 / 4)


def test_unseen_state_action_uses_global_empirical_prior() -> None:
    model = EmpiricalTransitionModel().fit(
        (
            sample("train-a", ("a",), "left", ("x",)),
            sample("train-b", ("b",), "right", ("y",)),
        )
    )
    prediction = model.predict(("never_seen",), "unknown_action")
    assert sum(probability for _, probability in prediction.probabilities) == pytest.approx(1.0)
    assert prediction.confidence == pytest.approx(0.5)


def test_environment_holdout_prevents_row_level_split_leakage() -> None:
    data = (
        sample("train-1", ("ready",), "go", ("done",)),
        sample("train-2", ("ready",), "go", ("done",)),
        sample("test-1", ("ready",), "go", ("done",)),
        sample("test-2", ("ready",), "go", ("done",)),
    )
    result = run_transition_benchmark(
        data,
        train_environments=frozenset({"train-1", "train-2"}),
        test_environments=frozenset({"test-1", "test-2"}),
    )
    assert result.metrics.samples == 2
    assert result.metrics.exact_accuracy == pytest.approx(1.0)
    assert result.metrics.mean_log_loss >= 0.0
    assert result.metrics.mean_brier_score >= 0.0


def test_unseen_test_outcome_is_reported_not_silently_dropped() -> None:
    data = (
        sample("train", ("ready",), "go", ("known",)),
        sample("test", ("ready",), "go", ("novel",)),
    )
    result = run_transition_benchmark(
        data,
        train_environments=frozenset({"train"}),
        test_environments=frozenset({"test"}),
    )
    assert result.metrics.unseen_target_rate == pytest.approx(1.0)
    assert result.metrics.exact_accuracy == pytest.approx(0.0)
    assert result.metrics.mean_log_loss > 20.0


def test_confidence_threshold_reports_coverage_and_selective_accuracy() -> None:
    training = (
        sample("train-a", ("s",), "a", ("x",)),
        sample("train-b", ("s",), "a", ("x",)),
        sample("train-c", ("s",), "a", ("y",)),
    )
    evaluation = (
        sample("test-a", ("s",), "a", ("x",)),
        sample("test-b", ("s",), "a", ("y",)),
    )
    model = EmpiricalTransitionModel().fit(training)
    metrics = evaluate_transition_model(
        model, evaluation, confidence_threshold=0.8
    )
    assert metrics.coverage == pytest.approx(0.0)
    assert metrics.selective_accuracy == pytest.approx(0.0)


def test_model_rejects_invalid_alpha_and_empty_training_data() -> None:
    with pytest.raises(ValueError, match="positive number"):
        EmpiricalTransitionModel(alpha=0)
    with pytest.raises(ValueError, match="cannot be empty"):
        EmpiricalTransitionModel().fit(())


def test_benchmark_rejects_environment_leakage_and_unassigned_samples() -> None:
    data = (
        sample("same", ("s",), "a", ("x",)),
    )
    with pytest.raises(ValueError, match="disjoint"):
        run_transition_benchmark(
            data,
            train_environments=frozenset({"same"}),
            test_environments=frozenset({"same"}),
        )
    with pytest.raises(ValueError, match="exactly cover"):
        run_transition_benchmark(
            data,
            train_environments=frozenset({"same"}),
            test_environments=frozenset({"other"}),
        )


def test_sample_canonicalizes_fact_order_and_rejects_duplicates() -> None:
    item = sample("env", ("z", "a"), "go", ("done",))
    assert item.state_before == ("a", "z")
    with pytest.raises(ValueError, match="duplicate"):
        sample("env", ("a", "a"), "go", ("done",))
