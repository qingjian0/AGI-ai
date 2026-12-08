import pytest

from agi_ai.benchmark import EnvironmentSample, evaluate_held_out_transitions
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def sample(
    environment: str,
    before: set[str],
    after: set[str],
) -> EnvironmentSample:
    return EnvironmentSample(
        environment,
        TransitionObservation(
            state_before=WorldState(frozenset(before)),
            state_after=WorldState(frozenset(after)),
            action="unlock",
            outcome=ActionOutcome.ACCEPTED,
            provenance=f"environment:{environment}",
            observed_at="2026-12-08T02:00:00+00:00",
        ),
    )


def test_held_out_benchmark_splits_by_environment_and_beats_no_change() -> None:
    samples = (
        sample("train-a", {"has_key", "room_a"}, {"door_open", "room_a"}),
        sample("train-b", {"has_key", "room_b"}, {"door_open", "room_b"}),
        sample("test-a", {"has_key", "room_c"}, {"door_open", "room_c"}),
        sample("test-b", {"has_key", "room_d"}, {"door_open", "room_d"}),
    )
    result = evaluate_held_out_transitions(
        samples,
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-a", "test-b"}),
    )
    assert result.induced.samples == 2
    assert result.induced.exact_state_accuracy == 1.0
    assert result.no_change.exact_state_accuracy == 0.0
    assert result.induced.fact_recall == 1.0


def test_held_out_benchmark_rejects_environment_leakage() -> None:
    samples = (
        sample("train-a", {"key"}, {"open"}),
        sample("test-a", {"key"}, {"open"}),
    )
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_held_out_transitions(
            samples,
            train_environments=frozenset({"train-a"}),
            test_environments=frozenset({"train-a", "test-a"}),
        )


def test_held_out_benchmark_requires_all_environments_to_be_assigned() -> None:
    samples = (
        sample("train-a", {"key"}, {"open"}),
        sample("test-a", {"key"}, {"open"}),
        sample("unused", {"key"}, {"open"}),
    )
    with pytest.raises(ValueError, match="exactly one split"):
        evaluate_held_out_transitions(
            samples,
            train_environments=frozenset({"train-a"}),
            test_environments=frozenset({"test-a"}),
        )


def test_majority_effect_baseline_exposes_overgeneralized_variable_effect() -> None:
    samples = (
        sample("train-a", {"key"}, {"open", "alarm"}),
        sample("train-b", {"key"}, {"open"}),
        sample("test-a", {"key"}, {"open"}),
    )
    result = evaluate_held_out_transitions(
        samples,
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-a"}),
        majority_threshold=0.5,
    )
    assert result.induced.exact_state_accuracy == 1.0
    assert result.majority_effect.exact_state_accuracy == 0.0
    assert result.majority_effect.false_positive_facts == 1
