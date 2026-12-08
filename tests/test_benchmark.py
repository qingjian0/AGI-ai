import pytest

from agi_ai.benchmark import EnvironmentSample, evaluate_held_out_transitions
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def sample(
    environment: str,
    before: set[str],
    after: set[str] | None,
    outcome: ActionOutcome = ActionOutcome.ACCEPTED,
) -> EnvironmentSample:
    return EnvironmentSample(
        environment,
        TransitionObservation(
            state_before=WorldState(frozenset(before)),
            state_after=WorldState(frozenset(after)) if after is not None else None,
            action="unlock",
            outcome=outcome,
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


def test_applicability_predictor_is_evaluated_on_held_out_outcomes() -> None:
    samples = (
        sample("train-a", {"has_key", "room_a"}, {"door_open", "room_a"}),
        sample("train-b", {"has_key", "room_b"}, {"door_open", "room_b"}),
        sample("train-c", {"door_jammed", "room_c"}, None, ActionOutcome.REJECTED),
        sample("train-d", {"door_jammed", "room_d"}, None, ActionOutcome.REJECTED),
        sample("test-a", {"has_key", "room_e"}, {"door_open", "room_e"}),
        sample("test-b", {"room_f"}, None, ActionOutcome.REJECTED),
    )
    result = evaluate_held_out_transitions(
        samples,
        train_environments=frozenset({"train-a", "train-b", "train-c", "train-d"}),
        test_environments=frozenset({"test-a", "test-b"}),
    )
    assert result.induced_applicability.samples == 2
    assert result.induced_applicability.accuracy == 1.0
    assert result.induced_applicability.false_applicable == 0
    assert result.induced_applicability.false_inapplicable == 0


def test_applicability_predictor_exposes_hidden_condition_errors() -> None:
    samples = (
        sample("train-a", {"has_key", "room_a"}, {"door_open", "room_a"}),
        sample("train-b", {"has_key", "room_b"}, {"door_open", "room_b"}),
        sample("train-c", {"door_jammed", "room_c"}, None, ActionOutcome.REJECTED),
        sample("train-d", {"door_jammed", "room_d"}, None, ActionOutcome.REJECTED),
        sample("test-a", {"has_key", "room_e"}, {"door_open", "room_e"}),
        sample("test-b", {"room_f"}, None, ActionOutcome.REJECTED),
        sample(
            "test-c", {"has_key", "door_jammed", "room_g"},
            None, ActionOutcome.REJECTED,
        ),
        sample(
            "test-d", {"room_h", "emergency_override"},
            {"door_open", "room_h", "emergency_override"},
        ),
    )
    result = evaluate_held_out_transitions(
        samples,
        train_environments=frozenset({"train-a", "train-b", "train-c", "train-d"}),
        test_environments=frozenset({"test-a", "test-b", "test-c", "test-d"}),
    )
    metrics = result.induced_applicability
    assert metrics.samples == 4
    assert metrics.false_applicable == 1
    assert metrics.false_inapplicable == 1
    assert metrics.accuracy == 0.5
