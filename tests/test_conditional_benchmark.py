from agi_ai.benchmark import EnvironmentSample
from agi_ai.conditional_benchmark import evaluate_conditional_effect_generalization
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def sample(before: set[str], after: set[str], action: str = "activate") -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(before)),
        state_after=WorldState(frozenset(after)),
        action=action,
        outcome=ActionOutcome.ACCEPTED,
        provenance="conditional-benchmark-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
    )


def test_conditional_effect_generalizes_to_held_out_environment() -> None:
    samples = (
        EnvironmentSample("train-a", sample({"power", "room_a"}, {"power", "room_a", "active"})),
        EnvironmentSample("train-b", sample({"power", "room_b"}, {"power", "room_b", "active"})),
        EnvironmentSample("train-a", sample({"room_a"}, {"room_a"})),
        EnvironmentSample("train-b", sample({"room_b"}, {"room_b"})),
        EnvironmentSample("test-c", sample({"power", "room_c"}, {"power", "room_c", "active"})),
        EnvironmentSample("test-c", sample({"room_d"}, {"room_d"})),
    )
    result = evaluate_conditional_effect_generalization(
        samples,
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-c"}),
    )
    assert result.candidate_count == 1
    assert result.invalid_predictions == 0
    assert result.conditional.exact_state_accuracy == 1.0
    assert result.invariant_only.exact_state_accuracy < 1.0


def test_held_out_hidden_confounder_falsifies_observational_guard() -> None:
    samples = (
        EnvironmentSample("train-a", sample({"power", "room_a"}, {"power", "room_a", "active"})),
        EnvironmentSample("train-b", sample({"power", "room_b"}, {"power", "room_b", "active"})),
        EnvironmentSample("train-a", sample({"room_a"}, {"room_a"})),
        EnvironmentSample("train-b", sample({"room_b"}, {"room_b"})),
        # In this environment, an unobserved interlock blocks activation.
        EnvironmentSample("test-c", sample({"power", "blocked"}, {"power", "blocked"})),
    )
    result = evaluate_conditional_effect_generalization(
        samples,
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-c"}),
    )
    assert result.conditional.false_positive_facts == 1
    assert result.invariant_only.false_positive_facts == 0


def test_conditional_benchmark_rejects_environment_leakage() -> None:
    samples = (
        EnvironmentSample("train-a", sample({"power"}, {"power", "active"})),
        EnvironmentSample("test-a", sample({"power"}, {"power", "active"})),
    )
    try:
        evaluate_conditional_effect_generalization(
            samples,
            train_environments=frozenset({"train-a"}),
            test_environments=frozenset({"train-a", "test-a"}),
        )
    except ValueError as error:
        assert "disjoint" in str(error)
    else:
        raise AssertionError("overlapping environments must be rejected")
