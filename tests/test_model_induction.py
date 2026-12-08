from agi_ai.model_induction import (
    identify_contrastive_precondition_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def sample(
    before: set[str],
    after: set[str] | None,
    outcome: ActionOutcome = ActionOutcome.ACCEPTED,
) -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(before)),
        state_after=WorldState(frozenset(after)) if after is not None else None,
        action="unlock",
        outcome=outcome,
        provenance="test-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
    )


def test_effect_induction_finds_only_invariant_effects() -> None:
    data = (
        sample({"has_key", "room_a"}, {"door_open", "room_a"}),
        sample({"has_key", "room_b"}, {"door_open", "room_b", "alarm"}),
    )
    result = induce_effects(data, "unlock")
    assert result.sample_count == 2
    assert result.invariant_additions == frozenset({"door_open"})
    assert result.invariant_deletions == frozenset({"has_key"})
    assert result.variable_additions == frozenset({"alarm"})


def test_positive_examples_alone_cannot_identify_preconditions() -> None:
    data = (
        sample({"has_key", "sunny"}, {"door_open", "sunny"}),
        sample({"has_key", "rainy"}, {"door_open", "rainy"}),
    )
    assert identify_contrastive_precondition_candidates(data, "unlock") == ()


def test_negative_contexts_produce_candidates_not_causal_claims() -> None:
    data = (
        sample({"has_key", "sunny"}, {"door_open", "sunny"}),
        sample({"has_key", "rainy"}, {"door_open", "rainy"}),
        sample({"door_jammed"}, None, ActionOutcome.REJECTED),
        sample({"door_jammed", "dark"}, None, ActionOutcome.REJECTED),
    )
    candidates = identify_contrastive_precondition_candidates(data, "unlock")
    assert [item.fact for item in candidates] == ["has_key"]
    assert candidates[0].positive_support == 2
    assert candidates[0].negative_support == 2


def test_effect_induction_ignores_rejected_attempts() -> None:
    data = (
        sample({"has_key"}, {"door_open"}),
        sample({"door_jammed"}, None, ActionOutcome.REJECTED),
    )
    result = induce_effects(data, "unlock")
    assert result.sample_count == 1
    assert result.invariant_additions == frozenset({"door_open"})
