from agi_ai.model_induction import induce_conditional_effect_candidates
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def sample(
    before: set[str],
    after: set[str],
    *,
    confidence: float = 1.0,
) -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(before)),
        state_after=WorldState(frozenset(after)),
        action="activate",
        outcome=ActionOutcome.ACCEPTED,
        provenance="conditional-induction-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
        confidence=confidence,
    )


def test_induces_single_literal_guard_for_variable_add_effect() -> None:
    observations = (
        sample({"power", "room_a"}, {"power", "room_a", "active"}),
        sample({"power", "room_b"}, {"power", "room_b", "active"}),
        sample({"room_a"}, {"room_a"}),
        sample({"room_b"}, {"room_b"}),
    )
    candidates = induce_conditional_effect_candidates(observations, "activate")
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.effect_kind == "add"
    assert candidate.effect_fact == "active"
    assert candidate.condition.fact == "power"
    assert candidate.condition.expected is True
    assert candidate.effect_present_support == 2
    assert candidate.effect_absent_support == 2


def test_candidate_requires_both_effect_present_and_absent_examples() -> None:
    observations = (
        sample({"power"}, {"power", "active"}),
        sample({"power", "room"}, {"power", "room", "active"}),
    )
    assert induce_conditional_effect_candidates(observations, "activate") == ()


def test_inferred_observations_are_not_used_to_induce_guards() -> None:
    from agi_ai.observations import ObservationKind

    direct = sample({"room"}, {"room"})
    inferred = TransitionObservation(
        state_before=WorldState(frozenset({"power", "room"})),
        state_after=WorldState(frozenset({"power", "room", "active"})),
        action="activate",
        outcome=ActionOutcome.ACCEPTED,
        provenance="model-inferred",
        observed_at="2026-12-08T02:00:00+00:00",
        kind=ObservationKind.INFERRED,
    )
    assert induce_conditional_effect_candidates(
        (direct, inferred), "activate"
    ) == ()
