from agi_ai.interventions import (
    InterventionPair,
    InterventionVerdict,
    evaluate_precondition_interventions,
)
from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.world_model import WorldState


def observation(
    facts: set[str],
    outcome: ActionOutcome,
    after: set[str] | None,
) -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(facts)),
        state_after=WorldState(frozenset(after)) if after is not None else None,
        action="unlock",
        outcome=outcome,
        provenance="controlled-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
    )


def test_matched_intervention_supports_local_precondition() -> None:
    pairs = (
        InterventionPair(
            "trial-1", "has_key",
            observation({"door_jammed"}, ActionOutcome.REJECTED, None),
            observation(
                {"door_jammed", "has_key"}, ActionOutcome.ACCEPTED,
                {"door_jammed", "door_open"},
            ),
        ),
        InterventionPair(
            "trial-2", "has_key",
            observation({"room_b"}, ActionOutcome.REJECTED, None),
            observation({"room_b", "has_key"}, ActionOutcome.ACCEPTED, {"room_b", "door_open"}),
        ),
    )
    result = evaluate_precondition_interventions(pairs, "unlock", "has_key")
    assert result.paired_trials == 2
    assert result.supporting_trials == 2
    assert result.verdict is InterventionVerdict.SUPPORTED


def test_matched_intervention_can_falsify_candidate() -> None:
    pair = InterventionPair(
        "trial-1", "has_key",
        observation({"room_a"}, ActionOutcome.ACCEPTED, {"room_a", "door_open"}),
        observation({"room_a", "has_key"}, ActionOutcome.REJECTED, None),
    )
    result = evaluate_precondition_interventions((pair,), "unlock", "has_key")
    assert result.contradicting_trials == 1
    assert result.verdict is InterventionVerdict.CONTRADICTED


def test_intervention_rejects_pairs_with_other_state_differences() -> None:
    without = observation({"room_a"}, ActionOutcome.REJECTED, None)
    with_fact = observation({"room_b", "has_key"}, ActionOutcome.ACCEPTED, {"door_open"})
    try:
        InterventionPair("bad-pair", "has_key", without, with_fact)
    except ValueError as error:
        assert "differ only" in str(error)
    else:
        raise AssertionError("confounded pair should be rejected")
