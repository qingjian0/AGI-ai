from agi_ai.model_induction import (
    identify_contrastive_precondition_candidates,
    induce_effects,
)
from agi_ai.observations import (
    ActionOutcome,
    ObservationKind,
    TransitionObservation,
)
from agi_ai.world_model import WorldState


def sample(
    before: set[str],
    after: set[str] | None,
    outcome: ActionOutcome = ActionOutcome.ACCEPTED,
    *,
    kind: ObservationKind = ObservationKind.DIRECT,
    confidence: float = 1.0,
) -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(before)),
        state_after=WorldState(frozenset(after)) if after is not None else None,
        action="unlock",
        outcome=outcome,
        provenance="test-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
        kind=kind,
        confidence=confidence,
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


def test_inferred_evidence_is_excluded_by_default() -> None:
    data = (
        sample({"has_key"}, {"door_open"}),
        sample(
            {"has_key"}, {"door_open", "alarm"},
            kind=ObservationKind.INFERRED, confidence=0.4,
        ),
    )
    assert induce_effects(data, "unlock").sample_count == 1
    included = induce_effects(data, "unlock", include_inferred=True)
    assert included.sample_count == 2
    assert included.variable_additions == frozenset({"alarm"})


def test_confidence_threshold_filters_low_reliability_observations() -> None:
    data = (
        sample({"has_key"}, {"door_open"}),
        sample({"has_key"}, {"door_open", "alarm"}, confidence=0.2),
    )
    result = induce_effects(data, "unlock", min_confidence=0.5)
    assert result.sample_count == 1
    assert result.variable_additions == frozenset()
