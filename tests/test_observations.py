import pytest

from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation
from agi_ai.world_model import WorldState


def observation(**overrides: object) -> TransitionObservation:
    values: dict[str, object] = {
        "state_before": WorldState(frozenset({"ready"})),
        "action": "open",
        "outcome": ActionOutcome.ACCEPTED,
        "provenance": "simulator:fixture-1",
        "observed_at": "2026-12-08T02:00:00Z",
        "state_after": WorldState(frozenset({"open"})),
    }
    values.update(overrides)
    return TransitionObservation(**values)  # type: ignore[arg-type]


def test_observation_preserves_provenance_and_confidence() -> None:
    item = observation(confidence=0.7, kind=ObservationKind.INFERRED)
    assert item.provenance == "simulator:fixture-1"
    assert item.confidence == 0.7
    assert item.kind is ObservationKind.INFERRED


def test_rejected_action_can_have_no_terminal_state() -> None:
    item = observation(outcome=ActionOutcome.REJECTED, state_after=None)
    assert item.state_after is None


@pytest.mark.parametrize("confidence", [-0.1, 1.1, True])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        observation(confidence=confidence)


def test_accepted_action_requires_terminal_state() -> None:
    with pytest.raises(ValueError, match="require state_after"):
        observation(state_after=None)


def test_timestamp_must_be_timezone_aware() -> None:
    with pytest.raises(ValueError, match="include a timezone"):
        observation(observed_at="2026-12-08T02:00:00")
