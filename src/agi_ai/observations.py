"""Validated records of observed environment transitions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from agi_ai.world_model import WorldState


class ActionOutcome(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"
    UNCERTAIN = "uncertain"


class ObservationKind(StrEnum):
    DIRECT = "direct"
    INFERRED = "inferred"


@dataclass(frozen=True, slots=True)
class TransitionObservation:
    """Evidence record; confidence describes observation reliability, not model truth."""

    state_before: WorldState
    action: str
    outcome: ActionOutcome
    provenance: str
    observed_at: str
    confidence: float = 1.0
    state_after: WorldState | None = None
    kind: ObservationKind = ObservationKind.DIRECT

    def __post_init__(self) -> None:
        if not isinstance(self.state_before, WorldState):
            raise TypeError("state_before must be a WorldState")
        if self.state_after is not None and not isinstance(self.state_after, WorldState):
            raise TypeError("state_after must be a WorldState or None")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("action must not be empty")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance must not be empty")
        if not isinstance(self.outcome, ActionOutcome):
            raise TypeError("outcome must be an ActionOutcome")
        if not isinstance(self.kind, ObservationKind):
            raise TypeError("kind must be an ObservationKind")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be a number")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(self.observed_at, str):
            raise TypeError("observed_at must be an ISO-8601 string")
        try:
            timestamp = datetime.fromisoformat(self.observed_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("observed_at must be a valid ISO-8601 timestamp") from error
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        if self.outcome is ActionOutcome.ACCEPTED and self.state_after is None:
            raise ValueError("accepted actions require state_after")
