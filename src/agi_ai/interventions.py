"""Matched single-fact intervention contrasts for precondition hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation


class InterventionVerdict(StrEnum):
    SUPPORTED = "supported_in_tested_contexts"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class InterventionPair:
    """Two direct observations with identical symbolic context except one fact."""

    trial_id: str
    target_fact: str
    without_fact: TransitionObservation
    with_fact: TransitionObservation

    def __post_init__(self) -> None:
        if not self.trial_id.strip() or not self.target_fact.strip():
            raise ValueError("trial_id and target_fact must not be empty")
        if self.with_fact.action != self.without_fact.action:
            raise ValueError("paired intervention actions must match")
        if (
            self.with_fact.kind is not ObservationKind.DIRECT
            or self.without_fact.kind is not ObservationKind.DIRECT
        ):
            raise ValueError("paired interventions require direct observations")
        if self.target_fact in self.without_fact.state_before.facts:
            raise ValueError("without_fact state must omit the target fact")
        if self.target_fact not in self.with_fact.state_before.facts:
            raise ValueError("with_fact state must contain the target fact")
        if (
            self.with_fact.state_before.facts - self.without_fact.state_before.facts
            != {self.target_fact}
            or self.without_fact.state_before.facts - self.with_fact.state_before.facts
        ):
            raise ValueError("paired states must differ only by the target fact")


@dataclass(frozen=True, slots=True)
class InterventionEvidence:
    action: str
    fact: str
    paired_trials: int
    supporting_trials: int
    contradicting_trials: int
    inconclusive_trials: int
    verdict: InterventionVerdict


def evaluate_precondition_interventions(
    pairs: tuple[InterventionPair, ...],
    action: str,
    fact: str,
) -> InterventionEvidence:
    """Test whether toggling one fact changes action acceptance in matched contexts.

    Support is local to the supplied contexts. It does not establish a universal
    precondition in untested environments or partially observed states.
    """
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must not be empty")
    if not isinstance(fact, str) or not fact.strip():
        raise ValueError("fact must not be empty")
    selected = tuple(
        pair for pair in pairs
        if pair.with_fact.action == action and pair.target_fact == fact
    )
    supporting = sum(
        pair.with_fact.outcome is ActionOutcome.ACCEPTED
        and pair.without_fact.outcome is ActionOutcome.REJECTED
        for pair in selected
    )
    contradicting = sum(
        pair.with_fact.outcome is ActionOutcome.REJECTED
        and pair.without_fact.outcome is ActionOutcome.ACCEPTED
        for pair in selected
    )
    inconclusive = len(selected) - supporting - contradicting
    if contradicting:
        verdict = InterventionVerdict.CONTRADICTED
    elif selected and supporting == len(selected):
        verdict = InterventionVerdict.SUPPORTED
    else:
        verdict = InterventionVerdict.INCONCLUSIVE
    return InterventionEvidence(
        action, fact, len(selected), supporting, contradicting, inconclusive, verdict
    )
