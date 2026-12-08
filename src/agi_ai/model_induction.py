"""Conservative symbolic effect induction from observed transitions."""
from __future__ import annotations

from dataclasses import dataclass

from agi_ai.observations import (
    ActionOutcome,
    ObservationKind,
    TransitionObservation,
)
from agi_ai.world_model import FactCondition


@dataclass(frozen=True, slots=True)
class EffectInduction:
    action: str
    sample_count: int
    invariant_additions: frozenset[str]
    invariant_deletions: frozenset[str]
    variable_additions: frozenset[str]
    variable_deletions: frozenset[str]


@dataclass(frozen=True, slots=True)
class PreconditionsEvidence:
    """Contrastive candidate evidence, not a causally established precondition."""

    fact: str
    positive_support: int
    negative_support: int


@dataclass(frozen=True, slots=True)
class ConditionalEffectCandidate:
    """Single-literal observational guard hypothesis, not a causal conclusion."""

    action: str
    effect_kind: str
    effect_fact: str
    condition: FactCondition
    effect_present_support: int
    effect_absent_support: int


def _eligible_observations(
    observations: tuple[TransitionObservation, ...],
    action: str,
    min_confidence: float,
    include_inferred: bool,
) -> tuple[TransitionObservation, ...]:
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must not be empty")
    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, (int, float))
        or not 0.0 <= min_confidence <= 1.0
    ):
        raise ValueError("min_confidence must be between 0 and 1")
    return tuple(
        item for item in observations
        if item.action == action
        and item.confidence >= min_confidence
        and (include_inferred or item.kind is ObservationKind.DIRECT)
    )


def induce_effects(
    observations: tuple[TransitionObservation, ...],
    action: str,
    *,
    min_confidence: float = 0.0,
    include_inferred: bool = False,
) -> EffectInduction:
    """Intersect accepted action deltas; inferred evidence is excluded by default."""
    eligible = _eligible_observations(
        observations, action, min_confidence, include_inferred
    )
    samples = tuple(
        item for item in eligible
        if item.outcome is ActionOutcome.ACCEPTED and item.state_after is not None
    )
    if not samples:
        return EffectInduction(action, 0, frozenset(), frozenset(), frozenset(), frozenset())

    additions = tuple(item.state_after.facts - item.state_before.facts for item in samples)
    deletions = tuple(item.state_before.facts - item.state_after.facts for item in samples)
    all_additions = frozenset().union(*additions)
    all_deletions = frozenset().union(*deletions)
    invariant_additions = frozenset.intersection(*additions)
    invariant_deletions = frozenset.intersection(*deletions)
    return EffectInduction(
        action=action,
        sample_count=len(samples),
        invariant_additions=invariant_additions,
        invariant_deletions=invariant_deletions,
        variable_additions=all_additions - invariant_additions,
        variable_deletions=all_deletions - invariant_deletions,
    )


def identify_contrastive_precondition_candidates(
    observations: tuple[TransitionObservation, ...],
    action: str,
    *,
    min_confidence: float = 0.0,
    include_inferred: bool = False,
) -> tuple[PreconditionsEvidence, ...]:
    """Find facts in every positive context and absent from every rejected context.

    Rejections can have other causes, and hidden/confounded variables can create
    the same pattern. The result is a candidate list, never a causal assertion.
    """
    eligible = _eligible_observations(
        observations, action, min_confidence, include_inferred
    )
    positives = tuple(
        item for item in eligible if item.outcome is ActionOutcome.ACCEPTED
    )
    negatives = tuple(
        item for item in eligible if item.outcome is ActionOutcome.REJECTED
    )
    if not positives or not negatives:
        return ()

    common_positive_facts = frozenset.intersection(
        *(item.state_before.facts for item in positives)
    )
    rejected_union = frozenset().union(*(item.state_before.facts for item in negatives))
    candidates = common_positive_facts - rejected_union
    return tuple(
        PreconditionsEvidence(fact, len(positives), len(negatives))
        for fact in sorted(candidates)
    )


def induce_conditional_effect_candidates(
    observations: tuple[TransitionObservation, ...],
    action: str,
    *,
    min_confidence: float = 0.0,
) -> tuple[ConditionalEffectCandidate, ...]:
    """Find perfectly separating single-fact guards for variable action effects.

    Only accepted direct transitions are used. For each effect that appears in
    some but not all examples, a positive or negative pre-state fact is returned
    when it perfectly separates effect-present from effect-absent examples.
    These are observational hypotheses: confounding and correlated features are
    not resolved without interventions and held-out evaluation.
    """
    samples = tuple(
        item for item in _eligible_observations(
            observations, action, min_confidence, include_inferred=False
        )
        if item.outcome is ActionOutcome.ACCEPTED and item.state_after is not None
    )
    if len(samples) < 2:
        return ()

    before_facts = frozenset().union(*(item.state_before.facts for item in samples))
    candidates: list[ConditionalEffectCandidate] = []
    for effect_kind in ("add", "delete"):
        deltas = tuple(
            (item.state_after.facts - item.state_before.facts)
            if effect_kind == "add"
            else (item.state_before.facts - item.state_after.facts)
            for item in samples
        )
        effect_facts = frozenset().union(*deltas)
        for effect_fact in sorted(effect_facts):
            present = tuple(
                item for item, delta in zip(samples, deltas, strict=True)
                if effect_fact in delta
            )
            absent = tuple(
                item for item, delta in zip(samples, deltas, strict=True)
                if effect_fact not in delta
            )
            if not present or not absent:
                continue
            for fact in sorted(before_facts):
                if all(fact in item.state_before.facts for item in present) and all(
                    fact not in item.state_before.facts for item in absent
                ):
                    candidates.append(
                        ConditionalEffectCandidate(
                            action, effect_kind, effect_fact,
                            FactCondition(fact, True), len(present), len(absent)
                        )
                    )
                if all(fact not in item.state_before.facts for item in present) and all(
                    fact in item.state_before.facts for item in absent
                ):
                    candidates.append(
                        ConditionalEffectCandidate(
                            action, effect_kind, effect_fact,
                            FactCondition(fact, False), len(present), len(absent)
                        )
                    )
    return tuple(candidates)
