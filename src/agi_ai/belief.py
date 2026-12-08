"""Three-valued symbolic beliefs that distinguish false from unobserved."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TruthValue(StrEnum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


def _facts(values: frozenset[str], field_name: str) -> frozenset[str]:
    try:
        frozen = frozenset(values)
    except TypeError as error:
        raise ValueError(f"{field_name} must be an iterable of strings") from error
    if any(not isinstance(item, str) or not item.strip() for item in frozen):
        raise ValueError(f"{field_name} must contain non-empty strings")
    return frozen


@dataclass(frozen=True, slots=True)
class BeliefState:
    """Known-true and known-false facts; all unlisted facts are unknown."""

    known_true: frozenset[str] = frozenset()
    known_false: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "known_true", _facts(self.known_true, "known_true"))
        object.__setattr__(self, "known_false", _facts(self.known_false, "known_false"))
        if self.known_true & self.known_false:
            raise ValueError("a fact cannot be both known true and known false")

    def query(self, fact: str) -> TruthValue:
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("fact must not be empty")
        if fact in self.known_true:
            return TruthValue.TRUE
        if fact in self.known_false:
            return TruthValue.FALSE
        return TruthValue.UNKNOWN

    def observe(self, fact: str, value: bool | None) -> BeliefState:
        """Return a new belief state after a direct observation.

        Passing None explicitly withdraws prior knowledge and returns the fact
        to the unknown state; it does not assert that the fact is false.
        """
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("fact must not be empty")
        if value is not None and not isinstance(value, bool):
            raise TypeError("observed value must be bool or None")
        true_facts = self.known_true - {fact}
        false_facts = self.known_false - {fact}
        if value is True:
            true_facts = true_facts | {fact}
        elif value is False:
            false_facts = false_facts | {fact}
        return BeliefState(true_facts, false_facts)
