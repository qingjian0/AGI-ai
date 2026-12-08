"""Inspectable deterministic world-transition baseline.

The simulator supports unconditional STRIPS-style effects and explicitly
conditional effects. It remains a fully observed, symbolic, deterministic model;
it is not a learned or probabilistic world model.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum

from agi_ai.belief import BeliefState, TruthValue


def _freeze_facts(values: frozenset[str], field_name: str) -> frozenset[str]:
    try:
        frozen = frozenset(values)
    except TypeError as error:
        raise ValueError(f"{field_name} must be an iterable of strings") from error
    if any(not isinstance(value, str) or not value.strip() for value in frozen):
        raise ValueError(f"{field_name} must contain non-empty strings")
    return frozen


@dataclass(frozen=True, slots=True)
class WorldState:
    """A fully observed symbolic snapshot of a toy environment."""

    facts: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "facts", _freeze_facts(self.facts, "facts"))


@dataclass(frozen=True, slots=True)
class FactCondition:
    """A positive or negative test against the pre-action state."""

    fact: str
    expected: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.fact, str) or not self.fact.strip():
            raise ValueError("condition fact must not be empty")
        if not isinstance(self.expected, bool):
            raise TypeError("condition expected must be a bool")

    def matches(self, state: WorldState) -> bool:
        return (self.fact in state.facts) is self.expected

    def evaluate_belief(self, belief: BeliefState) -> TruthValue:
        """Evaluate a guard without treating an unobserved fact as false."""
        value = belief.query(self.fact)
        if value is TruthValue.UNKNOWN:
            return TruthValue.UNKNOWN
        matches = (value is TruthValue.TRUE) is self.expected
        return TruthValue.TRUE if matches else TruthValue.FALSE


@dataclass(frozen=True, slots=True)
class ConditionalEffect:
    """Effects activated when every condition holds in the pre-action state."""

    conditions: tuple[FactCondition, ...]
    add_effects: frozenset[str] = frozenset()
    delete_effects: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        conditions = tuple(self.conditions)
        if not conditions:
            raise ValueError("conditional effect requires at least one condition")
        if any(not isinstance(item, FactCondition) for item in conditions):
            raise TypeError("conditions must contain FactCondition values")
        by_fact: dict[str, bool] = {}
        for condition in conditions:
            if condition.fact in by_fact and by_fact[condition.fact] is not condition.expected:
                raise ValueError("conditional effect has contradictory conditions")
            by_fact[condition.fact] = condition.expected
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "add_effects", _freeze_facts(self.add_effects, "add_effects"))
        object.__setattr__(
            self, "delete_effects", _freeze_facts(self.delete_effects, "delete_effects")
        )
        if self.add_effects & self.delete_effects:
            raise ValueError("a conditional fact cannot be both added and deleted")

    def applies(self, state: WorldState) -> bool:
        return all(condition.matches(state) for condition in self.conditions)

    def activation_status(self, belief: BeliefState) -> TruthValue:
        """Return TRUE/FALSE/UNKNOWN for the conjunction of guards."""
        statuses = tuple(condition.evaluate_belief(belief) for condition in self.conditions)
        if TruthValue.FALSE in statuses:
            return TruthValue.FALSE
        if all(status is TruthValue.TRUE for status in statuses):
            return TruthValue.TRUE
        return TruthValue.UNKNOWN


@dataclass(frozen=True, slots=True)
class ActionSchema:
    """A deterministic action with unconditional and conditional effects."""

    name: str
    preconditions: frozenset[str] = frozenset()
    add_effects: frozenset[str] = frozenset()
    delete_effects: frozenset[str] = frozenset()
    conditional_effects: tuple[ConditionalEffect, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("action name must not be empty")
        object.__setattr__(
            self, "preconditions", _freeze_facts(self.preconditions, "preconditions")
        )
        object.__setattr__(
            self, "add_effects", _freeze_facts(self.add_effects, "add_effects")
        )
        object.__setattr__(
            self, "delete_effects", _freeze_facts(self.delete_effects, "delete_effects")
        )
        conditional = tuple(self.conditional_effects)
        if any(not isinstance(item, ConditionalEffect) for item in conditional):
            raise TypeError("conditional_effects must contain ConditionalEffect values")
        object.__setattr__(self, "conditional_effects", conditional)
        if self.add_effects & self.delete_effects:
            raise ValueError("a fact cannot be both added and deleted")

    def applicable(self, state: WorldState) -> bool:
        """Return whether all action preconditions hold in the given state."""
        return self.preconditions <= state.facts

    def apply(self, state: WorldState) -> WorldState:
        """Apply matching effects evaluated against the original pre-action state."""
        if not self.applicable(state):
            missing = sorted(self.preconditions - state.facts)
            raise ValueError(f"action {self.name!r} missing preconditions: {missing}")

        additions = set(self.add_effects)
        deletions = set(self.delete_effects)
        for effect in self.conditional_effects:
            if effect.applies(state):
                additions.update(effect.add_effects)
                deletions.update(effect.delete_effects)
        conflicts = additions & deletions
        if conflicts:
            raise ValueError(
                f"action {self.name!r} has conflicting active effects: {sorted(conflicts)}"
            )
        return WorldState((state.facts - deletions) | additions)


def simulate(
    initial_state: WorldState,
    actions: tuple[ActionSchema, ...],
) -> tuple[WorldState, ...]:
    """Return the initial state and every subsequent state in an action trace."""
    trace = [initial_state]
    current = initial_state
    for action in actions:
        current = action.apply(current)
        trace.append(current)
    return tuple(trace)



class PlanSearchStatus(StrEnum):
    FOUND = "found"
    NO_PLAN = "no_plan"
    DEPTH_LIMIT = "depth_limit"
    EXPANSION_LIMIT = "expansion_limit"


@dataclass(frozen=True, slots=True)
class PlanSearchResult:
    status: PlanSearchStatus
    plan: tuple[ActionSchema, ...] | None
    expansions: int


def search_plan(
    initial_state: WorldState,
    actions: tuple[ActionSchema, ...],
    goal_facts: frozenset[str],
    *,
    max_depth: int = 8,
    max_expansions: int = 1_000,
) -> PlanSearchResult:
    """Run bounded BFS and distinguish proven failure from search cutoffs."""
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    if max_expansions < 1:
        raise ValueError("max_expansions must be at least 1")
    goal_facts = _freeze_facts(goal_facts, "goal_facts")
    if goal_facts <= initial_state.facts:
        return PlanSearchResult(PlanSearchStatus.FOUND, (), 0)

    queue: deque[tuple[WorldState, tuple[ActionSchema, ...]]] = deque(
        [(initial_state, ())]
    )
    visited = {initial_state.facts}
    expansions = 0
    depth_limited = False

    while queue:
        state, plan = queue.popleft()
        if len(plan) >= max_depth:
            depth_limited = True
            continue
        for action in actions:
            if not action.applicable(state):
                continue
            if expansions >= max_expansions:
                return PlanSearchResult(PlanSearchStatus.EXPANSION_LIMIT, None, expansions)
            next_state = action.apply(state)
            expansions += 1
            if next_state.facts in visited:
                continue
            next_plan = (*plan, action)
            if goal_facts <= next_state.facts:
                return PlanSearchResult(PlanSearchStatus.FOUND, next_plan, expansions)
            visited.add(next_state.facts)
            queue.append((next_state, next_plan))

    status = PlanSearchStatus.DEPTH_LIMIT if depth_limited else PlanSearchStatus.NO_PLAN
    return PlanSearchResult(status, None, expansions)


def find_plan(
    initial_state: WorldState,
    actions: tuple[ActionSchema, ...],
    goal_facts: frozenset[str],
    *,
    max_depth: int = 8,
    max_expansions: int = 1_000,
) -> tuple[ActionSchema, ...] | None:
    """Compatibility wrapper; use search_plan to inspect why no plan was found."""
    return search_plan(
        initial_state,
        actions,
        goal_facts,
        max_depth=max_depth,
        max_expansions=max_expansions,
    ).plan
