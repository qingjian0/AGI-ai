"""Inspectable deterministic world-transition baseline.

This STRIPS-like simulator uses manually supplied action schemas. It is a
baseline for testing planning and model-induction experiments, not a learned
world model and not evidence of autonomous environmental understanding.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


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
class ActionSchema:
    """A deterministic action with STRIPS-style preconditions and effects."""

    name: str
    preconditions: frozenset[str] = frozenset()
    add_effects: frozenset[str] = frozenset()
    delete_effects: frozenset[str] = frozenset()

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
        if self.add_effects & self.delete_effects:
            raise ValueError("a fact cannot be both added and deleted")

    def applicable(self, state: WorldState) -> bool:
        """Return whether all action preconditions hold in the given state."""

        return self.preconditions <= state.facts

    def apply(self, state: WorldState) -> WorldState:
        """Apply this action or raise ValueError if its preconditions do not hold."""

        if not self.applicable(state):
            missing = sorted(self.preconditions - state.facts)
            raise ValueError(f"action {self.name!r} missing preconditions: {missing}")
        return WorldState((state.facts - self.delete_effects) | self.add_effects)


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


def find_plan(
    initial_state: WorldState,
    actions: tuple[ActionSchema, ...],
    goal_facts: frozenset[str],
    *,
    max_depth: int = 8,
    max_expansions: int = 1_000,
) -> tuple[ActionSchema, ...] | None:
    """Find a shortest unit-cost plan by bounded breadth-first search.

    Returns None if no plan is found within the supplied depth/expansion budget.
    Action order determines tie-breaking. This planner assumes complete state
    observability and correct, deterministic action schemas.
    """

    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    if max_expansions < 1:
        raise ValueError("max_expansions must be at least 1")
    goal_facts = _freeze_facts(goal_facts, "goal_facts")

    if goal_facts <= initial_state.facts:
        return ()

    queue: deque[tuple[WorldState, tuple[ActionSchema, ...]]] = deque(
        [(initial_state, ())]
    )
    visited = {initial_state.facts}
    expansions = 0

    while queue and expansions < max_expansions:
        state, plan = queue.popleft()
        if len(plan) >= max_depth:
            continue

        for action in actions:
            if not action.applicable(state):
                continue
            next_state = action.apply(state)
            expansions += 1
            if next_state.facts in visited:
                continue
            next_plan = (*plan, action)
            if goal_facts <= next_state.facts:
                return next_plan
            visited.add(next_state.facts)
            queue.append((next_state, next_plan))
            if expansions >= max_expansions:
                break

    return None
