"""Small causal-identifiability fixtures for E024.

These deterministic fixtures separate observational association from
interventional effects. They are evaluators, not causal learners.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CausalRecord:
    """Binary X/Y record; intervention_target=None denotes passive observation."""

    x: bool
    y: bool
    intervention_target: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.x, bool) or not isinstance(self.y, bool):
            raise TypeError("x and y must be bool values")
        if self.intervention_target is not None:
            if not isinstance(self.intervention_target, bool):
                raise TypeError("intervention_target must be bool or None")
            if self.x is not self.intervention_target:
                raise ValueError("observed x must equal the assigned intervention value")


@dataclass(frozen=True, slots=True)
class CausalDataset:
    """Passive and randomized-intervention records from one causal mechanism."""

    observational: tuple[CausalRecord, ...]
    interventions: tuple[CausalRecord, ...]

    def __post_init__(self) -> None:
        observational = tuple(self.observational)
        interventions = tuple(self.interventions)
        if not observational or not interventions:
            raise ValueError("both observational and intervention records are required")
        if any(item.intervention_target is not None for item in observational):
            raise ValueError("observational records cannot contain intervention labels")
        if any(item.intervention_target is None for item in interventions):
            raise ValueError("intervention records must contain assignment labels")
        object.__setattr__(self, "observational", observational)
        object.__setattr__(self, "interventions", interventions)


def _risk_difference(records: tuple[CausalRecord, ...], *, intervention: bool) -> float:
    groups: dict[bool, list[bool]] = {False: [], True: []}
    for item in records:
        if intervention:
            if item.intervention_target is None:
                continue
            group = item.intervention_target
        else:
            if item.intervention_target is not None:
                continue
            group = item.x
        groups[group].append(item.y)
    if not groups[False] or not groups[True]:
        raise ValueError("both comparison groups must contain observations")
    risk_zero = sum(groups[False]) / len(groups[False])
    risk_one = sum(groups[True]) / len(groups[True])
    return risk_one - risk_zero


def observational_association(dataset: CausalDataset) -> float:
    """Estimate P(Y=1|X=1) - P(Y=1|X=0) from passive records."""
    return _risk_difference(dataset.observational, intervention=False)


def interventional_effect(dataset: CausalDataset) -> float:
    """Estimate P(Y=1|do(X=1)) - P(Y=1|do(X=0)) from assigned interventions."""
    return _risk_difference(dataset.interventions, intervention=True)


def make_observationally_equivalent_pair(
    *, repeats: int = 1,
) -> tuple[CausalDataset, CausalDataset]:
    """Return direct-effect and hidden-confounder worlds with identical passive data.

    In both worlds the passive observations satisfy X=Y, so their observational
    distributions are identical. In the direct-effect world, do(X) changes Y.
    In the confounded world, a hidden binary U causes both X and Y, so do(X)
    leaves Y unchanged. Interventions are balanced over assigned X and U.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    observational = tuple(
        CausalRecord(x=u, y=u)
        for _ in range(repeats)
        for u in (False, True)
    )
    direct_interventions = tuple(
        CausalRecord(x=assigned_x, y=assigned_x, intervention_target=assigned_x)
        for _ in range(repeats)
        for assigned_x in (False, True)
        for _u in (False, True)
    )
    confounded_interventions = tuple(
        CausalRecord(x=assigned_x, y=u, intervention_target=assigned_x)
        for _ in range(repeats)
        for assigned_x in (False, True)
        for u in (False, True)
    )
    return (
        CausalDataset(observational, direct_interventions),
        CausalDataset(observational, confounded_interventions),
    )


@dataclass(frozen=True, slots=True)
class SelectionRecord:
    """Population record with a collider-like selection indicator."""

    x: bool
    y: bool
    selected: bool

    def __post_init__(self) -> None:
        if any(not isinstance(value, bool) for value in (self.x, self.y, self.selected)):
            raise TypeError("x, y, and selected must be bool values")


@dataclass(frozen=True, slots=True)
class SelectionBiasDataset:
    records: tuple[SelectionRecord, ...]

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not records:
            raise ValueError("selection-bias dataset cannot be empty")
        object.__setattr__(self, "records", records)


def selection_association(
    dataset: SelectionBiasDataset, *, selected_only: bool = False
) -> float:
    """Return the X/Y risk difference, optionally conditioning on selection."""
    records = tuple(
        item for item in dataset.records if item.selected or not selected_only
    )
    groups: dict[bool, list[bool]] = {False: [], True: []}
    for item in records:
        groups[item.x].append(item.y)
    if not groups[False] or not groups[True]:
        raise ValueError("both X groups must remain after selection")
    return (
        sum(groups[True]) / len(groups[True])
        - sum(groups[False]) / len(groups[False])
    )


def make_selection_bias_dataset(*, repeats: int = 1) -> SelectionBiasDataset:
    """Create independent population X,Y whose selected subset is perfectly associated.

    X and Y are independently and uniformly assigned. Selection retains only
    records where X equals Y, making conditioning on the collider-like
    selection variable create a spurious positive association.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    return SelectionBiasDataset(
        tuple(
            SelectionRecord(x=x, y=y, selected=(x is y))
            for _ in range(repeats)
            for x in (False, True)
            for y in (False, True)
        )
    )


@dataclass(frozen=True, slots=True)
class PolicyOutcome:
    """Outcome observed for a binary action."""

    action: bool
    outcome: bool

    def __post_init__(self) -> None:
        if not isinstance(self.action, bool) or not isinstance(self.outcome, bool):
            raise TypeError("action and outcome must be bool values")


@dataclass(frozen=True, slots=True)
class PolicyCausalDataset:
    """Behavior-policy records and randomized action interventions."""

    behavior: tuple[PolicyOutcome, ...]
    interventions: tuple[PolicyOutcome, ...]

    def __post_init__(self) -> None:
        behavior = tuple(self.behavior)
        interventions = tuple(self.interventions)
        if not behavior or not interventions:
            raise ValueError("behavior and intervention records are required")
        if any(item.action for item in behavior):
            raise ValueError("behavior policy in this fixture must choose action=False")
        if {item.action for item in interventions} != {False, True}:
            raise ValueError("interventions must cover both actions")
        object.__setattr__(self, "behavior", behavior)
        object.__setattr__(self, "interventions", interventions)


def behavior_policy_value(dataset: PolicyCausalDataset) -> float:
    """Mean outcome under the observed behavior policy."""
    return sum(item.outcome for item in dataset.behavior) / len(dataset.behavior)


def interventional_action_effect(dataset: PolicyCausalDataset) -> float:
    """Difference in mean outcome under do(action=True) vs do(action=False)."""
    groups = {
        action: [item.outcome for item in dataset.interventions if item.action is action]
        for action in (False, True)
    }
    return (
        sum(groups[True]) / len(groups[True])
        - sum(groups[False]) / len(groups[False])
    )


def make_policy_equivalent_pair(
    *, repeats: int = 1
) -> tuple[PolicyCausalDataset, PolicyCausalDataset]:
    """Return equal behavior-policy value but different action intervention effects."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    behavior = tuple(
        PolicyOutcome(action=False, outcome=False) for _ in range(repeats)
    )
    causal = tuple(
        PolicyOutcome(action=action, outcome=action)
        for _ in range(repeats)
        for action in (False, True)
    )
    noncausal = tuple(
        PolicyOutcome(action=action, outcome=False)
        for _ in range(repeats)
        for action in (False, True)
    )
    return (
        PolicyCausalDataset(behavior, causal),
        PolicyCausalDataset(behavior, noncausal),
    )
