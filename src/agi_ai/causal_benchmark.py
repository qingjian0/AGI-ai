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
