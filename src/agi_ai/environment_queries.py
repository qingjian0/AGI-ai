"""Environment-level query benchmark with partial observations.

The evaluator stores labels separately from model inputs. A predictor receives
only a GridObservation and a query, never the complete GridEnvironment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

Cell = tuple[int, int]


class QueryKind(StrEnum):
    REACHABILITY = "reachability"
    INTERVENTION = "intervention"
    COUNTERFACTUAL = "counterfactual"


@dataclass(frozen=True, slots=True)
class GridEnvironment:
    environment_id: str
    width: int
    height: int
    blocked: frozenset[Cell]
    start: Cell
    goal: Cell
    topology_family: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise ValueError("environment_id must not be empty")
        if not isinstance(self.topology_family, str) or not self.topology_family.strip():
            raise ValueError("topology_family must not be empty")
        if (
            isinstance(self.width, bool) or not isinstance(self.width, int)
            or isinstance(self.height, bool) or not isinstance(self.height, int)
        ):
            raise TypeError("grid dimensions must be integers")
        if self.width < 2 or self.height < 2:
            raise ValueError("grid dimensions must be at least 2")
        for name, cell in (("start", self.start), ("goal", self.goal)):
            if not _inside(cell, self.width, self.height):
                raise ValueError(f"{name} must be inside the grid")
        if self.start == self.goal:
            raise ValueError("start and goal must be different")
        if self.start in self.blocked or self.goal in self.blocked:
            raise ValueError("start and goal cannot be blocked")
        if any(not _inside(cell, self.width, self.height) for cell in self.blocked):
            raise ValueError("blocked cells must be inside the grid")

    def is_reachable(self, *, override: tuple[Cell, bool] | None = None) -> bool:
        """Return exact reachability; override sets one cell's blocked status."""
        blocked = set(self.blocked)
        if override is not None:
            cell, is_blocked = override
            if not _inside(cell, self.width, self.height):
                raise ValueError("intervention cell must be inside the grid")
            if cell in (self.start, self.goal):
                raise ValueError("cannot intervene on start or goal")
            if is_blocked:
                blocked.add(cell)
            else:
                blocked.discard(cell)
        queue = deque([self.start])
        visited = {self.start}
        while queue:
            x, y = queue.popleft()
            if (x, y) == self.goal:
                return True
            for neighbour in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (
                    _inside(neighbour, self.width, self.height)
                    and neighbour not in blocked
                    and neighbour not in visited
                ):
                    visited.add(neighbour)
                    queue.append(neighbour)
        return False


@dataclass(frozen=True, slots=True)
class GridObservation:
    """Partial map available to a model; unlisted cells are unknown."""

    width: int
    height: int
    start: Cell
    goal: Cell
    observed_open: frozenset[Cell]
    observed_blocked: frozenset[Cell]

    def __post_init__(self) -> None:
        if (
            isinstance(self.width, bool) or not isinstance(self.width, int)
            or isinstance(self.height, bool) or not isinstance(self.height, int)
        ):
            raise TypeError("grid dimensions must be integers")
        if self.width < 2 or self.height < 2:
            raise ValueError("grid dimensions must be at least 2")
        if self.start == self.goal:
            raise ValueError("start and goal must be different")
        for cell in self.observed_open | self.observed_blocked | {self.start, self.goal}:
            if not _inside(cell, self.width, self.height):
                raise ValueError("observed cells and endpoints must be inside the grid")
        if self.observed_open & self.observed_blocked:
            raise ValueError("a cell cannot be observed both open and blocked")
        if self.start in self.observed_blocked or self.goal in self.observed_blocked:
            raise ValueError("start and goal cannot be observed as blocked")

    @property
    def unknown_cells(self) -> frozenset[Cell]:
        all_cells = {
            (x, y) for x in range(self.width) for y in range(self.height)
        }
        return frozenset(all_cells - self.observed_open - self.observed_blocked - {self.start, self.goal})


@dataclass(frozen=True, slots=True)
class EnvironmentQuery:
    query_id: str
    kind: QueryKind
    intervention_cell: Cell | None = None
    intervention_blocked: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must not be empty")
        if not isinstance(self.kind, QueryKind):
            raise TypeError("kind must be a QueryKind")
        if self.kind is QueryKind.REACHABILITY:
            if self.intervention_cell is not None or self.intervention_blocked is not None:
                raise ValueError("reachability query cannot include an intervention")
        elif self.intervention_cell is None or not isinstance(self.intervention_blocked, bool):
            raise ValueError("intervention queries require a cell and blocked status")


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    environment_id: str
    topology_family: str
    observation: GridObservation
    query: EnvironmentQuery
    expected: bool


class QueryPredictor(Protocol):
    def __call__(self, observation: GridObservation, query: EnvironmentQuery) -> bool: ...


@dataclass(frozen=True, slots=True)
class EnvironmentSplit:
    train: tuple[BenchmarkCase, ...]
    validation: tuple[BenchmarkCase, ...]
    test: tuple[BenchmarkCase, ...]


@dataclass(frozen=True, slots=True)
class QueryMetric:
    kind: QueryKind
    count: int
    correct: int
    accuracy: float


@dataclass(frozen=True, slots=True)
class EnvironmentQueryResult:
    count: int
    correct: int
    accuracy: float
    by_kind: tuple[QueryMetric, ...]
    environment_count: int


def _inside(cell: Cell, width: int, height: int) -> bool:
    return (
        isinstance(cell, tuple)
        and len(cell) == 2
        and all(isinstance(value, int) and not isinstance(value, bool) for value in cell)
        and 0 <= cell[0] < width
        and 0 <= cell[1] < height
    )


def observe_cells(
    environment: GridEnvironment,
    visible_cells: frozenset[Cell],
) -> GridObservation:
    """Expose only selected cells and the known start/goal coordinates."""
    if any(not _inside(cell, environment.width, environment.height) for cell in visible_cells):
        raise ValueError("visible cells must be inside the grid")
    visible = visible_cells - {environment.start, environment.goal}
    observed_blocked = visible & environment.blocked
    observed_open = visible - observed_blocked
    return GridObservation(
        environment.width,
        environment.height,
        environment.start,
        environment.goal,
        frozenset(observed_open),
        frozenset(observed_blocked),
    )


def _reachable_from_observation(
    observation: GridObservation,
    *,
    override: tuple[Cell, bool] | None = None,
) -> bool:
    """Conservative baseline: unknown cells are treated as blocked."""
    blocked = set(observation.observed_blocked | observation.unknown_cells)
    if override is not None:
        cell, is_blocked = override
        if not _inside(cell, observation.width, observation.height):
            raise ValueError("intervention cell must be inside the grid")
        if cell in (observation.start, observation.goal):
            raise ValueError("cannot intervene on start or goal")
        if is_blocked:
            blocked.add(cell)
        else:
            blocked.discard(cell)
    queue = deque([observation.start])
    visited = {observation.start}
    while queue:
        x, y = queue.popleft()
        if (x, y) == observation.goal:
            return True
        for neighbour in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (
                _inside(neighbour, observation.width, observation.height)
                and neighbour not in blocked
                and neighbour not in visited
            ):
                visited.add(neighbour)
                queue.append(neighbour)
    return False


def predict_observed_only(
    observation: GridObservation,
    query: EnvironmentQuery,
) -> bool:
    """Baseline predictor using only the partial map and conservative unknowns."""
    if query.kind is QueryKind.REACHABILITY:
        return _reachable_from_observation(observation)
    assert query.intervention_cell is not None
    assert query.intervention_blocked is not None
    after = _reachable_from_observation(
        observation,
        override=(query.intervention_cell, query.intervention_blocked),
    )
    if query.kind is QueryKind.INTERVENTION:
        return after
    before = _reachable_from_observation(observation)
    return before != after


def make_benchmark_case(
    environment: GridEnvironment,
    observation: GridObservation,
    query: EnvironmentQuery,
) -> BenchmarkCase:
    """Create a labelled case; only the observation/query are model inputs."""
    if (environment.width, environment.height, environment.start, environment.goal) != (
        observation.width, observation.height, observation.start, observation.goal
    ):
        raise ValueError("observation does not belong to the supplied environment")
    if observation.observed_open & environment.blocked:
        raise ValueError("observation labels a blocked environment cell as open")
    if not observation.observed_blocked <= environment.blocked:
        raise ValueError("observation labels an open environment cell as blocked")
    if query.kind is QueryKind.REACHABILITY:
        expected = environment.is_reachable()
    else:
        assert query.intervention_cell is not None
        assert query.intervention_blocked is not None
        after = environment.is_reachable(
            override=(query.intervention_cell, query.intervention_blocked)
        )
        if query.kind is QueryKind.INTERVENTION:
            expected = after
        else:
            expected = environment.is_reachable() != after
    return BenchmarkCase(
        environment.environment_id, environment.topology_family,
        observation, query, expected,
    )


def split_cases_by_environment(
    cases: tuple[BenchmarkCase, ...],
    *,
    train_ids: frozenset[str],
    validation_ids: frozenset[str],
    test_ids: frozenset[str],
) -> EnvironmentSplit:
    """Partition cases by environment identity and reject cross-split leakage."""
    groups = (train_ids, validation_ids, test_ids)
    if any(not group for group in groups):
        raise ValueError("train, validation, and test environment sets must be non-empty")
    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):
        raise ValueError("environment identities must be disjoint across splits")
    assigned = train_ids | validation_ids | test_ids
    observed = {case.environment_id for case in cases}
    if observed != assigned:
        missing = sorted(observed - assigned)
        unused = sorted(assigned - observed)
        raise ValueError(
            f"split identities must exactly cover cases (unassigned={missing}, unused={unused})"
        )
    return EnvironmentSplit(
        tuple(case for case in cases if case.environment_id in train_ids),
        tuple(case for case in cases if case.environment_id in validation_ids),
        tuple(case for case in cases if case.environment_id in test_ids),
    )


def split_cases_by_topology_family(
    cases: tuple[BenchmarkCase, ...],
    *,
    train_families: frozenset[str],
    validation_families: frozenset[str],
    test_families: frozenset[str],
) -> EnvironmentSplit:
    """Partition by topology family, preventing related maps crossing splits."""
    groups = (train_families, validation_families, test_families)
    if any(not group for group in groups):
        raise ValueError("train, validation, and test family sets must be non-empty")
    if (
        train_families & validation_families
        or train_families & test_families
        or validation_families & test_families
    ):
        raise ValueError("topology families must be disjoint across splits")
    assigned = train_families | validation_families | test_families
    observed = {case.topology_family for case in cases}
    if observed != assigned:
        missing = sorted(observed - assigned)
        unused = sorted(assigned - observed)
        raise ValueError(
            f"family sets must exactly cover cases (unassigned={missing}, unused={unused})"
        )
    return EnvironmentSplit(
        tuple(case for case in cases if case.topology_family in train_families),
        tuple(case for case in cases if case.topology_family in validation_families),
        tuple(case for case in cases if case.topology_family in test_families),
    )


def evaluate_environment_queries(
    cases: tuple[BenchmarkCase, ...],
    predictor: QueryPredictor,
) -> EnvironmentQueryResult:
    """Score environment-held-out queries, with per-family accuracy."""
    if not cases:
        raise ValueError("at least one benchmark case is required")
    seen: set[tuple[str, str]] = set()
    counts = {kind: [0, 0] for kind in QueryKind}
    for case in cases:
        key = (case.environment_id, case.query.query_id)
        if key in seen:
            raise ValueError("duplicate environment/query identifier")
        seen.add(key)
        predicted = predictor(case.observation, case.query)
        if not isinstance(predicted, bool):
            raise TypeError("predictor must return bool")
        counts[case.query.kind][0] += 1
        counts[case.query.kind][1] += predicted == case.expected
    metrics = tuple(
        QueryMetric(kind, values[0], values[1], values[1] / values[0] if values[0] else 0.0)
        for kind, values in counts.items()
        if values[0]
    )
    correct = sum(values[1] for values in counts.values())
    total = len(cases)
    return EnvironmentQueryResult(
        total, correct, correct / total,
        metrics, len({case.environment_id for case in cases}),
    )
