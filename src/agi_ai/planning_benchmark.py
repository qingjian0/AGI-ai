"""Held-out planning utility benchmark for experience-induced action schemas."""
from __future__ import annotations

from dataclasses import dataclass

from agi_ai.model_induction import (
    identify_contrastive_precondition_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation
from agi_ai.world_model import (
    ActionSchema,
    PlanSearchStatus,
    WorldState,
    search_plan,
    simulate,
)


@dataclass(frozen=True, slots=True)
class PlanningTask:
    """A held-out task with a ground-truth simulator used only for validation."""

    environment_id: str
    initial_state: WorldState
    goal_facts: frozenset[str]
    ground_truth_actions: tuple[ActionSchema, ...]
    max_depth: int = 8
    max_expansions: int = 1_000

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise ValueError("environment_id must not be empty")
        if not isinstance(self.initial_state, WorldState):
            raise TypeError("initial_state must be a WorldState")
        normalized_goal = frozenset(self.goal_facts)
        if any(not isinstance(fact, str) or not fact.strip() for fact in normalized_goal):
            raise ValueError("goal_facts must contain non-empty strings")
        object.__setattr__(self, "goal_facts", normalized_goal)
        names = [action.name for action in self.ground_truth_actions]
        if len(names) != len(set(names)):
            raise ValueError("ground-truth action names must be unique")
        if self.max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if self.max_expansions < 1:
            raise ValueError("max_expansions must be at least 1")


@dataclass(frozen=True, slots=True)
class PlanningBenchmarkResult:
    tasks: int
    oracle_solved: int
    oracle_proven_no_plan: int
    oracle_depth_limited: int
    oracle_expansion_limited: int
    induced_plans_found: int
    induced_proven_no_plan: int
    induced_depth_limited: int
    induced_expansion_limited: int
    induced_executable_successes: int
    reactive_successes: int
    invalid_induced_plans: int
    mean_induced_plan_length: float


def _induce_action_schemas(
    observations: tuple[TransitionObservation, ...],
) -> tuple[ActionSchema, ...]:
    action_names = sorted({
        item.action for item in observations
        if item.outcome is ActionOutcome.ACCEPTED
        and item.state_after is not None
        and item.kind is ObservationKind.DIRECT
    })
    schemas: list[ActionSchema] = []
    for name in action_names:
        effects = induce_effects(observations, name)
        if effects.sample_count == 0:
            continue
        preconditions = identify_contrastive_precondition_candidates(
            observations, name
        )
        schemas.append(
            ActionSchema(
                name=name,
                preconditions=frozenset(item.fact for item in preconditions),
                add_effects=effects.invariant_additions,
                delete_effects=effects.invariant_deletions,
            )
        )
    return tuple(schemas)


def _execute_candidate_plan(
    initial_state: WorldState,
    plan: tuple[ActionSchema, ...] | None,
    ground_truth_actions: tuple[ActionSchema, ...],
    goal_facts: frozenset[str],
) -> bool:
    if plan is None:
        return False
    oracle_by_name = {action.name: action for action in ground_truth_actions}
    try:
        executable = tuple(oracle_by_name[action.name] for action in plan)
        final_state = simulate(initial_state, executable)[-1]
    except (KeyError, ValueError):
        return False
    return goal_facts <= final_state.facts


def _reactive_greedy_plan(
    initial_state: WorldState,
    learned_actions: tuple[ActionSchema, ...],
    goal_facts: frozenset[str],
    *,
    max_depth: int,
) -> tuple[ActionSchema, ...] | None:
    """One-step goal-progress baseline using exactly the induced action model."""
    current = initial_state
    plan: list[ActionSchema] = []
    visited = {current.facts}
    for _ in range(max_depth):
        if goal_facts <= current.facts:
            return tuple(plan)
        candidates: list[tuple[int, int, ActionSchema, WorldState]] = []
        for index, action in enumerate(learned_actions):
            if not action.applicable(current):
                continue
            next_state = action.apply(current)
            if next_state.facts in visited:
                continue
            gain = len((next_state.facts - current.facts) & goal_facts)
            if gain > 0:
                candidates.append((gain, -index, action, next_state))
        if not candidates:
            return None
        _, _, action, current = max(candidates, key=lambda item: (item[0], item[1]))
        plan.append(action)
        visited.add(current.facts)
    return tuple(plan) if goal_facts <= current.facts else None


def evaluate_held_out_planning(
    training_samples: tuple[tuple[str, TransitionObservation], ...],
    tasks: tuple[PlanningTask, ...],
    *,
    train_environments: frozenset[str],
    test_environments: frozenset[str],
) -> PlanningBenchmarkResult:
    """Compare induced planning, fair reactive control, and oracle search.

    Both learned strategies use the same experience-induced action schemas.
    Ground-truth schemas are used only for oracle search and post-hoc execution
    validation. Search cutoffs are reported separately from proven no-plan cases.
    """
    if not train_environments or not test_environments:
        raise ValueError("train and test environment sets must be non-empty")
    if train_environments & test_environments:
        raise ValueError("train and test environments must be disjoint")
    observed_train = {environment_id for environment_id, _ in training_samples}
    observed_test = {task.environment_id for task in tasks}
    if observed_train != set(train_environments):
        raise ValueError("training observations must cover exactly the train environments")
    if not observed_test or not observed_test <= test_environments:
        raise ValueError("tasks must belong to the declared test environments")
    if test_environments - observed_test:
        raise ValueError("every declared test environment must contain a task")

    observations = tuple(
        observation for _, observation in training_samples
        if observation.kind is ObservationKind.DIRECT
    )
    induced_actions = _induce_action_schemas(observations)

    oracle_solved = oracle_no_plan = oracle_depth = oracle_expansion = 0
    induced_found = induced_no_plan = induced_depth = induced_expansion = 0
    induced_successes = reactive_successes = invalid_induced = 0
    plan_lengths: list[int] = []

    for task in tasks:
        oracle_search = search_plan(
            task.initial_state,
            task.ground_truth_actions,
            task.goal_facts,
            max_depth=task.max_depth,
            max_expansions=task.max_expansions,
        )
        if oracle_search.status is PlanSearchStatus.FOUND:
            oracle_solved += 1
        elif oracle_search.status is PlanSearchStatus.NO_PLAN:
            oracle_no_plan += 1
        elif oracle_search.status is PlanSearchStatus.DEPTH_LIMIT:
            oracle_depth += 1
        else:
            oracle_expansion += 1

        induced_search = search_plan(
            task.initial_state,
            induced_actions,
            task.goal_facts,
            max_depth=task.max_depth,
            max_expansions=task.max_expansions,
        )
        induced_plan = induced_search.plan
        if induced_search.status is PlanSearchStatus.NO_PLAN:
            induced_no_plan += 1
        elif induced_search.status is PlanSearchStatus.DEPTH_LIMIT:
            induced_depth += 1
        elif induced_search.status is PlanSearchStatus.EXPANSION_LIMIT:
            induced_expansion += 1

        if induced_plan is not None:
            induced_found += 1
            plan_lengths.append(len(induced_plan))
            if _execute_candidate_plan(
                task.initial_state,
                induced_plan,
                task.ground_truth_actions,
                task.goal_facts,
            ):
                induced_successes += 1
            else:
                invalid_induced += 1

        reactive_plan = _reactive_greedy_plan(
            task.initial_state,
            induced_actions,
            task.goal_facts,
            max_depth=task.max_depth,
        )
        if _execute_candidate_plan(
            task.initial_state,
            reactive_plan,
            task.ground_truth_actions,
            task.goal_facts,
        ):
            reactive_successes += 1

    mean_length = sum(plan_lengths) / len(plan_lengths) if plan_lengths else 0.0
    return PlanningBenchmarkResult(
        tasks=len(tasks),
        oracle_solved=oracle_solved,
        oracle_proven_no_plan=oracle_no_plan,
        oracle_depth_limited=oracle_depth,
        oracle_expansion_limited=oracle_expansion,
        induced_plans_found=induced_found,
        induced_proven_no_plan=induced_no_plan,
        induced_depth_limited=induced_depth,
        induced_expansion_limited=induced_expansion,
        induced_executable_successes=induced_successes,
        reactive_successes=reactive_successes,
        invalid_induced_plans=invalid_induced,
        mean_induced_plan_length=mean_length,
    )
