from agi_ai.observations import ActionOutcome, TransitionObservation
from agi_ai.planning_benchmark import PlanningTask, evaluate_held_out_planning
from agi_ai.world_model import ActionSchema, WorldState


def observation(
    before: set[str],
    after: set[str] | None,
    outcome: ActionOutcome,
    action: str,
) -> TransitionObservation:
    return TransitionObservation(
        state_before=WorldState(frozenset(before)),
        state_after=WorldState(frozenset(after)) if after is not None else None,
        action=action,
        outcome=outcome,
        provenance="planning-fixture",
        observed_at="2026-12-08T02:00:00+00:00",
    )


def training_data() -> tuple[tuple[str, TransitionObservation], ...]:
    return (
        ("train-a", observation({"room_a"}, {"room_a", "has_key"},
                                ActionOutcome.ACCEPTED, "take_key")),
        ("train-b", observation({"room_b"}, {"room_b", "has_key"},
                                ActionOutcome.ACCEPTED, "take_key")),
        ("train-a", observation({"room_a", "has_key"}, {"room_a", "door_open"},
                                ActionOutcome.ACCEPTED, "unlock")),
        ("train-b", observation({"room_b", "has_key"}, {"room_b", "door_open"},
                                ActionOutcome.ACCEPTED, "unlock")),
        ("train-a", observation({"room_a"}, None, ActionOutcome.REJECTED, "unlock")),
        ("train-b", observation({"room_b"}, None, ActionOutcome.REJECTED, "unlock")),
    )


def test_induced_planner_solves_held_out_setup_then_goal_task() -> None:
    actions = (
        ActionSchema("take_key", add_effects=frozenset({"has_key"})),
        ActionSchema(
            "unlock",
            preconditions=frozenset({"has_key"}),
            add_effects=frozenset({"door_open"}),
        ),
        # This oracle-only shortcut is deliberately absent from training.
        ActionSchema("secret_shortcut", add_effects=frozenset({"door_open"})),
    )
    task = PlanningTask(
        environment_id="test-a",
        initial_state=WorldState(frozenset({"room_c"})),
        goal_facts=frozenset({"door_open"}),
        ground_truth_actions=actions,
    )
    result = evaluate_held_out_planning(
        training_data(),
        (task,),
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-a"}),
    )
    assert result.oracle_solved == 1
    assert result.induced_plans_found == 1
    assert result.induced_executable_successes == 1
    # Reactive baseline must not exploit the oracle-only shortcut.
    assert result.reactive_successes == 0
    assert result.invalid_induced_plans == 0
    assert result.mean_induced_plan_length == 2.0


def test_planning_benchmark_catches_overgeneralized_action_preconditions() -> None:
    actions = (
        ActionSchema(
            "unlock",
            preconditions=frozenset({"has_key", "door_clear"}),
            add_effects=frozenset({"door_open"}),
        ),
    )
    task = PlanningTask(
        environment_id="test-jammed",
        initial_state=WorldState(frozenset({"has_key", "door_jammed"})),
        goal_facts=frozenset({"door_open"}),
        ground_truth_actions=actions,
    )
    result = evaluate_held_out_planning(
        training_data(),
        (task,),
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-jammed"}),
    )
    assert result.oracle_solved == 0
    assert result.induced_plans_found == 1
    assert result.induced_executable_successes == 0
    assert result.invalid_induced_plans == 1


def test_planning_benchmark_rejects_environment_leakage() -> None:
    task = PlanningTask(
        environment_id="train-a",
        initial_state=WorldState(),
        goal_facts=frozenset({"goal"}),
        ground_truth_actions=(),
    )
    try:
        evaluate_held_out_planning(
            training_data(),
            (task,),
            train_environments=frozenset({"train-a", "train-b"}),
            test_environments=frozenset({"train-a"}),
        )
    except ValueError as error:
        assert "disjoint" in str(error)
    else:
        raise AssertionError("overlapping train/test environments must be rejected")

def test_planning_benchmark_reports_search_cutoffs_separately() -> None:
    actions = (
        ActionSchema("take_key", add_effects=frozenset({"has_key"})),
        ActionSchema("extra", add_effects=frozenset({"extra_fact"})),
    )
    task = PlanningTask(
        environment_id="test-budget",
        initial_state=WorldState(),
        goal_facts=frozenset({"unreachable_goal"}),
        ground_truth_actions=actions,
        max_expansions=1,
    )
    result = evaluate_held_out_planning(
        training_data(),
        (task,),
        train_environments=frozenset({"train-a", "train-b"}),
        test_environments=frozenset({"test-budget"}),
    )
    assert result.oracle_expansion_limited == 1
    assert result.oracle_proven_no_plan == 0
