import pytest

from agi_ai.world_model import (
    ActionSchema,
    ConditionalEffect,
    FactCondition,
    WorldState,
    find_plan,
    simulate,
)


def test_action_applies_add_and_delete_effects() -> None:
    state = WorldState(frozenset({"at_start", "has_key"}))
    action = ActionSchema(
        "unlock",
        preconditions=frozenset({"at_start", "has_key"}),
        add_effects=frozenset({"door_open"}),
        delete_effects=frozenset({"has_key"}),
    )
    assert action.apply(state).facts == frozenset({"at_start", "door_open"})


def test_world_state_freezes_mutable_fact_inputs() -> None:
    facts = {"at_start"}
    state = WorldState(facts)
    facts.add("mutated_later")
    assert state.facts == frozenset({"at_start"})


def test_action_schema_freezes_mutable_fact_inputs() -> None:
    preconditions = {"has_key"}
    action = ActionSchema("unlock", preconditions=preconditions)
    preconditions.add("mutated_later")
    assert action.preconditions == frozenset({"has_key"})


def test_world_state_rejects_empty_or_non_string_facts() -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        WorldState(frozenset({"valid", "  "}))
    with pytest.raises(ValueError, match="non-empty strings"):
        WorldState(frozenset({"valid", 3}))


def test_action_rejects_missing_preconditions() -> None:
    action = ActionSchema("open", preconditions=frozenset({"has_key"}))
    with pytest.raises(ValueError, match="missing preconditions"):
        action.apply(WorldState())


def test_action_rejects_conflicting_effects() -> None:
    with pytest.raises(ValueError, match="both added and deleted"):
        ActionSchema(
            "invalid",
            add_effects=frozenset({"door_open"}),
            delete_effects=frozenset({"door_open"}),
        )


def test_conditional_effect_uses_pre_action_state() -> None:
    action = ActionSchema(
        "activate",
        add_effects=frozenset({"powered"}),
        conditional_effects=(
            ConditionalEffect(
                conditions=(FactCondition("powered"),),
                add_effects=frozenset({"active"}),
            ),
        ),
    )
    # Conditions are evaluated before the unconditional powered effect is applied.
    assert action.apply(WorldState()).facts == frozenset({"powered"})
    assert action.apply(WorldState(frozenset({"powered"}))).facts == frozenset(
        {"powered", "active"}
    )


def test_negative_condition_activates_effect_when_fact_is_absent() -> None:
    action = ActionSchema(
        "start",
        conditional_effects=(
            ConditionalEffect(
                conditions=(FactCondition("emergency", expected=False),),
                add_effects=frozenset({"normal_mode"}),
            ),
        ),
    )
    assert action.apply(WorldState()).facts == frozenset({"normal_mode"})
    assert action.apply(WorldState(frozenset({"emergency"}))).facts == frozenset({"emergency"})


def test_overlapping_conditional_effects_detect_conflicts_at_runtime() -> None:
    action = ActionSchema(
        "toggle",
        conditional_effects=(
            ConditionalEffect(
                conditions=(FactCondition("ready"),),
                add_effects=frozenset({"enabled"}),
            ),
            ConditionalEffect(
                conditions=(FactCondition("ready"),),
                delete_effects=frozenset({"enabled"}),
            ),
        ),
    )
    with pytest.raises(ValueError, match="conflicting active effects"):
        action.apply(WorldState(frozenset({"ready"})))


def test_conditional_effect_rejects_contradictory_guards() -> None:
    with pytest.raises(ValueError, match="contradictory"):
        ConditionalEffect(
            conditions=(
                FactCondition("ready", True),
                FactCondition("ready", False),
            ),
            add_effects=frozenset({"enabled"}),
        )


def test_simulation_returns_full_state_trace() -> None:
    actions = (
        ActionSchema("take_key", add_effects=frozenset({"has_key"})),
        ActionSchema(
            "open_door",
            preconditions=frozenset({"has_key"}),
            add_effects=frozenset({"door_open"}),
        ),
    )
    trace = simulate(WorldState(), actions)
    assert len(trace) == 3
    assert trace[1].facts == frozenset({"has_key"})
    assert trace[2].facts == frozenset({"has_key", "door_open"})


def test_breadth_first_planner_finds_shortest_plan() -> None:
    actions = (
        ActionSchema("find_map", add_effects=frozenset({"has_map"})),
        ActionSchema("take_key", add_effects=frozenset({"has_key"})),
        ActionSchema(
            "find_key",
            preconditions=frozenset({"has_map"}),
            add_effects=frozenset({"has_key"}),
        ),
        ActionSchema(
            "unlock",
            preconditions=frozenset({"has_key"}),
            add_effects=frozenset({"door_open"}),
        ),
    )
    plan = find_plan(WorldState(), actions, frozenset({"has_key", "door_open"}))
    assert plan is not None
    assert tuple(action.name for action in plan) == ("take_key", "unlock")


def test_planner_respects_depth_budget() -> None:
    actions = (
        ActionSchema("take_key", add_effects=frozenset({"has_key"})),
        ActionSchema(
            "unlock",
            preconditions=frozenset({"has_key"}),
            add_effects=frozenset({"door_open"}),
        ),
    )
    assert find_plan(
        WorldState(), actions, frozenset({"door_open"}), max_depth=1
    ) is None


def test_planner_returns_empty_plan_when_goal_already_holds() -> None:
    assert find_plan(
        WorldState(frozenset({"door_open"})), (), frozenset({"door_open"})
    ) == ()


def test_planner_rejects_invalid_search_budget() -> None:
    with pytest.raises(ValueError, match="max_expansions"):
        find_plan(WorldState(), (), frozenset({"goal"}), max_expansions=0)
