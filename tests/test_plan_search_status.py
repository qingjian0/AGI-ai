import pytest

from agi_ai.world_model import ActionSchema, PlanSearchStatus, WorldState, search_plan


def test_search_distinguishes_proven_no_plan() -> None:
    result = search_plan(WorldState(), (), frozenset({"goal"}))
    assert result.status is PlanSearchStatus.NO_PLAN
    assert result.plan is None
    assert result.expansions == 0


def test_search_distinguishes_depth_cutoff_from_no_plan() -> None:
    actions = (
        ActionSchema("prepare", add_effects=frozenset({"ready"})),
        ActionSchema(
            "finish",
            preconditions=frozenset({"ready"}),
            add_effects=frozenset({"goal"}),
        ),
    )
    result = search_plan(WorldState(), actions, frozenset({"goal"}), max_depth=1)
    assert result.status is PlanSearchStatus.DEPTH_LIMIT
    assert result.plan is None


def test_search_distinguishes_expansion_cutoff_from_no_plan() -> None:
    actions = (
        ActionSchema("make_a", add_effects=frozenset({"a"})),
        ActionSchema("make_b", add_effects=frozenset({"b"})),
    )
    result = search_plan(
        WorldState(), actions, frozenset({"goal"}), max_expansions=1
    )
    assert result.status is PlanSearchStatus.EXPANSION_LIMIT
    assert result.expansions == 1


def test_search_finds_goal_on_last_allowed_expansion() -> None:
    action = ActionSchema("finish", add_effects=frozenset({"goal"}))
    result = search_plan(
        WorldState(), (action,), frozenset({"goal"}), max_expansions=1
    )
    assert result.status is PlanSearchStatus.FOUND
    assert result.plan == (action,)
    assert result.expansions == 1


def test_search_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_depth"):
        search_plan(WorldState(), (), frozenset({"goal"}), max_depth=-1)
