import pytest

from agi_ai.belief import BeliefState, TruthValue
from agi_ai.world_model import ConditionalEffect, FactCondition


def test_unobserved_fact_is_unknown_not_false() -> None:
    belief = BeliefState()
    assert belief.query("door_open") is TruthValue.UNKNOWN
    assert FactCondition("door_open", expected=False).evaluate_belief(
        belief
    ) is TruthValue.UNKNOWN


def test_direct_observation_updates_known_true_and_false() -> None:
    belief = BeliefState().observe("door_open", True)
    assert belief.query("door_open") is TruthValue.TRUE
    belief = belief.observe("door_open", False)
    assert belief.query("door_open") is TruthValue.FALSE


def test_withdrawing_observation_returns_fact_to_unknown() -> None:
    belief = BeliefState().observe("door_open", False)
    assert belief.observe("door_open", None).query("door_open") is TruthValue.UNKNOWN


def test_belief_rejects_contradictory_known_values() -> None:
    with pytest.raises(ValueError, match="both known true and known false"):
        BeliefState(frozenset({"open"}), frozenset({"open"}))


def test_conditional_guard_stays_unknown_when_fact_is_unobserved() -> None:
    effect = ConditionalEffect(
        conditions=(FactCondition("emergency", expected=False),),
        add_effects=frozenset({"normal_mode"}),
    )
    assert effect.activation_status(BeliefState()) is TruthValue.UNKNOWN
    assert effect.activation_status(
        BeliefState().observe("emergency", False)
    ) is TruthValue.TRUE
    assert effect.activation_status(
        BeliefState().observe("emergency", True)
    ) is TruthValue.FALSE


def test_conjunction_is_false_if_one_guard_is_known_false() -> None:
    effect = ConditionalEffect(
        conditions=(
            FactCondition("power"),
            FactCondition("emergency", expected=False),
        ),
        add_effects=frozenset({"active"}),
    )
    belief = BeliefState().observe("power", False)
    assert effect.activation_status(belief) is TruthValue.FALSE
