import pytest

from agi_ai.experiment_design import (
    ExperimentCandidate,
    select_discriminating_experiment,
)
from agi_ai.world_model import ActionSchema, ConditionalEffect, FactCondition, WorldState


def competing_hypotheses() -> tuple[ActionSchema, ...]:
    return (
        ActionSchema(
            "activate",
            conditional_effects=(
                ConditionalEffect(
                    conditions=(FactCondition("power"),),
                    add_effects=frozenset({"active"}),
                ),
            ),
        ),
        ActionSchema(
            "activate",
            conditional_effects=(
                ConditionalEffect(
                    conditions=(FactCondition("emergency"),),
                    add_effects=frozenset({"active"}),
                ),
            ),
        ),
    )


def test_selects_probe_that_best_separates_hypotheses() -> None:
    candidates = (
        ExperimentCandidate("probe-power", "activate", WorldState(frozenset({"power"}))),
        ExperimentCandidate(
            "probe-both", "activate", WorldState(frozenset({"power", "emergency"}))
        ),
        ExperimentCandidate("probe-neither", "activate", WorldState()),
    )
    selected = select_discriminating_experiment(
        competing_hypotheses(), candidates, budget=2.0
    )
    assert selected is not None
    assert selected.experiment_id == "probe-power"
    assert selected.expected_information_gain_bits == 1.0
    assert selected.outcome_count == 2
    assert selected.partition_sizes == (1, 1)


def test_budget_filters_expensive_probes() -> None:
    candidates = (
        ExperimentCandidate(
            "expensive", "activate", WorldState(frozenset({"power"})), cost=3.0
        ),
        ExperimentCandidate("cheap", "activate", WorldState(), cost=1.0),
    )
    selected = select_discriminating_experiment(
        competing_hypotheses(), candidates, budget=1.0
    )
    assert selected is not None
    assert selected.experiment_id == "cheap"


def test_weighted_prior_changes_information_gain() -> None:
    candidate = ExperimentCandidate(
        "probe", "activate", WorldState(frozenset({"power"}))
    )
    selected = select_discriminating_experiment(
        competing_hypotheses(),
        (candidate,),
        budget=1.0,
        prior_weights=(0.9, 0.1),
    )
    assert selected is not None
    assert selected.expected_information_gain_bits == pytest.approx(0.4689955936)


def test_returns_none_when_no_probe_fits_budget() -> None:
    candidate = ExperimentCandidate(
        "too-expensive", "activate", WorldState(frozenset({"power"})), cost=2.0
    )
    assert select_discriminating_experiment(
        competing_hypotheses(), (candidate,), budget=1.0
    ) is None


def test_rejects_mismatched_hypothesis_action_names() -> None:
    with pytest.raises(ValueError, match="same action"):
        select_discriminating_experiment(
            (ActionSchema("a"), ActionSchema("b")), (), budget=1.0
        )
