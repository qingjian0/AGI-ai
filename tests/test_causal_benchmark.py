import pytest

from agi_ai.causal_benchmark import (
    CausalDataset,
    CausalRecord,
    PolicyCausalDataset,
    PolicyOutcome,
    SelectionBiasDataset,
    SelectionRecord,
    behavior_policy_value,
    interventional_action_effect,
    interventional_effect,
    make_observationally_equivalent_pair,
    make_policy_equivalent_pair,
    make_selection_bias_dataset,
    observational_association,
    selection_association,
)

def test_observationally_equivalent_worlds_have_same_passive_distribution() -> None:
    direct, confounded = make_observationally_equivalent_pair(repeats=3)
    assert direct.observational == confounded.observational
    assert observational_association(direct) == pytest.approx(1.0)
    assert observational_association(confounded) == pytest.approx(1.0)


def test_interventions_distinguish_direct_cause_from_hidden_confounder() -> None:
    direct, confounded = make_observationally_equivalent_pair(repeats=3)
    assert interventional_effect(direct) == pytest.approx(1.0)
    assert interventional_effect(confounded) == pytest.approx(0.0)


def test_fixture_rejects_invalid_repeat_count() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        make_observationally_equivalent_pair(repeats=0)
    with pytest.raises(ValueError, match="positive integer"):
        make_observationally_equivalent_pair(repeats=True)


def test_causal_record_requires_assigned_value_to_match_observed_x() -> None:
    with pytest.raises(ValueError, match="assigned intervention value"):
        CausalRecord(x=False, y=True, intervention_target=True)


def test_causal_dataset_rejects_mislabeled_observational_records() -> None:
    with pytest.raises(ValueError, match="cannot contain intervention labels"):
        CausalDataset(
            observational=(CausalRecord(x=True, y=True, intervention_target=True),),
            interventions=(CausalRecord(x=False, y=False, intervention_target=False),),
        )


def test_causal_dataset_requires_both_data_sources() -> None:
    with pytest.raises(ValueError, match="both observational and intervention"):
        CausalDataset(
            observational=(CausalRecord(x=False, y=False),),
            interventions=(),
        )


def test_selection_conditioning_creates_spurious_association() -> None:
    dataset = make_selection_bias_dataset(repeats=4)
    assert selection_association(dataset) == pytest.approx(0.0)
    assert selection_association(dataset, selected_only=True) == pytest.approx(1.0)


def test_policy_equivalent_models_disagree_on_intervention() -> None:
    causal, noncausal = make_policy_equivalent_pair(repeats=3)
    assert behavior_policy_value(causal) == pytest.approx(0.0)
    assert behavior_policy_value(noncausal) == pytest.approx(0.0)
    assert interventional_action_effect(causal) == pytest.approx(1.0)
    assert interventional_action_effect(noncausal) == pytest.approx(0.0)


def test_policy_equivalence_fixture_rejects_invalid_repeats() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        make_policy_equivalent_pair(repeats=True)
