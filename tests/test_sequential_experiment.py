import pytest

from agi_ai.sequential_experiment import (
    NoisyExperiment,
    expected_information_gain,
    select_next_experiment,
    update_posterior,
)


def noisy_probe() -> NoisyExperiment:
    return NoisyExperiment(
        experiment_id="sensor-a",
        action="intervene-a",
        outcome_labels=("positive", "negative"),
        likelihoods=((0.9, 0.1), (0.2, 0.8)),
        cost=2.0,
    )


def test_noisy_probe_has_positive_information_gain() -> None:
    gain, outcomes = expected_information_gain((0.5, 0.5), noisy_probe())
    assert gain == pytest.approx(0.3973126, abs=1e-6)
    assert outcomes == pytest.approx((0.55, 0.45))


def test_bayesian_update_uses_likelihood_not_hard_elimination() -> None:
    posterior = update_posterior((0.5, 0.5), noisy_probe(), "positive")
    assert posterior == pytest.approx((0.9 * 0.5 / 0.55, 0.2 * 0.5 / 0.55))
    assert sum(posterior) == pytest.approx(1.0)


def test_sequential_selection_respects_cost_and_information_rate() -> None:
    expensive = noisy_probe()
    cheap = NoisyExperiment(
        experiment_id="sensor-b",
        action="intervene-b",
        outcome_labels=("yes", "no"),
        likelihoods=((0.8, 0.2), (0.2, 0.8)),
        cost=1.0,
    )
    selected = select_next_experiment(
        (0.5, 0.5), (expensive, cheap), budget=1.0,
        confidence_threshold=None,
    )
    assert selected is not None
    assert selected.experiment_id == "sensor-b"


def test_stops_when_posterior_confidence_threshold_is_reached() -> None:
    assert select_next_experiment(
        (0.995, 0.005), (noisy_probe(),), budget=10.0
    ) is None


def test_stops_when_no_affordable_informative_experiment_exists() -> None:
    assert select_next_experiment(
        (0.5, 0.5), (noisy_probe(),), budget=1.0,
        confidence_threshold=None,
    ) is None


def test_zero_probability_observation_is_rejected() -> None:
    impossible = NoisyExperiment(
        "deterministic", "act", ("a", "b"), ((1.0, 0.0), (1.0, 0.0))
    )
    with pytest.raises(ValueError, match="zero probability"):
        update_posterior((0.0, 1.0), impossible, "b")


def test_invalid_likelihood_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        NoisyExperiment("bad", "act", ("a", "b"), ((0.7, 0.1),))


def test_candidate_hypothesis_count_must_match_prior() -> None:
    with pytest.raises(ValueError, match="hypothesis count"):
        select_next_experiment((0.5, 0.5), (
            NoisyExperiment("bad", "act", ("a",), ((1.0,),)),
        ), budget=1.0)
