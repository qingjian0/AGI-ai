from agi_ai.factorized_world_model import (
    FactorizedTransitionModel,
    evaluate_factorized_model,
    run_factorized_benchmark,
)
from agi_ai.probabilistic_world_model import TransitionSample


def make_sample(
    environment: str, before: tuple[str, ...], after: tuple[str, ...]
) -> TransitionSample:
    return TransitionSample(environment, before, "activate", after)


def test_factorized_model_generalizes_rule_to_unseen_fact_combinations() -> None:
    samples = (
        make_sample("train-a", ("red",), ("powered",)),
        make_sample("train-a", (), ()),
        make_sample("train-b", ("round",), ()),
        make_sample("train-b", ("red", "round"), ("powered",)),
        make_sample("train-c", ("large",), ()),
        make_sample("train-c", ("red", "large"), ("powered",)),
        make_sample("test", ("red", "round", "large"), ("powered",)),
        make_sample("test", ("round", "large"), ()),
    )
    result = run_factorized_benchmark(
        samples,
        train_environments=frozenset({"train-a", "train-b", "train-c"}),
        test_environments=frozenset({"test"}),
        epochs=500,
    )
    assert result.metrics.samples == 2
    assert result.metrics.exact_state_accuracy == 1.0
    assert result.metrics.unseen_target_fact_rate == 0.0


def test_factorized_model_reports_unseen_output_facts() -> None:
    training = (make_sample("train", ("red",), ("powered",)),)
    testing = (make_sample("test", ("red",), ("powered", "unknown_fact")),)
    model = FactorizedTransitionModel(epochs=20).fit(training)
    metrics = evaluate_factorized_model(model, testing)
    assert metrics.unseen_target_fact_rate == 0.5
    assert metrics.exact_state_accuracy == 0.0


def test_factorized_model_rejects_empty_data_and_invalid_parameters() -> None:
    import pytest

    with pytest.raises(ValueError, match="positive integer"):
        FactorizedTransitionModel(epochs=0)
    with pytest.raises(ValueError, match="cannot be empty"):
        FactorizedTransitionModel().fit(())


def test_factorized_benchmark_rejects_environment_overlap() -> None:
    import pytest

    samples = (make_sample("same", ("red",), ("powered",)),)
    with pytest.raises(ValueError, match="disjoint"):
        run_factorized_benchmark(
            samples,
            train_environments=frozenset({"same"}),
            test_environments=frozenset({"same"}),
        )
