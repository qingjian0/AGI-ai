import pytest

from agi_ai.environment_queries import (
    EnvironmentQuery,
    GridEnvironment,
    QueryKind,
    evaluate_environment_queries,
    make_benchmark_case,
    observe_cells,
    predict_observed_only,
)


def corridor(*, blocked=frozenset()):
    side_walls = frozenset(
        (x, y) for x in range(5) for y in (0, 2)
    )
    return GridEnvironment(
        "corridor", 5, 3, side_walls | frozenset(blocked), (0, 1), (4, 1)
    )


def test_partial_observation_does_not_leak_unseen_cells() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset({(1, 1)}))
    assert observation.observed_open == frozenset({(1, 1)})
    assert (2, 1) in observation.unknown_cells
    assert not hasattr(observation, "blocked")


def test_reachability_query_can_be_wrong_under_partial_observation() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset({(1, 1)}))
    query = EnvironmentQuery("reach", QueryKind.REACHABILITY)
    case = make_benchmark_case(env, observation, query)
    assert case.expected is True
    assert predict_observed_only(observation, query) is False


def test_intervention_query_uses_intervened_cell_state() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset({(1, 1), (2, 1), (3, 1)}))
    query = EnvironmentQuery("block-middle", QueryKind.INTERVENTION, (2, 1), True)
    case = make_benchmark_case(env, observation, query)
    assert case.expected is False
    assert predict_observed_only(observation, query) is False


def test_counterfactual_query_compares_paired_world_outcomes() -> None:
    env = corridor(blocked=frozenset({(2, 1)}))
    observation = observe_cells(env, frozenset({(1, 1), (2, 1), (3, 1)}))
    query = EnvironmentQuery("open-middle", QueryKind.COUNTERFACTUAL, (2, 1), False)
    case = make_benchmark_case(env, observation, query)
    assert case.expected is True
    assert predict_observed_only(observation, query) is True


def test_counterfactual_can_be_false_when_intervention_is_irrelevant() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset({(1, 1), (1, 0)}))
    query = EnvironmentQuery("open-side-cell", QueryKind.COUNTERFACTUAL, (1, 0), False)
    case = make_benchmark_case(env, observation, query)
    assert case.expected is False
    assert predict_observed_only(observation, query) is False


def test_evaluator_reports_accuracy_by_query_family() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset({(1, 1), (2, 1), (3, 1)}))
    cases = (
        make_benchmark_case(
            env, observation, EnvironmentQuery("r", QueryKind.REACHABILITY)
        ),
        make_benchmark_case(
            env, observation,
            EnvironmentQuery("i", QueryKind.INTERVENTION, (2, 1), True),
        ),
    )
    result = evaluate_environment_queries(cases, predict_observed_only)
    assert result.count == 2
    assert result.environment_count == 1
    assert len(result.by_kind) == 2
    assert result.accuracy == 1.0


def test_evaluator_rejects_duplicate_queries_and_non_boolean_predictions() -> None:
    env = corridor()
    observation = observe_cells(env, frozenset())
    case = make_benchmark_case(
        env, observation, EnvironmentQuery("r", QueryKind.REACHABILITY)
    )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_environment_queries((case, case), predict_observed_only)
    with pytest.raises(TypeError, match="bool"):
        evaluate_environment_queries((case,), lambda *_: 1)


def test_invalid_intervention_endpoint_is_rejected() -> None:
    env = corridor()
    with pytest.raises(ValueError, match="start or goal"):
        env.is_reachable(override=((0, 1), True))


def test_environment_split_prevents_query_level_leakage() -> None:
    from agi_ai.environment_queries import split_cases_by_environment

    cases = []
    for env_id in ("train-a", "validation-a", "test-a"):
        env = GridEnvironment(env_id, 5, 3, frozenset(), (0, 1), (4, 1))
        observation = observe_cells(env, frozenset({(1, 1), (2, 1), (3, 1)}))
        cases.append(make_benchmark_case(
            env, observation, EnvironmentQuery("same-query-id", QueryKind.REACHABILITY)
        ))
    split = split_cases_by_environment(
        tuple(cases),
        train_ids=frozenset({"train-a"}),
        validation_ids=frozenset({"validation-a"}),
        test_ids=frozenset({"test-a"}),
    )
    assert len(split.train) == len(split.validation) == len(split.test) == 1
    with pytest.raises(ValueError, match="disjoint"):
        split_cases_by_environment(
            tuple(cases),
            train_ids=frozenset({"train-a", "validation-a"}),
            validation_ids=frozenset({"validation-a"}),
            test_ids=frozenset({"test-a"}),
        )


def test_query_rejects_untyped_kind_and_case_rejects_inconsistent_observation() -> None:
    env = corridor(blocked=frozenset({(1, 1)}))
    with pytest.raises(TypeError, match="QueryKind"):
        EnvironmentQuery("bad-kind", "reachability")  # type: ignore[arg-type]
    inconsistent = observe_cells(corridor(), frozenset({(1, 1)}))
    with pytest.raises(ValueError, match="blocked environment cell"):
        make_benchmark_case(
            env, inconsistent, EnvironmentQuery("r", QueryKind.REACHABILITY)
        )


def test_topology_family_split_prevents_related_map_leakage() -> None:
    from agi_ai.environment_queries import split_cases_by_topology_family

    cases = []
    for env_id, family in (
        ("train-1", "corridor"),
        ("validation-1", "maze"),
        ("test-1", "barrier"),
    ):
        env = GridEnvironment(
            env_id, 5, 3, frozenset(), (0, 1), (4, 1), topology_family=family
        )
        observation = observe_cells(env, frozenset({(1, 1), (2, 1), (3, 1)}))
        cases.append(make_benchmark_case(
            env, observation, EnvironmentQuery("reach", QueryKind.REACHABILITY)
        ))
    split = split_cases_by_topology_family(
        tuple(cases),
        train_families=frozenset({"corridor"}),
        validation_families=frozenset({"maze"}),
        test_families=frozenset({"barrier"}),
    )
    assert split.train[0].topology_family == "corridor"
    assert split.validation[0].topology_family == "maze"
    assert split.test[0].topology_family == "barrier"
