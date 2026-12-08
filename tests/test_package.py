from agi_ai import PlanSearchResult, PlanSearchStatus, __version__, search_plan


def test_package_version_is_defined() -> None:
    assert __version__ == "0.14.0"


def test_structured_search_api_is_exported() -> None:
    assert PlanSearchResult is not None
    assert PlanSearchStatus is not None
    assert search_plan is not None


def test_environment_query_api_is_exported() -> None:
    from agi_ai import (
        EnvironmentQuery,
        EnvironmentQueryResult,
        EnvironmentSplit,
        GridEnvironment,
        GridObservation,
        QueryKind,
        evaluate_environment_queries,
        make_benchmark_case,
        split_cases_by_environment,
        split_cases_by_topology_family,
    )

    assert all((
        EnvironmentQuery,
        EnvironmentQueryResult,
        EnvironmentSplit,
        GridEnvironment,
        GridObservation,
        QueryKind,
        evaluate_environment_queries,
        make_benchmark_case,
        split_cases_by_environment,
        split_cases_by_topology_family,
    ))
