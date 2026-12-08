from agi_ai import PlanSearchResult, PlanSearchStatus, __version__, search_plan


def test_package_version_is_defined() -> None:
    assert __version__ == "0.13.0"


def test_structured_search_api_is_exported() -> None:
    assert PlanSearchResult is not None
    assert PlanSearchStatus is not None
    assert search_plan is not None
