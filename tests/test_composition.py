import pytest

from agi_ai import CognitiveState, Concept, Relation, find_relation_paths


def make_state() -> CognitiveState:
    return CognitiveState(
        concepts=(
            Concept("a", "A"),
            Concept("b", "B"),
            Concept("c", "C"),
            Concept("d", "D"),
        ),
        relations=(
            Relation("a", "supports", "b"),
            Relation("b", "regulates", "c"),
            Relation("a", "influences", "c"),
            Relation("c", "connects", "d"),
            Relation("d", "loops_to", "a"),
        ),
    )


def test_finds_direct_and_composed_paths_in_breadth_first_order() -> None:
    paths = find_relation_paths(make_state(), "a", "c", max_depth=3)

    assert tuple(len(path) for path in paths) == (1, 2)
    assert paths[0][0].relation_type == "influences"
    assert tuple(edge.relation_type for edge in paths[1]) == (
        "supports",
        "regulates",
    )


def test_respects_maximum_depth() -> None:
    paths = find_relation_paths(make_state(), "a", "d", max_depth=1)
    assert paths == ()


def test_does_not_revisit_nodes_in_cycles() -> None:
    paths = find_relation_paths(make_state(), "a", "d", max_depth=4)
    assert tuple(len(path) for path in paths) == (2, 3)
    for path in paths:
        vertices = (path[0].source_id, *(edge.target_id for edge in path))
        assert len(vertices) == len(set(vertices))


def test_respects_path_limit() -> None:
    paths = find_relation_paths(make_state(), "a", "c", max_paths=1)
    assert len(paths) == 1


def test_missing_concepts_return_no_paths() -> None:
    assert find_relation_paths(make_state(), "missing", "c") == ()


def test_invalid_search_budgets_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_depth"):
        find_relation_paths(make_state(), "a", "c", max_depth=0)
    with pytest.raises(ValueError, match="max_paths"):
        find_relation_paths(make_state(), "a", "c", max_paths=0)
