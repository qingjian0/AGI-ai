import pytest

from agi_ai import CognitiveState, Concept, Relation


def test_state_accepts_valid_relational_structure() -> None:
    state = CognitiveState(
        concepts=(
            Concept("fire", "Fire", ("hot", "energy source")),
            Concept("water", "Water", ("liquid",)),
        ),
        relations=(Relation("fire", "heats", "water", 0.9),),
    )

    assert state.get_concept("fire") == Concept(
        "fire", "Fire", ("hot", "energy source")
    )
    assert state.outgoing("fire", "heats") == (
        Relation("fire", "heats", "water", 0.9),
    )


def test_state_rejects_duplicate_concept_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        CognitiveState(
            concepts=(Concept("x", "First"), Concept("x", "Second")),
        )


def test_state_rejects_dangling_relation_endpoints() -> None:
    with pytest.raises(ValueError, match="unknown relation target"):
        CognitiveState(
            concepts=(Concept("x", "Known"),),
            relations=(Relation("x", "points_to", "missing"),),
        )


def test_relation_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Relation("a", "related_to", "b", 1.5)


def test_concept_rejects_empty_feature() -> None:
    with pytest.raises(ValueError, match="empty"):
        Concept("x", "Example", ("valid", "  "))


def test_unknown_concept_has_no_outgoing_relations() -> None:
    state = CognitiveState(concepts=(Concept("x", "Known"),))
    assert state.outgoing("missing") == ()
