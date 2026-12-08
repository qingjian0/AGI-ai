"""Inspectable relational-state primitives for AGI-AI experiments.

This is a deterministic symbolic baseline, not a complete cognitive architecture
or a claim of artificial general intelligence.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Concept:
    """A named concept with a small set of explicit observable features."""

    concept_id: str
    label: str
    features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.concept_id.strip():
            raise ValueError("concept_id must not be empty")
        if not self.label.strip():
            raise ValueError("label must not be empty")
        if any(not feature.strip() for feature in self.features):
            raise ValueError("features must not contain empty values")


@dataclass(frozen=True, slots=True)
class Relation:
    """A directed, typed relation between two concepts."""

    source_id: str
    relation_type: str
    target_id: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.target_id.strip():
            raise ValueError("relation endpoints must not be empty")
        if not self.relation_type.strip():
            raise ValueError("relation_type must not be empty")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and between 0.0 and 1.0")


@dataclass(frozen=True, slots=True)
class CognitiveState:
    """An immutable snapshot of concepts and their directed relations."""

    concepts: tuple[Concept, ...] = ()
    relations: tuple[Relation, ...] = ()

    def __post_init__(self) -> None:
        concept_ids = [concept.concept_id for concept in self.concepts]
        if len(concept_ids) != len(set(concept_ids)):
            raise ValueError("concept_id values must be unique")

        known_ids = set(concept_ids)
        for relation in self.relations:
            if relation.source_id not in known_ids:
                raise ValueError(f"unknown relation source: {relation.source_id}")
            if relation.target_id not in known_ids:
                raise ValueError(f"unknown relation target: {relation.target_id}")

    def get_concept(self, concept_id: str) -> Concept | None:
        """Return a concept by ID, or None when it is absent."""

        return next(
            (concept for concept in self.concepts if concept.concept_id == concept_id),
            None,
        )

    def outgoing(
        self,
        concept_id: str,
        relation_type: str | None = None,
    ) -> tuple[Relation, ...]:
        """Return outgoing relations, optionally restricted by relation type."""

        if self.get_concept(concept_id) is None:
            return ()
        return tuple(
            relation
            for relation in self.relations
            if relation.source_id == concept_id
            and (relation_type is None or relation.relation_type == relation_type)
        )
