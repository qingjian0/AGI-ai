"""Bounded graph-path composition baseline.

This deterministic graph search is a transparent symbolic baseline. It does not
learn relations, infer causal rules, or constitute a general reasoning system.
"""

from __future__ import annotations

from collections import deque

from agi_ai.cognition import CognitiveState, Relation


def find_relation_paths(
    state: CognitiveState,
    source_id: str,
    target_id: str,
    *,
    max_depth: int = 3,
    max_paths: int = 100,
) -> tuple[tuple[Relation, ...], ...]:
    """Find bounded simple directed paths between two known concepts.

    Paths are returned in breadth-first order. A path may not revisit a concept,
    which prevents cycles from creating infinite search. The result is capped
    by max_paths because the number of simple paths can grow exponentially.
    """

    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    if max_paths < 1:
        raise ValueError("max_paths must be at least 1")
    if state.get_concept(source_id) is None or state.get_concept(target_id) is None:
        return ()

    queue: deque[tuple[str, tuple[Relation, ...], frozenset[str]]] = deque(
        [(source_id, (), frozenset({source_id}))]
    )
    results: list[tuple[Relation, ...]] = []

    while queue and len(results) < max_paths:
        current_id, path, visited = queue.popleft()
        if len(path) >= max_depth:
            continue

        for relation in state.outgoing(current_id):
            if relation.target_id in visited:
                continue
            next_path = (*path, relation)
            if relation.target_id == target_id:
                results.append(next_path)
                if len(results) >= max_paths:
                    break
            else:
                queue.append(
                    (relation.target_id, next_path, visited | {relation.target_id})
                )

    return tuple(results)
