"""AGI-AI research foundation.

The package starts with inspectable, testable research primitives.
It does not claim to implement artificial general intelligence.
"""

from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.composition import find_relation_paths
from agi_ai.world_model import ActionSchema, WorldState, find_plan, simulate

__version__ = "0.3.0"

__all__ = [
    "ActionSchema",
    "CognitiveState",
    "Concept",
    "Relation",
    "WorldState",
    "__version__",
    "find_plan",
    "find_relation_paths",
    "simulate",
]
