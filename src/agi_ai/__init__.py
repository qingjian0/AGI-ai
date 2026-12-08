"""AGI-AI research foundation.

The package starts with inspectable, testable research primitives.
It does not claim to implement artificial general intelligence.
"""

from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.composition import find_relation_paths

__version__ = "0.2.0"

__all__ = [
    "CognitiveState",
    "Concept",
    "Relation",
    "__version__",
    "find_relation_paths",
]
