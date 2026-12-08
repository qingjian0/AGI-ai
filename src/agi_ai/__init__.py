"""AGI-AI research foundation.

The package starts with inspectable, testable research primitives.
It does not claim to implement artificial general intelligence.
"""

from agi_ai.benchmark import (
    BenchmarkResult,
    EnvironmentSample,
    PredictionMetrics,
    evaluate_held_out_transitions,
)
from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.composition import find_relation_paths
from agi_ai.interventions import (
    InterventionEvidence,
    InterventionPair,
    InterventionVerdict,
    evaluate_precondition_interventions,
)
from agi_ai.model_induction import (
    EffectInduction,
    PreconditionsEvidence,
    identify_contrastive_precondition_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation
from agi_ai.world_model import ActionSchema, WorldState, find_plan, simulate

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "ActionOutcome",
    "ActionSchema",
    "BenchmarkResult",
    "CognitiveState",
    "Concept",
    "EffectInduction",
    "EnvironmentSample",
    "InterventionEvidence",
    "InterventionPair",
    "InterventionVerdict",
    "ObservationKind",
    "PredictionMetrics",
    "PreconditionsEvidence",
    "Relation",
    "TransitionObservation",
    "WorldState",
    "evaluate_held_out_transitions",
    "evaluate_precondition_interventions",
    "find_plan",
    "find_relation_paths",
    "identify_contrastive_precondition_candidates",
    "induce_effects",
    "simulate",
]
