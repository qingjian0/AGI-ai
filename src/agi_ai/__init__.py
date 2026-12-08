"""AGI-AI research foundation.

The package starts with inspectable, testable research primitives.
It does not claim to implement artificial general intelligence.
"""

from agi_ai.belief import BeliefState, TruthValue
from agi_ai.benchmark import (
    ApplicabilityMetrics,
    BenchmarkResult,
    EnvironmentSample,
    PredictionMetrics,
    evaluate_held_out_transitions,
)
from agi_ai.cognition import CognitiveState, Concept, Relation
from agi_ai.composition import find_relation_paths
from agi_ai.conditional_benchmark import (
    ConditionalEffectBenchmarkResult,
    EffectPredictionMetrics,
    evaluate_conditional_effect_generalization,
)
from agi_ai.environment_queries import (\n    BenchmarkCase,\n    EnvironmentQuery,\n    EnvironmentQueryResult,\n    GridEnvironment,\n    GridObservation,\n    QueryKind,\n    QueryMetric,\n    evaluate_environment_queries,\n    make_benchmark_case,\n    observe_cells,\n    predict_observed_only,\n)\nfrom agi_ai.experiment_design import (
    ExperimentCandidate,
    ExperimentSelection,
    select_discriminating_experiment,
)
from agi_ai.interventions import (
    InterventionEvidence,
    InterventionPair,
    InterventionVerdict,
    evaluate_precondition_interventions,
)
from agi_ai.model_induction import (
    ConditionalEffectCandidate,
    EffectInduction,
    PreconditionsEvidence,
    identify_contrastive_precondition_candidates,
    induce_conditional_effect_candidates,
    induce_effects,
)
from agi_ai.observations import ActionOutcome, ObservationKind, TransitionObservation
from agi_ai.planning_benchmark import (
    PlanningBenchmarkResult,
    PlanningTask,
    evaluate_held_out_planning,
)
from agi_ai.sequential_experiment import (
    NoisyExperiment,
    SequentialExperimentSelection,
    expected_information_gain,
    select_next_experiment,
    update_posterior,
)
from agi_ai.world_model import (
    ActionSchema,
    ConditionalEffect,
    FactCondition,
    PlanSearchResult,
    PlanSearchStatus,
    WorldState,
    find_plan,
    search_plan,
    simulate,
)

__version__ = "0.13.0"

__all__ = [
    "ActionOutcome",
    "ActionSchema",
    "ApplicabilityMetrics",
    "BeliefState",
    "BenchmarkResult",
    "CognitiveState",
    "Concept",
    "ConditionalEffect",
    "ConditionalEffectBenchmarkResult",
    "ConditionalEffectCandidate",
    "EffectInduction",
    "EffectPredictionMetrics",
    "EnvironmentSample",
    "ExperimentCandidate",
    "ExperimentSelection",
    "FactCondition",
    "InterventionEvidence",
    "InterventionPair",
    "InterventionVerdict",
    "NoisyExperiment",
    "ObservationKind",
    "PlanSearchResult",
    "PlanSearchStatus",
    "PlanningBenchmarkResult",
    "PlanningTask",
    "PreconditionsEvidence",
    "PredictionMetrics",
    "Relation",
    "SequentialExperimentSelection",
    "TransitionObservation",
    "TruthValue",
    "WorldState",
    "__version__",
    "evaluate_conditional_effect_generalization",
    "evaluate_held_out_planning",
    "evaluate_held_out_transitions",
    "evaluate_precondition_interventions",
    "expected_information_gain",
    "find_plan",
    "find_relation_paths",
    "identify_contrastive_precondition_candidates",
    "induce_conditional_effect_candidates",
    "induce_effects",
    "search_plan",
    "select_discriminating_experiment",
    "select_next_experiment",
    "simulate",
    "update_posterior",
]
