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
from agi_ai.environment_queries import (
    BenchmarkCase,
    EnvironmentQuery,
    EnvironmentQueryResult,
    EnvironmentSplit,
    GridEnvironment,
    GridObservation,
    QueryKind,
    QueryMetric,
    evaluate_environment_queries,
    make_benchmark_case,
    observe_cells,
    predict_observed_only,
    split_cases_by_environment,
    split_cases_by_topology_family,
)
from agi_ai.experiment_design import (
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

__version__ = "0.14.0"

__all__ = [
    "ActionOutcome",
    "ActionSchema",
    "ApplicabilityMetrics",
    "BeliefState",
    "BenchmarkCase",
    "BenchmarkResult",
    "CognitiveState",
    "Concept",
    "ConditionalEffect",
    "ConditionalEffectBenchmarkResult",
    "ConditionalEffectCandidate",
    "EffectInduction",
    "EffectPredictionMetrics",
    "EnvironmentQuery",
    "EnvironmentQueryResult",
    "EnvironmentSample",
    "EnvironmentSplit",
    "ExperimentCandidate",
    "ExperimentSelection",
    "FactCondition",
    "GridEnvironment",
    "GridObservation",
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
    "QueryKind",
    "QueryMetric",
    "Relation",
    "SequentialExperimentSelection",
    "TransitionObservation",
    "TruthValue",
    "WorldState",
    "__version__",
    "evaluate_conditional_effect_generalization",
    "evaluate_environment_queries",
    "evaluate_held_out_planning",
    "evaluate_held_out_transitions",
    "evaluate_precondition_interventions",
    "expected_information_gain",
    "find_plan",
    "find_relation_paths",
    "identify_contrastive_precondition_candidates",
    "induce_conditional_effect_candidates",
    "induce_effects",
    "make_benchmark_case",
    "observe_cells",
    "predict_observed_only",
    "search_plan",
    "select_discriminating_experiment",
    "select_next_experiment",
    "simulate",
    "split_cases_by_environment",
    "split_cases_by_topology_family",
    "update_posterior",
]
