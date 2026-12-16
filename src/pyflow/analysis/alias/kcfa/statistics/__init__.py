"""Aggregate facts and compare precision without enabling any policy checks."""

from .type_errors import type_error_statistics
from ..derived import DerivedFacts
from .checks import capability_statistics, compare_checks
from .precision import (
    AnalysisStatistics,
    StatisticsComparison,
    collect_statistics,
    compare_statistics,
)
from .dynamic import (
    DynamicRecallReport,
    DynamicTrace,
    evaluate_dynamic_recall,
    trace_python_execution,
)


def effect_statistics(facts: DerivedFacts) -> dict:
    """Count context-qualified effects separately from distinct source functions."""
    summaries = facts.functions.summaries
    return {
        "solver_complete": facts.result.complete,
        "functions": len({s.function for s in summaries}),
        "contexts": len(summaries),
        "no_writes": sum(s.complete and not s.writes for s in summaries),
        "side_effect_free": sum(s.side_effect_free is True for s in summaries),
        "effectful": sum(s.side_effect_free is False for s in summaries),
        "unknown": sum(s.side_effect_free is None for s in summaries),
        "modifies_arguments": sum(bool(s.modified_arguments) for s in summaries),
        "modifies_receiver": sum(s.modifies_receiver for s in summaries),
        "modifies_globals": sum(bool(s.modified_globals) for s in summaries),
    }


__all__ = [
    "type_error_statistics",
    "capability_statistics",
    "compare_checks",
    "AnalysisStatistics",
    "StatisticsComparison",
    "collect_statistics",
    "compare_statistics",
    "effect_statistics",
    "DynamicRecallReport",
    "DynamicTrace",
    "evaluate_dynamic_recall",
    "trace_python_execution",
]
