# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT
#
"""Pointer analysis for Python

This package provides k-CFA pointer analysis with configurable context
sensitivity, based on a constraint-based k-CFA solver integrated directly under
``pyflow.analysis.alias.kcfa``.

Quick start::

    from pyflow.analysis.alias.kcfa import PointerAnalysis

    source = '''
    x = [1, 2, 3]
    y = x
    z = y[0]
    '''

    analysis = PointerAnalysis(source)
    results = analysis.run()
    print(results.points_to("z"))   # -> points-to set for z

Public API
----------
- ``PointerAnalysis`` — main entry point for running pointer analysis
- ``PointerAnalysisResult`` — result container with query methods
"""

from pyflow.analysis.alias.kcfa.bridge import (
    AliasStatus,
    BindingId,
    PointsToQueryResult,
    PointerAnalysis,
    PointerAnalysisResult,
)
from pyflow.analysis.alias.kcfa.evaluation import (
    ClientComparisonReport,
    ClientPrecisionReport,
    DynamicRecallReport,
    DynamicTrace,
    compare_client_reports,
    evaluate_clients,
    evaluate_dynamic_recall,
    trace_python_execution,
)

__all__ = [
    "AliasStatus",
    "BindingId",
    "ClientComparisonReport",
    "ClientPrecisionReport",
    "DynamicRecallReport",
    "DynamicTrace",
    "PointsToQueryResult",
    "PointerAnalysis",
    "PointerAnalysisResult",
    "compare_client_reports",
    "evaluate_clients",
    "evaluate_dynamic_recall",
    "trace_python_execution",
]
