"""Formal Python transfer semantics for legacy dataflow."""

from .events import TaintSinkEvent
from .expressions import ExpressionContext, ExpressionResult, PythonExpressionSemantics
from .transfer import (
    LegacyFunctionAnalysisResult,
    PythonStatementTransfer,
    analyze_legacy_function,
)

__all__ = [
    "LegacyFunctionAnalysisResult",
    "ExpressionContext",
    "ExpressionResult",
    "PythonExpressionSemantics",
    "PythonStatementTransfer",
    "TaintSinkEvent",
    "analyze_legacy_function",
]
