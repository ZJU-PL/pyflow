"""
Call graph extraction for Python code.

This package provides call graph analysis with multiple algorithm options:
- ast_based: Fast, lightweight lexical analysis lowered from canonical IR
- pycg: More sophisticated analysis using PyCG (if available)
- constraint_based: Value-flow solver with optional context-sensitive mode

The module is organized into focused components:
- Core CallGraph class in callgraph module
- Analysis algorithms in ast_based, pycg_based, and constraint_based
- Output formats in formats module
"""

# Prefer the more precise constraint-based implementation when available.
# If it's missing (e.g. in lightweight installs), fall back to the PyCG-backed
# implementation, which relies on the external `pycg` package. As a final
# fallback, use the minimal AST-based implementation so basic functionality
# still works even without optional dependencies.
try:
    from .constraint_based import (
        extract_call_graph_constraint as extract_call_graph,
        analyze_file_constraint as analyze_file,
    )
except ModuleNotFoundError:
    try:
        from .pycg_based import (
            extract_call_graph_pycg as extract_call_graph,
            analyze_file_pycg as analyze_file,
        )
    except (ModuleNotFoundError, ImportError):
        from .ast_based import extract_call_graph, analyze_file

from .constraint_based import (
    extract_call_graph_constraint,
    extract_call_site_edge_index_constraint,
    analyze_file_constraint,
    extract_value_flow_graph_constraint,
)
from .formats import generate_text_output, generate_dot_output, generate_json_output
from .callgraph import CallGraph, CallGraphError


def __getattr__(name):
    if name in {"extract_call_graph_pycg", "analyze_file_pycg"}:
        from . import pycg_based

        value = getattr(pycg_based, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "extract_call_graph",
    "analyze_file",
    "extract_call_graph_constraint",
    "extract_call_site_edge_index_constraint",
    "analyze_file_constraint",
    "extract_value_flow_graph_constraint",
    "extract_call_graph_pycg",
    "analyze_file_pycg",
    "CallGraph",
    "CallGraphError",
    "generate_text_output",
    "generate_dot_output",
    "generate_json_output",
]
