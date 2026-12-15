"""Frontends feeding the formal canonical-IR dataflow solver."""

from .canonical import (
    CanonicalCFGBuilder,
    CanonicalProcedureGraph,
    canonical_import_aliases,
    collect_canonical_sources,
    find_scope_graph,
    lower_source_to_module_graph,
    relative_scope_qualname,
)

__all__ = [
    "CanonicalCFGBuilder",
    "CanonicalProcedureGraph",
    "canonical_import_aliases",
    "collect_canonical_sources",
    "find_scope_graph",
    "lower_source_to_module_graph",
    "relative_scope_qualname",
]
