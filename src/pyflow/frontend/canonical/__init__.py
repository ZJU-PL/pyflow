"""Single-pass AST-free Braun-SSA lowering, lexical binding, and verification."""

from .lower import (
    CanonicalLoweringSession,
    DeclaredScopeHeader,
    lower_code_string_to_graph,
    lower_function_to_graph,
    lower_module_to_graph,
    lower_statements_to_graph,
    prepare_module_lowering,
)
from .scope_binder import BoundScope, bind_module_scopes, bind_statements_scope
from .verify import assert_canonical_ir, verify_canonical_ir

__all__ = [
    "BoundScope",
    "CanonicalLoweringSession",
    "DeclaredScopeHeader",
    "assert_canonical_ir",
    "bind_module_scopes",
    "bind_statements_scope",
    "lower_code_string_to_graph",
    "lower_function_to_graph",
    "lower_module_to_graph",
    "lower_statements_to_graph",
    "prepare_module_lowering",
    "verify_canonical_ir",
]
