"""Pre-call validation for Python argument binding.

The binder deliberately runs before a callee context or body is activated.  It
uses exact information for literal ``*``/``**`` sources when available and
otherwise reports a maybe-valid call, allowing the pointer analysis to retain
the conservative call edge.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import FrozenSet, Optional, Tuple

from .object import ConstantObject, TupleObject
from .variable import VariableKind


class BindingStatus(Enum):
    VALID = "valid"
    MAYBE_VALID = "maybe_valid"
    DEFINITELY_INVALID = "definitely_invalid"


@dataclass(frozen=True)
class ArgumentBinding:
    status: BindingStatus
    diagnostics: Tuple[str, ...] = ()

    @property
    def definitely_invalid(self) -> bool:
        return self.status is BindingStatus.DEFINITELY_INVALID


def star_lengths(state, source_var) -> Optional[FrozenSet[int]]:
    """Return known static lengths when every target of ``source_var`` is a non-starred tuple literal."""
    lengths = set()
    points_to = state.get_points_to(source_var)
    if points_to.is_empty():
        return None
    for obj in points_to:
        if not isinstance(obj, TupleObject):
            return None
        lit_len = getattr(obj.alloc_site, "literal_length", None)
        if lit_len is not None:
            lengths.add(lit_len)
            continue
        stmt = getattr(obj.alloc_site, "stmt", None)
        rval = stmt.get_rval() if hasattr(stmt, "get_rval") else None
        # Tuple length is immutable, unless the literal contains starred elements
        # whose runtime length is unknown.  A list allocation's original syntax is
        # not a current-shape fact after append/extend/slice mutation.
        if not isinstance(rval, ast.Tuple) or any(
            isinstance(elt, ast.Starred) for elt in rval.elts
        ):
            return None
        lengths.add(len(rval.elts))
    return frozenset(lengths)


_MISSING = object()


def _constant_name_value(state, source_var, name: str):
    for kind in (VariableKind.TEMPORARY, VariableKind.LOCAL, VariableKind.GLOBAL):
        ctx_var = state._get_variable_direct(source_var.scope, source_var.context, name, kind)
        if ctx_var is None:
            continue
        values = {
            obj.value for obj in state.get_points_to(ctx_var) if isinstance(obj, ConstantObject)
        }
        if len(values) == 1:
            return next(iter(values))
    const_allocs = getattr(state, "_constant_alloc_definitions", None)
    if const_allocs is not None:
        cached = const_allocs.get((source_var.scope, source_var.context, name), _MISSING)
        if cached is not _MISSING:
            return cached
    else:
        for defining_scope, defining_context, constraint in state.constraint_definitions:
            target = getattr(constraint, "target", None)
            alloc_site = getattr(constraint, "alloc_site", None)
            if (
                defining_scope == source_var.scope
                and defining_context == source_var.context
                and getattr(target, "name", None) == name
                and getattr(alloc_site, "has_constant_value", False)
            ):
                return alloc_site.constant_value
    scope_stmt = source_var.scope.stmt
    ast_cache = getattr(state, "_ast_constant_assigns", None)
    scope_graph = (
        scope_stmt if hasattr(scope_stmt, "blocks") and hasattr(scope_stmt, "lexical") else None
    )
    if scope_graph is None and hasattr(state, "scope_manager") and state.scope_manager is not None:
        scope_graph = state.scope_manager.get_ir(scope_stmt, "canonical_ir")
    if ast_cache is not None:
        scope_map = ast_cache.get(scope_stmt)
        if scope_map is None:
            scope_map = {}
            if scope_graph is not None:
                from pyflow.analysis.alias.kcfa.ir.canonical import (
                    AssignConst,
                    ConstOperand,
                    Copy,
                    Reg,
                )

                const_regs = {}
                for _, ins in scope_graph.iter_instrs():
                    if isinstance(ins, AssignConst):
                        const_regs[ins.target] = ins.value.value
                        if ins.target.name.isidentifier():
                            scope_map.setdefault(ins.target.name, ins.value.value)
                    elif isinstance(ins, Copy) and ins.src in const_regs:
                        scope_map.setdefault(ins.target.name, const_regs[ins.src])
            elif hasattr(scope_stmt, "get_ast"):
                scope_ast = scope_stmt.get_ast()
                for node in ast.walk(scope_ast):
                    if not isinstance(node, ast.Assign) or not node.targets:
                        continue
                    target = node.targets[0]
                    if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                        scope_map.setdefault(target.id, node.value.value)
            ast_cache[scope_stmt] = scope_map
        return scope_map.get(name)
    if scope_graph is not None:
        from pyflow.analysis.alias.kcfa.ir.canonical import AssignConst, Copy

        const_regs = {}
        for _, ins in scope_graph.iter_instrs():
            if isinstance(ins, AssignConst):
                const_regs[ins.target] = ins.value.value
                if ins.target.name == name:
                    return ins.value.value
            elif isinstance(ins, Copy) and ins.src in const_regs and ins.target.name == name:
                return const_regs[ins.src]
        return None
    scope_ast = scope_stmt.get_ast()
    for node in ast.walk(scope_ast):
        if not isinstance(node, ast.Assign) or not node.targets:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and target.id == name
            and isinstance(node.value, ast.Constant)
        ):
            return node.value.value
    return None


def mapping_key_hints(state, source_var) -> Optional[Tuple[FrozenSet[str], ...]]:
    """Return literal allocation keys as flow hints, never as absence facts."""
    possibilities = set()
    points_to = state.get_points_to(source_var)
    if points_to.is_empty():
        return None
    for obj in points_to:
        lit_keys = getattr(obj.alloc_site, "literal_keys", None)
        if lit_keys is not None:
            possibilities.add(frozenset(lit_keys))
            continue
        stmt = getattr(obj.alloc_site, "stmt", None)
        rval = stmt.get_rval() if hasattr(stmt, "get_rval") else None
        if not isinstance(rval, ast.Dict):
            return None
        keys = set()
        for item in rval.keys:
            if item is None:
                return None
            if isinstance(item, ast.Constant):
                key_value = item.value
            elif isinstance(item, ast.Name):
                key_value = _constant_name_value(state, source_var, item.id)
            else:
                return None
            if not isinstance(key_value, str):
                return None
            keys.add(key_value)
        possibilities.add(frozenset(keys))
    return tuple(sorted(possibilities, key=lambda keys: tuple(sorted(keys))))


def bind_arguments(state, scope, context, func_args, call, *, leading_positional=0):
    """Classify a call using Python's positional/keyword binding rules.

    Unknown unpacking sources produce ``MAYBE_VALID``.  A call is rejected only
    when every represented runtime alternative is invalid.
    """
    positional = [*getattr(func_args, "posonlyargs", ()), *func_args.args]
    positional_names = [param.arg for param in positional]
    regular_names = {param.arg for param in func_args.args}
    posonly_names = {param.arg for param in getattr(func_args, "posonlyargs", ())}
    kwonly_names = {param.arg for param in func_args.kwonlyargs}
    keyword_names = regular_names | kwonly_names
    accepted_keyword_names = keyword_names

    possible_counts = {leading_positional}
    uncertain = False
    for source, is_starred in call.iter_args():
        if not is_starred:
            possible_counts = {count + 1 for count in possible_counts}
            continue
        source_var = state.get_variable(scope, context, source)
        lengths = star_lengths(state, source_var)
        if lengths is None:
            uncertain = True
            possible_counts = None
            break
        possible_counts = {count + length for count, length in product(possible_counts, lengths)}

    explicit_keywords = [name for name, _ in call.kwargs if name is not None]
    dstar_key_options = []
    for name, source in call.kwargs:
        if name is not None:
            continue
        source_var = state.get_variable(scope, context, source)
        # Dicts are mutable and may alias; allocation-site keys cannot prove
        # current presence or absence at the call.
        uncertain = True

    diagnostics = []
    invalid_for_all = False

    guaranteed_keywords = set(explicit_keywords)
    possible_keywords = set(explicit_keywords)
    for options in dstar_key_options:
        if not options:
            continue
        guaranteed_keywords.update(set.intersection(*(set(keys) for keys in options)))
        possible_keywords.update(set.union(*(set(keys) for keys in options)))

    # A positional argument always binds before keywords are considered.
    for name in possible_keywords & regular_names:
        index = positional_names.index(name)
        if possible_counts is None:
            uncertain = True
        elif (
            name in guaranteed_keywords
            and possible_counts
            and all(count > index for count in possible_counts)
        ):
            diagnostics.append(f"multiple values for argument '{name}'")
            invalid_for_all = True
        elif any(count > index for count in possible_counts):
            uncertain = True

    if not func_args.vararg and possible_counts is not None:
        capacity = len(positional)
        if possible_counts and all(count > capacity for count in possible_counts):
            diagnostics.append(f"too many positional arguments (expected at most {capacity})")
            invalid_for_all = True
        elif any(count > capacity for count in possible_counts):
            uncertain = True

    if not func_args.kwarg:
        unexpected = [name for name in explicit_keywords if name not in accepted_keyword_names]
        if unexpected:
            diagnostics.append("unexpected keyword argument(s): " + ", ".join(unexpected))
            invalid_for_all = True
        for options in dstar_key_options:
            if options and all(
                any(key not in accepted_keyword_names for key in keys) for keys in options
            ):
                diagnostics.append("** mapping contains unexpected keyword(s)")
                invalid_for_all = True
            elif any(any(key not in accepted_keyword_names for key in keys) for keys in options):
                uncertain = True

    # Positional-only names passed explicitly are unexpected unless **kwargs
    # collects them (PEP 570).
    if not func_args.kwarg and any(name in posonly_names for name in explicit_keywords):
        diagnostics.append("positional-only argument passed as keyword")
        invalid_for_all = True

    # Duplicate known keyword keys, including across multiple ** mappings.
    if all(len(options) == 1 for options in dstar_key_options):
        seen = set(explicit_keywords)
        for options in dstar_key_options:
            keys = set(options[0])
            overlap = seen & keys
            if overlap:
                diagnostics.append("multiple values for keyword(s): " + ", ".join(sorted(overlap)))
                invalid_for_all = True
            seen.update(keys)
    elif dstar_key_options:
        uncertain = True

    positional_defaults = len(func_args.defaults)
    required_positional = len(positional) - positional_defaults
    supplied_known_keywords = set(explicit_keywords)
    if all(len(options) == 1 for options in dstar_key_options):
        for options in dstar_key_options:
            supplied_known_keywords.update(options[0])
    elif dstar_key_options:
        uncertain = True

    if possible_counts is not None and not uncertain:
        missing_in_every_alternative = []
        for index, name in enumerate(positional_names[:required_positional]):
            if name in posonly_names:
                supplied = any(count > index for count in possible_counts)
            else:
                supplied = (
                    any(count > index for count in possible_counts)
                    or name in supplied_known_keywords
                )
            if not supplied:
                missing_in_every_alternative.append(name)
        required_kwonly = {
            param.arg
            for index, param in enumerate(func_args.kwonlyargs)
            if not func_args.kw_defaults or func_args.kw_defaults[index] is None
        }
        missing_in_every_alternative.extend(sorted(required_kwonly - supplied_known_keywords))
        if missing_in_every_alternative:
            diagnostics.append(
                "missing required argument(s): " + ", ".join(missing_in_every_alternative)
            )
            invalid_for_all = True

    if invalid_for_all:
        return ArgumentBinding(BindingStatus.DEFINITELY_INVALID, tuple(diagnostics))
    if uncertain:
        return ArgumentBinding(BindingStatus.MAYBE_VALID, tuple(diagnostics))
    return ArgumentBinding(BindingStatus.VALID, tuple(diagnostics))
