"""Pre-call validation for Python argument binding.

The binder deliberately runs before a callee context or body is activated.  It
uses exact information for literal ``*``/``**`` sources when available and
otherwise reports a maybe-valid call, allowing the pointer analysis to retain
the conservative call edge.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import FrozenSet, Optional, Tuple

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AssignConst,
    ConstOperand,
    ContainerKind,
    Copy,
    IRScopeGraph,
    Reg,
)

from .object import AllocKind, ConstantObject, FunctionObject, MethodObject, TupleObject
from .variable import VariableKind


class BindingStatus(Enum):
    VALID = "valid"
    MAYBE_VALID = "maybe_valid"
    DEFINITELY_INVALID = "definitely_invalid"


@dataclass(frozen=True)
class ArgumentBinding:
    status: BindingStatus
    diagnostics: Tuple[str, ...] = ()
    missing: Tuple[str, ...] = ()

    @property
    def definitely_invalid(self) -> bool:
        return self.status is BindingStatus.DEFINITELY_INVALID


def default_owner(func: FunctionObject) -> FunctionObject:
    """Bound and inherited calls share defaults with the defining function."""
    if isinstance(func, MethodObject):
        if func.ir.is_class_method or func.alloc_site.kind is AllocKind.FUNCTION:
            return FunctionObject(func.context, func.alloc_site, func.container_scope, func.ir)
        return func.inherit_into(func.defining_class or func.class_obj)
    return func


def tuple_length(obj) -> Optional[int]:
    if not isinstance(obj, TupleObject):
        return None
    lit_len = obj.alloc_site.literal_length
    if lit_len is not None:
        return lit_len
    stmt = obj.alloc_site.stmt
    if (
        isinstance(stmt, AllocSequence)
        and stmt.kind is ContainerKind.TUPLE
        and not any(starred for _, starred in stmt.elements)
    ):
        return len(stmt.elements)
    return None


def star_lengths(state, source_var) -> Optional[FrozenSet[int]]:
    """Return known static lengths when every target of ``source_var`` is a non-starred tuple literal."""
    lengths = set()
    points_to = state.get_points_to(source_var)
    if points_to.is_empty():
        return None
    for obj in points_to:
        length = tuple_length(obj)
        if length is None:
            return None
        lengths.add(length)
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
    cache = getattr(state, "_canon_constant_assigns", None)
    scope_graph = (
        state.scope_manager.get_ir(scope_stmt, "canonical_ir")
        if hasattr(state, "scope_manager") and state.scope_manager is not None
        else None
    )
    if scope_graph is None and isinstance(scope_stmt, IRScopeGraph):
        scope_graph = scope_stmt
    if not isinstance(scope_graph, IRScopeGraph):
        return None
    if cache is not None:
        scope_map = cache.get(scope_stmt)
        if scope_map is None:
            scope_map = {}
            const_regs = {}
            for _, ins in scope_graph.iter_instrs():
                if isinstance(ins, AssignConst):
                    const_regs[ins.target] = ins.value.value
                    if ins.target.name.isidentifier():
                        scope_map.setdefault(ins.target.name, ins.value.value)
                elif isinstance(ins, Copy) and ins.src in const_regs:
                    scope_map.setdefault(ins.target.name, const_regs[ins.src])
            cache[scope_stmt] = scope_map
        return scope_map.get(name)
    const_regs = {}
    for _, ins in scope_graph.iter_instrs():
        if isinstance(ins, AssignConst):
            const_regs[ins.target] = ins.value.value
            if ins.target.name == name:
                return ins.value.value
        elif isinstance(ins, Copy) and ins.src in const_regs and ins.target.name == name:
            return const_regs[ins.src]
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
        if not isinstance(stmt, AllocDict):
            return None
        keys = set()
        for key_op, _ in stmt.entries:
            if key_op is None:
                return None
            if isinstance(key_op, ConstOperand):
                key_value = key_op.value
            elif isinstance(key_op, Reg):
                key_value = _constant_name_value(state, source_var, key_op.name)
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
        source_var = state.lookup_variable(scope, context, source)
        lengths = star_lengths(state, source_var)
        if lengths is None:
            uncertain = True
            possible_counts = None
            break
        possible_counts = {count + length for count, length in product(possible_counts, lengths)}

    explicit_keywords = [name for name, _ in call.kwargs if name is not None]
    # Dicts are mutable and may alias; allocation-site keys cannot prove
    # current presence or absence at the call.
    has_mapping = any(name is None for name, _ in call.kwargs)
    uncertain |= has_mapping
    supplied = set(explicit_keywords)
    diagnostics = []
    invalid_for_all = False

    # A positional argument always binds before keywords are considered.
    for name in sorted(supplied & regular_names):
        index = positional_names.index(name)
        if possible_counts is None:
            uncertain = True
        elif possible_counts and all(count > index for count in possible_counts):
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

    # Positional-only names passed explicitly are unexpected unless **kwargs
    # collects them (PEP 570).
    if not func_args.kwarg and any(name in posonly_names for name in explicit_keywords):
        diagnostics.append("positional-only argument passed as keyword")
        invalid_for_all = True

    # An unknown *iterable can supply further positional arguments, but
    # never a missing keyword-only one. A **mapping cannot supply posonly.
    required_positional = len(positional) - len(func_args.defaults)
    missing = []
    if possible_counts is not None:
        for index, name in enumerate(positional_names[:required_positional]):
            if any(count > index for count in possible_counts):
                continue
            if name in posonly_names or (not has_mapping and name not in supplied):
                missing.append(name)
    if not has_mapping:
        required_kwonly = {
            param.arg
            for index, param in enumerate(func_args.kwonlyargs)
            if not func_args.kw_defaults or func_args.kw_defaults[index] is None
        }
        missing.extend(sorted(required_kwonly - supplied))
    if missing:
        diagnostics.append("missing required argument(s): " + ", ".join(missing))
        return ArgumentBinding(
            BindingStatus.DEFINITELY_INVALID,
            tuple(diagnostics),
            () if invalid_for_all else tuple(missing),
        )

    if invalid_for_all:
        return ArgumentBinding(BindingStatus.DEFINITELY_INVALID, tuple(diagnostics))
    if uncertain:
        return ArgumentBinding(BindingStatus.MAYBE_VALID, tuple(diagnostics))
    return ArgumentBinding(BindingStatus.VALID, tuple(diagnostics))
