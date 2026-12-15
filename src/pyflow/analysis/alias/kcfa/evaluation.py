"""Client precision, cast-safety, escape, and dynamic-recall evaluation for k-CFA.

Implements Python-specific equivalents of classical pointer-analysis client
metrics (call-site devirtualization, reachable scopes/edges, attribute/binding
"cast" safety, ``isinstance`` folding, user variable points-to cardinality,
same-scope non-aliasing, scope-local escape analysis, capability consumption,
and dynamic execution trace recall via ``sys.monitoring``).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import runpy
import statistics
import sys
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

_EVALUATION_MODULE_FILE = str(Path(__file__).resolve())

from .analysis.pointer.kcfa.call_binding import BindingStatus, bind_arguments
from .analysis.pointer.kcfa.constraints import (
    AttrReadConstraint,
    CallConstraint,
    LoadConstraint,
)
from .analysis.pointer.kcfa.events import PointerEventKind
from .analysis.pointer.kcfa.heap_model import Field, FieldKind, attr, elem, key
from .analysis.pointer.kcfa.object import (
    AllocKind,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    MethodObject,
    ModuleObject,
    NativeObject,
    SetObject,
    TupleObject,
    TypeNewObject,
    is_summary_object,
)
from .analysis.pointer.kcfa.points_to_set import PointsToSet
from .analysis.pointer.kcfa.type_ref import TypeRef, TypeRefKind
from .analysis.pointer.kcfa.variable import Variable, VariableKind

__all__ = [
    "AttributeSafetyMetrics",
    "AliasAndPointsToMetrics",
    "CallBindingMetrics",
    "CallGraphMetrics",
    "CapabilityClientMetrics",
    "CastSafetyMetrics",
    "ClientComparisonReport",
    "ClientPrecisionReport",
    "DynamicRecallReport",
    "DynamicTrace",
    "DynamicTraceEdge",
    "EscapeMetrics",
    "IsinstanceFoldingMetrics",
    "compare_client_reports",
    "evaluate_clients",
    "evaluate_dynamic_recall",
    "trace_python_execution",
]

_INTERNAL_CALL_PREFIXES = (
    "$call@",
    "$metaclass_call@",
    "$class_factory@",
    "$await_",
    "$iter@",
    "$next@",
    "$enter@",
    "$exit@",
    "$getattr@",
    "$setattr@",
    "$delattr@",
)
_USER_HEAP_ALLOC_TYPES = (
    InstanceObject,
    ListObject,
    DictObject,
    SetObject,
    TupleObject,
)


def _percentile(values: Sequence[int | float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def _scope_filename(scope: Any) -> str:
    stmt = getattr(scope, "stmt", scope)
    module = getattr(scope, "module", None)
    mod_stmt = getattr(module, "stmt", None)
    for node in (stmt, mod_stmt):
        if node is None:
            continue
        for attr_name in ("filename", "file", "co_filename"):
            val = getattr(node, attr_name, None)
            if val:
                return str(val)
        getter = getattr(node, "get_filename", None)
        if callable(getter):
            try:
                val = getter()
                if val:
                    return str(val)
            except Exception:
                pass
    return ""


def _is_stub_location(loc: str) -> bool:
    return "/kcfa/stubs/" in loc or "stubs/stdlib" in loc


def _is_stub_scope(scope: Any) -> bool:
    filename = _scope_filename(scope).replace("\\", "/")
    return _is_stub_location(filename)


def _scope_qualname(scope: Any) -> str:
    if scope is None:
        return "<unknown>"
    stmt = getattr(scope, "stmt", scope)
    getter = getattr(stmt, "get_qualname", None)
    if callable(getter):
        return str(getter())
    getter = getattr(scope, "get_qualname", None)
    if callable(getter):
        return str(getter())
    return str(stmt)


def _statement_location(stmt: Any) -> Tuple[int, int]:
    if stmt is None:
        return 0, 0
    getter = getattr(stmt, "get_ast", None)
    ast_node = getter() if callable(getter) else stmt
    line = getattr(ast_node, "lineno", None)
    col = getattr(ast_node, "col_offset", None)
    return int(line or 0), int(col or 0)


def _syntactic_call_site_key(call_site: Any) -> str:
    if hasattr(call_site, "content"):
        scope = getattr(call_site, "scope", None)
        inner = call_site.content
        scope_label = _scope_qualname(scope)
        stmt = getattr(inner, "statement", None)
        line, col = _statement_location(stmt)
        idx = getattr(inner, "index", 0)
        return f"{scope_label}:{line}:{col}:{stmt}#{idx}"
    scope_name = getattr(call_site, "scope_name", None) or "<unknown>"
    stmt = getattr(call_site, "statement", call_site)
    line, col = _statement_location(stmt)
    idx = getattr(call_site, "index", 0)
    return f"{scope_name}:{line}:{col}:{stmt}#{idx}"


def _callee_object_label(obj: Any) -> str:
    if isinstance(obj, (FunctionObject, MethodObject, ClassObject)):
        stmt = getattr(obj.alloc_site, "stmt", None)
        return _scope_qualname(stmt)
    if isinstance(obj, BuiltinFunctionObject):
        return f"builtin:{obj.function_name}"
    if isinstance(obj, BuiltinMethodObject):
        return f"builtin_method:{obj.method_name}"
    if isinstance(obj, BuiltinClassObject):
        return f"builtin_class:{obj.builtin_name}"
    if isinstance(obj, NativeObject):
        return f"native:{obj.access_path}"
    return str(getattr(obj, "alloc_site", obj))


def _object_type_ref(state: Any, obj: AbstractObject, *, as_type_arg: bool) -> TypeRef:
    types = state.types
    if as_type_arg:
        return types.ref(obj)
    if isinstance(obj, (InstanceObject, ClassObject, BuiltinInstanceObject)):
        return types.instance_type(obj)
    if isinstance(obj, ListObject):
        return TypeRef.builtin("list")
    if isinstance(obj, DictObject):
        return TypeRef.builtin("dict")
    if isinstance(obj, TupleObject):
        return TypeRef.builtin("tuple")
    if isinstance(obj, SetObject):
        return TypeRef.builtin("set")
    if isinstance(obj, GeneratorObject):
        return TypeRef.builtin("generator")
    if isinstance(obj, ConstantObject):
        tname = type(obj.value).__name__
        if tname == "NoneType":
            return TypeRef.builtin("NoneType")
        return TypeRef.builtin(tname)
    if isinstance(obj, (FunctionObject, MethodObject, BuiltinFunctionObject, BuiltinMethodObject)):
        return TypeRef.opaque(str(obj), obj)
    return types.instance_type(obj)


@dataclass(frozen=True)
class CallGraphMetrics:
    reachable_scopes: int
    context_edges: int
    plain_edges: int
    resolved_call_sites: int
    monomorphic_sites: int
    polymorphic_sites: int
    megamorphic_sites: int
    unresolved_call_sites: int
    monomorphic_rate: float
    mean_targets_per_site: float
    p95_targets_per_site: float
    max_targets_per_site: int
    all_callee_sites: int
    all_callee_monomorphic_sites: int
    all_callee_monomorphic_rate: float
    all_callee_mean_targets: float
    site_targets: Dict[str, FrozenSet[str]] = field(default_factory=dict, repr=False)
    all_site_targets: Dict[str, FrozenSet[str]] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reachable_scopes": self.reachable_scopes,
            "context_edges": self.context_edges,
            "plain_edges": self.plain_edges,
            "resolved_call_sites": self.resolved_call_sites,
            "monomorphic_sites": self.monomorphic_sites,
            "polymorphic_sites": self.polymorphic_sites,
            "megamorphic_sites": self.megamorphic_sites,
            "unresolved_call_sites": self.unresolved_call_sites,
            "monomorphic_rate": round(self.monomorphic_rate, 6),
            "mean_targets_per_site": round(self.mean_targets_per_site, 6),
            "p95_targets_per_site": round(self.p95_targets_per_site, 6),
            "max_targets_per_site": self.max_targets_per_site,
            "all_callee_sites": self.all_callee_sites,
            "all_callee_monomorphic_sites": self.all_callee_monomorphic_sites,
            "all_callee_monomorphic_rate": round(self.all_callee_monomorphic_rate, 6),
            "all_callee_mean_targets": round(self.all_callee_mean_targets, 6),
        }


@dataclass(frozen=True)
class AttributeSafetyMetrics:
    total_attr_sites: int
    must_safe_sites: int
    resolved_safe_sites: int
    may_fail_sites: int
    unresolved_base_sites: int
    must_safe_rate: float
    resolved_safe_rate: float
    site_statuses: Dict[str, str] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_attr_sites": self.total_attr_sites,
            "must_safe_sites": self.must_safe_sites,
            "resolved_safe_sites": self.resolved_safe_sites,
            "may_fail_sites": self.may_fail_sites,
            "unresolved_base_sites": self.unresolved_base_sites,
            "must_safe_rate": round(self.must_safe_rate, 6),
            "resolved_safe_rate": round(self.resolved_safe_rate, 6),
        }


@dataclass(frozen=True)
class CallBindingMetrics:
    checked_call_sites: int
    valid_sites: int
    maybe_valid_sites: int
    definitely_invalid_sites: int
    non_callable_sites: int
    valid_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_call_sites": self.checked_call_sites,
            "valid_sites": self.valid_sites,
            "maybe_valid_sites": self.maybe_valid_sites,
            "definitely_invalid_sites": self.definitely_invalid_sites,
            "non_callable_sites": self.non_callable_sites,
            "valid_rate": round(self.valid_rate, 6),
        }


@dataclass(frozen=True)
class IsinstanceFoldingMetrics:
    total_sites: int
    folded_true_sites: int
    folded_false_sites: int
    ambiguous_sites: int
    folded_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_sites": self.total_sites,
            "folded_true_sites": self.folded_true_sites,
            "folded_false_sites": self.folded_false_sites,
            "ambiguous_sites": self.ambiguous_sites,
            "folded_rate": round(self.folded_rate, 6),
        }


@dataclass(frozen=True)
class CastSafetyMetrics:
    attribute_safety: AttributeSafetyMetrics
    call_binding_safety: CallBindingMetrics
    isinstance_folding: IsinstanceFoldingMetrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attribute_safety": self.attribute_safety.to_dict(),
            "call_binding_safety": self.call_binding_safety.to_dict(),
            "isinstance_folding": self.isinstance_folding.to_dict(),
        }


@dataclass(frozen=True)
class AliasAndPointsToMetrics:
    total_user_bindings: int
    empty_bindings: int
    singleton_bindings: int
    singleton_rate: float
    mean_pts_size: float
    p50_pts_size: float
    p90_pts_size: float
    max_pts_size: int
    syntactic_user_vars: int
    syntactic_singleton_vars: int
    syntactic_singleton_rate: float
    alloc_singleton_vars: int
    alloc_singleton_rate: float
    widened_nodes: int
    alias_pairs_checked: int
    does_not_alias_pairs: int
    may_alias_pairs: int
    unknown_alias_pairs: int
    non_alias_rate: float
    syntactic_var_sizes: Dict[Tuple[str, str, str], int] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_user_bindings": self.total_user_bindings,
            "empty_bindings": self.empty_bindings,
            "singleton_bindings": self.singleton_bindings,
            "singleton_rate": round(self.singleton_rate, 6),
            "mean_pts_size": round(self.mean_pts_size, 6),
            "p50_pts_size": round(self.p50_pts_size, 6),
            "p90_pts_size": round(self.p90_pts_size, 6),
            "max_pts_size": self.max_pts_size,
            "syntactic_user_vars": self.syntactic_user_vars,
            "syntactic_singleton_vars": self.syntactic_singleton_vars,
            "syntactic_singleton_rate": round(self.syntactic_singleton_rate, 6),
            "alloc_singleton_vars": self.alloc_singleton_vars,
            "alloc_singleton_rate": round(self.alloc_singleton_rate, 6),
            "widened_nodes": self.widened_nodes,
            "alias_pairs_checked": self.alias_pairs_checked,
            "does_not_alias_pairs": self.does_not_alias_pairs,
            "may_alias_pairs": self.may_alias_pairs,
            "unknown_alias_pairs": self.unknown_alias_pairs,
            "non_alias_rate": round(self.non_alias_rate, 6),
        }


@dataclass(frozen=True)
class EscapeMetrics:
    total_user_allocs: int
    native_escaped_allocs: int
    global_closure_escaped_allocs: int
    scope_escaped_allocs: int
    scope_local_allocs: int
    scope_local_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_user_allocs": self.total_user_allocs,
            "native_escaped_allocs": self.native_escaped_allocs,
            "global_closure_escaped_allocs": self.global_closure_escaped_allocs,
            "scope_escaped_allocs": self.scope_escaped_allocs,
            "scope_local_allocs": self.scope_local_allocs,
            "scope_local_rate": round(self.scope_local_rate, 6),
        }


@dataclass(frozen=True)
class CapabilityClientMetrics:
    capability_count: int
    unique_capability_kinds: int
    unresolved_calls: int
    solver_complete: bool
    fixpoint_complete: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capability_count": self.capability_count,
            "unique_capability_kinds": self.unique_capability_kinds,
            "unresolved_calls": self.unresolved_calls,
            "solver_complete": self.solver_complete,
            "fixpoint_complete": self.fixpoint_complete,
        }


@dataclass(frozen=True)
class ClientPrecisionReport:
    stop_reason: str
    complete: bool
    fixpoint_complete: bool
    iterations: int
    modules_resolved: int
    call_graph: CallGraphMetrics
    cast_safety: CastSafetyMetrics
    points_to: AliasAndPointsToMetrics
    escape: EscapeMetrics
    capability: Optional[CapabilityClientMetrics] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "stop_reason": self.stop_reason,
            "complete": self.complete,
            "fixpoint_complete": self.fixpoint_complete,
            "iterations": self.iterations,
            "modules_resolved": self.modules_resolved,
            "call_graph": self.call_graph.to_dict(),
            "cast_safety": self.cast_safety.to_dict(),
            "points_to": self.points_to.to_dict(),
            "escape": self.escape.to_dict(),
        }
        if self.capability is not None:
            data["capability"] = self.capability.to_dict()
        return data


@dataclass(frozen=True)
class ClientComparisonReport:
    baseline_label: str
    candidate_label: str
    common_call_sites: int
    baseline_common_mono_rate: float
    candidate_common_mono_rate: float
    baseline_common_mean_targets: float
    candidate_common_mean_targets: float
    common_all_callee_sites: int
    baseline_common_all_mono_rate: float
    candidate_common_all_mono_rate: float
    common_attr_sites: int
    baseline_common_attr_safe_rate: float
    candidate_common_attr_safe_rate: float
    common_user_vars: int
    baseline_common_var_singleton_rate: float
    candidate_common_var_singleton_rate: float
    baseline_common_mean_pts_size: float
    candidate_common_mean_pts_size: float
    baseline_report: ClientPrecisionReport
    candidate_report: ClientPrecisionReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_label": self.baseline_label,
            "candidate_label": self.candidate_label,
            "common_call_sites": self.common_call_sites,
            "baseline_common_mono_rate": round(self.baseline_common_mono_rate, 6),
            "candidate_common_mono_rate": round(self.candidate_common_mono_rate, 6),
            "baseline_common_mean_targets": round(self.baseline_common_mean_targets, 6),
            "candidate_common_mean_targets": round(self.candidate_common_mean_targets, 6),
            "common_all_callee_sites": self.common_all_callee_sites,
            "baseline_common_all_mono_rate": round(self.baseline_common_all_mono_rate, 6),
            "candidate_common_all_mono_rate": round(self.candidate_common_all_mono_rate, 6),
            "common_attr_sites": self.common_attr_sites,
            "baseline_common_attr_safe_rate": round(self.baseline_common_attr_safe_rate, 6),
            "candidate_common_attr_safe_rate": round(self.candidate_common_attr_safe_rate, 6),
            "common_user_vars": self.common_user_vars,
            "baseline_common_var_singleton_rate": round(self.baseline_common_var_singleton_rate, 6),
            "candidate_common_var_singleton_rate": round(
                self.candidate_common_var_singleton_rate, 6
            ),
            "baseline_common_mean_pts_size": round(self.baseline_common_mean_pts_size, 6),
            "candidate_common_mean_pts_size": round(self.candidate_common_mean_pts_size, 6),
            "baseline": self.baseline_report.to_dict(),
            "candidate": self.candidate_report.to_dict(),
        }


@dataclass(frozen=True, order=True)
class DynamicTraceEdge:
    caller_file: str
    caller_line: int
    caller_qualname: str
    callee_file: str
    callee_qualname: str


@dataclass(frozen=True)
class DynamicTrace:
    edges: FrozenSet[DynamicTraceEdge]
    call_count: int


@dataclass(frozen=True)
class DynamicRecallReport:
    dynamic_unique_edges: int
    matched_exact_site_edges: int
    matched_by_qualname_edges: int
    missed_edges: int
    recall_exact_site: float
    recall_relaxed: float
    static_edges_on_dynamic_sites: int
    precision_over_dynamic_sites: float
    missed_samples: Tuple[DynamicTraceEdge, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dynamic_unique_edges": self.dynamic_unique_edges,
            "matched_exact_site_edges": self.matched_exact_site_edges,
            "matched_by_qualname_edges": self.matched_by_qualname_edges,
            "missed_edges": self.missed_edges,
            "recall_exact_site": round(self.recall_exact_site, 6),
            "recall_relaxed": round(self.recall_relaxed, 6),
            "static_edges_on_dynamic_sites": self.static_edges_on_dynamic_sites,
            "precision_over_dynamic_sites": round(self.precision_over_dynamic_sites, 6),
            "missed_samples": [
                {
                    "caller_file": e.caller_file,
                    "caller_line": e.caller_line,
                    "caller_qualname": e.caller_qualname,
                    "callee_file": e.callee_file,
                    "callee_qualname": e.callee_qualname,
                }
                for e in self.missed_samples
            ],
        }


def _evaluate_call_graph(
    result: Any, *, exclude_stubs: bool
) -> Tuple[CallGraphMetrics, Dict[Any, int]]:
    state = result.state
    cg = state.call_graph

    internal_sites: Set[Tuple[Any, Any]] = set()
    scopes_by_stmt: Dict[Any, Set[Any]] = defaultdict(set)
    for scope, _context, constraint in state._constraint_definitions:
        stmt_scope = getattr(scope, "stmt", None)
        if stmt_scope is not None:
            scopes_by_stmt[stmt_scope].add(scope)
        if isinstance(constraint, CallConstraint):
            if constraint.callee.name.startswith(_INTERNAL_CALL_PREFIXES):
                internal_sites.add((stmt_scope, constraint.call_site))

    reachable_scope_stmts: Set[Any] = set()
    for node in cg.get_nodes():
        if exclude_stubs and _is_stub_scope(node):
            continue
        reachable_scope_stmts.add(getattr(node, "stmt", node))

    site_targets: Dict[str, Set[str]] = defaultdict(set)
    for edge in cg.get_edges():
        callsite_ctx = edge.callsite
        scope = getattr(callsite_ctx, "scope", None)
        if exclude_stubs and _is_stub_scope(scope):
            continue
        scope_stmt = getattr(scope, "stmt", None)
        call_site = getattr(callsite_ctx, "content", callsite_ctx)
        if (scope_stmt, call_site) in internal_sites:
            continue
        site_key = _syntactic_call_site_key(callsite_ctx)
        callee_label = _scope_qualname(edge.callee)
        site_targets[site_key].add(callee_label)

    all_site_targets: Dict[str, Set[str]] = defaultdict(set)
    for event in state._semantic_events:
        if event.kind is not PointerEventKind.CALL:
            continue
        if exclude_stubs and _is_stub_scope(event.scope):
            continue
        constraint = event.constraint
        if not isinstance(constraint, CallConstraint):
            continue
        if constraint.callee.name.startswith(_INTERNAL_CALL_PREFIXES):
            continue
        scope_stmt = getattr(event.scope, "stmt", None)
        site_key = f"{_scope_qualname(scope_stmt)}:{_statement_location(constraint.call_site.statement)[0]}:{_statement_location(constraint.call_site.statement)[1]}:{constraint.call_site.statement}#{constraint.call_site.index}"
        all_site_targets[site_key].add(_callee_object_label(event.abstract_object))

    # Merge any Python call-graph edges (e.g. closed-function or summary edges)
    for site_key, targets in site_targets.items():
        all_site_targets[site_key].update(targets)

    unresolved_locs: Set[str] = set()
    for detail in result.unknown_details():
        kind = detail.get("kind")
        if kind not in ("callee_empty", "callee_non_callable"):
            continue
        loc = str(detail.get("location") or "")
        if exclude_stubs and _is_stub_location(loc):
            continue
        unresolved_locs.add(loc)

    frozen_site_targets = {k: frozenset(v) for k, v in site_targets.items()}
    frozen_all_targets = {k: frozenset(v) for k, v in all_site_targets.items()}
    counts = [len(v) for v in frozen_site_targets.values()]
    resolved_sites = len(counts)
    mono = sum(1 for c in counts if c == 1)
    poly = sum(1 for c in counts if 2 <= c <= 5)
    mega = sum(1 for c in counts if c > 5)

    all_counts = [len(v) for v in frozen_all_targets.values()]
    all_mono = sum(1 for c in all_counts if c == 1)

    metrics = CallGraphMetrics(
        reachable_scopes=len(reachable_scope_stmts),
        context_edges=cg.get_number_of_edges(),
        plain_edges=cg.num_plain_edges(),
        resolved_call_sites=resolved_sites,
        monomorphic_sites=mono,
        polymorphic_sites=poly,
        megamorphic_sites=mega,
        unresolved_call_sites=len(unresolved_locs),
        monomorphic_rate=(mono / resolved_sites) if resolved_sites else 0.0,
        mean_targets_per_site=(sum(counts) / resolved_sites) if resolved_sites else 0.0,
        p95_targets_per_site=_percentile(counts, 95),
        max_targets_per_site=max(counts, default=0),
        all_callee_sites=len(all_counts),
        all_callee_monomorphic_sites=all_mono,
        all_callee_monomorphic_rate=(all_mono / len(all_counts)) if all_counts else 0.0,
        all_callee_mean_targets=(sum(all_counts) / len(all_counts)) if all_counts else 0.0,
        site_targets=frozen_site_targets,
        all_site_targets=frozen_all_targets,
    )
    return metrics, {k: len(v) for k, v in scopes_by_stmt.items()}


def _is_attr_guaranteed(state: Any, obj: Any, fld: Field) -> Tuple[bool, bool, bool]:
    """Return ``(must_safe, resolved_nonempty, uncertain)`` for ``obj.fld``."""
    alloc_kind = getattr(getattr(obj, "alloc_site", None), "kind", None)
    if (
        alloc_kind is AllocKind.UNKNOWN
        or is_summary_object(obj)
        or isinstance(obj, NativeObject)
        or obj in state._dynamic_attr_written
    ):
        return False, False, True

    attr_name = fld.name
    if isinstance(obj, BuiltinInstanceObject):
        methods = state._get_builtin_methods_for_type(obj.builtin_type)
        has_builtin = bool(attr_name and attr_name in methods)
        return has_builtin, has_builtin, False
    if isinstance(obj, ListObject):
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type("list"))
        return has_builtin, has_builtin, False
    if isinstance(obj, DictObject):
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type("dict"))
        return has_builtin, has_builtin, False
    if isinstance(obj, SetObject):
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type("set"))
        return has_builtin, has_builtin, False
    if isinstance(obj, TupleObject):
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type("tuple"))
        return has_builtin, has_builtin, False
    if isinstance(obj, GeneratorObject):
        tname = "async_generator" if getattr(obj, "is_async", False) else "generator"
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type(tname))
        return has_builtin, has_builtin, False
    if isinstance(obj, ConstantObject):
        tname = type(obj.value).__name__
        has_builtin = bool(attr_name and attr_name in state._get_builtin_methods_for_type(tname))
        return has_builtin, has_builtin, False

    presence = state.get_attribute_presence(obj, fld)
    if presence.must_exist:
        return True, True, False
    resolved = presence.may_exist or not presence.points_to.is_empty()

    if isinstance(obj, InstanceObject) and obj.class_obj is not None:
        for ref in state.types.mro(TypeRef.user(obj.class_obj)):
            if ref.kind is TypeRefKind.USER and isinstance(ref.target, ClassObject):
                cls_pres = state.get_attribute_presence(ref.target, fld)
                if cls_pres.must_exist:
                    return True, True, False
                if cls_pres.may_exist or not cls_pres.points_to.is_empty():
                    resolved = True
            elif ref.kind is TypeRefKind.BUILTIN and attr_name:
                if attr_name in state._get_builtin_methods_for_type(ref.name):
                    return True, True, False
    elif isinstance(obj, ClassObject):
        for ref in state.types.mro(TypeRef.user(obj)):
            if ref.kind is TypeRefKind.USER and isinstance(ref.target, ClassObject):
                cls_pres = state.get_attribute_presence(ref.target, fld)
                if cls_pres.must_exist:
                    return True, True, False
                if cls_pres.may_exist or not cls_pres.points_to.is_empty():
                    resolved = True
    elif isinstance(obj, ModuleObject):
        mod_scope = state.get_internal_scope(obj)
        if mod_scope is not None and attr_name:
            gvar = state._get_variable_direct(
                mod_scope, mod_scope.context, attr_name, VariableKind.GLOBAL
            )
            if gvar is not None and not state.get_points_to(gvar).is_empty():
                resolved = True

    return False, resolved, False


def _is_dunder_name(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _evaluate_attribute_safety(state: Any, *, exclude_stubs: bool) -> AttributeSafetyMetrics:
    site_bases: Dict[str, Tuple[Field, Set[Any]]] = {}
    for scope, context, constraint in state._constraint_definitions:
        if exclude_stubs and _is_stub_scope(scope):
            continue
        if isinstance(constraint, LoadConstraint):
            fld = constraint.field
            if fld is None or fld.kind is not FieldKind.ATTRIBUTE:
                continue
            stmt = constraint.site
        elif isinstance(constraint, AttrReadConstraint):
            fld = attr(constraint.attr) if isinstance(constraint.attr, str) else constraint.attr
            if fld.kind is not FieldKind.ATTRIBUTE:
                continue
            stmt = getattr(constraint.call_site, "statement", None)
        else:
            continue
        if not fld.name or fld.name.startswith("$") or _is_dunder_name(fld.name):
            continue
        if constraint.base.name.startswith("$class_"):
            continue
        line, col = _statement_location(stmt)
        site_key = f"{_scope_qualname(scope)}:{line}:{col}:{fld.name}"
        entry = site_bases.get(site_key)
        if entry is None:
            entry = (fld, set())
            site_bases[site_key] = entry
        base_cvar = state.get_variable(scope, context, constraint.base)
        pts = state.get_points_to(base_cvar)
        if not pts.is_empty():
            entry[1].update(pts)

    must_safe = 0
    resolved_safe = 0
    may_fail = 0
    unresolved = 0
    statuses: Dict[str, str] = {}

    for site_key, (fld, objs) in site_bases.items():
        if not objs:
            unresolved += 1
            statuses[site_key] = "unresolved_base"
            continue
        all_must = True
        all_resolved = True
        any_uncertain = False
        for obj in objs:
            is_must, is_res, is_unc = _is_attr_guaranteed(state, obj, fld)
            if is_unc:
                any_uncertain = True
                all_must = False
                all_resolved = False
                break
            if not is_must:
                all_must = False
            if not is_res:
                all_resolved = False
        if not any_uncertain and all_must:
            must_safe += 1
            resolved_safe += 1
            statuses[site_key] = "must_safe"
        elif not any_uncertain and all_resolved:
            resolved_safe += 1
            statuses[site_key] = "resolved_safe"
        else:
            may_fail += 1
            statuses[site_key] = "may_fail"

    total = len(site_bases)
    return AttributeSafetyMetrics(
        total_attr_sites=total,
        must_safe_sites=must_safe,
        resolved_safe_sites=resolved_safe,
        may_fail_sites=may_fail,
        unresolved_base_sites=unresolved,
        must_safe_rate=(must_safe / total) if total else 0.0,
        resolved_safe_rate=(resolved_safe / total) if total else 0.0,
        site_statuses=statuses,
    )


def _evaluate_call_binding_and_isinstance(
    result: Any, *, exclude_stubs: bool
) -> Tuple[CallBindingMetrics, IsinstanceFoldingMetrics]:
    state = result.state
    call_binding_states: Dict[str, Set[BindingStatus]] = defaultdict(set)
    isinstance_outcomes: Dict[str, Set[bool]] = defaultdict(set)

    for event in state._semantic_events:
        if event.kind is not PointerEventKind.CALL:
            continue
        if exclude_stubs and _is_stub_scope(event.scope):
            continue
        constraint = event.constraint
        if not isinstance(constraint, CallConstraint):
            continue
        if constraint.callee.name.startswith(_INTERNAL_CALL_PREFIXES):
            continue

        site_key = _syntactic_call_site_key(constraint.call_site)
        obj = event.abstract_object

        if isinstance(obj, (FunctionObject, MethodObject)):
            func_ir = getattr(obj.alloc_site, "stmt", None)
            func_args = getattr(func_ir, "args", None)
            if func_args is not None:
                leading = (
                    1
                    if isinstance(obj, MethodObject)
                    and not getattr(func_ir, "is_static_method", False)
                    else 0
                )
                binding = bind_arguments(
                    state,
                    event.scope,
                    event.context,
                    func_args,
                    constraint,
                    leading_positional=leading,
                )
                call_binding_states[site_key].add(binding.status)

        elif isinstance(obj, BuiltinFunctionObject) and obj.function_name in (
            "isinstance",
            "issubclass",
        ):
            if len(constraint.args) >= 2 and not any(constraint.starred[:2]):
                arg0_var = state.get_variable(event.scope, event.context, constraint.args[0])
                arg1_var = state.get_variable(event.scope, event.context, constraint.args[1])
                arg0_pts = state.get_points_to(arg0_var)
                arg1_pts = state.get_points_to(arg1_var)
                as_type = obj.function_name == "issubclass"
                if arg0_pts.is_empty() or arg1_pts.is_empty():
                    isinstance_outcomes[site_key].update((True, False))
                    continue

                target_refs: List[TypeRef] = []
                unknown_target = False
                for t_obj in arg1_pts:
                    if isinstance(t_obj, TupleObject):
                        elem_ctx = state.get_field(event.scope, event.context, t_obj, elem())
                        elem_pts = state.get_points_to(elem_ctx)
                        if elem_pts.is_empty():
                            unknown_target = True
                            break
                        for nested in elem_pts:
                            ref = _object_type_ref(state, nested, as_type_arg=True)
                            if ref.is_opaque:
                                unknown_target = True
                                break
                            target_refs.append(ref)
                    else:
                        ref = _object_type_ref(state, t_obj, as_type_arg=True)
                        if ref.is_opaque:
                            unknown_target = True
                            break
                        target_refs.append(ref)
                    if unknown_target:
                        break

                if unknown_target or not target_refs:
                    isinstance_outcomes[site_key].update((True, False))
                    continue

                for val_obj in arg0_pts:
                    alloc_kind = getattr(getattr(val_obj, "alloc_site", None), "kind", None)
                    if alloc_kind is AllocKind.UNKNOWN or is_summary_object(val_obj):
                        isinstance_outcomes[site_key].update((True, False))
                        break
                    val_ref = _object_type_ref(state, val_obj, as_type_arg=as_type)
                    if val_ref.is_opaque:
                        isinstance_outcomes[site_key].update((True, False))
                        break
                    matched = any(state.types.is_subtype(val_ref, t_ref) for t_ref in target_refs)
                    isinstance_outcomes[site_key].add(matched)

    valid = sum(1 for statuses in call_binding_states.values() if statuses == {BindingStatus.VALID})
    invalid = sum(
        1
        for statuses in call_binding_states.values()
        if BindingStatus.DEFINITELY_INVALID in statuses
    )
    maybe = len(call_binding_states) - valid - invalid
    non_callable = len(
        {
            str(d.get("location") or "")
            for d in result.unknown_details()
            if d.get("kind") == "callee_non_callable"
            and (not exclude_stubs or not _is_stub_location(str(d.get("location") or "")))
        }
    )
    checked = len(call_binding_states)
    binding_metrics = CallBindingMetrics(
        checked_call_sites=checked,
        valid_sites=valid,
        maybe_valid_sites=maybe,
        definitely_invalid_sites=invalid,
        non_callable_sites=non_callable,
        valid_rate=(valid / checked) if checked else 0.0,
    )

    folded_true = sum(1 for outs in isinstance_outcomes.values() if outs == {True})
    folded_false = sum(1 for outs in isinstance_outcomes.values() if outs == {False})
    ambiguous = len(isinstance_outcomes) - folded_true - folded_false
    total_isinst = len(isinstance_outcomes)
    isinst_metrics = IsinstanceFoldingMetrics(
        total_sites=total_isinst,
        folded_true_sites=folded_true,
        folded_false_sites=folded_false,
        ambiguous_sites=ambiguous,
        folded_rate=((folded_true + folded_false) / total_isinst) if total_isinst else 0.0,
    )
    return binding_metrics, isinst_metrics


def _evaluate_alias_and_points_to(
    result: Any,
    *,
    exclude_stubs: bool,
    max_alias_vars_per_scope: int,
) -> AliasAndPointsToMetrics:
    state = result.state
    arena = state.arena
    empty_pts = state._empty_pts
    live_checker = getattr(state, "is_superseded_ssa_variable", None)

    seen_cvars: Set[Any] = set()
    binding_sizes: List[int] = []
    empty_count = 0
    singleton_count = 0

    syntactic_union: Dict[Tuple[str, str, str], PointsToSet] = {}
    scope_vars_map: Dict[str, Dict[str, PointsToSet]] = defaultdict(dict)
    incomplete_var_cvars = set(getattr(result._query, "_incomplete_variables", {}).keys())
    incomplete_scopes_map = set(getattr(result._query, "_incomplete_scopes", {}).keys())
    has_global_incomplete = (
        bool(getattr(result._query, "_global_incomplete_reasons", ()))
        or not result.fixpoint_complete
    )
    incomplete_syntactic_vars: Set[Tuple[str, str, str]] = set()

    def _record_cvar(cvar: Any, pts: PointsToSet) -> None:
        nonlocal empty_count, singleton_count
        if cvar in seen_cvars:
            return
        seen_cvars.add(cvar)
        scope = getattr(cvar, "scope", None)
        content = getattr(cvar, "content", None)
        if scope is None or not isinstance(content, Variable):
            return
        if exclude_stubs and _is_stub_scope(scope):
            return
        if content.name.startswith("$"):
            return
        ir_scope = getattr(scope, "stmt", None)
        if live_checker is not None and ir_scope is not None and live_checker(ir_scope, content):
            return

        visible = [obj for obj in pts if not isinstance(obj, TypeNewObject)]
        sz = len(visible)
        binding_sizes.append(sz)
        if sz == 0:
            empty_count += 1
        elif sz == 1:
            singleton_count += 1

        scope_label = _scope_qualname(scope)
        kind_label = getattr(getattr(content, "kind", None), "value", "unknown")
        syn_key = (scope_label, kind_label, content.name)
        prev = syntactic_union.get(syn_key)
        syntactic_union[syn_key] = pts if prev is None else prev.union(pts)
        if not pts.is_empty():
            prev_sc = scope_vars_map[scope_label].get(content.name)
            scope_vars_map[scope_label][content.name] = (
                pts if prev_sc is None else prev_sc.union(pts)
            )
        if has_global_incomplete or cvar in incomplete_var_cvars or scope in incomplete_scopes_map:
            incomplete_syntactic_vars.add(syn_key)

    for cvar, pts in list(state._env.items()):
        if hasattr(cvar, "scope") and isinstance(getattr(cvar, "content", None), Variable):
            _record_cvar(cvar, pts)

    for scope, context, constraint in state._constraint_definitions:
        if exclude_stubs and _is_stub_scope(scope):
            continue
        for attr_name in ("target", "source", "base", "callee"):
            var = getattr(constraint, attr_name, None)
            if isinstance(var, Variable) and not var.name.startswith("$"):
                cvar = state.get_variable(scope, context, var)
                if cvar not in seen_cvars:
                    _record_cvar(cvar, state.get_points_to(cvar))

    syntactic_sizes: Dict[Tuple[str, str, str], int] = {
        k: len(
            {
                (type(obj), getattr(obj, "alloc_site", obj))
                for obj in pts
                if not isinstance(obj, TypeNewObject)
            }
        )
        for k, pts in syntactic_union.items()
    }
    raw_syntactic_sizes = {
        k: sum(1 for obj in pts if not isinstance(obj, TypeNewObject))
        for k, pts in syntactic_union.items()
    }
    syn_total = len(raw_syntactic_sizes)
    syn_single = sum(1 for sz in raw_syntactic_sizes.values() if sz == 1)
    alloc_single = sum(1 for sz in syntactic_sizes.values() if sz == 1)

    widened_nodes = sum(
        1 for d in result.unknown_details() if d.get("kind") == "points_to_widening"
    )

    alias_checked = 0
    does_not_alias = 0
    may_alias = 0
    unknown_alias = 0
    for scope_label, name_pts in scope_vars_map.items():
        if len(name_pts) < 2:
            continue
        names = sorted(name_pts.keys())[:max_alias_vars_per_scope]
        pts_list = [name_pts[n] for n in names]
        n_vars = len(names)
        for i in range(n_vars):
            p1 = pts_list[i]
            for j in range(i + 1, n_vars):
                p2 = pts_list[j]
                alias_checked += 1
                if p1.arena is p2.arena and p1.arena is arena:
                    overlaps = bool(
                        (p1.objs_mask & p2.objs_mask)
                        | (p1.classmethods_mask & p2.classmethods_mask)
                        | (p1.instancemethods_mask & p2.instancemethods_mask)
                    )
                else:
                    overlaps = not p1.intersection(p2).is_empty()
                if overlaps:
                    may_alias += 1
                elif not result.complete and (
                    has_global_incomplete
                    or any(
                        k[0] == scope_label and k[2] in (names[i], names[j])
                        for k in incomplete_syntactic_vars
                    )
                ):
                    unknown_alias += 1
                else:
                    does_not_alias += 1

    total_bindings = len(binding_sizes)
    return AliasAndPointsToMetrics(
        total_user_bindings=total_bindings,
        empty_bindings=empty_count,
        singleton_bindings=singleton_count,
        singleton_rate=(singleton_count / total_bindings) if total_bindings else 0.0,
        mean_pts_size=(sum(binding_sizes) / total_bindings) if total_bindings else 0.0,
        p50_pts_size=statistics.median(binding_sizes) if binding_sizes else 0.0,
        p90_pts_size=_percentile(binding_sizes, 90),
        max_pts_size=max(binding_sizes, default=0),
        syntactic_user_vars=syn_total,
        syntactic_singleton_vars=syn_single,
        syntactic_singleton_rate=(syn_single / syn_total) if syn_total else 0.0,
        alloc_singleton_vars=alloc_single,
        alloc_singleton_rate=(alloc_single / syn_total) if syn_total else 0.0,
        widened_nodes=widened_nodes,
        alias_pairs_checked=alias_checked,
        does_not_alias_pairs=does_not_alias,
        may_alias_pairs=may_alias,
        unknown_alias_pairs=unknown_alias,
        non_alias_rate=(does_not_alias / alias_checked) if alias_checked else 0.0,
        syntactic_var_sizes=syntactic_sizes,
    )


def _evaluate_escape(result: Any, *, exclude_stubs: bool) -> EscapeMetrics:
    state = result.state
    stub_alloc_stmts: Set[Any] = set()
    if exclude_stubs:
        for scope, _context, constraint in state._constraint_definitions:
            if not _is_stub_scope(scope):
                continue
            alloc_site = getattr(constraint, "alloc_site", None)
            if alloc_site is not None and getattr(alloc_site, "stmt", None) is not None:
                stub_alloc_stmts.add(alloc_site.stmt)
            call_site = getattr(constraint, "call_site", None)
            if call_site is not None and getattr(call_site, "statement", None) is not None:
                stub_alloc_stmts.add(call_site.statement)

    def _is_user_alloc(obj: Any) -> bool:
        if not isinstance(obj, _USER_HEAP_ALLOC_TYPES):
            return False
        stmt = getattr(getattr(obj, "alloc_site", None), "stmt", None)
        if exclude_stubs and (
            stmt in stub_alloc_stmts or (stmt is not None and _is_stub_scope(stmt))
        ):
            return False
        return True

    user_allocs: Set[Any] = set()

    global_closure_roots: Set[Any] = set(state._escaped_objects)
    return_roots: Set[Any] = set()
    for cvar, pts in state._env.items():
        if not hasattr(cvar, "scope"):
            continue
        content = getattr(cvar, "content", None)
        if not isinstance(content, Variable):
            continue
        if pts.is_empty():
            continue
        in_stub = exclude_stubs and _is_stub_scope(cvar.scope)
        kind = content.kind
        if kind in (VariableKind.GLOBAL, VariableKind.CELL, VariableKind.NONLOCAL):
            for obj in pts:
                if isinstance(obj, _USER_HEAP_ALLOC_TYPES):
                    global_closure_roots.add(obj)
                if not in_stub and _is_user_alloc(obj):
                    user_allocs.add(obj)
        elif content.name == "$return":
            for obj in pts:
                if isinstance(obj, _USER_HEAP_ALLOC_TYPES):
                    return_roots.add(obj)
                if not in_stub and _is_user_alloc(obj):
                    user_allocs.add(obj)
        elif not in_stub:
            for obj in pts:
                if _is_user_alloc(obj):
                    user_allocs.add(obj)

    for vars_map in (*state._heap.cell_vars.values(), *state._heap.nonlocal_vars.values()):
        for captured_cvar in vars_map.values():
            if captured_cvar is None:
                continue
            for obj in state.get_points_to(captured_cvar):
                if isinstance(obj, _USER_HEAP_ALLOC_TYPES):
                    global_closure_roots.add(obj)

    field_adj: Dict[Any, Set[Any]] = defaultdict(set)
    for (owner_obj, _fld), fa in state._field_accesses.items():
        field_ctx = state._field_ctx_cache.get((owner_obj, _fld))
        if field_ctx is None:
            continue
        pts = state.get_points_to(field_ctx)
        if pts.is_empty():
            continue
        targets = field_adj[owner_obj]
        for child in pts:
            if isinstance(child, _USER_HEAP_ALLOC_TYPES):
                targets.add(child)

    def _bfs(seeds: Set[Any]) -> Set[Any]:
        visited = set(seeds)
        queue = deque(seeds)
        while queue:
            cur = queue.popleft()
            for nxt in field_adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return visited

    global_escaped = _bfs(global_closure_roots)
    scope_escaped = _bfs(global_closure_roots | return_roots)

    native_cnt = sum(1 for o in user_allocs if o in state._escaped_objects)
    global_cnt = sum(1 for o in user_allocs if o in global_escaped)
    scope_esc_cnt = sum(1 for o in user_allocs if o in scope_escaped)
    total = len(user_allocs)
    local_cnt = total - scope_esc_cnt
    return EscapeMetrics(
        total_user_allocs=total,
        native_escaped_allocs=native_cnt,
        global_closure_escaped_allocs=global_cnt,
        scope_escaped_allocs=scope_esc_cnt,
        scope_local_allocs=local_cnt,
        scope_local_rate=(local_cnt / total) if total else 0.0,
    )


def evaluate_clients(
    result: Any,
    *,
    capability_result: Any = None,
    exclude_stubs: bool = True,
    max_alias_vars_per_scope: int = 25,
) -> ClientPrecisionReport:
    """Compute pointer-analysis client metrics from a solved ``PointerAnalysisResult``."""
    cg_metrics, _ = _evaluate_call_graph(result, exclude_stubs=exclude_stubs)
    attr_metrics = _evaluate_attribute_safety(result.state, exclude_stubs=exclude_stubs)
    bind_metrics, isinst_metrics = _evaluate_call_binding_and_isinstance(
        result, exclude_stubs=exclude_stubs
    )
    alias_metrics = _evaluate_alias_and_points_to(
        result,
        exclude_stubs=exclude_stubs,
        max_alias_vars_per_scope=max_alias_vars_per_scope,
    )
    escape_metrics = _evaluate_escape(result, exclude_stubs=exclude_stubs)

    cap_metrics: Optional[CapabilityClientMetrics] = None
    if capability_result is not None:
        caps = (
            getattr(capability_result, "findings", None)
            if hasattr(capability_result, "findings")
            else getattr(capability_result, "capabilities", ())
        ) or ()
        diagnostics = getattr(capability_result, "diagnostics", ()) or ()
        coverage = getattr(capability_result, "coverage", {}) or {}
        unresolved = sum(
            1 for d in diagnostics if getattr(d, "kind", None) in ("unknown", "unsupported")
        )
        kinds = {getattr(c, "capability", c) for c in caps}
        cap_metrics = CapabilityClientMetrics(
            capability_count=len(caps),
            unique_capability_kinds=len(kinds),
            unresolved_calls=unresolved,
            solver_complete=bool(coverage.get("solver_complete", result.complete)),
            fixpoint_complete=bool(coverage.get("fixpoint_complete", result.fixpoint_complete)),
        )

    stats = result.statistics()
    return ClientPrecisionReport(
        stop_reason=result.stop_reason,
        complete=result.complete,
        fixpoint_complete=result.fixpoint_complete,
        iterations=int(stats.get("iterations", 0) or 0),
        modules_resolved=int(stats.get("modules", 0) or 0),
        call_graph=cg_metrics,
        cast_safety=CastSafetyMetrics(
            attribute_safety=attr_metrics,
            call_binding_safety=bind_metrics,
            isinstance_folding=isinst_metrics,
        ),
        points_to=alias_metrics,
        escape=escape_metrics,
        capability=cap_metrics,
    )


def compare_client_reports(
    baseline_label: str,
    baseline_result: Any,
    candidate_label: str,
    candidate_result: Any,
    *,
    baseline_capability: Any = None,
    candidate_capability: Any = None,
    exclude_stubs: bool = True,
) -> ClientComparisonReport:
    """Compare two k-CFA runs normalized over common reached syntactic sites."""
    base_rep = evaluate_clients(
        baseline_result, capability_result=baseline_capability, exclude_stubs=exclude_stubs
    )
    cand_rep = evaluate_clients(
        candidate_result, capability_result=candidate_capability, exclude_stubs=exclude_stubs
    )

    common_sites = sorted(
        set(base_rep.call_graph.site_targets) & set(cand_rep.call_graph.site_targets)
    )
    if common_sites:
        b_counts = [len(base_rep.call_graph.site_targets[s]) for s in common_sites]
        c_counts = [len(cand_rep.call_graph.site_targets[s]) for s in common_sites]
        b_mono = sum(1 for x in b_counts if x == 1) / len(common_sites)
        c_mono = sum(1 for x in c_counts if x == 1) / len(common_sites)
        b_mean = sum(b_counts) / len(common_sites)
        c_mean = sum(c_counts) / len(common_sites)
    else:
        b_mono = c_mono = b_mean = c_mean = 0.0

    common_all_sites = sorted(
        set(base_rep.call_graph.all_site_targets) & set(cand_rep.call_graph.all_site_targets)
    )
    if common_all_sites:
        b_all_mono = sum(
            1 for s in common_all_sites if len(base_rep.call_graph.all_site_targets[s]) == 1
        ) / len(common_all_sites)
        c_all_mono = sum(
            1 for s in common_all_sites if len(cand_rep.call_graph.all_site_targets[s]) == 1
        ) / len(common_all_sites)
    else:
        b_all_mono = c_all_mono = 0.0

    common_attrs = sorted(
        set(base_rep.cast_safety.attribute_safety.site_statuses)
        & set(cand_rep.cast_safety.attribute_safety.site_statuses)
    )
    if common_attrs:
        b_attr_safe = sum(
            1
            for s in common_attrs
            if base_rep.cast_safety.attribute_safety.site_statuses[s]
            in ("must_safe", "resolved_safe")
        ) / len(common_attrs)
        c_attr_safe = sum(
            1
            for s in common_attrs
            if cand_rep.cast_safety.attribute_safety.site_statuses[s]
            in ("must_safe", "resolved_safe")
        ) / len(common_attrs)
    else:
        b_attr_safe = c_attr_safe = 0.0

    common_vars = sorted(
        set(base_rep.points_to.syntactic_var_sizes) & set(cand_rep.points_to.syntactic_var_sizes)
    )
    if common_vars:
        b_vsizes = [base_rep.points_to.syntactic_var_sizes[k] for k in common_vars]
        c_vsizes = [cand_rep.points_to.syntactic_var_sizes[k] for k in common_vars]
        b_vsingle = sum(1 for x in b_vsizes if x == 1) / len(common_vars)
        c_vsingle = sum(1 for x in c_vsizes if x == 1) / len(common_vars)
        b_vmean = sum(b_vsizes) / len(common_vars)
        c_vmean = sum(c_vsizes) / len(common_vars)
    else:
        b_vsingle = c_vsingle = b_vmean = c_vmean = 0.0

    return ClientComparisonReport(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        common_call_sites=len(common_sites),
        baseline_common_mono_rate=b_mono,
        candidate_common_mono_rate=c_mono,
        baseline_common_mean_targets=b_mean,
        candidate_common_mean_targets=c_mean,
        common_all_callee_sites=len(common_all_sites),
        baseline_common_all_mono_rate=b_all_mono,
        candidate_common_all_mono_rate=c_all_mono,
        common_attr_sites=len(common_attrs),
        baseline_common_attr_safe_rate=b_attr_safe,
        candidate_common_attr_safe_rate=c_attr_safe,
        common_user_vars=len(common_vars),
        baseline_common_var_singleton_rate=b_vsingle,
        candidate_common_var_singleton_rate=c_vsingle,
        baseline_common_mean_pts_size=b_vmean,
        candidate_common_mean_pts_size=c_vmean,
        baseline_report=base_rep,
        candidate_report=cand_rep,
    )


def trace_python_execution(
    target: Callable[[], Any] | str | Path,
    *,
    project_roots: Iterable[str | Path] = (),
    argv: Sequence[str] = (),
    extra_sys_paths: Iterable[str | Path] = (),
) -> DynamicTrace:
    """Record runtime call edges under ``project_roots`` using ``sys.monitoring``."""
    roots = tuple(str(Path(r).resolve()) for r in project_roots)
    if not roots and isinstance(target, (str, Path)):
        roots = (str(Path(target).resolve().parent),)

    root_cache: Dict[str, Optional[str]] = {}

    def _resolved_in_roots(filename: Optional[str]) -> Optional[str]:
        if not filename or filename.startswith("<"):
            return None
        cached = root_cache.get(filename, "")
        if cached != "":
            return cached
        try:
            resolved = str(Path(filename).resolve())
        except Exception:
            root_cache[filename] = None
            return None
        ok = (not roots) or any(
            resolved == root or resolved.startswith(root + "/") for root in roots
        )
        res = resolved if ok else None
        root_cache[filename] = res
        return res

    edges: Set[DynamicTraceEdge] = set()
    call_count = 0
    monitoring = getattr(sys, "monitoring", None)
    code_lines_cache: Dict[Any, List[int]] = {}
    type_file_cache: Dict[type, Optional[str]] = {}

    def _resolve_callee(callable_obj: Any) -> Optional[Tuple[str, str]]:
        target_fn = getattr(callable_obj, "__func__", callable_obj)
        callee_code = getattr(target_fn, "__code__", None)
        if callee_code is not None:
            resolved = _resolved_in_roots(callee_code.co_filename)
            if resolved is None:
                return None
            qual = str(getattr(callee_code, "co_qualname", callee_code.co_name))
            return resolved, qual
        if isinstance(callable_obj, type):
            if callable_obj in type_file_cache:
                resolved = type_file_cache[callable_obj]
            else:
                mod = sys.modules.get(getattr(callable_obj, "__module__", ""))
                mod_file = getattr(mod, "__file__", None)
                resolved = _resolved_in_roots(mod_file)
                type_file_cache[callable_obj] = resolved
            if resolved is None:
                return None
            qual = str(getattr(callable_obj, "__qualname__", callable_obj.__name__))
            return resolved, qual
        return None

    if monitoring is not None:
        tool_id = None
        for candidate_id in (monitoring.PROFILER_ID, monitoring.OPTIMIZER_ID, 3, 4):
            try:
                if monitoring.get_tool(candidate_id) is None:
                    monitoring.use_tool_id(candidate_id, "pyflow_kcfa_oracle")
                    tool_id = candidate_id
                    break
            except Exception:
                continue

        if tool_id is not None:

            def _on_call(caller_code: Any, offset: int, callable_obj: Any, _arg0: Any) -> Any:
                nonlocal call_count
                caller_file = _resolved_in_roots(caller_code.co_filename)
                if caller_file is None:
                    return monitoring.DISABLE
                caller_qual = str(getattr(caller_code, "co_qualname", caller_code.co_name))
                if caller_file == _EVALUATION_MODULE_FILE and caller_qual in {
                    "_invoke_trace_target",
                    "trace_python_execution",
                }:
                    return None
                callee_info = _resolve_callee(callable_obj)
                if callee_info is None:
                    return None
                callee_file, callee_qual = callee_info
                lines = code_lines_cache.get(caller_code)
                if lines is None:
                    lines = [int(pos[0] or 0) for pos in caller_code.co_positions()]
                    code_lines_cache[caller_code] = lines
                idx = offset // 2
                caller_line = (
                    lines[idx] if idx < len(lines) else int(caller_code.co_firstlineno or 0)
                )
                call_count += 1
                edges.add(
                    DynamicTraceEdge(
                        caller_file=caller_file,
                        caller_line=caller_line,
                        caller_qualname=str(
                            getattr(caller_code, "co_qualname", caller_code.co_name)
                        ),
                        callee_file=callee_file,
                        callee_qualname=callee_qual,
                    )
                )
                return None

            monitoring.register_callback(tool_id, monitoring.events.CALL, _on_call)
            monitoring.set_events(tool_id, monitoring.events.CALL)
            try:
                _invoke_trace_target(target, argv=argv, extra_sys_paths=extra_sys_paths)
            finally:
                monitoring.set_events(tool_id, 0)
                monitoring.register_callback(tool_id, monitoring.events.CALL, None)
                monitoring.free_tool_id(tool_id)
            return DynamicTrace(edges=frozenset(edges), call_count=call_count)

    # Fallback profiler path
    def _profile(frame, event, _arg):
        nonlocal call_count
        if event != "call":
            return
        callee_code = frame.f_code
        callee_file = _resolved_in_roots(callee_code.co_filename)
        if callee_file is None:
            return
        caller_frame = frame.f_back
        if caller_frame is None:
            return
        caller_code = caller_frame.f_code
        caller_file = _resolved_in_roots(caller_code.co_filename)
        if caller_file is None:
            return
        caller_qual = str(getattr(caller_code, "co_qualname", caller_code.co_name))
        if caller_file == _EVALUATION_MODULE_FILE and caller_qual in {
            "_invoke_trace_target",
            "trace_python_execution",
        }:
            return
        if (
            callee_file == caller_file
            and getattr(callee_code, "co_firstlineno", -1) == caller_frame.f_lineno
            and getattr(caller_code, "co_qualname", caller_code.co_name) == "<module>"
        ):
            # Class body evaluation during module import, not an invocation
            return
        call_count += 1
        edges.add(
            DynamicTraceEdge(
                caller_file=caller_file,
                caller_line=int(caller_frame.f_lineno or 0),
                caller_qualname=str(getattr(caller_code, "co_qualname", caller_code.co_name)),
                callee_file=callee_file,
                callee_qualname=str(getattr(callee_code, "co_qualname", callee_code.co_name)),
            )
        )

    old_prof = sys.getprofile()
    sys.setprofile(_profile)
    try:
        _invoke_trace_target(target, argv=argv, extra_sys_paths=extra_sys_paths)
    finally:
        sys.setprofile(old_prof)
    return DynamicTrace(edges=frozenset(edges), call_count=call_count)


def _invoke_trace_target(
    target: Callable[[], Any] | str | Path,
    *,
    argv: Sequence[str],
    extra_sys_paths: Iterable[str | Path],
) -> None:
    if callable(target):
        target()
        return
    old_argv = list(sys.argv)
    old_path = list(sys.path)
    try:
        script_path = str(Path(target).resolve())
        sys.argv = [script_path, *argv]
        for extra in reversed([str(Path(p).resolve()) for p in extra_sys_paths]):
            if extra not in sys.path:
                sys.path.insert(0, extra)
        runpy.run_path(script_path, run_name="__main__")
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path


def _norm_qualname_suffix(qualname: str) -> str:
    return qualname.replace(".<locals>.", ".").split(".")[-1]


def _qualnames_compatible(static_q: str, dyn_q: str) -> bool:
    if static_q == dyn_q:
        return True
    s_norm = static_q.replace(".<locals>.", ".")
    d_norm = dyn_q.replace(".<locals>.", ".")
    if s_norm == d_norm or s_norm.endswith("." + d_norm) or d_norm.endswith("." + s_norm):
        return True
    # Match class instantiation __init__ / __new__ or local short names
    if _norm_qualname_suffix(s_norm) == _norm_qualname_suffix(d_norm):
        return True
    return False


def evaluate_dynamic_recall(
    result: Any,
    trace: DynamicTrace,
) -> DynamicRecallReport:
    """Measure static k-CFA soundness recall against a recorded ``DynamicTrace``."""
    cg = result.state.call_graph
    static_by_file_line: Dict[Tuple[str, int], Set[str]] = defaultdict(set)
    static_by_caller_qual: Dict[str, Set[str]] = defaultdict(set)

    for edge in cg.get_edges():
        callsite_ctx = edge.callsite
        caller_scope = getattr(callsite_ctx, "scope", None)
        call_site = getattr(callsite_ctx, "content", callsite_ctx)
        stmt = getattr(call_site, "statement", None)
        caller_file = _scope_filename(caller_scope)
        if caller_file and not caller_file.startswith("<"):
            caller_file = str(Path(caller_file).resolve())
        line, _ = _statement_location(stmt)
        caller_q = _scope_qualname(caller_scope)

        callee_stmt = getattr(edge.callee, "stmt", edge.callee)
        callee_q = _scope_qualname(callee_stmt)
        static_by_file_line[(caller_file, line)].add(callee_q)
        static_by_caller_qual[caller_q].add(callee_q)

        # Class call edges target ClassObject (IRScopeGraph with kind == "class") or __init__ / __new__
        if (
            isinstance(callee_stmt, type)
            or getattr(getattr(callee_stmt, "lexical", None), "kind", None) == "class"
        ):
            static_by_file_line[(caller_file, line)].add(f"{callee_q}.__init__")
            static_by_caller_qual[caller_q].add(f"{callee_q}.__init__")
        if callee_q.endswith(".__init__"):
            cls_q = callee_q[: -len(".__init__")]
            static_by_file_line[(caller_file, line)].add(cls_q)
            static_by_caller_qual[caller_q].add(cls_q)

    for event in result.state._semantic_events:
        if event.kind is not PointerEventKind.CALL:
            continue
        constraint = event.constraint
        if not isinstance(constraint, CallConstraint):
            continue
        caller_file = _scope_filename(event.scope)
        if caller_file and not caller_file.startswith("<"):
            caller_file = str(Path(caller_file).resolve())
        line, _ = _statement_location(getattr(constraint.call_site, "statement", None))
        caller_q = _scope_qualname(event.scope)
        obj = event.abstract_object
        if isinstance(obj, (FunctionObject, MethodObject, ClassObject)):
            lbl = _callee_object_label(obj)
            static_by_file_line[(caller_file, line)].add(lbl)
            static_by_caller_qual[caller_q].add(lbl)

    # Ignore top-level <module> import wrapper calls that Python traces at runtime
    relevant_dyn = [e for e in trace.edges if e.callee_qualname != "<module>"]
    matched_exact = 0
    matched_relaxed = 0
    missed: List[DynamicTraceEdge] = []
    covered_sites: Set[Tuple[str, int]] = set()

    for de in relevant_dyn:
        exact_targets = set()
        for delta in (0, -1, 1):
            exact_targets.update(
                static_by_file_line.get((de.caller_file, de.caller_line + delta), ())
            )
        if any(_qualnames_compatible(st, de.callee_qualname) for st in exact_targets):
            matched_exact += 1
            matched_relaxed += 1
            covered_sites.add((de.caller_file, de.caller_line))
            continue

        relaxed_targets: Set[str] = set()
        for cq, targets in static_by_caller_qual.items():
            if de.caller_qualname == "<module>" and cq.endswith(Path(de.caller_file).stem):
                relaxed_targets.update(targets)
            elif _qualnames_compatible(cq, de.caller_qualname):
                relaxed_targets.update(targets)
        if any(_qualnames_compatible(st, de.callee_qualname) for st in relaxed_targets):
            matched_relaxed += 1
            covered_sites.add((de.caller_file, de.caller_line))
        else:
            missed.append(de)

    static_on_dyn_sites = sum(
        len(static_by_file_line.get((f, ln), ())) for (f, ln) in covered_sites
    )
    total_dyn = len(relevant_dyn)
    return DynamicRecallReport(
        dynamic_unique_edges=total_dyn,
        matched_exact_site_edges=matched_exact,
        matched_by_qualname_edges=matched_relaxed,
        missed_edges=len(missed),
        recall_exact_site=(matched_exact / total_dyn) if total_dyn else 1.0,
        recall_relaxed=(matched_relaxed / total_dyn) if total_dyn else 1.0,
        static_edges_on_dynamic_sites=static_on_dyn_sites,
        precision_over_dynamic_sites=(
            (matched_exact / static_on_dyn_sites) if static_on_dyn_sites else 1.0
        ),
        missed_samples=tuple(sorted(missed)[:20]),
    )
