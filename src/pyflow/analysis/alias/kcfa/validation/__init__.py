"""Opt-in consistency checks over a solved k-CFA result."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from pyflow.ir.canonical import IRScopeGraph, MakeClass, MakeFunc

from ..analysis.pointer.kcfa.context import CallStringContext, Ctx
from ..analysis.pointer.kcfa.object import AllocSite
from ..analysis.pointer.kcfa.pointer_flow_graph import GuardNode, NormalNode, PointerFlowKind
from ..analysis.pointer.kcfa.points_to_set import AnalysisArena


@dataclass(frozen=True, order=True)
class Violation:
    invariant: str
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    violations: tuple[Violation, ...]
    checked: dict[str, int]
    skipped: tuple[str, ...]

    @property
    def valid(self):
        return not self.violations

    def to_dict(self):
        return {**asdict(self), "valid": self.valid}


def _shape(state):
    return (
        state.facts.epoch,
        len(state._env),
        len(state._field_accesses),
        len(state._field_ctx_cache),
        len(state._normal_nodes),
        sum(len(v) for v in state._heap.heap.values()),
        len(state.arena._id_to_obj),
        len(state.pointer_flow_graph.edges),
        len(state.call_graph.get_edges()),
    )


def _mask(pts):
    return pts.objs_mask | pts.classmethods_mask | pts.instancemethods_mask


def _valid_context(ctx, expected):
    if type(ctx) is not type(expected):
        return False
    if isinstance(ctx, CallStringContext):
        # Decorator dispatch preserves a short construction prefix.
        limit = ctx.k
        if (
            ctx.k in (1, 2)
            and ctx.call_sites
            and isinstance(ctx.call_sites[0].statement, (MakeClass, MakeFunc, IRScopeGraph))
        ):
            limit = 3
        return ctx.k == expected.k and len(ctx.call_sites) <= limit
    if hasattr(ctx, "call_k"):
        return (
            ctx.call_k == expected.call_k
            and ctx.obj_depth == expected.obj_depth
            and len(ctx.call_sites) <= ctx.call_k
            and len(ctx.alloc_sites) <= ctx.obj_depth
        )
    return ctx.depth == expected.depth and all(
        len(getattr(ctx, name, ())) <= ctx.depth
        for name in ("alloc_sites", "types", "params", "receivers")
    )


def validate_analysis(result) -> ValidationReport:
    """Check structural invariants even if a solver budget interrupted propagation."""
    state, rel = result.state, result.relations
    before = _shape(state)
    counts = Counter()
    issues = set()
    skipped = []

    def check(name, condition, subject):
        counts[name] += 1
        if not condition:
            issues.add(Violation(name, str(subject)))

    arena, env = state.arena, state._env
    for location, pts in env.items():
        check(
            "arena",
            pts.is_empty()
            or (pts.arena is arena and _mask(pts).bit_length() <= len(arena._id_to_obj)),
            location,
        )
    selector = state.context_selector
    for i, obj in enumerate(arena._id_to_obj):
        if selector:
            check(
                "heap_context",
                selector.allocation_policy.identity(obj) == (obj.context, obj.alloc_site),
                obj,
            )

        check(
            "allocation",
            isinstance(obj.alloc_site, AllocSite) and arena._obj_to_id.get(obj) == i,
            obj,
        )
    for owner, field, cell in rel.field_cells():
        check(
            "field_owner",
            cell.content.obj == owner
            and cell.content.field == field
            and state._field_ctx_cache.get((owner, field), cell) == cell,
            cell,
        )
    for scope in rel.reachable_contexts():
        if selector:
            check("context", _valid_context(scope.context, selector.empty_context()), scope)

    graph = state.pointer_flow_graph
    for member, rep in graph._redirections.items():
        check(
            "scc",
            member in graph._scc_members.get(rep, ()) and rep not in graph._redirections,
            member,
        )
    for rep, members in graph._scc_members.items():
        for member in members:
            check("scc", graph._redirections.get(member) == rep, member)

    # Never decode foreign or dangling bits, nor traverse malformed redirects.
    if not issues:
        if result.fixpoint_complete:
            _check_propagation(result, check, skipped)
        else:
            skipped.append("propagation: solver did not reach a fixed point")
        for var in result.raw.query()._incomplete_variables:
            check("unknown_propagation", not result.completeness.for_variable(var).complete, var)
        for var, _ in rel.bindings():
            rel.resolve(var.scope, var.context, var.content)
        for obj, field, _ in rel.field_cells():
            result.raw.query().get_field(obj, field)
    check("query_immutability", before == _shape(state), "solver stores changed during validation")
    return ValidationReport(tuple(sorted(issues)), dict(sorted(counts.items())), tuple(skipped))


def _check_propagation(result, check, skipped):
    state, rel = result.state, result.relations
    graph = state.pointer_flow_graph
    scratch = AnalysisArena()
    widened = state.facts.get("solver.widened_points_to_nodes", ())
    if widened:
        skipped.append("inclusion at widened destinations")

    def points(node):
        if isinstance(node, NormalNode):
            node = node.var
        return state._env.get(node, state._empty_pts)

    def contains(name, expected, target):
        actual = points(target)
        if expected.arena is actual.arena:
            missing = bool(_mask(expected) & ~_mask(actual))
        else:
            missing = not set(expected).issubset(actual)
        if missing and widened:
            node = NormalNode(target) if isinstance(target, Ctx) else target
            if graph.representative(node) in widened:
                return
        check(name, not missing, target)

    for member, rep in graph._redirections.items():
        check("scc_values", _mask(points(member)) == _mask(points(rep)), member)
    for edge in graph.get_edges():
        check(
            "edge_index",
            edge in graph.get_succs(edge.source) and edge in graph.get_preds(edge.target),
            edge,
        )
        if graph.representative(edge.target) in widened:
            continue
        if isinstance(edge.target, GuardNode):
            # Guard callbacks can install new dependencies. Check recorded
            # outputs instead of invoking them on finalized state.
            check(
                "guard", not (edge.target.accepted_mask & ~_mask(points(edge.target))), edge.target
            )
            continue
        expected = points(edge.source)
        if edge.kind != PointerFlowKind.NORMAL or not isinstance(edge.target, NormalNode):
            expected = graph.flow_through_edge(edge, expected.rebase(scratch))
        contains("pfg_closure", expected, edge.target)
    for row in rel.argument_bindings():
        check(
            "formal", row.formal.content.name in row.formal.scope.stmt.get_arg_names(), row.formal
        )
        contains("argument", points(row.source), row.destination)
    for row in rel.return_flows():
        contains("return", points(row.source), row.target)
    for baseline in state.hydrated_points:
        for var, pts in baseline.items():
            contains("summary", pts, var)
