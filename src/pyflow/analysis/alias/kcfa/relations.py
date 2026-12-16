"""Typed, read-only projections of one k-CFA fixed point."""

from __future__ import annotations

from typing import NamedTuple

from .analysis.pointer.kcfa.constraints import (
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    LoadConstraint,
    StoreConstraint,
)
from .analysis.pointer.kcfa.context import Ctx, Scope
from .analysis.pointer.kcfa.heap_model import Field, FieldKind
from .analysis.pointer.kcfa.object import AbstractObject
from .analysis.pointer.kcfa.variable import Variable


class CallEdge(NamedTuple):
    callsite: Ctx
    callee: Scope
    kind: object


class ArgumentBinding(NamedTuple):
    callsite: Ctx
    source: Ctx
    formal: Ctx
    destination: Ctx  # element/key cell for packed arguments


class ReturnFlow(NamedTuple):
    callsite: Ctx
    callee: Scope
    source: Ctx
    target: Ctx


class AttributeAccess(NamedTuple):
    scope: Scope
    site: object
    owner: AbstractObject
    name: str
    operation: str


class PointerRelations:
    """Immutable rows over solved identities, never display-string joins.

    Iterators expose individual facts; grouped bindings preserve immutable
    PointsToSets for clients that need set operations.
    """

    def __init__(self, state):
        self._state = state

    def bindings(self):
        for var, pts in self._state._env.items():
            if isinstance(var, Ctx) and isinstance(var.content, Variable):
                yield var, pts

    def var_points_to(self):
        for var, pts in self.bindings():
            for obj in pts:
                yield var, obj

    def field_cells(self):
        for (owner, field), access in self._state._field_accesses.items():
            yield owner, field, Ctx(owner.context, None, access)

    def field_points_to(self):
        for owner, field, cell in self.field_cells():
            for obj in self._state.get_points_to(cell):
                yield owner, field, obj

    def call_edges(self):
        for edge in self._state.call_graph.get_edges():
            yield CallEdge(edge.callsite, edge.callee, edge.kind)

    def reachable_contexts(self):
        scopes = {s for s, _, _ in self.constraints()}
        scopes.update(self._state._internal_scope.values())
        for edge in self.call_edges():
            scopes.update((edge.callsite.scope, edge.callee))
        return frozenset(scopes - {None})

    def allocations(self):
        """All observed abstract objects, including synthetic and builtin sites."""
        for obj in self._state.arena._id_to_obj:
            yield obj.alloc_site, obj

    def allocation_origins(self):
        yield from self._state.instance_origins
        for (scope, _, _, _), obj in self._state._heap.objects.items():
            yield scope, obj

    def argument_bindings(self):
        return (ArgumentBinding(*row) for row in self._state.argument_bindings)

    def return_flows(self):
        return (ReturnFlow(*row) for row in self._state.return_flows)

    def constraints(self):
        return self._state.constraint_definitions

    def events(self):
        return self._state.semantic_events

    def captured_variables(self):
        heap = self._state._heap
        for table in (heap.cell_vars, heap.nonlocal_vars):
            for variables in table.values():
                yield from (v for v in variables.values() if v is not None)

    def captured_binding(self, func, name):
        heap = self._state._heap
        return heap.get_cell_vars(func).get(name) or heap.get_nonlocal_vars(func).get(name)

    def escaped_objects(self):
        return frozenset(self._state._escaped_objects)

    def resolve(self, scope, context, variable):
        return self._state.lookup_variable(scope, context, variable)

    def _attributes(self, writes):
        for scope, context, c in self.constraints():
            if isinstance(c, (AttrReadConstraint, AttrWriteConstraint, AttrDeleteConstraint)):
                if writes == isinstance(c, AttrReadConstraint):
                    continue
                name = c.attr
                site = c.call_site.statement
            elif isinstance(c, (StoreConstraint, LoadConstraint)) and c.site is not None:
                if writes == isinstance(c, LoadConstraint):
                    continue
                name = c.field
                site = c.site
            else:
                continue
            if isinstance(name, Field):
                if name.kind != FieldKind.ATTRIBUTE:
                    continue
                name = name.name
            if not name:
                continue
            var = self.resolve(scope, context, c.base)
            op = (
                "delete" if isinstance(c, AttrDeleteConstraint) else ("write" if writes else "read")
            )
            for owner in self._state.get_points_to(var):
                yield AttributeAccess(scope, site, owner, name, op)

    def attribute_reads(self):
        return self._attributes(False)

    def attribute_writes(self):
        return self._attributes(True)

    def export(self, directory):
        """Write deterministic, tab-separated facts with header rows and join keys."""
        import csv
        from pathlib import Path
        from .analysis.pointer.kcfa.stable_key import stable_token
        from .analysis.pointer.kcfa.variable import FieldAccess

        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        ids = {}
        counts = {}

        def obj_id(obj):
            if obj not in ids:
                ids[obj] = stable_token(type(obj).__name__, *obj._cached_identity, length=32)
            return ids[obj]

        def scope_id(scope):
            return f"{scope.stmt.get_qualname()}@{stable_token(scope)}"

        def var_id(var):
            if isinstance(var.content, FieldAccess):
                return f"{obj_id(var.content.obj)}:{var.content.field}"
            return f"{scope_id(var.scope)}:{var.content}"

        def site_id(site):
            return f"{scope_id(site.scope)}:{site.content.site_id}"

        def emit(name, header, rows):
            unique = sorted(set(rows))
            with (root / f"{name}.tsv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(header.split())
                writer.writerows(unique)
            counts[name] = len(unique)

        emit(
            "VarPointsTo",
            "variable object",
            ((var_id(v), obj_id(o)) for v, o in self.var_points_to()),
        )
        emit(
            "FieldPointsTo",
            "owner field object",
            ((obj_id(o), str(f), obj_id(t)) for o, f, t in self.field_points_to()),
        )
        emit(
            "ReachableContext",
            "scope function context",
            (
                (scope_id(s), s.stmt.get_qualname(), stable_token(s.context))
                for s in self.reachable_contexts()
            ),
        )
        emit(
            "CallGraphEdge",
            "site callee kind",
            ((site_id(e.callsite), scope_id(e.callee), e.kind.name) for e in self.call_edges()),
        )
        emit(
            "ArgumentBinding",
            "site source formal destination",
            (
                (site_id(b.callsite), var_id(b.source), var_id(b.formal), var_id(b.destination))
                for b in self.argument_bindings()
            ),
        )
        emit(
            "ReturnFlow",
            "site callee source target",
            (
                (site_id(f.callsite), scope_id(f.callee), var_id(f.source), var_id(f.target))
                for f in self.return_flows()
            ),
        )
        for name, accesses in (
            ("AttributeRead", self.attribute_reads()),
            ("AttributeWrite", self.attribute_writes()),
        ):
            emit(
                name,
                "scope site owner attribute operation",
                (
                    (scope_id(a.scope), stable_token(a.site), obj_id(a.owner), a.name, a.operation)
                    for a in accesses
                ),
            )
        emit(
            "Allocation",
            "object kind function line column context",
            (
                (
                    obj_id(o),
                    site.kind.value,
                    site.resolved_span.qualname or "",
                    site.line,
                    site.col,
                    stable_token(o.context),
                )
                for site, o in self.allocations()
            ),
        )
        return counts
