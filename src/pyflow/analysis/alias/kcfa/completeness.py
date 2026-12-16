"""Dependency-local coverage of values, reachable fields and call effects."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property

from .analysis.pointer.kcfa.constraints import AttrReadConstraint, CallConstraint
from .analysis.pointer.kcfa.context import Ctx
from .analysis.pointer.kcfa.variable import Variable


@dataclass(frozen=True)
class Coverage:
    reasons: tuple[str, ...] = ()

    @property
    def complete(self):
        return not self.reasons


class QueryCompleteness:
    """Index unresolved effects lazily; a global budget or lowering gap always wins."""

    def __init__(self, result):
        self.result = result
        self.relations = result.relations
        self.query = result.raw.query()

    def _coverage(self, variables=(), scopes=()):
        _, reasons = self.query.completeness_for(variables, scopes=scopes)
        return Coverage(tuple(sorted({r["kind"] for r in reasons})))

    @cached_property
    def global_coverage(self):
        return self._coverage()

    def for_variable(self, binding):
        if isinstance(binding, Ctx):
            return self._coverage((binding,))
        answer = self.result.points_to_query(binding)
        return Coverage(tuple(sorted({r["kind"] for r in answer.reasons})))

    @cached_property
    def _index(self):
        variables = defaultdict(set)
        children = defaultdict(set)
        fields = defaultdict(set)
        calls = defaultdict(set)
        for owner, _, cell in self.relations.field_cells():
            fields[owner].add(cell)
            children[owner].update(self.query.points_to(cell))
        for edge in self.relations.call_edges():
            calls[edge.callsite.scope].add((edge.callsite.content.statement, edge.callee))
        receivers = defaultdict(set)
        invokes = []
        for scope, ctx, c in self.relations.constraints():
            site = getattr(getattr(c, "call_site", None), "statement", None) or getattr(
                c, "site", None
            )
            row = variables[scope, site]
            for value in vars(c).values():
                if isinstance(value, Variable):
                    row.add(self.relations.resolve(scope, ctx, value))
            if isinstance(c, AttrReadConstraint):
                receivers[self.relations.resolve(scope, ctx, c.target)].add(
                    self.relations.resolve(scope, ctx, c.base)
                )
            if isinstance(c, CallConstraint):
                args = {
                    self.relations.resolve(scope, ctx, v)
                    for v in (*c.args, *(arg for _, arg in c.kwargs))
                }
                row.update(args)
                invokes.append((scope, ctx, c, args))

        # An unresolved call can mutate its arguments even when its result
        # does not flow back to the queried binding. Include bound receivers.
        gaps = defaultdict(set)
        for scope, ctx, c, args in invokes:
            callee = self.relations.resolve(scope, ctx, c.callee)
            target = self.relations.resolve(scope, ctx, c.target) if c.target else None
            reasons = self._coverage((callee,), (scope,)).reasons
            if target is not None and target in self.query._incomplete_variables:
                reasons += self._coverage((target,)).reasons
            if not reasons:
                continue
            for var in args | receivers.get(callee, set()):
                for obj in self.query.points_to(var):
                    gaps[obj].update(reasons)
        todo = deque(gaps)
        while todo:
            owner = todo.popleft()
            for child in children.get(owner, ()):
                if not gaps[owner].issubset(gaps[child]):
                    gaps[child].update(gaps[owner])
                    todo.append(child)
        by_scope = defaultdict(dict)
        for (scope, site), row in variables.items():
            by_scope[scope][site] = row
        return by_scope, calls, children, fields, gaps

    def for_client_query(self, *, objects=(), variables=(), scopes=(), sites=None):
        """Restrict root scopes to selected sites, then follow full callees."""
        if self.result.complete or not self.global_coverage.complete:
            return self.global_coverage
        by_scope, calls, children, fields, gaps = self._index
        bindings = set(variables)
        reached = set()
        expanded = set()
        todo = [(scope, sites) for scope in scopes]
        while todo:
            scope, selected = todo.pop()
            if selected is None:
                if scope in expanded:
                    continue
                expanded.add(scope)
            reached.add(scope)
            for site, row in by_scope.get(scope, {}).items():
                if selected is None or site in selected:
                    bindings.update(row)
            todo.extend(
                (callee, None)
                for site, callee in calls.get(scope, ())
                if selected is None or site in selected
            )

        reasons = set()
        pending = list(objects)
        seen = set()
        while pending:
            obj = pending.pop()
            if obj in seen:
                continue
            seen.add(obj)
            reasons.update(gaps.get(obj, ()))
            bindings.update(fields.get(obj, ()))
            pending.extend(children.get(obj, ()))
        reasons.update(self._coverage(bindings, reached).reasons)
        return Coverage(tuple(sorted(reasons)))

    def for_object(self, obj):
        return self.for_client_query(objects=(obj,))

    def for_function(self, scope):
        if isinstance(scope, str):
            matches = tuple(
                s for s in self.relations.reachable_contexts() if s.stmt.get_qualname() == scope
            )
            if not matches:
                return Coverage(("unreached_function",))
        else:
            matches = (scope,)
        return self.for_client_query(scopes=matches)

    def for_effect(self, access):
        return self.for_client_query(
            objects=(access.target,), scopes=(access.scope,), sites={access.site}
        )
