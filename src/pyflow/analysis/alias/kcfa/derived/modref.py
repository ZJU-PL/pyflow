"""Read-only object-level effects and heap paths for a solved k-CFA run."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

from pyflow.ir.canonical import (
    Call,
    DeleteSubscr,
    IRScopeGraph,
    LoadAttr,
    LoadSubscr,
    Reg,
    StorageKind,
    StoreAttr,
    StoreSubscr,
    DeleteAttr,
)

from ..analysis.pointer.kcfa.constraints import (
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    CallConstraint,
)
from ..analysis.pointer.kcfa.context import Scope
from ..analysis.pointer.kcfa.events import PointerEventKind
from ..analysis.pointer.kcfa.heap_model import FieldKind
from ..analysis.pointer.kcfa.object import (
    AbstractObject,
    BuiltinFunctionObject,
    BuiltinMethodObject,
    ClassObject,
    DictObject,
    DictViewObject,
    FrozenSetObject,
    FunctionObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    SetObject,
)
from ..analysis.pointer.kcfa.variable import Variable
from ..bridge import BindingId, PointerAnalysisResult

Binding = str | BindingId

# Methods that can change the shape of an active iteration. A write need
# not actually change the size (e.g. adding an existing member).
RESIZERS = {
    DictObject: frozenset(
        "clear pop popitem setdefault update __ior__ __delitem__ __setitem__".split()
    ),
    ListObject: frozenset(
        "append extend insert remove pop clear __iadd__ __imul__ __delitem__".split()
    ),
    SetObject: frozenset(
        "add discard remove pop clear update difference_update intersection_update symmetric_difference_update __ior__ __iand__ __isub__ __ixor__".split()
    ),
}
_MUTATORS = frozenset.union(*RESIZERS.values()) | {"sort", "reverse", "__setattr__", "__delattr__"}
_READ_MODIFY = frozenset(
    "sort reverse pop popitem remove discard setdefault difference_update intersection_update "
    "symmetric_difference_update __iand__ __isub__ __ixor__ __imul__".split()
)


def is_mutable(obj: AbstractObject) -> bool:
    return isinstance(
        obj,
        (
            ListObject,
            DictObject,
            SetObject,
            InstanceObject,
            ClassObject,
            ModuleObject,
            FunctionObject,
        ),
    ) and not isinstance(obj, FrozenSetObject)


@dataclass(frozen=True)
class ObjectAccess:
    scope: Scope
    site: object
    target: AbstractObject
    operation: str
    write: bool


class ModRefQuery:
    """Index direct effects once. Scope queries include callees by default.

    Pass a Scope for a single context, or a qualified scope name for a union.
    All object sets are may sets, local to the supplied result.
    """

    def __init__(self, result: PointerAnalysisResult, *, exclude_stubs: bool = True):
        self.result = result
        relations = result.relations
        self.accesses = defaultdict(set)
        self.writes_by_target = defaultdict(set)
        self.calls = defaultdict(set)
        self.views = defaultdict(set)
        self.key_views = set()
        self.copies = []
        self.loops = []
        self.allocators = defaultdict(set)
        for scope, obj in relations.allocation_origins():
            self.allocators[obj].add(scope)
        self._fields = defaultdict(list)
        self._regs = defaultdict(set)
        self.scopes = set()
        self._bindings = defaultdict(set)
        for var, pts in relations.bindings():
            content = getattr(var, "content", None)
            if not isinstance(content, Variable):
                continue
            self._regs[var.scope, content.name, content.ssa_version].update(pts)
            if not result._is_superseded_ssa_binding(var) and not (
                exclude_stubs and result._is_stub_cvar(var)
            ):
                self._bindings[result._binding_id(var)].update(pts)

        for owner, field, child in relations.field_points_to():
            # Prefer a named field over a summary edge of equal length.
            summary = field.kind not in (FieldKind.KEY, FieldKind.ATTRIBUTE, FieldKind.POSITION)
            self._fields[owner].append((summary, str(field), child))
        for edges in self._fields.values():
            edges.sort(key=lambda e: (e[0], e[1], str(e[2])))

        for edge in relations.call_edges():
            self.calls[edge.callsite.scope].add((edge.callsite.content.statement, edge.callee))
            # A reached no-op body may generate no constraints at all.
            if not exclude_stubs or "/kcfa/stubs/" not in edge.callee.stmt.get_filename().replace(
                "\\", "/"
            ):
                self.scopes.add(edge.callee)

        for scope, _, c in relations.constraints():
            if exclude_stubs and "/kcfa/stubs/" in scope.stmt.get_filename().replace("\\", "/"):
                continue
            self.scopes.add(scope)
            if isinstance(c, CallConstraint):
                site = c.call_site.statement
                if (
                    isinstance(site, Call)
                    and site.is_synthetic
                    and c.callee.name == "iter"
                    and c.args
                ):
                    owners = self._points(scope, c.args[0])
                    self.loops.append((scope, site, owners))
                    self._record(scope, site, owners, "iter", False)
            elif isinstance(c, (AttrReadConstraint, AttrWriteConstraint, AttrDeleteConstraint)):
                site = c.call_site.statement
                if isinstance(site, (StoreSubscr, DeleteSubscr, LoadSubscr)):
                    op = {
                        StoreSubscr: "__setitem__",
                        DeleteSubscr: "__delitem__",
                        LoadSubscr: "__getitem__",
                    }[type(site)]
                    write = not isinstance(site, LoadSubscr)
                elif isinstance(site, (LoadAttr, StoreAttr, DeleteAttr)):
                    op = f"{type(site).__name__}.{site.attr}"
                    write = not isinstance(site, LoadAttr)
                else:
                    continue
                self._record(scope, site, self._points(scope, c.base), op, write)

        for event in result.semantic_events:
            if event.kind != PointerEventKind.CALL or event.scope not in self.scopes:
                continue
            scope, c, obj = event.scope, event.constraint, event.abstract_object
            site = c.call_site.statement
            if not isinstance(site, Call):
                continue
            if isinstance(obj, BuiltinMethodObject):
                receiver, op = obj.receiver, obj.method_name
                self._record(scope, site, (receiver,), op, op in _MUTATORS)
                if op in _READ_MODIFY:
                    self._record(scope, site, (receiver,), op, False)
                if op in {"keys", "values", "items"} and isinstance(receiver, DictObject):
                    for view in self._points(scope, c.target):
                        self.views[view].add(receiver)
                        if op == "keys":
                            self.key_views.add(view)
                if op == "copy" and isinstance(receiver, (ListObject, DictObject, SetObject)):
                    self.copies.append((scope, site, {receiver}, self._points(scope, c.target)))
            elif (
                isinstance(obj, FunctionObject) and obj.ir.get_qualname() == "copy.copy" and c.args
            ):
                self.copies.append(
                    (scope, site, self._points(scope, c.args[0]), self._points(scope, c.target))
                )
            elif isinstance(obj, BuiltinFunctionObject) and c.args:
                op = obj.function_name
                if op in {"setattr", "delattr", "getattr", "hasattr", "len", "iter"}:
                    self._record(
                        scope,
                        site,
                        self._points(scope, c.args[0]),
                        op,
                        op in {"setattr", "delattr"},
                    )

    def _record(self, scope, site, targets, operation, write):
        for obj in targets:
            if isinstance(obj, DictViewObject):
                obj = obj.instance
            access = ObjectAccess(scope, site, obj, operation, write)
            self.accesses[scope].add(access)
            if write:
                self.writes_by_target[obj].add(access)

    def _points(self, scope, var):
        if var is None:
            return frozenset()
        binding = self.result.relations.resolve(scope, scope.context, var)
        return frozenset(self.result.state.get_points_to(binding))

    def register_version(self, reg):
        """Only version local registers when the translator retained SSA."""
        if self.result.flow_sensitive_ssa and reg.storage is StorageKind.LOCAL_SSA:
            return reg.version
        return None

    def register_objects(self, scope, reg):
        """Resolve a canonical SSA operand without falling back to a name union."""
        if not isinstance(reg, Reg):
            return frozenset()
        if reg.storage is StorageKind.GLOBAL_SLOT:
            scope = scope.module
        if reg.storage is StorageKind.CELL_SLOT:
            captured = self.result.relations.captured_binding(scope.obj, reg.name)
            if captured is not None:
                return frozenset(self.result.state.get_points_to(captured))
        # The translator maps version-zero parameter registers to entry
        # bindings. Only LOCAL_SSA carries an actual solver version.
        version = self.register_version(reg)
        return frozenset(self._regs.get((scope, reg.name, version), ()))

    def entry_objects(self, scope, name):
        """Parameter or channel objects before any SSA rebinding."""
        return frozenset(self._regs.get((scope, name, None), ()))

    def objects(self, binding: Binding) -> frozenset[AbstractObject]:
        if isinstance(binding, BindingId):
            return frozenset(self._bindings.get(binding, ()))
        return frozenset(
            obj for key, pts in self._bindings.items() if key.name == binding for obj in pts
        )

    def graph(self, scope: Scope) -> IRScopeGraph | None:
        if isinstance(scope.stmt, IRScopeGraph):
            return scope.stmt
        return self.result.state.scope_manager.get_ir(scope.stmt, "canonical_ir")

    def _walk(self, scope, transitive, sites):
        initial = (
            (scope,)
            if isinstance(scope, Scope)
            else (s for s in self.scopes if s.stmt.get_qualname() == scope)
        )
        pending = deque((s, sites) for s in initial)
        visited = set()
        while pending:
            current, selected = pending.popleft()
            if selected is None:
                if current in visited:
                    continue
                visited.add(current)
            yield current, selected
            if transitive:
                pending.extend(
                    (callee, None)
                    for site, callee in self.calls.get(current, ())
                    if selected is None or site in selected
                )

    def reachable_scopes(self, scope: Scope | str) -> frozenset[Scope]:
        """Include the starting scope and every resolved, context-qualified callee."""
        return frozenset(s for s, _ in self._walk(scope, True, None))

    def effects(self, scope: Scope | str, *, transitive=True, sites=None) -> set[ObjectAccess]:
        """Restrict only the initial scope to sites; follow full callee bodies."""
        return {
            a
            for current, selected in self._walk(scope, transitive, sites)
            for a in self.accesses.get(current, ())
            if selected is None or a.site in selected
        }

    def read_objects(self, scope, *, transitive=True):
        return frozenset(
            a.target for a in self.effects(scope, transitive=transitive) if not a.write
        )

    def modified_objects(self, scope, *, transitive=True):
        return frozenset(a.target for a in self.effects(scope, transitive=transitive) if a.write)

    def may_modify(self, scope, obj: AbstractObject) -> bool | None:
        if obj in self.modified_objects(scope):
            return True
        if (
            self.result.completeness.for_function(scope).complete
            and self.result.completeness.for_object(obj).complete
            and any(s == scope or s.stmt.get_qualname() == scope for s in self.scopes)
        ):
            return False
        return None

    def paths(self, roots: Iterable[AbstractObject]) -> dict[AbstractObject, tuple[str, ...]]:
        """One shortest path per object, including roots. Cycles terminate."""
        paths = {root: () for root in sorted(roots, key=str)}
        todo = deque(paths)
        while todo:
            owner = todo.popleft()
            for _, label, child in self._fields.get(owner, ()):
                if child not in paths:
                    paths[child] = paths[owner] + (label,)
                    todo.append(child)
        return paths

    def reachable_objects(self, roots):
        return frozenset(self.paths(roots))

    def shared_mutable_objects(self, left, right):
        common = self.reachable_objects(left) & self.reachable_objects(right)
        return frozenset(o for o in common if is_mutable(o))

    def explain_reachability(self, root, obj):
        return self.paths((root,)).get(obj)
