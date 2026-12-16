"""Find writes through aliases of shared mutable state."""

from pyflow.ir.canonical import BinaryOp, BinaryOpKind, ConstOperand, LoadAttr, Reg, RETURN_VAR

from ..analysis.pointer.kcfa.object import ListObject
from ..derived import DerivedFacts
from ..derived.modref import Binding, is_mutable
from .reports import WriteChecks, WriteReport, _location


class _SharedWrites(WriteChecks):
    def shared(
        self, kind, origin, left, right, *, scope=None, site=None, nested=False, bindings=()
    ):
        key = self.check(
            kind,
            origin,
            known=bool(left and right),
            objects=left | right,
            bindings=bindings,
            scopes=(scope,) if scope else (),
            sites={site},
        )
        paths = self.q.paths(left)
        other = self.q.paths(right)
        for obj in paths.keys() & other.keys():
            if not is_mutable(obj) or (nested and not paths[obj]):
                continue
            for access in self.q.writes_by_target.get(obj, ()):
                if scope == access.scope and site and access.site.span.lineno < site.span.lineno:
                    continue
                self.report(key, access, paths[obj], other[obj], scope)

    def collect(self, pairs):
        for a, b in pairs:
            self.shared(
                "shared_state_write",
                f"{a} & {b}",
                self.q.objects(a),
                self.q.objects(b),
                bindings=(a, b),
            )
        for scope, site, sources, copies in self.q.copies:
            # The copy.copy stub can alias the outer root itself. Require
            # a nested mutable target, not merely a write to the new shell.
            self.shared(
                "shallow_copy",
                _location(scope, site),
                sources,
                copies,
                scope=scope,
                site=site,
                nested=True,
            )
        for scope in self.q.scopes:
            graph = self.q.graph(scope)
            if not graph:
                continue
            if graph.func_meta:
                for param in graph.func_meta.params:
                    if not isinstance(param.default, Reg):
                        continue
                    default = self.q.register_objects(scope.parent, param.default)
                    entry = self.q.entry_objects(scope, param.name)
                    shared = default & entry
                    if not shared:
                        continue
                    origin = f"{scope.stmt.get_qualname()}.{param.name}"
                    key = self.check("mutable_default", origin, objects=shared, scopes=(scope,))
                    paths = self.q.paths(shared)
                    for access in self.q.effects(scope):
                        if access.write and access.target in paths and is_mutable(access.target):
                            self.report(key, access, paths[access.target], origin_scope=scope)

            for _, site in graph.iter_instrs():
                if isinstance(site, BinaryOp) and site.op == BinaryOpKind.MULT:
                    for operand, count in ((site.left, site.right), (site.right, site.left)):
                        if isinstance(count, ConstOperand) and (
                            not isinstance(count.value, int) or count.value < 2
                        ):
                            continue
                        lists = {
                            o
                            for o in self.q.register_objects(scope, operand)
                            if isinstance(o, ListObject)
                        }
                        if lists:
                            self.shared(
                                "repeated_element",
                                _location(scope, site),
                                lists,
                                self.q.register_objects(scope, site.target),
                                scope=scope,
                                site=site,
                                nested=True,
                            )
                if isinstance(site, LoadAttr) and graph.func_meta:
                    # Exposed mutable fields require a return and a write in
                    # a different scope, not merely a getter definition.
                    fields = self.q.register_objects(scope, site.target)
                    returned = fields & self.q.entry_objects(scope, RETURN_VAR)
                    if not any(is_mutable(o) for o in returned):
                        continue
                    key = self.check(
                        "returned_field", _location(scope, site), objects=returned, scopes=(scope,)
                    )
                    for obj, path in self.q.paths(returned).items():
                        for access in self.q.writes_by_target.get(obj, ()):
                            if access.scope != scope:
                                self.report(
                                    key, access, ("." + site.attr,) + path, origin_scope=scope
                                )


def check_shared_state_writes(
    facts: DerivedFacts,
    *,
    pairs: tuple[tuple[Binding, Binding], ...] = (),
) -> WriteReport:
    checks = _SharedWrites(facts.modref)
    checks.collect(pairs)
    return checks.finish()
