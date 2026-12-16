"""Report writes reaching explicitly protected objects or their fields."""

from ..derived import DerivedFacts
from ..derived.modref import Binding
from .reports import WriteChecks, WriteReport


def check_protected_object_writes(
    facts: DerivedFacts,
    *,
    roots: tuple[Binding, ...],
    allowed_scopes: tuple[str, ...] = (),
    allowed_sites: tuple[tuple[str, int], ...] = (),
) -> WriteReport:
    query = facts.modref
    checks = WriteChecks(query)
    for binding in roots:
        objects = query.objects(binding)
        key = checks.check(
            "protected_object_write",
            str(binding),
            known=bool(objects),
            objects=objects,
            bindings=(binding,),
        )
        for obj, path in query.paths(objects).items():
            for access in query.writes_by_target.get(obj, ()):
                name = access.scope.stmt.get_qualname()
                if name in allowed_scopes or (name, access.site.span.lineno) in allowed_sites:
                    continue
                checks.report(key, access, path)
    return checks.finish()
