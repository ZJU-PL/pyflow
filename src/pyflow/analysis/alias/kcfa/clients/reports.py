"""Shared evidence and completeness reporting for checks on object writes."""

from dataclasses import asdict, dataclass
from collections import Counter


@dataclass(frozen=True, order=True)
class WriteFinding:
    kind: str
    origin: str
    scope: str
    line: int
    column: int
    context: str
    operation: str
    target: str
    allocation: str
    path: tuple[str, ...]
    other_path: tuple[str, ...]
    origin_context: str


@dataclass(frozen=True)
class WriteReport:
    findings: tuple[WriteFinding, ...]
    # Keys deliberately omit contexts so different policies can be compared.
    checks: dict[str, str]
    unknown: tuple[str, ...]

    @property
    def complete(self):
        return not self.unknown

    def to_dict(self):
        return {
            "complete": self.complete,
            "counts": dict(Counter(f.kind for f in self.findings)),
            "checks": self.checks,
            "unknown": list(self.unknown),
            "findings": [asdict(f) for f in self.findings],
        }


def _location(scope, site):
    return f"{scope.stmt.get_qualname()}:{site.span.lineno}:{site.span.col_offset}"


class WriteChecks:
    def __init__(self, query):
        self.q = query
        self.findings = set()
        self.checks = {}
        self.unknown = set()

    def check(self, kind, origin, *, known=True, objects=(), bindings=(), scopes=(), sites=None):
        key = f"{kind}:{origin}"
        coverage = self.q.result.completeness
        if (
            not known
            or not coverage.for_client_query(objects=objects, scopes=scopes, sites=sites).complete
            or any(not coverage.for_variable(b).complete for b in bindings)
        ):
            self.unknown.add(key)
        self.checks.setdefault(key, "no_match")
        return key

    def report(self, key, access, path=(), other=(), origin_scope=None):
        kind, origin = key.split(":", 1)
        site = access.site.span
        alloc = access.target.alloc_site.resolved_span
        self.findings.add(
            WriteFinding(
                kind,
                origin,
                access.scope.stmt.get_qualname(),
                site.lineno,
                site.col_offset,
                str(access.scope.context),
                access.operation,
                str(access.target),
                f"{alloc.qualname or alloc.filename}:{alloc.lineno}:{alloc.col_offset}",
                path,
                other,
                str(origin_scope.context) if origin_scope else "",
            )
        )
        self.checks[key] = "may_match"

    def finish(self):
        for key in self.unknown:
            if self.checks[key] != "may_match":
                self.checks[key] = "unknown"
        self.unknown.update(self.q.result.completeness.global_coverage.reasons)
        if not self.checks and not self.q.result.complete:
            self.unknown.add(self.q.result.incomplete_reason or "incomplete")
        return WriteReport(
            tuple(sorted(self.findings)),
            dict(sorted(self.checks.items())),
            tuple(sorted(self.unknown)),
        )
