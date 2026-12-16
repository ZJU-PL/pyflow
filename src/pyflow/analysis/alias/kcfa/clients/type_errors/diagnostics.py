"""Source-located operation checks and four-way reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from itertools import product


class Verdict(str, Enum):
    DEFINITELY_INVALID = "definitely_invalid"
    POSSIBLY_INVALID = "possibly_invalid"
    VALID = "valid"
    UNKNOWN = "unknown"


@dataclass(frozen=True, order=True)
class TypeCheck:
    filename: str
    line: int
    column: int
    function: str
    context: str
    code: str
    operation: str
    operands: tuple[tuple[str, ...], ...]
    verdict: Verdict
    reasons: tuple[str, ...]
    hints: tuple[str, ...]


@dataclass(frozen=True)
class TypeErrorReport:
    checks: tuple[TypeCheck, ...]
    solver_complete: bool

    @property
    def findings(self):
        return tuple(
            c
            for c in self.checks
            if c.verdict in (Verdict.DEFINITELY_INVALID, Verdict.POSSIBLY_INVALID)
        )

    def to_dict(self):
        from ...statistics.type_errors import type_error_statistics

        return {
            "solver_complete": self.solver_complete,
            "statistics": type_error_statistics(self),
            "findings": [asdict(c) for c in self.findings],
        }


class Checks:
    def __init__(self, facts):
        self.facts = facts
        self.rows = set()

    def add(
        self,
        scope,
        site,
        code,
        operation,
        operands,
        supports=None,
        *,
        outcomes=None,
        gaps=(),
        hints=(),
    ):
        reasons = set(gaps) | set(self.facts.result.completeness.global_coverage.reasons)
        evidence = set(hints)
        for types in operands:
            reasons.update(types.reasons)
            evidence.update(types.hints)
            if not types.names:
                reasons.add("empty_operand")
        if outcomes is None:
            combinations = product(*(t.names for t in operands))
            outcomes = {supports(*args) for args in combinations}
        else:
            outcomes = set(outcomes)
        if None in outcomes:
            reasons.add("unmodeled_combination")
        if False in outcomes:
            verdict = (
                Verdict.DEFINITELY_INVALID
                if outcomes == {False} and not reasons and not evidence
                else Verdict.POSSIBLY_INVALID
            )
        elif outcomes == {True} and not reasons and not evidence:
            verdict = Verdict.VALID
        else:
            verdict = Verdict.UNKNOWN
        span = site.span
        self.rows.add(
            TypeCheck(
                span.filename,
                span.lineno,
                span.col_offset,
                scope.stmt.get_qualname(),
                str(scope.context),
                code,
                operation,
                tuple(tuple(sorted(t.names)) for t in operands),
                verdict,
                tuple(sorted(reasons)),
                tuple(sorted(evidence)),
            )
        )
