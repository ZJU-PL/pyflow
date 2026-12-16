"""Report incompatible operations per reached k-CFA context."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyflow.ir.canonical import Call
from ...derived import DerivedFacts
from .calls import Calls, check_return
from .diagnostics import Checks, TypeCheck, TypeErrorReport, Verdict
from .inference import Evidence, Operands
from .operations import check_operation

if TYPE_CHECKING:
    from pyflow.analysis.typeinfo import OperandEvidence


def check_type_errors(
    facts: DerivedFacts,
    *,
    infer_usage: bool = True,
    refine_members: bool = True,
    stub_resolver=None,
    typeinfo: OperandEvidence | None = None,
) -> TypeErrorReport:
    """Check reached canonical instructions; inferred evidence stays outside the solver."""
    evidence = Evidence(facts, infer_usage=infer_usage, refine_members=refine_members)
    checks = Checks(facts)
    calls = Calls(facts, stub_resolver)
    for scope in evidence.q.scopes:
        if evidence.q.graph(scope) is None:
            continue
        values = Operands(evidence, scope)
        for block in values.graph.blocks:
            values.block = block.block_id
            for site in block.instrs:
                check_operation(checks, values, site, typeinfo)
                if isinstance(site, Call):
                    calls.check(checks, values, site)
            check_return(checks, values, block.terminator)
    return TypeErrorReport(tuple(sorted(checks.rows)), facts.result.complete)


__all__ = ["check_type_errors", "TypeCheck", "TypeErrorReport", "Verdict"]
