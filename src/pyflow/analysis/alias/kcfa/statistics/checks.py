"""Summarize capability output and compare complete client checks."""

from dataclasses import dataclass
from typing import Any, Dict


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


def capability_statistics(result, capability_result) -> CapabilityClientMetrics:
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
    return CapabilityClientMetrics(
        capability_count=len(caps),
        unique_capability_kinds=len(kinds),
        unresolved_calls=unresolved,
        solver_complete=bool(coverage.get("solver_complete", result.complete)),
        fixpoint_complete=bool(coverage.get("fixpoint_complete", result.fixpoint_complete)),
    )


def compare_checks(base, cand) -> dict[str, list[str]]:
    """Compare common, complete checks, independently of context counts."""
    common = base.checks.keys() & cand.checks.keys()
    comparable = common.difference(base.unknown, cand.unknown)
    return {
        "comparable": sorted(comparable),
        "removed": sorted(
            k for k in comparable if base.checks[k] == "may_match" and cand.checks[k] == "no_match"
        ),
        "added": sorted(
            k for k in comparable if base.checks[k] == "no_match" and cand.checks[k] == "may_match"
        ),
        "incomparable": sorted((base.checks.keys() | cand.checks.keys()) - comparable),
    }
