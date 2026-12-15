"""Data models shared by legacy dataflow taint components."""

from pyflow.checker.common.diagnostics import CheckerDiagnostic

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Tuple


@dataclass(frozen=True)
class LegacyDataflowTraceStep:
    """One source, propagation, or sink step in a bounded witness."""

    operation: str
    location: str
    filename: str | None = None
    line: int | None = None
    detail: str | None = None
    column: int | None = None
    procedure: str = ""
    nesting_level: int = 0


@dataclass(frozen=True)
class LegacyDataflowTaintFinding:
    """Typed source-to-sink result produced by legacy dataflow analysis."""

    function: str
    filename: str
    sink_name: str
    sink_line: int | None
    source_kinds: FrozenSet[str]
    rule_id: str
    rule_title: str
    severity: str
    cwe: str | None = None
    suggestion: str | None = None
    confidence: str = "HIGH"
    precision_reasons: Tuple[str, ...] = ()
    trace: Tuple[LegacyDataflowTraceStep, ...] = ()
    related_rules: Tuple[Tuple[str, str, str], ...] = ()
    sink_column: int | None = None
    sink_end_column: int | None = None


@dataclass(frozen=True)
class LegacyDataflowTaintResult:
    """Findings plus explicit completion and observability information."""

    findings: Tuple[LegacyDataflowTaintFinding, ...]
    status: str = "complete"
    diagnostics: Tuple[CheckerDiagnostic, ...] = ()
    statistics: Dict[str, int] = field(default_factory=dict)
