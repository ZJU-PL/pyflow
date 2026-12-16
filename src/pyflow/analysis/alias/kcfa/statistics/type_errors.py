"""Count source sites separately from context-specific type checks."""

from collections import Counter


def type_error_statistics(report):
    return {
        "checks": len(report.checks),
        "sites": len({(c.filename, c.line, c.column, c.code) for c in report.checks}),
        "verdicts": dict(sorted(Counter(c.verdict.value for c in report.checks).items())),
        "finding_sites": len({(c.filename, c.line, c.column, c.code) for c in report.findings}),
        "findings_by_code": dict(sorted(Counter(c.code for c in report.findings).items())),
    }
