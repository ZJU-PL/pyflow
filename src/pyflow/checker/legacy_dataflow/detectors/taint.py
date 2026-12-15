"""Public entry point for strict-policy legacy dataflow taint detection."""

from ._taint_detector import LegacyDataflowTaintDetector
from ._taint_models import (
    LegacyDataflowTaintFinding,
    LegacyDataflowTaintResult,
    LegacyDataflowTraceStep,
)

__all__ = [
    "LegacyDataflowTaintDetector",
    "LegacyDataflowTaintFinding",
    "LegacyDataflowTaintResult",
    "LegacyDataflowTraceStep",
]
