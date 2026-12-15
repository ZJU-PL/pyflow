"""Detector registry for the legacy dataflow analyzer.

Available Detectors:
- LegacyDataflowTaintDetector: Canonical-IR interprocedural taint detector
"""

from .taint import LegacyDataflowTaintDetector

__all__ = [
    "LegacyDataflowTaintDetector",
]
