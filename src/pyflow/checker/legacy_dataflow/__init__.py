"""
Static bug finder built on PyFlow canonical IR analyses.

  core/      - session, runner, manager, detector base
  detectors/ - legacy dataflow taint detection
"""

from .core import (
    Issue,
    Cwe,
    StaticBugFinder,
    BugFinderConfig,
    LegacyDataflowManager,
)

__all__ = [
    "StaticBugFinder",
    "BugFinderConfig",
    "LegacyDataflowManager",
    "Issue",
    "Cwe",
]
