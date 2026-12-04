"""Pointer analysis module"""

# Import from refactored k-CFA implementation
from .kcfa import PointerAnalysis, Config, AnalysisResult

# Create alias for backwards compatibility
PointerAnalysisDriver = PointerAnalysis

__all__ = ["PointerAnalysis", "PointerAnalysisDriver", "Config", "AnalysisResult"]
