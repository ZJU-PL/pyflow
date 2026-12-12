"""Constraint-based k-CFA pointer analysis solver package."""

from .core import PointerSolver
from .query import SolverQuery

__all__ = ["PointerSolver", "SolverQuery"]
