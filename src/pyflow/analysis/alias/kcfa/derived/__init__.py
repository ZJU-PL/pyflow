"""Reusable post-solve facts. No policy checks or benchmark aggregation."""

from functools import cached_property

from ..bridge import PointerAnalysisResult
from .effects import FunctionEffect, FunctionEffectSummary, FunctionFacts, infer_function_effects
from .runtime_types import RuntimeTypes, TypeSet
from .modref import ModRefQuery, ObjectAccess


class DerivedFacts:
    """Lazily index one solved program, sharing work across downstream analyses."""

    def __init__(self, result: PointerAnalysisResult, *, exclude_stubs: bool = True):
        self.result = result
        self.exclude_stubs = exclude_stubs

    @cached_property
    def modref(self) -> ModRefQuery:
        return ModRefQuery(self.result, exclude_stubs=self.exclude_stubs)

    @cached_property
    def runtime_types(self) -> RuntimeTypes:
        return RuntimeTypes(self.modref)

    @cached_property
    def functions(self) -> FunctionFacts:
        return infer_function_effects(self.modref)


__all__ = [
    "DerivedFacts",
    "RuntimeTypes",
    "TypeSet",
    "FunctionEffect",
    "FunctionEffectSummary",
    "FunctionFacts",
    "ModRefQuery",
    "ObjectAccess",
    "infer_function_effects",
]
