"""Guards, super() resolution, allocations, and dynamic code/type semantic propagator."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..constraints import SuperResolveConstraint
from ..processor.super_resolve import SuperResolveProcessor
from ._allocations import _AllocationsMixin
from ._dynamic_eval import _DynamicEvalMixin
from ._guards import _GuardsMixin
from .base import SemanticPropagator

if TYPE_CHECKING:
    from ..constraints import AllocConstraint, Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

__all__ = ["DynamicAndSuperPropagator"]


class DynamicAndSuperPropagator(
    _AllocationsMixin,
    _GuardsMixin,
    _DynamicEvalMixin,
    SemanticPropagator,
):
    """Unified propagator for ``super()``, branch guards, allocations, dynamic types, and eval/exec."""

    domain = "dynamic"

    def __init__(self) -> None:
        super().__init__()
        self.super_resolver = SuperResolveProcessor()

    def handle_allocation(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        context: "AbstractContext",
        constraint: "AllocConstraint",
    ) -> bool:
        return self.super_resolver.handle_allocation(solver, target, scope, context, constraint)

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Any,
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        if isinstance(constraint, SuperResolveConstraint):
            return self.super_resolver.handle_new_constraint(solver, scope, constraint)
        return False

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        if isinstance(constraint, SuperResolveConstraint):
            return self.super_resolver.handle_new_constraint(solver, scope, constraint)
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        if isinstance(constraint, SuperResolveConstraint):
            return self.super_resolver.handle_constraint(solver, target, scope, constraint, pts)
        return False
