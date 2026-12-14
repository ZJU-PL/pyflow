"""Container allocation, precise element/slice, and subscript semantic propagator."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..constraints import (
    ContainerPreciseConstraint,
    LoadSubscrConstraint,
    StoreSubscrConstraint,
)
from ..object import DictObject, ListObject, TupleObject
from ..processor.container import ContainerProcessor
from .base import SemanticPropagator

if TYPE_CHECKING:
    from ..constraints import AllocConstraint, Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

__all__ = ["ContainerAndSlicePropagator"]


class ContainerAndSlicePropagator(SemanticPropagator):
    """Unified propagator for containers, slices, comprehensions, and subscript indexing."""

    domain = "containers"

    def __init__(self, *, index_sensitive: bool = True) -> None:
        super().__init__()
        self.index_sensitive = index_sensitive
        self.container = ContainerProcessor(index_sensitive=index_sensitive)

    def handle_allocation(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        context: "AbstractContext",
        constraint: "AllocConstraint",
    ) -> bool:
        return self.container.handle_allocation(solver, target, scope, context, constraint)

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Any,
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        if isinstance(constraint, ContainerPreciseConstraint):
            target = solver.state.get_variable(scope, context, constraint.target)
            solver.state._precise_container_targets.add(target)
            solver.state.on_each_object(
                ("precise-container", scope, context, constraint),
                target,
                solver.state._precise_container_objects.add,
                obj_types=(ListObject, TupleObject, DictObject),
                immediate=True,
            )
            return True
        if isinstance(constraint, (LoadSubscrConstraint, StoreSubscrConstraint)):
            handled = self.container.handle_new_constraint(solver, scope, constraint)
            if handled and isinstance(constraint, LoadSubscrConstraint):
                idx_ctx = solver.state.get_variable(scope, context, constraint.index)
                if solver.state.get_points_to(idx_ctx).is_empty():
                    solver._track_unresolved_subscript(scope, constraint)
                else:
                    solver._mark_subscript_resolved(scope, constraint)
            return handled
        return False

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        ctx = scope.context if scope is not None else None
        return self.on_new_constraint(solver, scope, ctx, constraint)

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        if isinstance(constraint, (LoadSubscrConstraint, StoreSubscrConstraint)):
            if isinstance(constraint, LoadSubscrConstraint) and not pts.is_empty():
                solver._mark_subscript_resolved(scope, constraint)
            return self.container.handle_constraint(solver, target, scope, constraint, pts)
        return False
