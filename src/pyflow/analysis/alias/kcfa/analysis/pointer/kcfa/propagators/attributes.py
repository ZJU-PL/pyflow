"""Attribute, descriptor, and field-access semantic propagator."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..constraints import (
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..processor.attributes import AttributeResolver
from ._field_ops import _FieldOperationsMixin
from .base import SemanticPropagator

if TYPE_CHECKING:
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..heap_model import Field
    from ..object import AbstractObject
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

__all__ = ["AttributeAndDescriptorPropagator"]


class AttributeAndDescriptorPropagator(_FieldOperationsMixin, SemanticPropagator):
    """Unified propagator for attribute reads/writes/deletes, descriptors, and fields."""

    domain = "attributes"

    def __init__(self) -> None:
        super().__init__()
        self.resolver = AttributeResolver()

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Any,
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        if isinstance(constraint, (AttrReadConstraint, AttrWriteConstraint, AttrDeleteConstraint)):
            return self.resolver.handle_new_constraint(solver, scope, constraint)
        if isinstance(constraint, LoadConstraint):
            base = solver.state.get_variable(scope, context, constraint.base)
            solver.state.constraints.add(scope, base, constraint)
            base_pts = solver.state.get_points_to(base)
            if len(base_pts) > 0:
                self._apply_load(scope, base, constraint, base_pts)
            return True
        if isinstance(constraint, StoreConstraint):
            base = solver.state.get_variable(scope, context, constraint.base)
            solver.state.constraints.add(scope, base, constraint)
            base_pts = solver.state.get_points_to(base)
            if len(base_pts) > 0:
                self._apply_store(scope, base, constraint, base_pts)
            return True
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
        if isinstance(constraint, (AttrReadConstraint, AttrWriteConstraint, AttrDeleteConstraint)):
            return self.resolver.handle_constraint(solver, target, scope, constraint, pts)
        if isinstance(constraint, LoadConstraint):
            self._apply_load(scope, target, constraint, pts)
            return True
        if isinstance(constraint, StoreConstraint):
            self._apply_store(scope, target, constraint, pts)
            return True
        return False

    def handle_pts(
        self, solver: "PointerSolver", target: Any, scope: "Scope", pts: "PointsToSet"
    ) -> bool:
        return self.resolver.handle_pts(solver, target, scope, pts)

    def handle_field_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        field: "Field",
        target: Any,
    ) -> bool:
        return self.resolver.handle_field_read(solver, scope, context, base_obj, field, target)

    def handle_dunder_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        field: "Field",
        target: Any,
    ) -> bool:
        return self.resolver.handle_dunder_read(solver, scope, context, base_obj, field, target)
