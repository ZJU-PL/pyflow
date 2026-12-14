"""Class construction, inheritance/MRO, metaclasses, dataclasses, and instantiation propagator."""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

from ..constraints import BaseResolutionConstraint, InheritanceConstraint
from ..object import ClassObject
from ..pointer_flow_graph import NormalNode, PointerFlowEdge, PointerFlowKind
from ..processor.base_resolution import BaseResolutionProcessor
from ._class_construction import _ClassConstructionMixin
from ._dataclasses import _DataclassesMixin
from ._instantiation import _ClassInstantiationMixin
from .base import SemanticPropagator

if TYPE_CHECKING:
    from ..constraints import Constraint
    from ..context import Ctx, Scope
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

logger = logging.getLogger(__name__)
__all__ = ["ClassAndMetaclassPropagator"]


class ClassAndMetaclassPropagator(
    _ClassConstructionMixin,
    _DataclassesMixin,
    _ClassInstantiationMixin,
    SemanticPropagator,
):
    """Unified propagator for class construction, MRO/metaclasses, dataclasses, enums, and init."""

    domain = "classes"

    def __init__(self) -> None:
        super().__init__()
        self.base_resolution = BaseResolutionProcessor()

    def on_new_constraint(
        self, solver: "PointerSolver", scope: Any, context: Any, constraint: "Constraint"
    ) -> bool:
        if isinstance(constraint, BaseResolutionConstraint):
            return self.base_resolution.handle_new_constraint(solver, scope, constraint)
        if isinstance(constraint, InheritanceConstraint):
            base = solver.state.get_variable(scope, context, constraint.base)
            solver.state.constraints.add(scope, base, constraint)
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
        if isinstance(constraint, InheritanceConstraint):
            self._apply_inheritance(scope, target, constraint, pts)
            return True
        return False

    def _apply_inheritance(
        self, scope: "Scope", variable: "Ctx", c: InheritanceConstraint, pts: "PointsToSet"
    ):
        """Apply inheritance constraint: resolve field from base class."""
        if isinstance(c.owner, ClassObject) and c.field is not None:
            self.state.refresh_class_inheritance(c.owner, c.field, c.target)
            return True
        for base_obj in pts:
            if isinstance(base_obj, ClassObject):
                base_internal_scope = self.state.get_internal_scope(base_obj)
                field_access = self.state.get_field(
                    base_internal_scope, base_obj.context, base_obj, c.field
                )
                if self.config.debug_inheritance:
                    logger.info(
                        f"[INHERIT] Applying inheritance: {base_obj.alloc_site.stmt.name if hasattr(base_obj.alloc_site.stmt, 'name') else base_obj}.{c.field} -> selector"
                    )
            else:
                field_access = self.state.get_field(scope, scope.context, base_obj, c.field)
            edge = PointerFlowEdge(NormalNode(field_access), c.target, PointerFlowKind.NORMAL)
            c.target.add_edge(edge, c.index)
            self.state._add_points_flow_edge(edge)
        return True
