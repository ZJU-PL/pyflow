"""Combine multiple semantic processors into one ordered dispatch chain."""

from typing import List, TYPE_CHECKING, Any
from .processor import Processor

if TYPE_CHECKING:
    from ..solver import PointerSolver
    from ..pointer_flow_graph import PointerFlowNode
    from ..context import Ctx, Scope, AbstractContext
    from ..constraints import Constraint
    from ..object import AbstractObject
    from ..points_to_set import PointsToSet


class ComposeProcessor(Processor):
    """Dispatch each solver event to the first processor that handles it.

    Processor order is significant: once a hook returns ``True``, later
    processors do not observe that event.
    """

    def __init__(self, processors: List[Processor]):
        self.processors = processors
        self._rebuild_dispatch()

    def add_processor(self, processor: Processor):
        self.processors.append(processor)
        self._rebuild_dispatch()

    def _rebuild_dispatch(self) -> None:
        hook_names = (
            "handle_allocation",
            "handle_call",
            "handle_constraint",
            "handle_new_constraint",
            "handle_pts",
            "handle_new_points_to",
            "handle_field_read",
            "handle_dunder_read",
        )
        for hook_name in hook_names:
            base_impl = getattr(Processor, hook_name)
            handlers = []
            for processor in self.processors:
                method = getattr(processor, hook_name, None)
                if method is not None and getattr(method, "__func__", None) is not base_impl:
                    handlers.append(method)
            setattr(self, f"_{hook_name}_handlers", tuple(handlers))

    def _call_processors(self, method_name: str, *args, **kwargs) -> bool:
        for method in getattr(self, f"_{method_name}_handlers", ()):
            if method(*args, **kwargs):
                return True
        return False

    def handle_allocation(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        for method in self._handle_allocation_handlers:
            if method(solver, target, scope, context, constraint):
                return True
        return False

    def handle_call(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        for method in self._handle_call_handlers:
            if method(solver, target, scope, constraint, callee_obj):
                return True
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        for method in self._handle_constraint_handlers:
            if method(solver, target, scope, constraint, pts):
                return True
        return False

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        for method in self._handle_new_constraint_handlers:
            if method(solver, scope, constraint):
                return True
        return False

    def handle_pts(
        self, solver: "PointerSolver", target: "PointerFlowNode", scope: "Scope", pts: "PointsToSet"
    ) -> bool:
        for method in self._handle_pts_handlers:
            if method(solver, target, scope, pts):
                return True
        return False

    def handle_new_points_to(
        self, solver: "PointerSolver", target: "PointerFlowNode", scope: "Scope", pts: "PointsToSet"
    ) -> bool:
        for method in self._handle_new_points_to_handlers:
            if method(solver, target, scope, pts):
                return True
        return False

    def handle_field_read(self, solver, scope, context, base_obj, field, target) -> bool:
        for method in self._handle_field_read_handlers:
            if method(solver, scope, context, base_obj, field, target):
                return True
        return False

    def handle_dunder_read(self, solver, scope, context, base_obj, field, target) -> bool:
        for method in self._handle_dunder_read_handlers:
            if method(solver, scope, context, base_obj, field, target):
                return True
        return False
