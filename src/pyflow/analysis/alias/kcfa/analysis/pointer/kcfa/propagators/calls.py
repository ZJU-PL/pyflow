"""Call dispatch, parameter binding, closures, generators, and coroutines propagator."""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, TYPE_CHECKING

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import AwaitConstraint, CallConstraint, RaiseConstraint, StoreConstraint
from ..context import CallSite
from ..heap_model import attr
from ..object import BuiltinClassObject, BuiltinFunctionObject, ClassObject
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable, VariableKind
from ..processor.calls import PythonCallService, connect_awaitable_variable
from ..processor.generator import GeneratorProcessor
from ._call_effects import _CallEffectsMixin
from ._callable_allocs import _CallableAllocMixin
from .base import SemanticPropagator

if TYPE_CHECKING:
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject, FunctionObject
    from ..solver import PointerSolver

__all__ = ["CallAndCoroutinePropagator"]


class CallAndCoroutinePropagator(_CallEffectsMixin, _CallableAllocMixin, SemanticPropagator):
    """Unified propagator for calls, closures, generators, coroutines, builtins, and native effects."""

    domain = "calls"

    def __init__(self) -> None:
        super().__init__()
        self.call_service = PythonCallService()
        self.generator_processor = GeneratorProcessor(self.call_service)
        self._native_effects_ref = None
        self._native_effect_match_cache: Dict[Any, Any] = {}
        self._native_exhaustive_cache: Dict[Any, Any] = {}
        self._ir_free_globals_cache: Dict[Any, Any] = {}
        self._cached_builtin_global_names: Optional[Set[str]] = None

    def _handle_dataclass_conversion(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: CallConstraint,
        callee: "FunctionObject",
    ) -> bool:
        return self.classes._handle_dataclass_conversion(scope, context, call, callee)

    def handle_call(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        if self.generator_processor.handle_call(solver, target, scope, constraint, callee_obj):
            return True
        return self.call_service.handle_call(solver, target, scope, constraint, callee_obj)

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Any,
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        if isinstance(constraint, RaiseConstraint):
            if constraint.exception is not None:
                solver.state._traceback_sources.add(
                    solver.state.get_variable(scope, context, constraint.exception)
                )
            if constraint.cause is None or constraint.exception is None:
                return True
            # "raise exc from Error" instantiates the class. An instance,
            # even a callable one, is used directly without a second call.
            state = solver.state
            cause = state.get_variable(scope, context, constraint.cause)

            def instantiate(cls):
                if not isinstance(cls, ClassObject) and not (
                    isinstance(cls, BuiltinClassObject)
                    and cls.builtin_name in BUILTIN_EXCEPTION_NAMES
                    or isinstance(cls, BuiltinFunctionObject)
                    and cls.function_name in BUILTIN_EXCEPTION_NAMES
                ):
                    return
                token = stable_token(constraint)
                factory = Variable(f"$cause_class@{token}", VariableKind.TEMPORARY)
                instance = Variable(f"$cause_instance@{token}", VariableKind.TEMPORARY)
                solver.handle_new_points_to(
                    state.get_variable(scope, context, factory),
                    scope,
                    PointsToSet.singleton(cls, arena=state.arena),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=factory,
                        args=(),
                        kwargs=(),
                        target=instance,
                        call_site=CallSite(
                            constraint.site or scope.stmt, scope.stmt.get_qualname()
                        ),
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(
                        base=constraint.exception,
                        field=attr("__cause__"),
                        source=instance,
                    ),
                )

            state.on_each_object(("raise-cause", scope, context, constraint), cause, instantiate)
            return True
        if isinstance(constraint, AwaitConstraint):
            connect_awaitable_variable(
                solver,
                scope,
                context,
                constraint.awaitable,
                target=constraint.target,
                site=constraint.site,
                key_prefix="await-protocol",
                allow_user_protocol=True,
            )
            return True
        if isinstance(constraint, CallConstraint):
            callee = solver.state.get_variable(scope, context, constraint.callee)
            is_new = solver.state.constraints.add(scope, callee, constraint)
            callee_pts = solver.state.get_points_to(callee)
            if callee_pts.is_empty():
                solver._track_unresolved_call(scope, constraint)
            elif is_new:
                solver._mark_call_resolved(scope, constraint, callee_pts)
                solver.state._pending_call_activations.append(
                    (scope, callee, constraint, callee_pts)
                )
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
        if isinstance(constraint, CallConstraint):
            return self._apply_call(scope, target, constraint, pts)
        return False
