"""Unified frame-channel constants and suspendable (generator/coroutine) wiring.

Centralizes result, yield, return, and exception channel propagation across
normal function calls, generators, async generators, coroutines, ``await``,
and ``asyncio`` combinators so symmetric paths share one implementation.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from pyflow.ir.canonical.frame_slots import (
    ACTIVE_EXC_VAR,
    ALL_FRAME_TEMP_SLOTS,
    AWAIT_RESULT_FIELD,
    CAUGHT_EXC_VAR,
    COROUTINE_VAR,
    GENERATOR_VAR,
    RAISED_EXC_FIELD,
    RAISED_EXC_VAR,
    RETURN_VAR,
    SENT_FIELD,
    YIELD_FROM_DELEGATE_FIELD,
    YIELD_FROM_RETURN_FIELD,
)
from ...constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ...context import CallSite
from ...heap_model import attr, elem
from ...object import (
    AllocKind,
    AllocSite,
    CoroutineObject,
    GeneratorObject,
    InstanceObject,
    ObjectFactory,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...context import AbstractContext, Ctx, Scope
    from ...object import AbstractObject
    from ...solver import PointerSolver


def is_suspendable_object(obj: "AbstractObject") -> bool:
    """Return True when ``obj`` is a generator, coroutine, or coroutine allocation."""
    return isinstance(obj, (CoroutineObject, GeneratorObject)) or (
        getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.COROUTINE
    )


def bind_suspendable_frame_exceptions(
    solver: "PointerSolver",
    callee_scope: "Scope",
    call_context: "AbstractContext",
    frame_obj: "AbstractObject",
) -> None:
    """Propagate exceptions raised in ``callee_scope`` onto ``frame_obj.$raised_exception``."""
    callee_raised = solver.state.get_variable(
        callee_scope,
        call_context,
        solver.variable_factory.make_variable(RAISED_EXC_VAR, VariableKind.TEMPORARY),
    )
    frame_raised_field = solver.state.raw_field(
        callee_scope,
        call_context,
        frame_obj,
        attr(RAISED_EXC_FIELD),
    )
    solver.state._add_var_points_flow(callee_raised, frame_raised_field)


def connect_suspendable_object_effects(
    solver: "PointerSolver",
    scope: "Scope",
    context: "AbstractContext",
    suspendable_obj: "AbstractObject",
    *,
    target_ctx: Optional["Ctx[Variable]"] = None,
    caught_ctx: Optional["Ctx[Variable]"] = None,
    raised_ctx: Optional["Ctx[Variable]"] = None,
    bridge_exc_ctx: Optional["Ctx[Variable]"] = None,
) -> None:
    """Wire exception and ``StopIteration.value`` effects of one suspendable frame."""
    frame_raised = solver.state.raw_field(scope, context, suspendable_obj, attr(RAISED_EXC_FIELD))
    if caught_ctx is not None:
        solver.state._add_var_points_flow(frame_raised, caught_ctx)
    if raised_ctx is not None:
        solver.state._add_var_points_flow(frame_raised, raised_ctx)
    if bridge_exc_ctx is not None:
        solver.state._add_var_points_flow(frame_raised, bridge_exc_ctx)
    if target_ctx is not None and isinstance(suspendable_obj, GeneratorObject):
        yf_return = solver.state.raw_field(
            scope, context, suspendable_obj, attr(YIELD_FROM_RETURN_FIELD)
        )
        solver.state._add_var_points_flow(yf_return, target_ctx)


def connect_awaitable_variable(
    solver: "PointerSolver",
    scope: "Scope",
    context: "AbstractContext",
    awaitable_var: Variable,
    *,
    target: Optional[Variable] = None,
    site=None,
    key_prefix: str = "await-protocol",
    allow_user_protocol: bool = True,
    exc_target_var: Optional[Variable] = None,
) -> None:
    """Connect result, yield, and exception channels from ``awaitable_var`` to caller/wrapper."""
    if target is not None:
        for field in (attr(AWAIT_RESULT_FIELD), attr(YIELD_FROM_RETURN_FIELD), elem()):
            solver.add_constraint(
                scope,
                context,
                LoadConstraint(
                    base=awaitable_var,
                    field=field,
                    target=target,
                    site=site,
                ),
            )

    awaitable_ctx = solver.state.get_variable(scope, context, awaitable_var)
    target_ctx = solver.state.get_variable(scope, context, target) if target is not None else None
    site_statement = site or scope.stmt
    call_site = CallSite(
        statement=site_statement,
        scope_name=(
            scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else str(scope.stmt)
        ),
    )

    caught_ctx = None
    raised_ctx = None
    bridge_exc_ctx = None
    if exc_target_var is not None:
        bridge_var = solver.variable_factory.make_variable(
            f"$await_exc_bridge@{stable_token((key_prefix, scope, context, awaitable_var, exc_target_var, site_statement))}",
            VariableKind.TEMPORARY,
        )
        bridge_exc_ctx = solver.state.get_variable(scope, context, bridge_var)
        solver.add_constraint(
            scope,
            context,
            StoreConstraint(
                base=exc_target_var,
                field=attr(RAISED_EXC_FIELD),
                source=bridge_var,
                site=site,
            ),
        )
    else:
        caught_ctx = solver.state.get_variable(
            scope,
            context,
            solver.variable_factory.make_variable(CAUGHT_EXC_VAR, VariableKind.TEMPORARY),
        )
        raised_ctx = solver.state.get_variable(
            scope,
            context,
            solver.variable_factory.make_variable(RAISED_EXC_VAR, VariableKind.TEMPORARY),
        )

    def handle_awaitable(awaitable_obj: "AbstractObject") -> None:
        is_task = (
            isinstance(awaitable_obj, InstanceObject)
            and solver.calls._configured_access_path(awaitable_obj.class_obj)
            == "asyncio.tasks.Task"
        )
        if is_task:
            # Task construction and awaiting can be processed in either order.
            # Mirror the wrapped frame onto the task without merging their identities.
            state = solver.state
            wrapped = state.raw_field(scope, context, awaitable_obj, attr("_coro"))

            def forward_frame(coro):
                for name in (AWAIT_RESULT_FIELD, RAISED_EXC_FIELD):
                    state._add_var_points_flow(
                        state.raw_field(scope, context, coro, attr(name)),
                        state.raw_field(scope, context, awaitable_obj, attr(name)),
                    )

            state.on_each_object(("asyncio-task-frame", awaitable_obj), wrapped, forward_frame)
        if is_task or is_suspendable_object(awaitable_obj):
            connect_suspendable_object_effects(
                solver,
                scope,
                context,
                awaitable_obj,
                target_ctx=target_ctx,
                caught_ctx=caught_ctx,
                raised_ctx=raised_ctx,
                bridge_exc_ctx=bridge_exc_ctx,
            )
            return

        if not allow_user_protocol:
            return

        if not isinstance(awaitable_obj, InstanceObject):
            affected = (target_ctx,) if target_ctx is not None else ()
            solver.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
                kind="await_protocol_unmodeled",
                message="await result came from an unmodeled awaitable object",
            )
            if target is not None:
                solver.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=target,
                        alloc_site=AllocSite(site_statement, AllocKind.UNKNOWN),
                    ),
                )
            return

        protocol_key = (key_prefix, scope, context, awaitable_var, site_statement, awaitable_obj)
        if target_ctx is not None:
            solver.mark_semantic_incomplete(
                variables=(target_ctx,),
                kind="await_protocol_incomplete",
                message="user-defined __await__ execution may raise or suspend dynamically",
            )

        method = solver.variable_factory.make_variable(
            f"$await_method@{stable_token(protocol_key)}", VariableKind.TEMPORARY
        )
        iterator = solver.variable_factory.make_variable(
            f"$await_iterator@{stable_token(protocol_key)}", VariableKind.TEMPORARY
        )
        solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(
                base=awaitable_var,
                attr="__await__",
                target=method,
                call_site=call_site,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=method,
                args=(),
                kwargs=(),
                target=iterator,
                call_site=call_site,
            ),
        )
        next_function = solver.variable_factory.make_variable(
            f"$await_next@{stable_token(protocol_key)}", VariableKind.TEMPORARY
        )
        next_function_ctx = solver.state.get_variable(scope, context, next_function)
        solver.handle_new_points_to(
            next_function_ctx,
            scope,
            PointsToSet.singleton(
                ObjectFactory.create_builtin_function("next", context),
                arena=solver.state.arena,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=next_function,
                args=(iterator,),
                kwargs=(),
                target=target,
                call_site=call_site,
            ),
        )
        if target is not None:
            for await_field in (attr(YIELD_FROM_RETURN_FIELD), attr(AWAIT_RESULT_FIELD)):
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=iterator,
                        field=await_field,
                        target=target,
                    ),
                )

    solver.state.on_each_object(
        (key_prefix, scope, context, awaitable_var, exc_target_var, site_statement),
        awaitable_ctx,
        handle_awaitable,
    )
