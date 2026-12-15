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
from ...builtin_types import OS_ERROR_NAMES
from ...constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
)
from ...context import CallSite
from ...heap_model import attr, elem, elem_only, key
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


_EXCEPTION_FIELDS = {
    "StopIteration": ("value",),
    "SystemExit": ("code",),
    "ImportError": ("msg",),
    "ModuleNotFoundError": ("msg",),
    "SyntaxError": ("msg",),
    "IndentationError": ("msg",),
    "TabError": ("msg",),
    "ExceptionGroup": ("message",),
    "BaseExceptionGroup": ("message",),
    "UnicodeEncodeError": ("encoding", "object", "start", "end", "reason"),
    "UnicodeDecodeError": ("encoding", "object", "start", "end", "reason"),
    "UnicodeTranslateError": ("object", "start", "end", "reason"),
}

_EXCEPTION_KEYWORDS = {
    "AttributeError": ("name", "obj"),
    "NameError": ("name",),
    "UnboundLocalError": ("name",),
    "ImportError": ("name", "path", "name_from"),
    "ModuleNotFoundError": ("name", "path", "name_from"),
}


def exception_arguments(scope, context, call, handler, *, exception_types):
    """Retain exception arguments and the named attributes exposed by builtin types."""

    def temp(name):
        return Variable(f"${name}@{call.call_site.short_id()}", VariableKind.TEMPORARY)

    args = temp("exception_args")
    constraints = [
        AllocConstraint(target=args, alloc_site=AllocSite(call.stmt, AllocKind.TUPLE)),
        StoreConstraint(base=call.target, field=attr("args"), source=args),
    ]
    fields = set()
    keywords = set()
    for name in exception_types:
        fields.update(enumerate(_EXCEPTION_FIELDS.get(name, ())))
        keywords.update(_EXCEPTION_KEYWORDS.get(name, ()))
        if name in OS_ERROR_NAMES:
            fields.update(((0, "errno"), (1, "strerror"), (2, "filename"), (4, "filename2")))
    for kw_index, (name, source) in enumerate(call.kwargs):
        if name in keywords:
            constraints.append(StoreConstraint(base=call.target, field=attr(name), source=source))
        elif name is None:
            for keyword in sorted(keywords):
                value = temp(f"exception_kw_{keyword}")
                index = temp(f"exception_index_{kw_index}_{keyword}")
                constraints.extend(
                    [
                        AllocConstraint(
                            target=index,
                            alloc_site=AllocSite.constant(
                                keyword, token=index.name, site=call.stmt
                            ),
                        ),
                        LoadSubscrConstraint(
                            base=source, index=index, target=value, site=call.stmt
                        ),
                        StoreConstraint(base=call.target, field=attr(keyword), source=value),
                    ]
                )
    shifted = False
    for index, argument in enumerate((*call.args, *(arg for _, arg in call.kwargs))):
        if index < len(call.starred) and call.starred[index]:
            shifted = True
            item = temp(f"exception_star_{index}")
            if handler is None:
                constraints.append(LoadConstraint(base=argument, field=elem(), target=item))
            else:
                constraints.extend(
                    handler._emit_iterable_elem_reads(
                        scope, context, call, argument, item, f"exception_star_{index}"
                    )
                )
            argument = item
        position = elem_only() if shifted else key(index)
        constraints.append(StoreConstraint(base=args, field=position, source=argument))
        constraints.append(StoreConstraint(base=args, field=elem(), source=argument))
        for position, name in fields:
            if index < len(call.args) and (shifted or position == index):
                constraints.append(
                    StoreConstraint(base=call.target, field=attr(name), source=argument)
                )
        if (index == 1 or shifted) and {"SyntaxError", "IndentationError", "TabError"}.intersection(
            exception_types
        ):
            for offset, field in enumerate(
                ("filename", "lineno", "offset", "text", "end_lineno", "end_offset")
            ):
                part = temp(f"syntax_{field}")
                constraints.extend(
                    [
                        LoadConstraint(base=argument, field=key(offset), target=part),
                        LoadConstraint(base=argument, field=elem_only(), target=part),
                        StoreConstraint(base=call.target, field=attr(field), source=part),
                    ]
                )
    if "SystemExit" in exception_types and (len(call.args) > 1 or any(call.starred)):
        constraints.append(StoreConstraint(base=call.target, field=attr("code"), source=args))
    if "StopIteration" in exception_types and all(call.starred):
        none = temp("stop_none")
        constraints.extend(
            [
                AllocConstraint(
                    target=none,
                    alloc_site=AllocSite.constant(None, token=none.name, site=call.stmt),
                ),
                StoreConstraint(base=call.target, field=attr("value"), source=none),
            ]
        )
    return constraints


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

    def connect_delegate(iterator):
        """Drive the iterator returned by __await__, not its wrapper object."""
        if key_prefix != "await-protocol" or not getattr(scope.stmt, "is_async", False):
            return
        async_gen = scope.stmt.is_generator
        frame = Variable(GENERATOR_VAR if async_gen else COROUTINE_VAR, VariableKind.TEMPORARY)
        token = stable_token(frame, iterator, site_statement)
        sent = Variable(f"$await_sent@{token}", VariableKind.TEMPORARY)
        for field in ("ag_await" if async_gen else "cr_await", YIELD_FROM_DELEGATE_FIELD):
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=frame,
                    field=attr(field),
                    source=iterator,
                ),
            )
        solver.add_constraint(
            scope,
            context,
            LoadConstraint(
                base=frame,
                field=attr(SENT_FIELD),
                target=sent,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            StoreConstraint(
                base=iterator,
                field=attr(SENT_FIELD),
                source=sent,
            ),
        )
        if not async_gen:
            # For an async generator elem() represents explicit yields, not
            # the objects temporarily yielded by an underlying await.
            yielded = Variable(f"$await_yielded@{token}", VariableKind.TEMPORARY)
            solver.add_constraint(
                scope,
                context,
                LoadConstraint(
                    base=iterator,
                    field=elem(),
                    target=yielded,
                ),
            )
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=frame,
                    field=elem(),
                    source=yielded,
                ),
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
            connect_delegate(awaitable_var)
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
        connect_delegate(iterator)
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
                iteration_owner=iterator,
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
