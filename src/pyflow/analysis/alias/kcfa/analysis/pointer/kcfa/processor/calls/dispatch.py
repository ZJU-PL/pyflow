"""Core Python call dispatcher assembling call-binding mixins."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.graph.call_graph import CallEdge, CallKind
from pyflow.ir.canonical import IRScopeGraph, MakeClass, MakeFunc, Raise

from ..processor import Processor
from .frame_channels import (
    ACTIVE_EXC_VAR,
    CAUGHT_EXC_VAR,
    RAISED_EXC_VAR,
    RETURN_VAR,
    YIELD_FROM_RETURN_FIELD,
)
from ...call_binding import ArgumentBinding, BindingStatus, bind_arguments
from ...constraints import (
    AllocConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
    argument_source_signature,
)
from ...context import AbstractContext, CallStringContext, Ctx, Scope
from ...heap_model import attr, elem, key, value
from ...object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    BuiltinObject,
    ClassObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    SuperObject,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...unknown_tracker import UnknownKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...pointer_flow_graph import NormalNode
    from ...solver import PointerSolver

from .class_calls import _ClassCallsMixin
from .special_calls import _SpecialCallsMixin
from .parameter_binding import _ParameterBindingMixin

logger = logging.getLogger(__name__)

# Unlike Python functions these summaries have no IR signature. Bound the
# possible unpacked lengths for operations that consume individual arguments.
_BUILTIN_POSITION_LIMITS = {
    1: "list tuple set frozenset dict reversed sorted vars all any len bool repr ascii hash memoryview",
    2: "iter next enumerate filter sum int format round divmod hasattr delattr isinstance issubclass ExceptionGroup BaseExceptionGroup",
    3: "getattr setattr str bytes bytearray pow slice range",
}
_FUNCTION_CAPACITY = {
    name: limit for limit, names in _BUILTIN_POSITION_LIMITS.items() for name in names.split()
}
_METHOD_CAPACITY = {
    "get": 2,
    "setdefault": 2,
    "pop": 2,
    "append": 1,
    "extend": 1,
    "insert": 2,
    "add": 1,
    "discard": 1,
    "remove": 1,
    "join": 1,
    "__getitem__": 1,
    "__setitem__": 2,
}
__all__ = ["PythonCallService"]


_NON_CALLABLE_BUILTIN_INSTANCE_TYPES = frozenset(
    {
        "str",
        "bytes",
        "int",
        "float",
        "bool",
        "slice",
        "range",
        "frozenset",
        "file",
        "memoryview",
        "dict_keys",
        "dict_values",
        "dict_items",
        "BaseExceptionGroup",
        "ExceptionGroup",
        "str_iterator",
        "list_iterator",
        "tuple_iterator",
        "dict_keyiterator",
        "dict_valueiterator",
        "dict_itemiterator",
        "set_iterator",
    }
)


class PythonCallService(
    _ClassCallsMixin,
    _SpecialCallsMixin,
    _ParameterBindingMixin,
    Processor,
):
    """Single dispatcher and binder for every ordinary Python callable."""

    def __init__(self) -> None:
        self._default_alloc_sites: Dict[Tuple[IRScopeGraph, str, int, AllocKind], AllocSite] = {}
        self._installed_metaclass_call_edges = set()
        self._applied_default_metaclass_calls = set()
        self._installed_thread_runs = set()

    def handle_call(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        if isinstance(callee_obj, MethodObject):
            return self._handle_method_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, FunctionObject):
            return self._handle_function_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, BuiltinInstanceObject):
            if callee_obj.builtin_type in _NON_CALLABLE_BUILTIN_INSTANCE_TYPES:
                return False
            return self._handle_object_call(solver, scope, scope.context, constraint, callee_obj)
        if (
            isinstance(
                callee_obj,
                (
                    BuiltinObject,
                    BuiltinFunctionObject,
                    BuiltinMethodObject,
                    BuiltinClassObject,
                ),
            )
            or callee_obj.kind == AllocKind.BUILTIN
        ):
            return self._handle_builtin_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, ClassObject):
            return self._handle_class_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, InstanceObject):
            return self._handle_object_call(solver, scope, scope.context, constraint, callee_obj)
        return self._handle_object_call(solver, scope, scope.context, constraint, callee_obj)

    @staticmethod
    def _select_call_context(
        solver: "PointerSolver",
        call_site,
        caller_ctx: "AbstractContext",
        callee_obj: Optional["AbstractObject"] = None,
        params: Optional[Tuple[Any, ...]] = None,
    ) -> "AbstractContext":
        """Select callee context while preserving multi-hop decorator call origins."""
        if (
            isinstance(caller_ctx, CallStringContext)
            and 1 <= caller_ctx.k < 3
            and caller_ctx.call_sites
            and isinstance(
                getattr(caller_ctx.call_sites[0], "statement", None),
                (MakeClass, MakeFunc, IRScopeGraph),
            )
            and len(caller_ctx.call_sites) < 3
            and call_site not in caller_ctx.call_sites
        ):
            return CallStringContext((*caller_ctx.call_sites, call_site), caller_ctx.k)
        return solver.context_selector.select_call_context(
            call_site,
            caller_ctx,
            callee_obj,
            params=params,
        )

    def _bind_starred_map(self, solver, scope, context, call, builtin_obj):
        """Split map(*args) into possible callbacks and a variadic iterable tail."""
        slots, _, tail = self._positional_sources(solver, scope, context, call, None, 1, 1, True)
        token = call.call_site.short_id()
        fn = solver.variable_factory.make_variable(f"$map_func@{token}", VariableKind.TEMPORARY)
        streams = solver.variable_factory.make_variable(
            f"$map_streams@{token}", VariableKind.TEMPORARY
        )
        for source in slots[0]:
            solver.state._add_var_points_flow(source, solver.state.get_variable(scope, context, fn))
        solver.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=streams,
                alloc_site=AllocSite.synthetic(
                    AllocKind.LIST, ("map-streams", token), site=call.stmt
                ),
            ),
        )
        for _, source in tail:
            solver.add_constraint(
                scope, context, StoreConstraint(base=streams, field=elem(), source=source.content)
            )
        normalized = replace(call, args=(fn, streams), starred=(False, True))
        return solver._handle_builtin_call(scope, context, normalized, builtin_obj)

    def _bind_builtin_stars(self, solver, scope, context, call, builtin_obj, name):
        """Dispatch ordinary positional calls as unpacked sources become known."""
        if self._defer_unpack_dependent_call(
            solver,
            scope,
            context,
            call,
            builtin_obj,
            lambda: self._handle_builtin_call(solver, scope, context, call, builtin_obj),
        ):
            return True

        if isinstance(builtin_obj, BuiltinMethodObject):
            capacity = _METHOD_CAPACITY.get(name)
            if capacity is not None and isinstance(
                builtin_obj.receiver, (BuiltinFunctionObject, BuiltinClassObject)
            ):
                capacity += 1
        else:
            capacity = _FUNCTION_CAPACITY.get(name)

        # Variadic summaries (zip, print, etc.) already handle open-ended
        # sources. Only flatten them when the full argument count is known.
        if capacity is None:
            capacity = 0
            for arg, starred in call.iter_args():
                if not starred:
                    capacity += 1
                    continue
                lengths = self._known_star_lengths(
                    solver.state, solver.state.get_variable(scope, context, arg)
                )
                if lengths is None or len(lengths) != 1:
                    if name == "map" and call.starred[0]:
                        return self._bind_starred_map(solver, scope, context, call, builtin_obj)
                    return False
                capacity += next(iter(lengths))

        slots, minimum, _ = self._positional_sources(
            solver, scope, context, call, None, capacity, 0, False
        )
        args = []
        for index, sources in enumerate(slots):
            if not sources:
                break
            slot = solver.variable_factory.make_variable(
                f"$builtin_arg@{call.call_site.short_id()}@{name}:{index}", VariableKind.TEMPORARY
            )
            target = solver.state.get_variable(scope, context, slot)
            for source in sources:
                solver.state._add_var_points_flow(source, target)
            args.append(slot)

        # Optional trailing arguments change behavior, e.g. iter(x) versus
        # iter(fn, sentinel). Install all feasible arities, not just the largest.
        for count in range(minimum, len(args) + 1):
            expanded = replace(call, args=tuple(args[:count]), starred=(False,) * count)
            self._handle_builtin_call(solver, scope, context, expanded, builtin_obj)
        return True

    def _handle_builtin_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_obj: "AbstractObject",
    ) -> bool:
        handler = solver.builtin_manager.get_handler() if solver.builtin_manager else None
        builtin_name = (
            getattr(builtin_obj, "function_name", None)
            or getattr(builtin_obj, "builtin_name", None)
            or getattr(builtin_obj, "method_name", None)
            or getattr(builtin_obj, "name", None)
            or str(builtin_obj)
        )
        if any(call.starred) and self._bind_builtin_stars(
            solver, scope, context, call, builtin_obj, builtin_name
        ):
            return True
        if builtin_name == "__import__" and self._handle_builtin_import_call(
            solver, scope, context, call
        ):
            return True
        if isinstance(builtin_obj, BuiltinFunctionObject):
            precise = handler is not None and builtin_name in handler._function_handlers
        elif isinstance(builtin_obj, BuiltinClassObject):
            precise = handler is not None and builtin_name in handler._function_handlers
        elif isinstance(builtin_obj, BuiltinMethodObject):
            precise = handler is not None and builtin_name in handler._method_handlers
        else:
            precise = False

        if builtin_name in {"exec", "eval", "compile"}:
            precise = True
        elif (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_name == "__get__"
            and isinstance(getattr(builtin_obj, "receiver", None), SuperObject)
        ):
            precise = True
        elif (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_name == "__class_getitem__"
            and isinstance(
                getattr(builtin_obj, "receiver", None),
                (BuiltinClassObject, BuiltinFunctionObject, ClassObject),
            )
        ):
            precise = True
        elif (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_name in {"__new__", "__init__", "__init_subclass__"}
            and isinstance(
                getattr(builtin_obj, "receiver", None),
                (BuiltinClassObject, BuiltinFunctionObject),
            )
        ):
            precise = True

        handled = solver._handle_builtin_call(scope, context, call, builtin_obj)
        if precise and handled:
            return True

        affected = []
        if call.target is not None:
            affected.append(solver.state.get_variable(scope, context, call.target))
        dynamic_scope = builtin_name in {"exec", "eval", "compile"}
        solver.mark_semantic_incomplete(
            variables=affected,
            scopes=(scope,) if dynamic_scope else (),
            kind=UnknownKind.UNKNOWN_BUILTIN.value,
            message=f"no exhaustive summary for builtin {builtin_name}",
        )
        solver._unknown_tracker.record(
            UnknownKind.UNKNOWN_BUILTIN,
            str(call.call_site),
            f"No precise summary for builtin call: {builtin_name}",
            context=str(context),
        )
        if call.target and not handled:
            unknown_obj = AbstractObject(
                context=context,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
            )
            target_var = solver.state.get_variable(scope, context, call.target)
            solver.handle_new_points_to(
                target_var,
                scope,
                PointsToSet.singleton(unknown_obj, arena=solver.state.arena),
            )
        return True

    def _analyze_function_body(
        self,
        solver: "PointerSolver",
        func_obj: "FunctionObject",
        func_ir: IRScopeGraph,
        callee_scope: "Scope",
        call_context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        analysis_key = (func_obj, call_context)
        if analysis_key in solver._analyzed_functions:
            return False
        solver._analyzed_functions.add(analysis_key)

        old_scope = solver.ir_translator._current_scope
        solver.ir_translator._current_scope = func_ir
        try:
            body_constraints = solver.ir_translator.translate_function(func_ir)
        except TimeoutError:
            raise
        except Exception as e:
            solver.mark_semantic_incomplete(scopes=(callee_scope,))
            solver._unknown_tracker.record(
                UnknownKind.TRANSLATION_ERROR,
                str(call.call_site),
                f"Error translating function body: {str(e)}",
                context=func_ir.get_name(),
            )
            if solver.config.verbose:
                logger.warning(f"[UNKNOWN] Translation error for {func_ir.get_name()}: {e}")
            body_constraints = []
        finally:
            solver.ir_translator._current_scope = old_scope

        for constraint in body_constraints:
            solver.add_constraint(callee_scope, call_context, constraint)
        return bool(body_constraints)

    @staticmethod
    def _subscribe_invalid_star_call(solver, scope, context, call, retry_key, retry_cb) -> None:
        """Re-run call validation if a starred argument later receives new objects."""
        starred_vars = tuple(
            solver.state.get_variable(scope, context, arg)
            for arg, is_starred in call.iter_args()
            if is_starred
        )
        if not starred_vars:
            return
        solver.state.dependencies.subscribe(
            ("invalid-star-call-retry", scope, context, call, retry_key),
            starred_vars,
            retry_cb,
            run_initial=False,
        )

    def runtime_default_slots(self, solver, callee_obj, names):
        """Return the live replacement defaults that could supply missing parameters."""
        args = callee_obj.ir.args
        positional = [*getattr(args, "posonlyargs", ()), *args.args]
        from_end = {param.arg: len(positional) - i for i, param in enumerate(positional)}
        return tuple(
            self._runtime_default_slot(solver, callee_obj, name, from_end.get(name))
            for name in names
        )

    def _validate_call(
        self, solver, scope, context, func_ir, call, *, callee_obj, leading_positional=0
    ):
        state = solver.state

        def validate():
            return bind_arguments(
                state, scope, context, func_ir.args, call, leading_positional=leading_positional
            )

        binding = validate()
        if not binding.definitely_invalid:
            return binding
        if binding.missing:
            slots = self.runtime_default_slots(solver, callee_obj, binding.missing)
            if all(state.get_points_to(slot) for slot in slots):
                return ArgumentBinding(BindingStatus.MAYBE_VALID)

            def retry():
                if all(state.get_points_to(slot) for slot in slots):
                    solver._apply_call(
                        scope,
                        state.get_variable(scope, context, call.callee),
                        call,
                        PointsToSet.singleton(callee_obj, arena=state.arena),
                    )

            state.dependencies.subscribe(
                ("runtime-default-retry", scope, context, call, callee_obj, binding.missing),
                slots,
                retry,
            )

        def record_invalid():
            final = validate()
            if not final.definitely_invalid:
                return
            if final.missing and all(
                state.get_points_to(slot)
                for slot in self.runtime_default_slots(solver, callee_obj, final.missing)
            ):
                return
            if final.missing and solver._is_summary_solver:
                state._summary_default_calls.add((scope, context, call, callee_obj))
                return
            solver._unknown_tracker.record(
                UnknownKind.INVALID_CALL,
                str(call.call_site),
                "; ".join(final.diagnostics) or "definitely invalid call",
                context=func_ir.get_qualname(),
            )

        # Both starred sources and replacement defaults may still grow.
        if any(call.starred) or binding.missing:
            solver.register_post_fixpoint_check(record_invalid)
        else:
            record_invalid()
        return binding

    def _connect_call_return_target(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        ret_var: Ctx[Any],
    ) -> None:
        """Connect ``ret_var`` to ``call.target``, unwrapping bare stub ``_decorator`` closures."""
        target_var = solver.state.get_variable(scope, context, call.target)
        if not (
            call.target is not None
            and "_bare_decorated@" in call.target.name
            and len(call.args) == 1
        ):
            solver.state._add_var_points_flow(ret_var, target_var)
            return

        state = solver.state
        unwrap_var = solver.variable_factory.make_variable(
            f"$bare_dec_closure@{call.call_site.short_id()}"
        )
        unwrap_ctx = state.get_variable(scope, context, unwrap_var)
        seen_rets: set = set()

        def route_bare_decorator_return() -> None:
            passthrough: list = []
            wrappers: list = []
            for obj in state.get_points_to(ret_var):
                if obj in seen_rets:
                    continue
                seen_rets.add(obj)
                if (
                    isinstance(obj, FunctionObject)
                    and obj.ir.name == "_decorator"
                    and len(getattr(obj.ir.args, "args", ())) == 1
                ):
                    wrappers.append(obj)
                else:
                    passthrough.append(obj)
            if passthrough:
                solver.handle_new_points_to(
                    target_var, scope, PointsToSet.from_objects(passthrough, arena=state.arena)
                )
            if wrappers:
                solver.handle_new_points_to(
                    unwrap_ctx, scope, PointsToSet.from_objects(wrappers, arena=state.arena)
                )
                unwrap_key = ("bare-dec-closure-unwrap", scope, context, call)
                if unwrap_key not in solver._scheduled_optional_calls:
                    solver._scheduled_optional_calls.add(unwrap_key)
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=unwrap_var,
                            args=(call.args[0],),
                            kwargs=(),
                            target=call.target,
                            call_site=call.call_site,
                        ),
                    )

        state.dependencies.subscribe(
            ("bare-dec-return-route", scope, context, call, ret_var),
            (ret_var,),
            route_bare_decorator_return,
            run_initial=True,
        )

    @staticmethod
    def _connect_raised_exception(
        solver, caller_scope, caller_context, callee_scope, callee_context, call
    ):
        """Flow explicit exceptions from an analyzed callee into its caller."""
        callee_raised = solver.variable_factory.make_variable(
            RAISED_EXC_VAR, VariableKind.TEMPORARY
        )
        callee_raised_var = solver.state.get_variable(callee_scope, callee_context, callee_raised)
        caller_caught = solver.variable_factory.make_variable(
            CAUGHT_EXC_VAR, VariableKind.TEMPORARY
        )
        caller_caught_var = solver.state.get_variable(caller_scope, caller_context, caller_caught)
        solver.state._traceback_sources.add(caller_caught_var)
        solver.state._traceback_sources.add(callee_raised_var)
        solver.state._add_var_points_flow(callee_raised_var, caller_caught_var)
        if call.iteration_owner is not None:
            # Project just this protocol call's exceptions. Reading the
            # caller-wide exception variable would join unrelated iterators.
            token = stable_token(call, callee_scope)
            exc = solver.variable_factory.make_variable(
                f"$iterator_exc@{token}", VariableKind.TEMPORARY
            )
            result = solver.variable_factory.make_variable(
                f"$iterator_result@{token}", VariableKind.TEMPORARY
            )
            solver.state._add_var_points_flow(
                callee_raised_var, solver.state.get_variable(caller_scope, caller_context, exc)
            )
            solver.add_constraint(
                caller_scope,
                caller_context,
                LoadConstraint(base=exc, field=attr("value"), target=result),
            )
            solver.add_constraint(
                caller_scope,
                caller_context,
                StoreConstraint(
                    base=call.iteration_owner, field=attr(YIELD_FROM_RETURN_FIELD), source=result
                ),
            )

        # A handler elsewhere in the caller (or for an unrelated type)
        # cannot prove that this particular exception is caught.
        caller_raised = solver.state.get_variable(caller_scope, caller_context, callee_raised)
        solver.state._add_var_points_flow(callee_raised_var, caller_raised)

        callee_ir = getattr(callee_scope, "stmt", None)
        scope_mgr = getattr(solver.state, "scope_manager", None)
        if callee_ir is not None and scope_mgr is not None:
            callee_ir = scope_mgr.get_ir(callee_ir, "canonical_ir") or callee_ir
        callee_caught = solver.variable_factory.make_variable(
            CAUGHT_EXC_VAR, VariableKind.TEMPORARY
        )
        has_bare_raise = False
        if isinstance(callee_ir, IRScopeGraph):
            has_bare_raise = any(
                isinstance(blk.terminator, Raise) and blk.terminator.exc is None
                for blk in callee_ir.blocks
            )
        if has_bare_raise:
            callee_caught_var = solver.state.get_variable(
                callee_scope, callee_context, callee_caught
            )
            solver.state._add_var_points_flow(caller_caught_var, callee_caught_var)

        caller_active_var = solver.state.get_variable(
            caller_scope,
            caller_context,
            solver.variable_factory.make_variable(ACTIVE_EXC_VAR, VariableKind.TEMPORARY),
        )
        callee_active_var = solver.state.get_variable(
            callee_scope,
            callee_context,
            solver.variable_factory.make_variable(ACTIVE_EXC_VAR, VariableKind.TEMPORARY),
        )
        solver.state._add_var_points_flow(caller_caught_var, callee_active_var)
        solver.state._add_var_points_flow(caller_active_var, callee_active_var)

    def _handle_method_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "MethodObject",
        *,
        _skip_bare_decorator: bool = False,
    ) -> bool:
        # logger.info(f"Handling method call: {call.call_site} -> {method_obj.alloc_site.stmt.get_qualname()}")

        if not isinstance(method_obj, MethodObject):
            logger.info(f"is not method object, {type(method_obj)} got!")
            return False

        func_ir = method_obj.alloc_site.stmt
        assert isinstance(
            func_ir, IRScopeGraph
        ), f"MethodObject alloc site stmt should be IRScopeGraph, {type(func_ir)} got!"
        if func_ir.is_static_method:
            return self._handle_function_call(solver, scope, context, call, method_obj)

        if func_ir.is_class_method:
            holder_obj = method_obj.class_obj
        else:
            holder_obj = method_obj.instance_obj
            if holder_obj is None:
                if call.callee.name.startswith(
                    (
                        "$optional_callee@fstr_",
                        "$optional_callee@protocol_",
                        "$optional_callee@truth_",
                        "$optional_callee@binop:",
                        "$optional_callee@rbinop:",
                        "$optional_callee@unaryop:",
                        "$optional_callee@getitem:",
                        "$optional_callee@setitem:",
                        "$optional_callee@delitem:",
                        "$optional_callee@iter:",
                        "$optional_callee@next:",
                        "$optional_callee@enter:",
                        "$optional_callee@exit:",
                    )
                ):
                    return True
                return self._handle_function_call(solver, scope, context, call, method_obj)

        if not holder_obj:
            logger.info(f"No holder got in {method_obj}")
            return False

        if self._defer_unpack_dependent_call(
            solver,
            scope,
            context,
            call,
            method_obj,
            lambda: self._handle_method_call(solver, scope, context, call, method_obj),
        ):
            return True

        if isinstance(holder_obj, ClassObject) and func_ir.get_qualname() in {
            "abc.ABCMeta.register",
            "abc.ABC.register",
        }:
            solver._opaque_isinstance_classes.add(holder_obj)

        if not _skip_bare_decorator and self._handle_bare_method_decorator_call(
            solver, scope, context, call, method_obj, holder_obj
        ):
            return True

        if self._handle_asyncio_run_call(solver, scope, context, call, method_obj):
            return True

        if self._handle_threading_run_call(solver, scope, context, call, method_obj, holder_obj):
            return True

        self_var = solver.state.get_variable(
            scope,
            context,
            solver.variable_factory.make_variable(
                f"$self@{call.call_site.short_id()}@{stable_token(holder_obj)}"
            ),
        )
        solver.handle_new_points_to(
            self_var, scope, PointsToSet.singleton(holder_obj, arena=solver.state.arena)
        )

        binding = self._validate_call(
            solver, scope, context, func_ir, call, leading_positional=1, callee_obj=method_obj
        )
        if binding.definitely_invalid:
            self._subscribe_invalid_star_call(
                solver,
                scope,
                context,
                call,
                method_obj,
                lambda: self._handle_method_call(solver, scope, context, call, method_obj),
            )
            return True

        args = tuple(
            (solver.state.get_variable(scope, context, arg), is_starred)
            for arg, is_starred in call.iter_args()
        )
        kwargs = tuple(
            (name, solver.state.get_variable(scope, context, arg)) for name, arg in call.kwargs
        )

        call_context = self._select_call_context(
            solver,
            call.call_site,
            context,
            holder_obj,
            params=argument_source_signature(args, kwargs, receiver=holder_obj),
        )

        if self._try_closed_summary_call(
            solver=solver,
            scope=scope,
            context=context,
            call=call,
            callable_obj=method_obj,
            func_ir=func_ir,
            call_context=call_context,
            self_var=self_var,
        ):
            return True

        logger.debug(f"Handling function call: {call.call_site} -> {method_obj.alloc_site.stmt}")

        definition_scope = method_obj.container_scope
        # A bound receiver is an argument, not an additional context policy.
        # Keeping it in Scope.obj implicitly adds object sensitivity even to
        # 0-CFA, and recursive allocations then duplicate the entire body.
        # Receiver-sensitive policies already encode it in call_context.
        body_obj = self._body_function(method_obj)
        callee_scope = Scope.new(
            body_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        assert holder_obj

        if func_ir.is_class_method:
            call_kind = CallKind.CLASS
        else:
            call_kind = CallKind.INSTANCE
        call_edge = CallEdge(
            kind=call_kind, callsite=Ctx(context, scope, call.call_site), callee=callee_scope
        )
        # if self.state.call_graph.has_edge(edge):
        #     return False

        self._dispatch_closure(solver, method_obj, call_context, scope, callee_scope)

        self._install_parameter_flows(
            solver,
            method_obj,
            call,
            scope,
            callee_scope,
            context,
            call_context,
            self_var,
        )

        self._analyze_function_body(solver, body_obj, func_ir, callee_scope, call_context, call)

        if call.target:
            ret = solver.variable_factory.make_variable(RETURN_VAR, VariableKind.TEMPORARY)
            ret_var = solver.state.get_variable(callee_scope, call_context, ret)
            self._connect_call_return_target(solver, scope, context, call, ret_var)

        self._connect_raised_exception(solver, scope, context, callee_scope, call_context, call)

        solver.state.call_graph.add_edge(call_edge)
        logger.debug(f"Adding call edge: {call_edge}")

        # Debug monitoring: record call edge creation
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="method",
            )

        return True

    @staticmethod
    def _body_function(func_obj):
        if isinstance(func_obj, MethodObject) and func_obj.instance_obj is not None:
            return func_obj.inherit_into(func_obj.class_obj)
        return func_obj

    def _handle_function_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: "AbstractObject",
        *,
        _skip_bare_decorator: bool = False,
    ) -> bool:
        """Handle function call: analyze function body with parameter bindings.
        1. Selects calling context
        2. Translates function body to constraints
        3. Generates parameter passing constraints
        4. Connects return value to caller
        5. Adds call edge to call graph
        """
        # logger.info(f"Handling function call: {call.call_site} -> {func_obj.alloc_site.stmt}")

        if not isinstance(func_obj, FunctionObject):
            logger.info(f"is not function object, {type(func_obj)} got!")
            return False

        if self._dispatch_special_function_call(
            solver,
            scope,
            context,
            call,
            func_obj,
            skip_bare_decorator=_skip_bare_decorator,
        ):
            return True

        if self._defer_unpack_dependent_call(
            solver,
            scope,
            context,
            call,
            func_obj,
            lambda: self._handle_function_call(solver, scope, context, call, func_obj),
        ):
            return True

        func_ir: IRScopeGraph = func_obj.alloc_site.stmt
        if (
            call.callee.name.startswith(
                (
                    "$optional_callee@fstr_",
                    "$optional_callee@protocol_",
                    "$optional_callee@truth_",
                )
            )
            and not getattr(func_ir, "is_static_method", False)
            and func_ir.args.args
            and func_ir.args.args[0].arg == "self"
        ):
            return True

        binding = self._validate_call(solver, scope, context, func_ir, call, callee_obj=func_obj)
        if binding.definitely_invalid:
            self._subscribe_invalid_star_call(
                solver,
                scope,
                context,
                call,
                func_obj,
                lambda: self._handle_function_call(solver, scope, context, call, func_obj),
            )
            return True

        args = tuple(
            (solver.state.get_variable(scope, context, arg), is_starred)
            for arg, is_starred in call.iter_args()
        )
        kwargs = tuple(
            (name, solver.state.get_variable(scope, context, arg)) for name, arg in call.kwargs
        )

        call_context = self._select_call_context(
            solver,
            call.call_site,
            context,
            None,  # No receiver ffor regular functions
            params=argument_source_signature(args, kwargs),
        )

        if self._try_closed_summary_call(
            solver=solver,
            scope=scope,
            context=context,
            call=call,
            callable_obj=func_obj,
            func_ir=func_ir,
            call_context=call_context,
            self_var=None,
        ):
            return True

        logger.debug(f"Handling function call: {call.call_site} -> {func_obj.alloc_site.stmt}")

        definition_scope = func_obj.container_scope
        callee_scope = Scope.new(
            func_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        call_kind = CallKind.STATIC if func_ir.is_static_method else CallKind.FUNCTION
        call_edge = CallEdge(
            kind=call_kind, callsite=Ctx(context, scope, call.call_site), callee=callee_scope
        )
        # if self.state.call_graph.has_edge(edge):
        #     return False

        self._dispatch_closure(solver, func_obj, call_context, scope, callee_scope)

        self._install_parameter_flows(
            solver,
            func_obj,
            call,
            scope,
            callee_scope,
            context,
            call_context,
        )

        self._analyze_function_body(solver, func_obj, func_ir, callee_scope, call_context, call)

        if call.target:
            ret = solver.variable_factory.make_variable(RETURN_VAR, VariableKind.TEMPORARY)
            ret_var = solver.state.get_variable(callee_scope, call_context, ret)
            target_var = solver.state.get_variable(scope, context, call.target)
            if solver.config.verbose:
                logger.info(f"[RETURN] Connecting return: {ret_var} -> {target_var}")
                logger.info(
                    f"  Callee scope: {callee_scope.stmt.get_qualname() if hasattr(callee_scope.stmt, 'get_qualname') else callee_scope.stmt}, context={call_context}"
                )
                logger.info(
                    f"  Caller scope (input): {scope.stmt.get_qualname() if hasattr(scope.stmt, 'get_qualname') else scope.stmt}, context={context}"
                )
                logger.info(
                    f"  Target var scope (result): {target_var.scope.stmt.get_qualname() if hasattr(target_var.scope.stmt, 'get_qualname') else target_var.scope.stmt}, context={target_var.context}"
                )
                logger.info(f"  Call target var: {call.target.name}, kind={call.target.kind}")
            self._connect_call_return_target(solver, scope, context, call, ret_var)

        self._connect_raised_exception(solver, scope, context, callee_scope, call_context, call)

        solver.state.call_graph.add_edge(call_edge)
        logger.debug(f"Adding call edge: {call_edge}")

        # Debug monitoring: record call edge creation
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="function",
            )

        return True

    @staticmethod
    def _match_closed_call_args(
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        func_ir: IRScopeGraph,
        call: "CallConstraint",
        self_var: Optional["Ctx[Variable]"],
    ):
        if any(call.starred) or any(name is None for name, _ in call.kwargs):
            return None
        func_args = getattr(func_ir, "args", None)
        if func_args is None:
            return () if not call.args and not call.kwargs and self_var is None else None
        if func_args.vararg is not None or func_args.kwarg is not None:
            return None
        posonly = tuple(getattr(func_args, "posonlyargs", ()) or ())
        regular = tuple(getattr(func_args, "args", ()) or ())
        kwonly = tuple(getattr(func_args, "kwonlyargs", ()) or ())
        pos_params = posonly + regular
        total_params = len(pos_params) + len(kwonly)

        pos_supplied = []
        if self_var is not None:
            pos_supplied.append(self_var)
        for arg in call.args:
            pos_supplied.append(solver.state.get_variable(scope, context, arg))
        if len(pos_supplied) > len(pos_params):
            return None

        matched = [None] * total_params
        for idx, val in enumerate(pos_supplied):
            matched[idx] = val

        pos_kw_map = {param.arg: len(posonly) + idx for idx, param in enumerate(regular)}
        kwonly_map = {param.arg: len(pos_params) + idx for idx, param in enumerate(kwonly)}
        for kw_name, kw_arg in call.kwargs:
            if kw_name in pos_kw_map:
                target_idx = pos_kw_map[kw_name]
                if matched[target_idx] is not None:
                    return None
                matched[target_idx] = solver.state.get_variable(scope, context, kw_arg)
            elif kw_name in kwonly_map:
                target_idx = kwonly_map[kw_name]
                if matched[target_idx] is not None:
                    return None
                matched[target_idx] = solver.state.get_variable(scope, context, kw_arg)
            else:
                return None

        if any(slot is None for slot in matched):
            return None
        return tuple(matched)

    def _try_closed_summary_call(
        self,
        *,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callable_obj: "FunctionObject",
        func_ir: IRScopeGraph,
        call_context: "AbstractContext",
        self_var: Optional["Ctx[Variable]"],
    ) -> bool:
        if not getattr(solver.config, "modular_summaries", True):
            return False
        definition_scope = callable_obj.container_scope
        def_module_ir = getattr(getattr(definition_scope, "module", None), "stmt", None)
        if (
            def_module_ir is None
            or def_module_ir in solver._active_scc
            or def_module_ir in solver._non_closable_modules
            or def_module_ir not in solver._hydrated_summaries
        ):
            return False

        matched_vars = self._match_closed_call_args(solver, scope, context, func_ir, call, self_var)
        if matched_vars is None:
            return False

        summary = solver._closed_function_summaries.get(func_ir)
        if summary is None:
            if solver.ir_translator is None:
                return False
            old_scope = solver.ir_translator._current_scope
            solver.ir_translator._current_scope = func_ir
            try:
                body_constraints = solver.ir_translator.translate_function(func_ir)
            except Exception:
                return False
            finally:
                solver.ir_translator._current_scope = old_scope

            from ...module_analysis import compute_closed_function_summary

            empty_ctx = (
                solver.context_selector.empty_context() if solver.context_selector else context
            )
            summary = compute_closed_function_summary(
                func_ir,
                body_constraints,
                index_sensitive=solver.config.index_sensitive,
                scope_manager=solver.state.scope_manager,
                arena=solver.state.arena,
                empty_context=empty_ctx,
            )
            solver._closed_function_summaries[func_ir] = summary

        if not summary.summary_closed:
            return False

        body_obj = self._body_function(callable_obj) if self_var is not None else callable_obj
        callee_scope = Scope.new(
            body_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        # Preserve parameter bindings even when we skip the body. A bare
        # name query can otherwise see only an unrelated same-named global
        # and incorrectly conclude that the argument cannot alias it.
        for name, actual in zip(summary.params, matched_vars):
            formal = solver.state.get_variable(
                callee_scope, call_context, solver.variable_factory.make_variable(name)
            )
            solver.state._add_var_points_flow(actual, formal)
        if func_ir.is_static_method:
            call_kind = CallKind.STATIC
        elif self_var is not None and func_ir.is_class_method:
            call_kind = CallKind.CLASS
        elif self_var is not None:
            call_kind = CallKind.INSTANCE
        else:
            call_kind = CallKind.FUNCTION

        call_edge = CallEdge(
            kind=call_kind,
            callsite=Ctx(context, scope, call.call_site),
            callee=callee_scope,
        )
        if call.target is not None:
            target_var = solver.state.get_variable(scope, context, call.target)
            for param_idx in summary.param_to_return:
                solver.state._add_var_points_flow(matched_vars[param_idx], target_var)
            if summary.return_objects is not None and not summary.return_objects.is_empty():
                solver.handle_new_points_to(target_var, scope, summary.return_objects)

        solver.state.call_graph.add_edge(call_edge)
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="method" if self_var is not None else "function",
            )
        return True

    @staticmethod
    def _defer_unpack_dependent_call(
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
        retry,
    ) -> bool:
        """Retry argument binding whenever a ``*``/``**`` source grows.

        A callee can become known before its unpacking sources.  Treating an
        empty source as an unknown iterable activates infeasible calls and
        makes binding depend on worklist order.  Subscriptions are retained
        after the first retry so later source alternatives are processed too.
        """
        sources = [
            solver.state.get_variable(scope, context, argument)
            for argument, is_starred in call.iter_args()
            if is_starred
        ]
        sources.extend(
            solver.state.get_variable(scope, context, argument)
            for name, argument in call.kwargs
            if name is None
        )
        if not sources:
            return False
        key = ("unpack-call", scope, context, call, callee_obj)
        solver.state.dependencies.subscribe(key, sources, retry)
        return any(solver.state.get_points_to(source).is_empty() for source in sources)

    def _dispatch_closure(
        self,
        solver: "PointerSolver",
        callee_obj: "FunctionObject",
        call_context: "AbstractContext",
        scope: "Scope",
        callee_scope: "Scope",
    ):
        """Dispatch closure: dispatch closure variables to the callee."""
        state = solver.state

        cell_vars = state.get_cell_vars(callee_obj)
        for name, var in cell_vars.items():
            target_var = state.get_variable(
                callee_scope, call_context, solver.variable_factory.make_variable(name)
            )
            state._add_var_points_flow(var, target_var)

        nonlocal_vars = state.get_nonlocal_vars(callee_obj)
        for name, var in nonlocal_vars.items():
            if var is not None:
                state.set_variable(callee_scope, call_context, var.content, var)

        global_vars = state.get_global_vars(callee_obj)
        for name, var in global_vars.items():
            definition_module = callee_obj.container_scope.module
            captured = state.get_variable(
                definition_module,
                definition_module.context,
                solver.variable_factory.make_variable(name, VariableKind.GLOBAL),
            )
            state.set_variable(callee_scope, call_context, captured.content, captured)
