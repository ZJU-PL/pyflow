"""Positional, keyword, starred, and default parameter flow installation."""

from __future__ import annotations

import ast
import logging
from typing import Any, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign, IRFunc

from ...call_binding import mapping_key_hints, star_lengths
from ...constraints import AllocConstraint, CallConstraint, LoadConstraint
from ...context import AbstractContext, Ctx, Scope
from ...heap_model import dict_keys, elem, elem_only, key, value
from ...object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ConstantObject,
    DictObject,
    DictViewObject,
    FunctionObject,
    InstanceObject,
    NativeObject,
    TupleObject,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...unknown_tracker import UnknownKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...pointer_flow_graph import NormalNode
    from ...solver import PointerSolver

logger = logging.getLogger(__name__)


class _ParameterBindingMixin:
    """Positional, keyword, starred, and default parameter flow installation."""

    @staticmethod
    def _known_star_lengths(state, source_var: "Ctx[Variable]"):
        return star_lengths(state, source_var)

    @staticmethod
    def _mapping_key_sets(state, source_var: "Ctx[Variable]"):
        return mapping_key_hints(state, source_var)

    def _expanded_argument(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source: "Variable",
        label: str,
        fields,
    ) -> "Ctx[Variable]":
        target = solver.variable_factory.make_variable(
            f"$expand@{call.call_site.short_id()}@{label}",
            VariableKind.TEMPORARY,
        )
        handler = (
            solver.builtin_manager.get_handler() if solver.builtin_manager is not None else None
        )
        for field in fields:
            if field == elem() and handler is not None:
                for sub_c in handler._emit_iterable_elem_reads(
                    scope,
                    context,
                    call,
                    source,
                    target,
                    f"star_expand_{label}",
                ):
                    solver.add_constraint(scope, context, sub_c)
            else:
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=source, field=field, target=target),
                )
        return solver.state.get_variable(scope, context, target)

    def _install_parameter_flows(
        self,
        solver: "PointerSolver",
        callee_obj: "FunctionObject",
        call: "CallConstraint",
        scope: "Scope",
        callee_scope: "Scope",
        context: "AbstractContext",
        call_context: "AbstractContext",
        self_var: Optional["Ctx[Variable]"] = None,
    ) -> None:
        """Install flows for a call already accepted by ``bind_arguments``."""
        state = solver.state

        method_obj = callee_obj
        func_ir: IRFunc = method_obj.alloc_site.stmt
        func_name = func_ir.get_qualname()

        if hasattr(func_ir, "args"):
            func_args = func_ir.args
            positional_params = []
            if hasattr(func_args, "posonlyargs") and func_args.posonlyargs:
                positional_params.extend(func_args.posonlyargs)
            if func_args.args:
                positional_params.extend(func_args.args)

            arg_vars = []
            # Parallel to ``arg_vars``: True when the value is a speculative
            # expansion of an ``*args`` source whose length is unknown.  Such a
            # value may occupy the slot, but it must not preempt a known
            # ``**kwargs`` binding for the same parameter.
            arg_uncertain = []
            if self_var is not None:
                arg_vars.append(self_var)
                arg_uncertain.append(False)
            starred_sources = []
            uncertain_star_values = []
            plain_after_uncertain_star = []
            saw_uncertain_star = False
            first_uncertain_index: Optional[int] = None
            raw_args = tuple(call.iter_args())
            for source_index, (source, is_starred) in enumerate(raw_args):
                source_var = state.get_variable(scope, context, source)
                if not is_starred:
                    arg_vars.append(source_var)
                    arg_uncertain.append(saw_uncertain_star)
                    if saw_uncertain_star:
                        plain_after_uncertain_star.append(source_var)
                    continue
                known_lengths = self._known_star_lengths(state, source_var)
                future_plain = sum(
                    not later_starred for _, later_starred in raw_args[source_index + 1 :]
                )
                positional_room = max(
                    0,
                    len(positional_params) - len(arg_vars) - future_plain,
                )
                if known_lengths is None:
                    if not saw_uncertain_star:
                        first_uncertain_index = len(arg_vars)
                    saw_uncertain_star = True
                    expansion_count = positional_room
                else:
                    expansion_count = max(known_lengths, default=0)
                    if not func_args.vararg:
                        expansion_count = min(expansion_count, positional_room)
                for item_index in range(expansion_count):
                    fields = [key(item_index)]
                    if known_lengths is None:
                        fields.append(elem())
                    arg_vars.append(
                        self._expanded_argument(
                            solver,
                            scope,
                            context,
                            call,
                            source,
                            f"star{source_index}:{item_index}",
                            fields,
                        )
                    )
                    arg_uncertain.append(known_lengths is None)
                starred_sources.append((source_index, source, known_lengths))

                if known_lengths is None:
                    uncertain_star_values.append(
                        self._expanded_argument(
                            solver,
                            scope,
                            context,
                            call,
                            source,
                            f"star{source_index}:any-position",
                            (elem(),),
                        )
                    )

            # Unknown unpacking may occupy any remaining positional slot.  The
            # following plain arguments consequently also have multiple valid
            # alignments.  Join all feasible formal flows instead of selecting
            # one flattened sequence.
            first_user_param = 1 if self_var is not None else 0
            first_uncertain_param = (
                first_uncertain_index if first_uncertain_index is not None else first_user_param
            )
            uncertain_positional_values = [
                *uncertain_star_values,
                *plain_after_uncertain_star,
            ]
            for param in positional_params[first_uncertain_param:]:
                param_var = state.get_variable(
                    callee_scope,
                    call_context,
                    solver.variable_factory.make_variable(param.arg),
                )
                for possible_value in uncertain_positional_values:
                    state._add_var_points_flow(possible_value, param_var)

            kwarg_vars = {}
            dstar_sources = []
            for keyword_index, (name, source) in enumerate(call.kwargs):
                source_var = state.get_variable(scope, context, source)
                if name is None:
                    dstar_sources.append((keyword_index, source, source_var))
                else:
                    kwarg_vars[name] = source_var

            handler = (
                solver.builtin_manager.get_handler() if solver.builtin_manager is not None else None
            )
            dstar_custom_map_vars = []
            if dstar_sources and handler is not None:
                for keyword_index, source, source_var in dstar_sources:
                    installed_cm = False

                    def ensure_custom_mapping(
                        src: "Variable" = source,
                        src_v: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                    ) -> None:
                        nonlocal installed_cm
                        if installed_cm:
                            return
                        for src_obj in state.get_points_to(src_v):
                            if isinstance(src_obj, InstanceObject) and (
                                state.builtin_base_name(src_obj.class_obj) != "dict"
                                or handler._instance_has_mapping_keys(src_obj)
                            ):
                                installed_cm = True
                                handler._install_custom_mapping_kv(
                                    scope,
                                    context,
                                    call,
                                    src,
                                    tag=f"call-dstar-{kw_idx}",
                                )
                                return

                    state.dependencies.subscribe(
                        ("dstar-custom-map-trigger", scope, context, call, keyword_index),
                        (source_var,),
                        ensure_custom_mapping,
                        run_initial=True,
                    )
                    dstar_custom_map_vars.append((keyword_index, source, source_var))

            keyword_parameters = [*positional_params, *func_args.kwonlyargs]
            maybe_dstar_params = set()
            dstar_source_entries = (
                [
                    (keyword_index, source, source_var, self._mapping_key_sets(state, source_var))
                    for keyword_index, source, source_var in dstar_sources
                ]
                if dstar_sources
                else ()
            )
            for param in keyword_parameters:
                param_name = param.arg
                if param_name in kwarg_vars or not dstar_sources:
                    continue
                maybe_dstar_params.add(param_name)
                target = solver.variable_factory.make_variable(
                    f"$dstar@{call.call_site.short_id()}@{param_name}",
                    VariableKind.TEMPORARY,
                )
                target_ctx = state.get_variable(scope, context, target)
                for keyword_index, source, source_var, key_sets in dstar_source_entries:
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source, field=key(param_name), target=target),
                    )
                    if key_sets is not None and any(param_name in keys for keys in key_sets):
                        continue
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source, field=elem_only(), target=target),
                    )
                    seen_non_precise: Set[Any] = set()

                    def forward_imprecise_dstar(
                        src: "Variable" = source,
                        src_var: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                        tgt_ctx: "Ctx[Variable]" = target_ctx,
                        seen: Set[Any] = seen_non_precise,
                    ) -> None:
                        for src_obj in state.get_points_to(src_var):
                            if src_obj in seen:
                                continue
                            if (
                                isinstance(src_obj, DictObject)
                                and src_obj in state._precise_container_objects
                            ):
                                continue
                            seen.add(src_obj)
                            if isinstance(src_obj, NativeObject):
                                solver.handle_new_points_to(
                                    tgt_ctx,
                                    scope,
                                    PointsToSet.singleton(src_obj.child("*"), arena=state.arena),
                                )
                            elif isinstance(src_obj, DictViewObject):
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj.instance, elem()),
                                    tgt_ctx,
                                )
                            elif (
                                isinstance(src_obj, InstanceObject)
                                and handler is not None
                                and (
                                    state.builtin_base_name(src_obj.class_obj) != "dict"
                                    or handler._instance_has_mapping_keys(src_obj)
                                )
                            ):
                                _k_var, v_var = handler._install_custom_mapping_kv(
                                    scope,
                                    context,
                                    call,
                                    src,
                                    tag=f"call-dstar-{kw_idx}",
                                )
                                v_ctx = state.get_variable(scope, context, v_var)
                                state._add_var_points_flow(v_ctx, tgt_ctx)
                            else:
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj, elem()),
                                    tgt_ctx,
                                )
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj, value()),
                                    tgt_ctx,
                                )

                    state.dependencies.subscribe(
                        ("dstar-param-fallback", scope, context, call, source_var, param_name),
                        (source_var,),
                        forward_imprecise_dstar,
                        run_initial=True,
                    )
                kwarg_vars[param_name] = target_ctx

            positional_defaults = {}
            if func_args.defaults:
                first_default_idx = len(positional_params) - len(func_args.defaults)
                for idx, default_expr in enumerate(func_args.defaults):
                    param = positional_params[first_default_idx + idx]
                    positional_defaults[param.arg] = (default_expr, first_default_idx + idx)

            def _bind_positional_default(name: str, target_var: "Ctx[Variable]") -> bool:
                default_entry = positional_defaults.get(name)
                if default_entry is None:
                    return False
                default_expr, default_idx = default_entry
                def_scope = callee_obj.container_scope
                default_ctx = self._materialize_default(
                    solver=solver,
                    func_ir=func_ir,
                    def_scope=def_scope,
                    def_context=def_scope.context,
                    param_name=name,
                    default_index=default_idx,
                    default_expr=default_expr,
                    callee_obj=callee_obj,
                )
                state._add_var_points_flow(default_ctx, target_var)
                return True

            # Track which parameters have been bound
            arg_index = 0
            consumed_kwargs = set()  # Track which keyword arguments have been matched

            # 1. Handle positional-only parameters (Python 3.8+)
            # These can ONLY be filled by positional arguments, not keywords
            if hasattr(func_args, "posonlyargs") and func_args.posonlyargs:
                for param in func_args.posonlyargs:
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    if arg_index < len(arg_vars):
                        # Bind positional argument to parameter
                        state._add_var_points_flow(arg_vars[arg_index], param_var)
                        if arg_uncertain[arg_index]:
                            if param_name in kwarg_vars:
                                state._add_var_points_flow(kwarg_vars[param_name], param_var)
                            _bind_positional_default(param_name, param_var)
                        arg_index += 1
                    elif not _bind_positional_default(param_name, param_var):
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required positional-only parameter {param_name} not provided",
                            context=func_name,
                        )

            # 2. Handle regular positional/keyword parameters
            # These can be filled by either positional OR keyword arguments
            if func_args.args:
                for param_idx, param in enumerate(func_args.args):
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    # Python assigns positional arguments first.  A simultaneous
                    # keyword was rejected by the pre-call binder as a duplicate.
                    if arg_index < len(arg_vars):
                        # Bind positional argument to parameter
                        state._add_var_points_flow(arg_vars[arg_index], param_var)
                        if arg_uncertain[arg_index]:
                            if param_name in kwarg_vars:
                                # An unknown-length ``*args`` may or may not reach
                                # this slot; the explicit keyword remains feasible.
                                state._add_var_points_flow(kwarg_vars[param_name], param_var)
                                consumed_kwargs.add(param_name)
                            if param_name not in kwarg_vars or param_name in maybe_dstar_params:
                                _bind_positional_default(param_name, param_var)
                        arg_index += 1
                    elif param_name in kwarg_vars:
                        # Bind keyword argument to parameter
                        state._add_var_points_flow(kwarg_vars[param_name], param_var)
                        consumed_kwargs.add(param_name)
                        if param_name in maybe_dstar_params:
                            _bind_positional_default(param_name, param_var)
                    elif not _bind_positional_default(param_name, param_var):
                        # Missing required parameter - this is an error in real Python
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required parameter {param_name} not provided",
                            context=func_name,
                        )

            # 3. Handle *args (vararg) - collects remaining positional arguments
            if func_args.vararg:
                vararg_name = func_args.vararg.arg
                vararg_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(vararg_name)
                )

                # Create a tuple object to hold the varargs
                vararg_alloc = AllocSite(
                    f"{call.call_site}:*args@{stable_token(callee_scope.obj)}",
                    AllocKind.TUPLE,
                )
                vararg_tuple_obj = TupleObject(call_context, vararg_alloc)

                # Add the tuple to the vararg parameter
                solver.handle_new_points_to(
                    vararg_var,
                    callee_scope,
                    PointsToSet.singleton(vararg_tuple_obj, arena=state.arena),
                )

                # All remaining positional arguments go into *args.  Each value
                # is stored at its index *and* through ``elem()`` so that a
                # later ``f(*args)`` expansion can read the tuple generically.
                generic_element = state.get_field(
                    callee_scope, call_context, vararg_tuple_obj, elem()
                )
                unknown_pos_element = state.get_field(
                    callee_scope, call_context, vararg_tuple_obj, elem_only()
                )
                for i in range(arg_index, len(arg_vars)):
                    # Store each remaining argument as an element of the tuple
                    field = key(i - arg_index)
                    element_var = state.get_field(
                        callee_scope, call_context, vararg_tuple_obj, field
                    )
                    state._add_var_points_flow(arg_vars[i], element_var)
                    state._add_var_points_flow(arg_vars[i], generic_element)
                for source_index, source, known_lengths in starred_sources:
                    if known_lengths is not None:
                        continue
                    expanded = self._expanded_argument(
                        solver,
                        scope,
                        context,
                        call,
                        source,
                        f"star{source_index}:rest",
                        (elem(),),
                    )
                    state._add_var_points_flow(expanded, generic_element)
                    state._add_var_points_flow(expanded, unknown_pos_element)
                for possible_value in plain_after_uncertain_star:
                    state._add_var_points_flow(possible_value, generic_element)
                    state._add_var_points_flow(possible_value, unknown_pos_element)
            elif arg_index < len(arg_vars):
                # Too many positional arguments and no *args to catch them
                solver._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"Too many positional arguments: expected {arg_index}, got {len(arg_vars)}",
                    context=func_name,
                )

            # 4. Handle keyword-only parameters
            # These MUST be provided by keyword arguments (or use defaults)
            if func_args.kwonlyargs:
                for kw_idx, param in enumerate(func_args.kwonlyargs):
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    # Check if provided as keyword argument
                    if param_name in kwarg_vars:
                        # Bind keyword argument to parameter
                        state._add_var_points_flow(kwarg_vars[param_name], param_var)
                        consumed_kwargs.add(param_name)
                        if (
                            param_name in maybe_dstar_params
                            and func_args.kw_defaults
                            and kw_idx < len(func_args.kw_defaults)
                            and func_args.kw_defaults[kw_idx] is not None
                        ):
                            default_ctx = self._materialize_default(
                                solver=solver,
                                func_ir=func_ir,
                                def_scope=callee_obj.container_scope,
                                def_context=callee_obj.container_scope.context,
                                param_name=param_name,
                                default_index=kw_idx,
                                default_expr=func_args.kw_defaults[kw_idx],
                                callee_obj=callee_obj,
                            )
                            state._add_var_points_flow(default_ctx, param_var)
                    elif func_args.kw_defaults and kw_idx < len(func_args.kw_defaults):
                        # Check if there's a default value
                        kw_default = func_args.kw_defaults[kw_idx]
                        if kw_default is not None:
                            # Has a default value
                            def_scope = callee_obj.container_scope
                            def_context = def_scope.context
                            default_ctx = self._materialize_default(
                                solver=solver,
                                func_ir=func_ir,
                                def_scope=def_scope,
                                def_context=def_context,
                                param_name=param_name,
                                default_index=kw_idx,
                                default_expr=kw_default,
                                callee_obj=callee_obj,
                            )
                            state._add_var_points_flow(default_ctx, param_var)
                        else:
                            # Missing required keyword-only parameter
                            solver._unknown_tracker.record(
                                UnknownKind.MISSING_ARGUMENT,
                                str(call.call_site),
                                f"Required keyword-only parameter {param_name} not provided",
                                context=func_name,
                            )
                    else:
                        # Missing required keyword-only parameter with no default
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required keyword-only parameter {param_name} not provided",
                            context=func_name,
                        )

            # 5. Handle **kwargs (kwarg) - collects remaining keyword arguments
            # ``maybe_dstar_params`` entries are *speculative* bindings read out
            # of a ``**mapping`` argument; they were never written as keywords
            # at the call site.  Reporting them as "unexpected keyword
            # arguments" fired for every ``fn(*args, **kwargs)`` forwarder when
            # the callee also had positional parameters.
            remaining_kwargs = {
                k: v
                for k, v in kwarg_vars.items()
                if k not in consumed_kwargs and k not in maybe_dstar_params
            }

            if func_args.kwarg:
                kwarg_name = func_args.kwarg.arg
                kwarg_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(kwarg_name)
                )

                # Create a dict object to hold the kwargs
                kwarg_alloc = AllocSite(
                    f"{call.call_site}:**kwargs@{stable_token(callee_scope.obj)}",
                    AllocKind.DICT,
                )
                kwarg_dict_obj = DictObject(call_context, kwarg_alloc)
                state._precise_container_objects.add(kwarg_dict_obj)

                # Add the dict to the kwarg parameter
                solver.handle_new_points_to(
                    kwarg_var,
                    callee_scope,
                    PointsToSet.singleton(kwarg_dict_obj, arena=state.arena),
                )

                # Store all remaining keyword arguments into the **kwargs dict
                for kw_name, kw_var in remaining_kwargs.items():
                    # Use the keyword name as the dict key (field)
                    field = key(kw_name)
                    dict_value_var = state.get_field(
                        callee_scope, call_context, kwarg_dict_obj, field
                    )
                    state._add_var_points_flow(kw_var, dict_value_var)
                    # Also expose the value through ``elem()`` so that
                    # ``kwargs.items()`` / ``values()`` / iteration see the
                    # keyword arguments (dict literals do the same).
                    elem_var = state.get_field(callee_scope, call_context, kwarg_dict_obj, elem())
                    state._add_var_points_flow(kw_var, elem_var)
                    # Keep the *key* as a real string constant so that
                    # ``kwargs.items()`` yields usable names.
                    key_var_name = f"$kw_key@{call.call_site.short_id()}@{kw_name}"
                    key_stmt = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=key_var_name, ctx=ast.Store())],
                            value=ast.Constant(value=kw_name),
                        )
                    )
                    key_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(key_var_name, VariableKind.TEMPORARY),
                    )
                    solver.add_constraint(
                        callee_scope,
                        call_context,
                        AllocConstraint(
                            target=solver.variable_factory.make_variable(
                                key_var_name, VariableKind.TEMPORARY
                            ),
                            alloc_site=AllocSite.from_ir_node(key_stmt, AllocKind.CONSTANT),
                        ),
                    )
                    keys_field = state.get_field(
                        callee_scope, call_context, kwarg_dict_obj, dict_keys()
                    )
                    state._add_var_points_flow(key_var, keys_field)
                dict_value_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    elem(),
                )
                dict_only_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    elem_only(),
                )
                dict_keys_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    dict_keys(),
                )
                for keyword_index, source, source_var in dstar_sources:
                    seen_dstar_objs: Set[Any] = set()
                    wired_dstar_keys: Set[Tuple[Any, str]] = set()
                    seen_dstar_key_objs: Set[Tuple[Any, Any]] = set()

                    def forward_dstar_to_kwargs(
                        src: "Variable" = source,
                        src_var: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                        seen: Set[Any] = seen_dstar_objs,
                        wired_keys: Set[Tuple[Any, str]] = wired_dstar_keys,
                        seen_key_objs: Set[Tuple[Any, Any]] = seen_dstar_key_objs,
                    ) -> None:
                        for src_obj in state.get_points_to(src_var):
                            if src_obj in seen:
                                continue
                            seen.add(src_obj)
                            if isinstance(src_obj, DictObject):
                                is_precise = src_obj in state._precise_container_objects
                                src_elem_field = elem_only() if is_precise else elem()
                                src_elem_var = state.raw_field(
                                    scope, context, src_obj, src_elem_field
                                )
                                state._add_var_points_flow(src_elem_var, dict_value_var)
                                state._add_var_points_flow(src_elem_var, dict_only_var)
                                src_keys_ctx = state.raw_field(scope, context, src_obj, dict_keys())

                                def copy_dict_dstar_keys(
                                    s_obj: "AbstractObject" = src_obj,
                                    k_ctx: "Ctx[Variable]" = src_keys_ctx,
                                ) -> None:
                                    for k_obj in state.get_points_to(k_ctx):
                                        if not isinstance(k_obj, ConstantObject) or not isinstance(
                                            k_obj.value, str
                                        ):
                                            continue
                                        k_name = k_obj.value
                                        if k_name in consumed_kwargs:
                                            continue
                                        key_obj_id = (s_obj, k_obj)
                                        if key_obj_id not in seen_key_objs:
                                            seen_key_objs.add(key_obj_id)
                                            solver.handle_new_points_to(
                                                dict_keys_var,
                                                callee_scope,
                                                PointsToSet.singleton(k_obj, arena=state.arena),
                                            )
                                        edge_id = (s_obj, k_name)
                                        if edge_id in wired_keys:
                                            continue
                                        wired_keys.add(edge_id)
                                        src_kf = state.raw_field(scope, context, s_obj, key(k_name))
                                        dst_kf = state.get_field(
                                            callee_scope,
                                            call_context,
                                            kwarg_dict_obj,
                                            key(k_name),
                                        )
                                        state._add_var_points_flow(src_kf, dst_kf)
                                        state._add_var_points_flow(src_kf, dict_value_var)

                                state.dependencies.subscribe(
                                    (
                                        "dstar-forward-keys",
                                        scope,
                                        context,
                                        call,
                                        kw_idx,
                                        src_obj,
                                    ),
                                    (src_keys_ctx,),
                                    copy_dict_dstar_keys,
                                    run_initial=True,
                                )
                            elif isinstance(src_obj, NativeObject):
                                child_pts = PointsToSet.singleton(
                                    src_obj.child("*"), arena=state.arena
                                )
                                solver.handle_new_points_to(dict_value_var, callee_scope, child_pts)
                                solver.handle_new_points_to(dict_only_var, callee_scope, child_pts)
                            elif isinstance(src_obj, DictViewObject):
                                src_elem = state.raw_field(scope, context, src_obj.instance, elem())
                                state._add_var_points_flow(src_elem, dict_value_var)
                                state._add_var_points_flow(src_elem, dict_only_var)
                            elif (
                                isinstance(src_obj, InstanceObject)
                                and handler is not None
                                and (
                                    state.builtin_base_name(src_obj.class_obj) != "dict"
                                    or handler._instance_has_mapping_keys(src_obj)
                                )
                            ):
                                k_var, v_var = handler._install_custom_mapping_kv(
                                    scope,
                                    context,
                                    call,
                                    src,
                                    tag=f"call-dstar-{kw_idx}",
                                )
                                k_ctx = state.get_variable(scope, context, k_var)
                                v_ctx = state.get_variable(scope, context, v_var)
                                state._add_var_points_flow(k_ctx, dict_keys_var)
                                state._add_var_points_flow(v_ctx, dict_value_var)
                                state._add_var_points_flow(v_ctx, dict_only_var)

                                def copy_cm_keys(
                                    s_obj: "AbstractObject" = src_obj,
                                    kc: "Ctx[Variable]" = k_ctx,
                                    vc: "Ctx[Variable]" = v_ctx,
                                ) -> None:
                                    for k_obj in state.get_points_to(kc):
                                        if not isinstance(k_obj, ConstantObject) or not isinstance(
                                            k_obj.value, str
                                        ):
                                            continue
                                        k_name = k_obj.value
                                        if k_name in consumed_kwargs:
                                            continue
                                        edge_id = (s_obj, k_name)
                                        if edge_id in wired_keys:
                                            continue
                                        wired_keys.add(edge_id)
                                        dst_kf = state.get_field(
                                            callee_scope,
                                            call_context,
                                            kwarg_dict_obj,
                                            key(k_name),
                                        )
                                        state._add_var_points_flow(vc, dst_kf)

                                state.dependencies.subscribe(
                                    (
                                        "dstar-forward-cm-keys",
                                        scope,
                                        context,
                                        call,
                                        kw_idx,
                                        src_obj,
                                    ),
                                    (k_ctx,),
                                    copy_cm_keys,
                                    run_initial=True,
                                )
                            else:
                                for fld in (elem(), value()):
                                    src_fld = state.raw_field(scope, context, src_obj, fld)
                                    state._add_var_points_flow(src_fld, dict_value_var)
                                    state._add_var_points_flow(src_fld, dict_only_var)

                    state.dependencies.subscribe(
                        ("dstar-forward", scope, context, call, keyword_index),
                        (source_var,),
                        forward_dstar_to_kwargs,
                        run_initial=True,
                    )
            elif remaining_kwargs:
                # Unexpected keyword arguments and no **kwargs to catch them
                extra_kw_names = ", ".join(remaining_kwargs.keys())
                solver._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"Unexpected keyword arguments: {extra_kw_names}",
                    context=func_name,
                )
