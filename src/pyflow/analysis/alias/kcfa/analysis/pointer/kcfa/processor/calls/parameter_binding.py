"""Positional, keyword, starred, and default parameter flow installation."""

from __future__ import annotations

import logging
from typing import Any, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.ir.canonical import IRScopeGraph

from ...call_binding import default_owner, mapping_key_hints, star_lengths, tuple_length
from ...constraints import AllocConstraint, CallConstraint, LoadConstraint
from ...context import AbstractContext, Ctx, Scope
from ...heap_model import Field, attr, dict_keys, dynamic_attr, elem, elem_only, key, value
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

    @staticmethod
    def _runtime_default_slot(solver, callee_obj, name, from_end=None):
        """Expose defaults added by writes to a function's runtime metadata.

        Tuple defaults align with the last N positional parameters, including
        positional-only parameters. Keyword-only defaults are a mutable mapping.
        Keep the same slot across calls and observe later container replacements.
        """
        state = solver.state
        owner = default_owner(callee_obj)
        solver.summary_dependencies.default_slot(owner, name, from_end)
        scope = owner.container_scope
        metadata = "__kwdefaults__" if from_end is None else "__defaults__"
        source = state.raw_field(scope, owner.context, owner, attr(metadata))
        slot = state.raw_field(scope, owner.context, owner, attr(f"$default@{name}"))

        def connect(container):
            if from_end is None and isinstance(container, DictViewObject):
                container = container.instance
                fields = [attr(name), dynamic_attr()]
            elif from_end is None:
                if not isinstance(container, (DictObject, InstanceObject)):
                    return
                fields = [
                    key(name),
                    elem_only() if container in state._precise_container_objects else elem(),
                ]
            else:
                if not isinstance(container, (TupleObject, InstanceObject)):
                    return
                length = tuple_length(container)
                if length is None:
                    fields = [elem()]
                elif length < from_end:
                    return
                else:
                    fields = [key(length - from_end), elem_only()]
            for field in fields:
                state._add_var_points_flow(
                    state.raw_field(scope, owner.context, container, field), slot
                )

        state.on_each_object(("runtime-default", owner, name), source, connect, immediate=True)
        state.on_each_object(
            ("runtime-default-dynamic", owner, name),
            state.raw_field(scope, owner.context, owner, dynamic_attr()),
            connect,
            immediate=True,
        )
        return slot

    def _expanded_argument(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source: "Variable",
        label: str,
        field: Field,
    ) -> "Ctx[Variable]":
        target = solver.variable_factory.make_variable(
            f"$expand@{call.call_site.short_id()}@{label}",
            VariableKind.TEMPORARY,
        )
        handler = (
            solver.builtin_manager.get_handler() if solver.builtin_manager is not None else None
        )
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

    def _positional_sources(
        self,
        solver: "PointerSolver",
        scope: Scope,
        context: AbstractContext,
        call: CallConstraint,
        self_var: Optional[Ctx[Variable]],
        capacity: int,
        required: int,
        has_varargs: bool,
    ) -> tuple[list[list[Ctx[Variable]]], int, list[tuple[Optional[int], Ctx[Variable]]]]:
        """Collect possible sources per formal and (offset, source) pairs for *args.

        Track both prefix and suffix lengths instead of flattening every tuple
        to its maximum length. Only values with a unique position get a
        precise vararg index.
        """
        slots: list[list[Ctx[Variable]]] = [[] for _ in range(capacity)]
        rest: list[tuple[Optional[int], Ctx[Variable]]] = []

        # Each expanded item contributes either one position, zero or one
        # (optional tuple suffix), or zero or more (unknown iterable).
        items = []
        if self_var is not None:
            items.append((self_var, True, False))
        for index, (source, starred) in enumerate(call.iter_args()):
            source_var = solver.state.get_variable(scope, context, source)
            if not starred:
                items.append((source_var, True, False))
                continue

            lengths = self._known_star_lengths(solver.state, source_var)
            if lengths is None:
                item = self._expanded_argument(
                    solver, scope, context, call, source, f"star{index}:any-position", elem()
                )
                items.append((item, False, True))
                continue

            shortest = min(lengths)
            count = max(lengths)
            if not has_varargs:
                count = min(count, capacity)
            for offset in range(count):
                item = self._expanded_argument(
                    solver, scope, context, call, source, f"star{index}:{offset}", key(offset)
                )
                items.append((item, offset < shortest, False))

        # Bound each position from both ends. In f(*xs, *(a, b)) with
        # four required slots and no varargs, a and b must occupy slots 2, 3.
        minimum = sum(mandatory for _, mandatory, _ in items)
        remaining = minimum
        suffix_unbounded = sum(repeated for _, _, repeated in items)
        prefix_min = 0
        prefix_unbounded = False
        for index, (source_var, mandatory, repeated) in enumerate(items):
            remaining -= mandatory
            prefix_unbounded |= repeated
            low = prefix_min
            if not suffix_unbounded:
                low = max(low, required - (len(items) - index))
            stop = capacity if prefix_unbounded else min(capacity, index + 1)
            if not has_varargs:
                stop = min(stop, capacity - remaining)
            for slot in range(low, stop):
                slots[slot].append(source_var)
            if has_varargs and (prefix_unbounded or index >= capacity):
                offset = low - capacity if not prefix_unbounded and low == index else None
                rest.append((offset, source_var))
            prefix_min += mandatory
            suffix_unbounded -= repeated
        return slots, minimum, rest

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

        def bind(source, target, formal=None):
            # For packed arguments the value flows into a tuple/dict cell,
            # not into the formal that holds the container itself.
            state.argument_bindings.add(
                (Ctx(context, scope, call.call_site), source, formal or target, target)
            )
            state._add_var_points_flow(source, target)

        method_obj = callee_obj
        func_ir: IRScopeGraph = method_obj.alloc_site.stmt
        func_name = func_ir.get_qualname()

        if hasattr(func_ir, "args"):
            func_args = func_ir.args
            positional_params = []
            if hasattr(func_args, "posonlyargs") and func_args.posonlyargs:
                positional_params.extend(func_args.posonlyargs)
            if func_args.args:
                positional_params.extend(func_args.args)

            # Suffix anchoring applies only to starred calls with no keyword
            # arguments. Runtime defaults can make a shorter prefix valid.
            required = 0
            if any(call.starred) and not call.kwargs:
                owner = default_owner(callee_obj)
                defaults_field = state.raw_field(
                    owner.container_scope, owner.context, owner, attr("__defaults__")
                )
                if state.get_points_to(defaults_field).is_empty():
                    required = len(positional_params) - len(func_args.defaults)
                    if required:
                        state.dependencies.subscribe_once_nonempty(
                            ("star-defaults", scope, context, call, callee_scope),
                            (defaults_field,),
                            lambda: self._install_parameter_flows(
                                solver,
                                callee_obj,
                                call,
                                scope,
                                callee_scope,
                                context,
                                call_context,
                                self_var,
                            ),
                        )
            slots, minimum, rest = self._positional_sources(
                solver,
                scope,
                context,
                call,
                self_var,
                len(positional_params),
                required,
                bool(func_args.vararg),
            )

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
            if dstar_sources and handler is not None:
                for keyword_index, source, source_var in dstar_sources:

                    def ensure_custom_mapping(
                        src: "Variable" = source,
                        src_v: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                    ) -> None:
                        for src_obj in state.get_points_to(src_v):
                            if isinstance(src_obj, InstanceObject) and (
                                state.builtin_base_name(src_obj.class_obj) != "dict"
                                or handler._instance_has_mapping_keys(src_obj)
                            ):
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

            keyword_parameters = [*positional_params, *func_args.kwonlyargs]
            maybe_dstar_params = set()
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
                for keyword_index, source, source_var in dstar_sources:
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source, field=key(param_name), target=target),
                    )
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
                bind(default_ctx, target_var)
                return True

            consumed_kwargs = set()
            posonly_count = len(getattr(func_args, "posonlyargs", ()))
            for index, param in enumerate(positional_params):
                param_name = param.arg
                param_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(param_name)
                )
                for source_var in slots[index]:
                    bind(source_var, param_var)
                if index < minimum:
                    continue

                # A shorter expansion may leave this slot open for a keyword or default.
                has_keyword = index >= posonly_count and param_name in kwarg_vars
                if has_keyword:
                    bind(kwarg_vars[param_name], param_var)
                    consumed_kwargs.add(param_name)
                    if param_name not in maybe_dstar_params:
                        continue
                runtime_slot = self._runtime_default_slot(
                    solver, callee_obj, param_name, len(positional_params) - index
                )
                bind(runtime_slot, param_var)
                has_default = _bind_positional_default(param_name, param_var)
                if not (
                    has_default or has_keyword or slots[index] or state.get_points_to(runtime_slot)
                ):
                    kind = "positional-only " if index < posonly_count else ""
                    solver._unknown_tracker.record(
                        UnknownKind.MISSING_ARGUMENT,
                        str(call.call_site),
                        f"Required {kind}parameter {param_name} not provided",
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
                for offset, source_var in rest:
                    element_var = (
                        unknown_pos_element
                        if offset is None
                        else state.get_field(
                            callee_scope, call_context, vararg_tuple_obj, key(offset)
                        )
                    )
                    bind(source_var, element_var, vararg_var)
                    state._add_var_points_flow(source_var, generic_element)

            # A speculative **mapping entry need not be present, so both
            # definition-time and subsequently installed defaults may apply.
            for kw_idx, param in enumerate(func_args.kwonlyargs):
                param_name = param.arg
                param_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(param_name)
                )
                if param_name in kwarg_vars:
                    bind(kwarg_vars[param_name], param_var)
                    consumed_kwargs.add(param_name)
                    if param_name not in maybe_dstar_params:
                        continue
                runtime_slot = self._runtime_default_slot(solver, callee_obj, param_name)
                bind(runtime_slot, param_var)
                defaults = func_args.kw_defaults or ()
                default = defaults[kw_idx] if kw_idx < len(defaults) else None
                if default is not None:
                    default_ctx = self._materialize_default(
                        solver=solver,
                        func_ir=func_ir,
                        def_scope=callee_obj.container_scope,
                        def_context=callee_obj.container_scope.context,
                        param_name=param_name,
                        default_index=kw_idx,
                        default_expr=default,
                        callee_obj=callee_obj,
                    )
                    bind(default_ctx, param_var)
                elif param_name not in maybe_dstar_params and not state.get_points_to(runtime_slot):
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
                    bind(kw_var, dict_value_var, kwarg_var)
                    # Also expose the value through ``elem()`` so that
                    # ``kwargs.items()`` / ``values()`` / iteration see the
                    # keyword arguments (dict literals do the same).
                    elem_var = state.get_field(callee_scope, call_context, kwarg_dict_obj, elem())
                    state._add_var_points_flow(kw_var, elem_var)
                    # Keep the *key* as a real string constant so that
                    # ``kwargs.items()`` yields usable names.
                    key_var_name = f"$kw_key@{call.call_site.short_id()}@{kw_name}"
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
                            alloc_site=AllocSite.constant(
                                kw_name, token=key_var_name, site=call.stmt
                            ),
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

                    def forward_dstar_to_kwargs(
                        src: "Variable" = source,
                        src_var: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                        seen: Set[Any] = seen_dstar_objs,
                        wired_keys: Set[Tuple[Any, str]] = wired_dstar_keys,
                    ) -> None:
                        for src_obj in state.get_points_to(src_var):
                            if src_obj in seen:
                                continue
                            seen.add(src_obj)
                            if isinstance(src_obj, (DictObject, DictViewObject)):
                                # A namespace view stores attribute values and key
                                # metadata on its owner, not the view itself.
                                if isinstance(src_obj, DictViewObject):
                                    owner = src_obj.instance
                                    if handler is not None:
                                        handler.connect_attribute_mapping(
                                            scope, context, owner, src_obj
                                        )
                                    fallback_field = dynamic_attr()
                                else:
                                    owner = src_obj
                                    fallback_field = (
                                        elem_only()
                                        if src_obj in state._precise_container_objects
                                        else elem()
                                    )
                                fallback = state.raw_field(scope, context, owner, fallback_field)
                                state._add_var_points_flow(fallback, dict_value_var)
                                state._add_var_points_flow(fallback, dict_only_var)
                                src_keys_ctx = state.raw_field(scope, context, owner, dict_keys())

                                def copy_key(k_obj, source_obj=src_obj, source_owner=owner):
                                    # Preserve nonliteral string objects in keyword
                                    # iteration, even when no fixed key can be wired.
                                    if isinstance(k_obj, ConstantObject) and isinstance(
                                        k_obj.value, str
                                    ):
                                        name = k_obj.value
                                        if name in consumed_kwargs:
                                            return
                                        field = (
                                            attr(name)
                                            if isinstance(source_obj, DictViewObject)
                                            else key(name)
                                        )
                                        src_cell = state.raw_field(
                                            scope, context, source_owner, field
                                        )
                                        dst_cell = state.get_field(
                                            callee_scope, call_context, kwarg_dict_obj, key(name)
                                        )
                                        state._add_var_points_flow(src_cell, dst_cell)
                                        state._add_var_points_flow(src_cell, dict_value_var)
                                    solver.handle_new_points_to(
                                        dict_keys_var,
                                        callee_scope,
                                        PointsToSet.singleton(k_obj, arena=state.arena),
                                    )

                                state.on_each_object(
                                    (
                                        "dstar-forward-keys",
                                        scope,
                                        context,
                                        call,
                                        kw_idx,
                                        src_obj,
                                        kwarg_dict_obj,
                                    ),
                                    src_keys_ctx,
                                    copy_key,
                                )
                            elif isinstance(src_obj, NativeObject):
                                child_pts = PointsToSet.singleton(
                                    src_obj.child("*"), arena=state.arena
                                )
                                solver.handle_new_points_to(dict_value_var, callee_scope, child_pts)
                                solver.handle_new_points_to(dict_only_var, callee_scope, child_pts)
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
                                        callee_scope.obj,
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
                        ("dstar-forward", scope, context, call, keyword_index, kwarg_dict_obj),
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
