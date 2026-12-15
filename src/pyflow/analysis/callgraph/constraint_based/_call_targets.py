"""Dispatch and invocation of abstract call targets."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple

from pyflow.frontend.canonical import lower_code_string_to_graph

from .model import (
    AbstractValue,
    BOUND_CLASS_METHOD_KIND,
    BOUND_METHOD_KIND,
    BOOL_KIND,
    BOOL_VALUE,
    CLASS_KIND,
    CONTAINER_KIND,
    COROUTINE_KIND,
    CallSpec,
    ContextKey,
    FUNC_KIND,
    GENERATOR_KIND,
    INSTANCE_KIND,
    NONE_KIND,
    NONE_VALUE,
    PARTIAL_KIND,
    STRING_KIND,
    ScopeInfo,
    UNKNOWN_KIND,
    UNKNOWN_VALUE,
    instance_class_name,
    join_envs,
    make_class,
    make_func,
    make_instance,
    make_module,
    make_partial,
    parse_bound_class_method,
    parse_bound_method,
    parse_instance_name,
    parse_partial,
    copy_env,
)


class _CallTargetMixin:
    """Abstract call-target dispatch."""

    def _invoke_targets(
        self,
        caller_scope: ScopeInfo,
        caller_context: ContextKey,
        target_values: Set[AbstractValue],
        call_spec: CallSpec,
        env: Dict[str, Set[AbstractValue]],
        callees: Set[str],
        input_changed_scope_contexts: Set[Tuple[str, ContextKey]],
    ) -> Set[AbstractValue]:
        """
        Invoke abstract call targets and accumulate edges/return abstractions.

        This is the interprocedural transfer function. It is responsible for:
        - argument extraction (`args`, `*args`, `**kwargs`),
        - call edge emission,
        - callee input binding and dependency tracking,
        - conservative dynamic summary node generation when unresolved.
        """
        caller_scope_key = (
            caller_scope.name,
            self._normalize_context_for_scope(caller_scope.name, caller_context),
        )
        arg_values: List[Set[AbstractValue]] = [set(values) for values in call_spec.arg_values]
        star_arg_values: List[Set[AbstractValue]] = [
            set(values) for values in call_spec.star_arg_values
        ]
        kwarg_values: Dict[str, Set[AbstractValue]] = (
            {key: set(values) for key, values in call_spec.kwarg_values.items()}
            if call_spec.kwarg_values
            else {}
        )
        dynamic_kwarg_values: Set[AbstractValue] = (
            set(call_spec.dynamic_kwarg_values) if call_spec.dynamic_kwarg_values else set()
        )

        if not target_values and call_spec.callee_name in self._builtin_callable_names:
            target_values = {make_func(f"<builtin>.{call_spec.callee_name}")}

        out: Set[AbstractValue] = set()
        # All receivers of the same bound method enter the same call-string
        # context at this site.  Bind their union once instead of repeatedly
        # reprocessing identical explicit arguments, returns and side effects.
        method_receivers: Dict[str, Set[AbstractValue]] = {}
        class_receivers: Dict[str, Set[AbstractValue]] = {}
        for target in target_values:
            if target.kind == BOUND_METHOD_KIND:
                name, receiver = parse_bound_method(target)
                klass, allocation = parse_instance_name(receiver)
                method_receivers.setdefault(name, set()).add(make_instance(klass, allocation))
            elif target.kind == BOUND_CLASS_METHOD_KIND:
                name, receiver = parse_bound_class_method(target)
                class_receivers.setdefault(name, set()).add(make_class(receiver))
        invoked_methods: Set[Tuple[str, str]] = set()

        def add_direct_callee(callee_name: str) -> None:
            if call_spec.is_synthetic and callee_name not in self.scopes:
                return
            callees.add(callee_name)
            self._record_callsite_callee(
                caller_scope,
                caller_context,
                call_spec,
                callee_name,
            )

        def discard_direct_callee(callee_name: str) -> None:
            callees.discard(callee_name)
            self._discard_callsite_callee(
                caller_scope,
                caller_context,
                call_spec,
                callee_name,
            )

        unresolved_dynamic = not target_values
        unresolved_reasons: Set[str] = set()
        deferred_parameter_call = False
        if unresolved_dynamic:
            unresolved_reasons.add("missing_target")
            caller_is_root_context = self._normalize_context_for_scope(
                caller_scope.name, caller_context
            ) == ("<global>",)
            if call_spec.callee_name:
                unresolved_name = call_spec.callee_name
                is_parameter_name = (
                    unresolved_name in caller_scope.params
                    or unresolved_name in caller_scope.closure_vars
                    or unresolved_name == caller_scope.method_self_param
                    or unresolved_name == caller_scope.method_cls_param
                )
                if (
                    caller_is_root_context
                    and is_parameter_name
                    and (unresolved_name not in env or not env.get(unresolved_name, set()))
                ):
                    # In root/unbound contexts, parameter call targets are not
                    # known yet. Defer emitting dynamic edges until bindings arrive.
                    deferred_parameter_call = True
            elif call_spec.subscript_root:
                unresolved_name = call_spec.subscript_root
                if (
                    caller_is_root_context
                    and unresolved_name in caller_scope.params
                    and unresolved_name in env
                    and not env[unresolved_name]
                ):
                    deferred_parameter_call = True
            elif call_spec.attr_receiver_root:
                unresolved_name = call_spec.attr_receiver_root
                if (
                    caller_is_root_context
                    and unresolved_name in caller_scope.params
                    and unresolved_name in env
                    and not env[unresolved_name]
                ):
                    deferred_parameter_call = True

        for target in target_values:
            if target.kind == FUNC_KIND:
                callee_name = target.name
                add_direct_callee(callee_name)
                if callee_name in {"<builtin>.setattr", "<builtin>.delattr"}:
                    if len(arg_values) >= 2:
                        attr_names = self._string_constants(arg_values[1])
                        if callee_name == "<builtin>.setattr" and len(arg_values) >= 3:
                            self._assign_reflective_attribute(
                                arg_values[0], attr_names, set(arg_values[2])
                            )
                        elif callee_name == "<builtin>.delattr":
                            self._mark_attribute_maybe_missing(arg_values[0], attr_names)
                    out.add(NONE_VALUE)
                elif callee_name == "<builtin>.hasattr":
                    out.add(UNKNOWN_VALUE)
                elif callee_name in {"typing.cast", "cast"}:
                    if len(arg_values) >= 2:
                        cast_values = set(arg_values[1])
                        target_types = (
                            self._resolve_type_expression_text(
                                call_spec.first_arg_annotation_text,
                                caller_scope.module,
                                env=env,
                            )
                            if call_spec.first_arg_annotation_text
                            else set()
                        )
                        if target_types:
                            out.update(
                                self._refine_values_with_type_filter(
                                    cast_values, target_types, True
                                )
                            )
                        else:
                            out.update(cast_values or {UNKNOWN_VALUE})
                    else:
                        out.add(UNKNOWN_VALUE)
                elif callee_name == "<builtin>.getattr":
                    resolved_attrs: Set[AbstractValue] = set()
                    default_values = set(arg_values[2]) if len(arg_values) >= 3 else set()
                    maybe_missing = False
                    if arg_values:
                        obj_values = arg_values[0]
                        attr_names = (
                            self._string_constants(arg_values[1]) if len(arg_values) >= 2 else set()
                        )
                        for attr_name in attr_names:
                            resolved_attrs.update(self._resolve_attribute(obj_values, attr_name))
                            maybe_missing = (
                                maybe_missing
                                or self._attribute_maybe_missing(obj_values, attr_name)
                                or any(
                                    not self._resolve_attribute({obj_value}, attr_name)
                                    for obj_value in obj_values
                                )
                            )
                        if len(arg_values) >= 3 and not attr_names:
                            maybe_missing = True
                    if resolved_attrs:
                        out.update(resolved_attrs)
                        if default_values and maybe_missing:
                            out.update(default_values)
                    elif default_values:
                        out.update(default_values)
                    else:
                        out.add(UNKNOWN_VALUE)
                elif callee_name == "<builtin>.super":
                    owner_class = self._owner_class_for_scope(caller_scope.name)
                    resolved_super: Set[AbstractValue] = set()
                    if len(arg_values) >= 2:
                        candidate_classes = [
                            value.name for value in arg_values[0] if value.kind == CLASS_KIND
                        ]
                        obj_values = arg_values[1]
                        if obj_values:
                            for candidate in candidate_classes:
                                receiver = self._super_receiver_value(candidate, obj_values)
                                if receiver:
                                    resolved_super = receiver
                                    break
                        out.update(resolved_super or {UNKNOWN_VALUE})
                    else:
                        receiver_vals: Set[AbstractValue] = set()
                        if caller_scope.method_self_param:
                            receiver_vals.update(env.get(caller_scope.method_self_param, set()))
                        if caller_scope.method_cls_param:
                            receiver_vals.update(env.get(caller_scope.method_cls_param, set()))
                        if owner_class and receiver_vals:
                            resolved_super = self._super_receiver_value(owner_class, receiver_vals)
                        if not resolved_super and owner_class:
                            class_order = self._class_lookup_order(owner_class)
                            if len(class_order) >= 2:
                                resolved_super = {make_class(class_order[1])}
                        out.update(resolved_super or {UNKNOWN_VALUE})
                elif callee_name == "<builtin>.isinstance":
                    out.add(BOOL_VALUE)
                elif callee_name == "_match_class_attr" and call_spec.is_synthetic:
                    matched_attr_vals: Set[AbstractValue] = set()
                    if len(arg_values) >= 3:
                        subj_values = arg_values[0]
                        idx_tokens = {
                            v.name
                            for v in arg_values[2]
                            if v.kind == STRING_KIND and v.name.startswith("#")
                        }
                        for subj in subj_values:
                            if subj.kind != INSTANCE_KIND:
                                continue
                            cls_name = instance_class_name(subj)
                            match_args_containers = self.class_fields.get(cls_name, {}).get(
                                "__match_args__", set()
                            )
                            for ma_val in match_args_containers:
                                if ma_val.kind != CONTAINER_KIND:
                                    continue
                                key_map = self.container_key_values.get(ma_val.name, {})
                                for idx_tok in idx_tokens:
                                    for attr_v in key_map.get(idx_tok, ()):
                                        if attr_v.kind == STRING_KIND:
                                            matched_attr_vals.update(
                                                self._resolve_attribute({subj}, attr_v.name)
                                            )
                    out.update(matched_attr_vals or {UNKNOWN_VALUE})
                elif callee_name == "<builtin>.iter":
                    iter_container = self._new_container(
                        "iter",
                        caller_scope,
                        caller_context,
                        call_spec,
                    )
                    if arg_values:
                        members = self._iterable_members(
                            arg_values[0],
                            scope=caller_scope,
                            scope_context=caller_context,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                        )
                        if members and self._merge_value_set(
                            self.container_elements[iter_container.name],
                            members,
                            preserve_callables=True,
                        ):
                            self._note_container_state_changed(iter_container.name, "*")
                    out.add(iter_container)
                elif callee_name == "<builtin>.next":
                    iter_items: Set[AbstractValue] = set()
                    if arg_values:
                        other_iterables: Set[AbstractValue] = set()
                        for val in arg_values[0]:
                            if val.kind == CONTAINER_KIND and val.name.startswith("iter:"):
                                self._register_container_read(val.name)
                                iter_items.update(self.container_elements.get(val.name, set()))
                            else:
                                other_iterables.add(val)
                        if other_iterables:
                            iter_items.update(
                                self._iterable_members(
                                    other_iterables,
                                    scope=caller_scope,
                                    scope_context=caller_context,
                                    env=env,
                                    callees=callees,
                                    input_changed_scope_contexts=input_changed_scope_contexts,
                                )
                            )
                    if len(arg_values) >= 2:
                        iter_items.update(arg_values[1])
                    out.update(iter_items or {UNKNOWN_VALUE})
                elif callee_name == "<builtin>.exec":
                    if arg_values:
                        merged_env = copy_env(env)
                        for code_value in arg_values[0]:
                            if code_value.kind != STRING_KIND:
                                continue
                            exec_graph = lower_code_string_to_graph(
                                code_value.name,
                                mode="exec",
                                qualname=f"{caller_scope.name}.<exec>",
                                parent_lexical=(
                                    caller_scope.graph.lexical
                                    if caller_scope.graph is not None
                                    else None
                                ),
                            )
                            if exec_graph is None:
                                continue
                            eval_res = self._evaluate_ir_graph(
                                caller_scope,
                                caller_context,
                                exec_graph,
                                copy_env(env),
                                collect_all_targets=False,
                            )
                            merged_env = join_envs(merged_env, eval_res.env)
                            callees.update(eval_res.callees)
                            input_changed_scope_contexts.update(
                                eval_res.input_changed_scope_contexts
                            )
                            for name, values in eval_res.global_writes.items():
                                if values:
                                    self._merge_value_set(
                                        merged_env.setdefault(name, set()),
                                        set(values),
                                        preserve_callables=True,
                                    )
                            for name, values in eval_res.nonlocal_writes.items():
                                if values:
                                    self._merge_value_set(
                                        merged_env.setdefault(name, set()),
                                        set(values),
                                        preserve_callables=True,
                                    )
                        env.clear()
                        env.update(merged_env)
                    out.add(NONE_VALUE)
                elif callee_name == "<builtin>.eval":
                    if arg_values:
                        for code_value in arg_values[0]:
                            if code_value.kind != STRING_KIND:
                                continue
                            eval_graph = lower_code_string_to_graph(
                                code_value.name,
                                mode="eval",
                                qualname=f"{caller_scope.name}.<eval>",
                                parent_lexical=(
                                    caller_scope.graph.lexical
                                    if caller_scope.graph is not None
                                    else None
                                ),
                            )
                            if eval_graph is None:
                                continue
                            eval_res = self._evaluate_ir_graph(
                                caller_scope,
                                caller_context,
                                eval_graph,
                                copy_env(env),
                                collect_all_targets=False,
                            )
                            callees.update(eval_res.callees)
                            input_changed_scope_contexts.update(
                                eval_res.input_changed_scope_contexts
                            )
                            out.update(eval_res.returns)
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "<builtin>.list",
                    "<builtin>.set",
                    "<builtin>.tuple",
                    "<builtin>.dict",
                    "collections.deque",
                }:
                    container_kind = {
                        "<builtin>.list": "list",
                        "<builtin>.set": "set",
                        "<builtin>.tuple": "tuple",
                        "<builtin>.dict": "dict",
                        "collections.deque": "deque",
                    }[callee_name]
                    container = self._new_container(
                        container_kind,
                        caller_scope,
                        caller_context,
                        call_spec,
                    )
                    if arg_values:
                        if container_kind in {"list", "tuple"}:
                            self._copy_sequence_positions_if_unique(container.name, arg_values[0])
                        members = self._iterable_members(
                            arg_values[0],
                            scope=caller_scope,
                            scope_context=caller_context,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                        )
                        if members:
                            if self._merge_value_set(
                                self.container_elements[container.name],
                                members,
                                preserve_callables=True,
                            ):
                                self._note_container_state_changed(container.name, "*")
                    out.add(container)
                elif callee_name in {
                    "<**PyList**>.append",
                    "<**PyList**>.extend",
                    "<**PyList**>.insert",
                    "<**PyList**>.pop",
                    "<**PyList**>.sort",
                    "<**PySet**>.add",
                    "<**PySet**>.update",
                    "<**PySet**>.pop",
                    "<**PyDeque**>.append",
                    "<**PyDeque**>.appendleft",
                    "<**PyDeque**>.extend",
                    "<**PyDeque**>.extendleft",
                    "<**PyDeque**>.pop",
                    "<**PyDeque**>.popleft",
                }:
                    receiver_values = set(call_spec.receiver_values)
                    method_name = callee_name.rsplit(".", 1)[-1]
                    incoming_values: Set[AbstractValue] = set()
                    if method_name in {"append", "appendleft", "add"}:
                        if arg_values:
                            incoming_values.update(arg_values[0])
                    elif method_name in {"extend", "extendleft", "update"}:
                        if arg_values:
                            incoming_values.update(
                                self._iterable_members(
                                    arg_values[0],
                                    scope=caller_scope,
                                    scope_context=caller_context,
                                    env=env,
                                    callees=callees,
                                    input_changed_scope_contexts=(input_changed_scope_contexts),
                                )
                            )
                    elif method_name == "insert":
                        if len(arg_values) >= 2:
                            incoming_values.update(arg_values[1])
                    elif method_name == "sort":
                        sort_callbacks = {
                            value
                            for value in kwarg_values.get("key", set())
                            if self._is_callable_value(value)
                        }
                        if sort_callbacks:
                            self._invoke_callback_values(
                                caller_scope=caller_scope,
                                caller_context=caller_context,
                                call_spec=call_spec,
                                env=env,
                                callees=callees,
                                input_changed_scope_contexts=(input_changed_scope_contexts),
                                callback_values=sort_callbacks,
                            )
                    for receiver in receiver_values:
                        if receiver.kind != CONTAINER_KIND:
                            continue
                        if incoming_values:
                            if self._merge_value_set(
                                self.container_elements[receiver.name],
                                incoming_values,
                                preserve_callables=True,
                            ):
                                self._note_container_state_changed(receiver.name, "*")
                        if method_name in {"pop", "popleft"}:
                            out.update(self.container_elements.get(receiver.name, set()))
                    if method_name not in {"pop", "popleft"}:
                        out.add(NONE_VALUE)
                elif callee_name in {
                    "functools.cache",
                    "functools.cached_property",
                    "functools.lru_cache",
                    "functools.total_ordering",
                    "contextlib.contextmanager",
                    "contextlib.asynccontextmanager",
                }:
                    # These decorators preserve the wrapped callable/class for
                    # call-graph purposes.  A zero-argument form is a
                    # decorator factory, so keep the qualified target for the
                    # subsequent synthetic decorator application.
                    if arg_values and arg_values[0]:
                        out.update(arg_values[0])
                    else:
                        out.add(make_func(callee_name))
                elif callee_name in {
                    "atexit.register",
                    "signal.signal",
                    "weakref.finalize",
                    "concurrent.futures.Future.add_done_callback",
                    "asyncio.Future.add_done_callback",
                    "asyncio.Task.add_done_callback",
                    "contextlib.ExitStack.callback",
                    "contextlib.AsyncExitStack.push_async_callback",
                    "contextlib.AsyncExitStack.push_callback",
                }:
                    registered_callback_values: Set[AbstractValue] = set()
                    callback_index = 0
                    if callee_name == "signal.signal":
                        callback_index = 1
                    elif callee_name == "weakref.finalize":
                        callback_index = 1
                    if len(arg_values) > callback_index:
                        registered_callback_values.update(arg_values[callback_index])
                    registered_callback_values = {
                        value
                        for value in registered_callback_values
                        if self._is_callable_value(value)
                    }
                    if registered_callback_values:
                        self._invoke_callback_values(
                            caller_scope=caller_scope,
                            caller_context=caller_context,
                            call_spec=call_spec,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            callback_values=registered_callback_values,
                        )
                    if callee_name == "atexit.register" and registered_callback_values:
                        out.update(registered_callback_values)
                    else:
                        out.add(NONE_VALUE)
                elif callee_name in {
                    "threading.Thread",
                    "threading.Timer",
                    "multiprocessing.Process",
                    "concurrent.futures.ThreadPoolExecutor.submit",
                    "concurrent.futures.ProcessPoolExecutor.submit",
                    "concurrent.futures.Executor.submit",
                }:
                    scheduled_callback_values: Set[AbstractValue] = set()
                    callback_index = 0
                    if callee_name in {
                        "threading.Timer",
                        "multiprocessing.Process",
                    }:
                        callback_index = 1
                    if callee_name.endswith(".submit"):
                        callback_index = 0
                    if "target" in kwarg_values:
                        scheduled_callback_values.update(kwarg_values["target"])
                    if len(arg_values) > callback_index:
                        scheduled_callback_values.update(arg_values[callback_index])
                    scheduled_callback_values = {
                        value
                        for value in scheduled_callback_values
                        if self._is_callable_value(value)
                    }
                    if scheduled_callback_values:
                        self._invoke_callback_values(
                            caller_scope=caller_scope,
                            caller_context=caller_context,
                            call_spec=call_spec,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            callback_values=scheduled_callback_values,
                        )
                    if callee_name.endswith(".submit"):
                        out.add(UNKNOWN_VALUE)
                    else:
                        out.add(make_instance(callee_name))
                elif callee_name in {
                    "asyncio.create_task",
                    "asyncio.ensure_future",
                    "asyncio.shield",
                    "asyncio.gather",
                    "asyncio.TaskGroup.create_task",
                }:
                    # Task/future wrappers preserve coroutine identities so a
                    # later await can materialize the original async body.
                    for values in arg_values:
                        out.update(value for value in values if value.kind == COROUTINE_KIND)
                    for values in star_arg_values:
                        out.update(value for value in values if value.kind == COROUTINE_KIND)
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "asyncio.get_event_loop",
                    "asyncio.get_running_loop",
                    "asyncio.new_event_loop",
                }:
                    out.add(make_instance("asyncio.AbstractEventLoop"))
                elif callee_name in {
                    "asyncio.AbstractEventLoop.call_soon",
                    "asyncio.AbstractEventLoop.call_soon_threadsafe",
                    "asyncio.AbstractEventLoop.call_later",
                    "asyncio.AbstractEventLoop.call_at",
                }:
                    loop_callback_values = {
                        value
                        for value in (arg_values[0] if arg_values else set())
                        if self._is_callable_value(value)
                    }
                    if loop_callback_values:
                        self._invoke_callback_values(
                            caller_scope=caller_scope,
                            caller_context=caller_context,
                            call_spec=call_spec,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            callback_values=loop_callback_values,
                        )
                    out.add(NONE_VALUE)
                elif callee_name == "asyncio.run":
                    if arg_values:
                        out.update(
                            self._materialize_suspended_values(
                                arg_values[0],
                                expected_kind=COROUTINE_KIND,
                                caller_scope=caller_scope,
                                caller_context=caller_context,
                                env=env,
                                input_changed_scope_contexts=(input_changed_scope_contexts),
                            )
                        )
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "concurrent.futures.Executor.map",
                    "concurrent.futures.ThreadPoolExecutor.map",
                    "concurrent.futures.ProcessPoolExecutor.map",
                }:
                    map_callback_values = {
                        value
                        for value in (arg_values[0] if arg_values else set())
                        if self._is_callable_value(value)
                    }
                    if map_callback_values:
                        self._invoke_callback_values(
                            caller_scope=caller_scope,
                            caller_context=caller_context,
                            call_spec=call_spec,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            callback_values=map_callback_values,
                        )
                    out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "asyncio.to_thread",
                    "asyncio.AbstractEventLoop.run_in_executor",
                }:
                    async_callback_values: Set[AbstractValue] = set()
                    callback_index = 0 if callee_name == "asyncio.to_thread" else 1
                    if len(arg_values) > callback_index:
                        async_callback_values.update(arg_values[callback_index])
                    async_callback_values = {
                        value for value in async_callback_values if self._is_callable_value(value)
                    }
                    if async_callback_values:
                        out.update(
                            self._invoke_callback_values(
                                caller_scope=caller_scope,
                                caller_context=caller_context,
                                call_spec=call_spec,
                                env=env,
                                callees=callees,
                                input_changed_scope_contexts=(input_changed_scope_contexts),
                                callback_values=async_callback_values,
                            )
                        )
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name == "functools.partial":
                    if arg_values:
                        for callback in arg_values[0]:
                            if callback.kind in {
                                FUNC_KIND,
                                BOUND_METHOD_KIND,
                                BOUND_CLASS_METHOD_KIND,
                                CLASS_KIND,
                                INSTANCE_KIND,
                            }:
                                out.add(make_partial(callback.kind, callback.name))
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "importlib.import_module",
                    "<builtin>.__import__",
                }:
                    imported_modules: Set[AbstractValue] = set()
                    if arg_values:
                        for module_name in self._string_constants(arg_values[0]):
                            imported_modules.add(make_module(module_name))
                            self._register_imported_module_chain(module_name)
                    out.update(imported_modules or {UNKNOWN_VALUE})
                elif callee_name in self.singledispatch_functions:
                    discard_direct_callee(callee_name)
                    matched_targets: Set[AbstractValue] = set()
                    first_arg_values = arg_values[0] if arg_values else set()
                    registrations = self.singledispatch_registrations.get(callee_name, [])
                    has_unmatched_runtime = not first_arg_values
                    for value in first_arg_values:
                        matched_for_value = False
                        for registered_name, dispatch_types in registrations:
                            if dispatch_types and not self._matches_type_values(
                                value, dispatch_types
                            ):
                                continue
                            matched_targets.add(make_func(registered_name))
                            matched_for_value = True
                        if not matched_for_value and value.kind != UNKNOWN_KIND:
                            has_unmatched_runtime = True
                    for matched_target in sorted(matched_targets, key=lambda item: item.name):
                        out.update(
                            self._invoke_named_function(
                                matched_target.name,
                                caller_scope,
                                caller_context,
                                call_spec,
                                env,
                                callees,
                                input_changed_scope_contexts,
                                arg_values,
                                kwarg_values,
                                star_arg_values=star_arg_values,
                                dynamic_kwarg_values=dynamic_kwarg_values,
                            )
                        )
                    if has_unmatched_runtime or not matched_targets:
                        out.update(
                            self._invoke_named_function(
                                callee_name,
                                caller_scope,
                                caller_context,
                                call_spec,
                                env,
                                callees,
                                input_changed_scope_contexts,
                                arg_values,
                                kwarg_values,
                                star_arg_values=star_arg_values,
                                dynamic_kwarg_values=dynamic_kwarg_values,
                            )
                        )
                elif callee_name in self.scopes:
                    out.update(
                        self._invoke_named_function(
                            callee_name,
                            caller_scope,
                            caller_context,
                            call_spec,
                            env,
                            callees,
                            input_changed_scope_contexts,
                            arg_values,
                            kwarg_values,
                            star_arg_values=star_arg_values,
                            dynamic_kwarg_values=dynamic_kwarg_values,
                            closure_context=target.closure_context,
                        )
                    )
                elif callee_name in {
                    "<builtin>.map",
                    "<builtin>.filter",
                    "<builtin>.sorted",
                    "functools.reduce",
                }:
                    callback_values: Set[AbstractValue] = set()
                    callback_index = 0
                    if callee_name == "<builtin>.sorted":
                        if "key" in kwarg_values:
                            callback_values.update(kwarg_values["key"])
                        callback_index = -1
                    elif callee_name == "functools.reduce":
                        callback_index = 0
                    if callback_index >= 0 and len(arg_values) > callback_index:
                        for callback in arg_values[callback_index]:
                            if callback.kind in {
                                FUNC_KIND,
                                BOUND_METHOD_KIND,
                                BOUND_CLASS_METHOD_KIND,
                                CLASS_KIND,
                                INSTANCE_KIND,
                                PARTIAL_KIND,
                            }:
                                callback_values.add(callback)
                    if (
                        callee_name in {"<builtin>.filter", "<builtin>.map"}
                        and not callback_values
                        and arg_values
                    ):
                        callback_values = set(arg_values[0])
                    if callback_values:
                        callback_results = self._invoke_callback_values(
                            caller_scope=caller_scope,
                            caller_context=caller_context,
                            call_spec=call_spec,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            callback_values=callback_values,
                        )
                        if callback_results:
                            out.update(callback_results)
                    if not out:
                        out.add(UNKNOWN_VALUE)
                elif callee_name == "<**PyDict**>.update":
                    discard_direct_callee(callee_name)
                    # Update dict container contents when receiver and source
                    # dictionary literals are available in the environment.
                    receiver_values = set(call_spec.receiver_values)
                    if receiver_values:
                        receiver_dicts = {
                            value.name
                            for value in receiver_values
                            if value.kind == CONTAINER_KIND and value.name.startswith("dict:")
                        }
                        source_dicts: Set[str] = set()
                        for values in arg_values:
                            for value in values:
                                if value.kind == CONTAINER_KIND and value.name.startswith("dict:"):
                                    source_dicts.add(value.name)
                        for receiver_dict in receiver_dicts:
                            for source_dict in source_dicts:
                                changed = self._merge_value_set(
                                    self.container_elements[receiver_dict],
                                    set(self.container_elements.get(source_dict, set())),
                                    preserve_callables=True,
                                )
                                if changed:
                                    self._note_container_state_changed(receiver_dict, "*")
                                self._register_container_read(source_dict)
                                source_key_map = self.container_key_values.get(source_dict, {})
                                for key_name, key_values in source_key_map.items():
                                    self._register_container_read(source_dict, {key_name})
                                    if self._merge_value_set(
                                        self.container_key_values[receiver_dict][key_name],
                                        set(key_values),
                                        preserve_callables=True,
                                    ):
                                        self._note_container_state_changed(receiver_dict, key_name)
                    out.add(UNKNOWN_VALUE)
                elif callee_name in {
                    "<**PyDict**>.items",
                    "<**PyStr**>.join",
                    "<**PyStr**>.split",
                }:
                    out.add(UNKNOWN_VALUE)
                elif callee_name == "<**PyDict**>.get":
                    receiver_values = set(call_spec.receiver_values)
                    key_names: Set[str] = set()
                    if arg_values:
                        key_names = self._string_constants(arg_values[0])
                    matched_values: Set[AbstractValue] = set()
                    maybe_missing = False
                    for receiver in receiver_values:
                        if receiver.kind != CONTAINER_KIND:
                            continue
                        key_map = self.container_key_values.get(receiver.name, {})
                        self._register_container_read(receiver.name, key_names)
                        if key_names:
                            for key_name in key_names:
                                existing = key_map.get(key_name, set())
                                if existing:
                                    matched_values.update(existing)
                                else:
                                    maybe_missing = True
                            maybe_missing = maybe_missing or self._container_key_maybe_missing(
                                receiver.name, key_names
                            )
                        else:
                            if key_map and len(key_map) <= 8:
                                for key_values in key_map.values():
                                    matched_values.update(key_values)
                            else:
                                self._register_container_read(receiver.name)
                                matched_values.update(
                                    self.container_elements.get(receiver.name, set())
                                )
                            maybe_missing = True
                    if matched_values:
                        out.update(matched_values)
                    if len(arg_values) >= 2 and (maybe_missing or not matched_values):
                        out.update(arg_values[1])
                    elif not matched_values:
                        out.add(UNKNOWN_VALUE)
                elif callee_name == "<**PyDict**>.setdefault":
                    receiver_values = set(call_spec.receiver_values)
                    key_names = self._string_constants(arg_values[0]) if arg_values else set()
                    default_values = arg_values[1] if len(arg_values) >= 2 else {UNKNOWN_VALUE}
                    matched_values: Set[AbstractValue] = set()
                    maybe_missing = False
                    for receiver in receiver_values:
                        if receiver.kind != CONTAINER_KIND:
                            continue
                        key_map = self.container_key_values.get(receiver.name, {})
                        self._register_container_read(receiver.name, key_names)
                        if key_names:
                            for key_name in key_names:
                                existing = key_map.get(key_name, set())
                                if existing:
                                    matched_values.update(existing)
                                else:
                                    maybe_missing = True
                                    if self._merge_value_set(
                                        self.container_key_values[receiver.name][key_name],
                                        set(default_values),
                                        preserve_callables=True,
                                    ):
                                        self._note_container_state_changed(receiver.name, key_name)
                                    if self._merge_value_set(
                                        self.container_elements[receiver.name],
                                        set(default_values),
                                        preserve_callables=True,
                                    ):
                                        self._note_container_state_changed(receiver.name, "*")
                            maybe_missing = maybe_missing or self._container_key_maybe_missing(
                                receiver.name, key_names
                            )
                        else:
                            self._register_container_read(receiver.name)
                            matched_values.update(self.container_elements.get(receiver.name, set()))
                            maybe_missing = True
                    if matched_values:
                        out.update(matched_values)
                    if maybe_missing or not matched_values:
                        out.update(default_values)
                elif callee_name == "<**PyDict**>.pop":
                    receiver_values = set(call_spec.receiver_values)
                    key_names = self._string_constants(arg_values[0]) if arg_values else set()
                    default_values = arg_values[1] if len(arg_values) >= 2 else set()
                    popped_values: Set[AbstractValue] = set()
                    maybe_missing = False
                    for receiver in receiver_values:
                        if receiver.kind != CONTAINER_KIND:
                            continue
                        key_map = self.container_key_values.get(receiver.name, {})
                        self._register_container_read(receiver.name, key_names)
                        if key_names:
                            for key_name in key_names:
                                existing = key_map.get(key_name, set())
                                if existing:
                                    popped_values.update(existing)
                                else:
                                    maybe_missing = True
                            maybe_missing = maybe_missing or self._container_key_maybe_missing(
                                receiver.name, key_names
                            )
                        else:
                            if key_map and len(key_map) <= 8:
                                for existing in key_map.values():
                                    popped_values.update(existing)
                            else:
                                self._register_container_read(receiver.name)
                                popped_values.update(
                                    self.container_elements.get(receiver.name, set())
                                )
                            maybe_missing = True
                    if popped_values:
                        out.update(popped_values)
                    if default_values and (maybe_missing or not popped_values):
                        out.update(default_values)
                    elif not popped_values and not default_values:
                        out.add(UNKNOWN_VALUE)
                else:
                    from pyflow.model.library_models import default_library_models

                    lib_model = default_library_models().lookup_callable(callee_name)
                    if lib_model is not None and (
                        lib_model.callback_arg_positions or lib_model.callback_kwarg_names
                    ):
                        modeled_callbacks: Set[AbstractValue] = set()
                        for pos in lib_model.callback_arg_positions:
                            if 0 <= pos < len(arg_values):
                                modeled_callbacks.update(
                                    v
                                    for v in arg_values[pos]
                                    if v.kind != UNKNOWN_KIND and self._is_callable_value(v)
                                )
                        for kw_name in lib_model.callback_kwarg_names:
                            if kw_name in kwarg_values:
                                modeled_callbacks.update(
                                    v
                                    for v in kwarg_values[kw_name]
                                    if v.kind != UNKNOWN_KIND and self._is_callable_value(v)
                                )
                        if modeled_callbacks:
                            self._invoke_callback_values(
                                caller_scope=caller_scope,
                                caller_context=caller_context,
                                call_spec=call_spec,
                                env=env,
                                callees=callees,
                                input_changed_scope_contexts=input_changed_scope_contexts,
                                callback_values=modeled_callbacks,
                            )
                    last_segment = callee_name.rsplit(".", 1)[-1]
                    if last_segment and last_segment[0].isupper():
                        out.add(make_instance(callee_name))
                        continue
                    bridge = self._get_typeinfo_bridge()
                    if bridge is not None:
                        callee_module, sep, _ = callee_name.rpartition(".")
                        query_module = callee_module if sep else caller_scope.module
                        if query_module and (
                            query_module in self.modules
                            or query_module == self.entry_module_import_name
                        ):
                            fact = bridge.return_type(query_module, callee_name)
                            if fact is not None:
                                matched_classes = self._resolve_typeinfo_class_names(
                                    fact.type_names,
                                    module_name=query_module,
                                )
                                if matched_classes:
                                    for cls_name in matched_classes:
                                        out.add(make_instance(cls_name))
                                    continue
                    out.add(UNKNOWN_VALUE)

            elif target.kind == CLASS_KIND:
                class_name = target.name
                class_info = self.classes.get(class_name)
                if self.options.allocation_site_sensitive_instances:
                    line = call_spec.lineno
                    col = call_spec.col_offset
                    normalized_ctx = self._normalize_context_for_scope(
                        caller_scope.name, caller_context
                    )
                    context_token = "|".join(normalized_ctx)
                    alloc_site = f"{caller_scope.name}@{line}:{col}:{context_token}"
                    instance_value = make_instance(class_name, alloc_site)
                else:
                    instance_value = make_instance(class_name)
                raw_context = self._derive_callee_context(
                    caller_scope.name, caller_context, call_spec
                )
                init_name: Optional[str] = None
                new_name: Optional[str] = None
                constructed_values: Set[AbstractValue] = set()
                init_receivers: Set[AbstractValue] = {instance_value}
                metaclass_results: Set[AbstractValue] = set()
                if (
                    class_info is not None
                    and class_info.metaclass
                    and class_info.metaclass != "type"
                ):
                    metaclass_call = f"{class_info.metaclass}.__call__"
                    if metaclass_call in self.scopes:
                        metaclass_results.update(
                            self._invoke_with_implicit_receiver(
                                metaclass_call,
                                {make_class(class_name)},
                                caller_scope,
                                caller_context,
                                call_spec,
                                env,
                                callees,
                                input_changed_scope_contexts,
                                arg_values,
                                kwarg_values,
                                star_arg_values=star_arg_values,
                                dynamic_kwarg_values=dynamic_kwarg_values,
                            )
                        )
                use_default_constructor = not metaclass_results or any(
                    value.kind == UNKNOWN_KIND for value in metaclass_results
                )
                constructed_values.update(metaclass_results)
                class_order = self._class_lookup_order(class_name)
                for klass in class_order:
                    new_candidate = f"{klass}.__new__"
                    if new_name is None:
                        if new_candidate in self.scopes:
                            new_name = new_candidate
                        elif klass not in self.classes and "." in klass:
                            new_name = new_candidate
                    candidate = f"{klass}.__init__"
                    if candidate in self.scopes:
                        init_name = candidate
                        break
                    if klass not in self.classes and "." in klass:
                        init_name = candidate
                        break

                if use_default_constructor and new_name is not None:
                    add_direct_callee(new_name)
                    callee_context = self._normalize_context_for_scope(new_name, raw_context)
                    if new_name in self.scopes:
                        changed = self._bind_call_arguments(
                            new_name,
                            callee_context,
                            [{make_class(class_name)}] + arg_values,
                            kwarg_values,
                            star_arg_values=star_arg_values,
                            dynamic_kwarg_values=dynamic_kwarg_values,
                        )
                        if changed:
                            input_changed_scope_contexts.add((new_name, callee_context))
                        if (
                            new_name,
                            callee_context,
                        ) not in self._analyzed_scope_contexts:
                            input_changed_scope_contexts.add((new_name, callee_context))
                        self._add_call_dependency(new_name, callee_context, caller_scope_key)
                        new_returns = set(self.scope_returns[(new_name, callee_context)])
                        if new_returns:
                            constructed_values = set(new_returns)
                            matching_receivers = {
                                value
                                for value in new_returns
                                if value.kind == INSTANCE_KIND
                                and self._matches_type_values(value, {make_class(class_name)})
                            }
                            if matching_receivers:
                                init_receivers = matching_receivers
                            elif any(value.kind == UNKNOWN_KIND for value in new_returns):
                                init_receivers = {instance_value}
                            else:
                                init_receivers = set()
                        self._apply_callee_side_effects(new_name, callee_context, env)

                if use_default_constructor:
                    constructed_values.add(instance_value)
                out.update(constructed_values)
                if use_default_constructor and init_name is not None and init_receivers:
                    add_direct_callee(init_name)
                    implicit_values = [init_receivers] + arg_values
                    callee_context = self._normalize_context_for_scope(init_name, raw_context)
                    if init_name in self.scopes:
                        changed = self._bind_call_arguments(
                            init_name,
                            callee_context,
                            implicit_values,
                            kwarg_values,
                            star_arg_values=star_arg_values,
                            dynamic_kwarg_values=dynamic_kwarg_values,
                        )
                        if changed:
                            input_changed_scope_contexts.add((init_name, callee_context))
                        if (
                            init_name,
                            callee_context,
                        ) not in self._analyzed_scope_contexts:
                            input_changed_scope_contexts.add((init_name, callee_context))
                        self._add_call_dependency(init_name, callee_context, caller_scope_key)
                        self._apply_callee_side_effects(init_name, callee_context, env)

            elif target.kind == BOUND_METHOD_KIND:
                method_name, _ = parse_bound_method(target)
                marker = (target.kind, method_name)
                if marker in invoked_methods:
                    continue
                invoked_methods.add(marker)
                add_direct_callee(method_name)
                if method_name not in self.scopes:
                    unresolved_dynamic = True
                    unresolved_reasons.add("external_bound_method")
                    out.add(UNKNOWN_VALUE)
                    continue
                implicit_values = [method_receivers[method_name]] + arg_values
                callee_context = self._derive_callee_context(
                    caller_scope.name, caller_context, call_spec
                )
                callee_context = self._normalize_context_for_scope(method_name, callee_context)
                changed = self._bind_call_arguments(
                    method_name,
                    callee_context,
                    implicit_values,
                    kwarg_values,
                    star_arg_values=star_arg_values,
                    dynamic_kwarg_values=dynamic_kwarg_values,
                )
                if changed:
                    input_changed_scope_contexts.add((method_name, callee_context))
                if (method_name, callee_context) not in self._analyzed_scope_contexts:
                    input_changed_scope_contexts.add((method_name, callee_context))
                function_info = self.functions.get(method_name)
                if function_info and function_info.is_async:
                    out.add(self._suspended_value(COROUTINE_KIND, method_name, callee_context))
                    continue
                if function_info and function_info.is_generator:
                    out.add(self._suspended_value(GENERATOR_KIND, method_name, callee_context))
                    continue
                self._add_call_dependency(method_name, callee_context, caller_scope_key)
                out.update(self.scope_returns[(method_name, callee_context)])
                self._apply_callee_side_effects(method_name, callee_context, env)

            elif target.kind == BOUND_CLASS_METHOD_KIND:
                method_name, _ = parse_bound_class_method(target)
                marker = (target.kind, method_name)
                if marker in invoked_methods:
                    continue
                invoked_methods.add(marker)
                add_direct_callee(method_name)
                if method_name not in self.scopes:
                    unresolved_dynamic = True
                    unresolved_reasons.add("external_bound_class_method")
                    out.add(UNKNOWN_VALUE)
                    continue
                implicit_values = [class_receivers[method_name]] + arg_values
                callee_context = self._derive_callee_context(
                    caller_scope.name, caller_context, call_spec
                )
                callee_context = self._normalize_context_for_scope(method_name, callee_context)
                changed = self._bind_call_arguments(
                    method_name,
                    callee_context,
                    implicit_values,
                    kwarg_values,
                    star_arg_values=star_arg_values,
                    dynamic_kwarg_values=dynamic_kwarg_values,
                )
                if changed:
                    input_changed_scope_contexts.add((method_name, callee_context))
                if (method_name, callee_context) not in self._analyzed_scope_contexts:
                    input_changed_scope_contexts.add((method_name, callee_context))
                function_info = self.functions.get(method_name)
                if function_info and function_info.is_async:
                    out.add(self._suspended_value(COROUTINE_KIND, method_name, callee_context))
                    continue
                if function_info and function_info.is_generator:
                    out.add(self._suspended_value(GENERATOR_KIND, method_name, callee_context))
                    continue
                self._add_call_dependency(method_name, callee_context, caller_scope_key)
                out.update(self.scope_returns[(method_name, callee_context)])
                self._apply_callee_side_effects(method_name, callee_context, env)

            elif target.kind == INSTANCE_KIND:
                called = False
                target_class_name = instance_class_name(target)
                lookup_order = self._class_lookup_order(target_class_name)
                for klass in lookup_order:
                    class_info = self.classes.get(klass)
                    if not class_info:
                        continue
                    call_name = class_info.methods.get("__call__")
                    if not call_name:
                        continue
                    called = True
                    add_direct_callee(call_name)
                    implicit_values = [{target}] + arg_values
                    callee_context = self._derive_callee_context(
                        caller_scope.name, caller_context, call_spec
                    )
                    callee_context = self._normalize_context_for_scope(call_name, callee_context)
                    changed = self._bind_call_arguments(
                        call_name,
                        callee_context,
                        implicit_values,
                        kwarg_values,
                        star_arg_values=star_arg_values,
                        dynamic_kwarg_values=dynamic_kwarg_values,
                    )
                    if changed:
                        input_changed_scope_contexts.add((call_name, callee_context))
                    if (call_name, callee_context) not in self._analyzed_scope_contexts:
                        input_changed_scope_contexts.add((call_name, callee_context))
                    function_info = self.functions.get(call_name)
                    if function_info and function_info.is_async:
                        out.add(self._suspended_value(COROUTINE_KIND, call_name, callee_context))
                        if not self._uses_conservative_dispatch(target_class_name):
                            break
                        continue
                    if function_info and function_info.is_generator:
                        out.add(self._suspended_value(GENERATOR_KIND, call_name, callee_context))
                        if not self._uses_conservative_dispatch(target_class_name):
                            break
                        continue
                    self._add_call_dependency(call_name, callee_context, caller_scope_key)
                    out.update(self.scope_returns[(call_name, callee_context)])
                    self._apply_callee_side_effects(call_name, callee_context, env)
                    if not self._uses_conservative_dispatch(target_class_name):
                        break
                if not called:
                    unresolved_dynamic = True
                    unresolved_reasons.add("instance_without_call")
                    out.add(UNKNOWN_VALUE)

            elif target.kind == PARTIAL_KIND:
                inner_kind, inner_name = parse_partial(target)
                forwarded_target = AbstractValue(inner_kind, inner_name)
                partial_result = self._invoke_targets(
                    caller_scope=caller_scope,
                    caller_context=caller_context,
                    target_values={forwarded_target},
                    call_spec=call_spec,
                    env=env,
                    callees=callees,
                    input_changed_scope_contexts=input_changed_scope_contexts,
                )
                out.update(partial_result or {UNKNOWN_VALUE})

            elif target.kind in {
                BOOL_KIND,
                CONTAINER_KIND,
                STRING_KIND,
                UNKNOWN_KIND,
                NONE_KIND,
            }:
                if target.kind not in {BOOL_KIND, NONE_KIND}:
                    unresolved_dynamic = True
                    unresolved_reasons.add("unknown_callable")
                out.add(UNKNOWN_VALUE)

        if (
            unresolved_dynamic
            and not deferred_parameter_call
            and not call_spec.is_synthetic
            and not call_spec.is_optional
        ):
            reasons = unresolved_reasons or {"unresolved"}
            for reason in sorted(reasons):
                add_direct_callee(
                    self._dynamic_summary_node_with_reason(caller_scope, call_spec, reason)
                )
                self.solver_stats.dynamic_summary_edges += 1
            out.add(UNKNOWN_VALUE)

        return out
