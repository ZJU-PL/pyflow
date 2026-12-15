"""Fixpoint solving, scope analysis, and environment refinement."""

from __future__ import annotations

import heapq
import warnings
from collections import deque
from typing import Dict, Mapping, Sequence, Set, Tuple, List

from .model import (
    AbstractValue,
    CLASS_KIND,
    ContextKey,
    FUNC_KIND,
    NONE_VALUE,
    ScopeInfo,
    ScopeResult,
    UNKNOWN_VALUE,
    copy_env,
    make_class,
    make_instance,
)


class _FixpointSolverMixin:
    """Fixpoint iteration and per-scope/block analysis."""

    def _stub_return_values_from_annotation(
        self,
        scope: ScopeInfo,
    ) -> Set[AbstractValue]:
        """Seed return values for `.pyi`-style functions from return annotations."""
        function_info = self.functions.get(scope.name)
        if (
            function_info is None
            or not function_info.return_annotation
            or not function_info.is_stub_body
        ):
            return set()

        type_values = self._resolve_type_expression_text(
            function_info.return_annotation,
            function_info.module,
        )
        if self._annotation_text_is_type_object(
            function_info.return_annotation, function_info.module
        ):
            return set(type_values)

        out: Set[AbstractValue] = set()
        for value in type_values:
            if value.kind == CLASS_KIND:
                out.add(make_instance(value.name))
            else:
                out.add(value)
        return out

    def _update_runtime_class_bases(
        self,
        class_name: str,
        base_value_sets: Sequence[Set[AbstractValue]],
    ) -> None:
        """Merge runtime-resolved base classes discovered during class definition."""
        class_info = self.classes.get(class_name)
        if class_info is None:
            return
        candidates = self._class_base_candidates.setdefault(
            class_name, [set() for _ in base_value_sets]
        )
        changed = False
        for names, values in zip(candidates, base_value_sets):
            for value in values:
                if value.kind != CLASS_KIND or value.name in names:
                    continue
                if value.name == class_name and names:
                    continue
                names.add(value.name)
                if len(names) > 1 and class_name in names:
                    names.discard(class_name)
                changed = True
        if changed:
            # Keep source base positions: a late first base must not be
            # appended after an already-resolved second base.
            class_info.bases = [name for names in candidates for name in sorted(names)]
            self._prune_redundant_generic_bases((class_name,))
            self._mro_cache.clear()
            self._mro_epoch += 1
            self._hook_mro_cache.clear()
            self._invalid_mro_classes.clear()
            self._uncertain_mro_classes.clear()
            self._is_callable_cache.clear()
            self._is_protocol_class_cache.clear()
            if self._active_changed_class_fields is not None:
                self._active_changed_class_fields.add((class_name, "*"))

    def _merge_value_maps(
        self,
        target: Dict[str, Set[AbstractValue]],
        source: Mapping[str, Set[AbstractValue]],
    ) -> bool:
        changed = False
        for name, values in source.items():
            if not values:
                continue
            current = target.get(name)
            if current is None:
                target[name] = self._cap_values(values)
                changed = True
            elif not values.issubset(current):
                changed = self._merge_value_set(current, values) or changed
        return changed

    def _scope_state_fingerprint(self, scope: ScopeInfo, scope_context: ContextKey) -> int:
        scope_key = (scope.name, scope_context)
        input_bindings = self.scope_inputs.get(scope_key, {})
        flow_bindings = self.scope_flow_bindings.get(scope_key, {})
        # Closure definition contexts are part of value identity.  Dropping
        # them can skip a newly bound closure with a different captured value.
        # Bindings are unordered, so no sorting is needed for this hash.
        normalized_bindings = frozenset(
            (name, frozenset(values)) for name, values in input_bindings.items()
        )
        normalized_flow_bindings = frozenset(
            (name, frozenset(values)) for name, values in flow_bindings.items()
        )
        # Coarse, monotonic side-effect stamps used to avoid redundant re-analysis.
        return hash(
            (
                normalized_bindings,
                normalized_flow_bindings,
                self._global_module_stamp,
                self._global_heap_stamp,
                self._global_return_stamp,
            )
        )

    def _run_fixpoint(self) -> None:
        """
        Solve interprocedural constraints to a fixpoint over scope-context pairs.

        Worklist strategy:
        - Seed module scopes and top-level functions in root context.
        - Requeue direct callees when argument/closure inputs change.
        - Requeue dependents when outputs/fields/module bindings change.
        """

        def _is_seed_scope(scope_name: str) -> bool:
            if self.options.analyze_reachable_only:
                # ``main`` is the requested entry module.  Additional modules
                # are available for import/call resolution, but seeding every
                # one as an independent root defeats entry-rooted analysis and
                # makes large repositories converge over unrelated code.
                return scope_name == self.entry_module_name or (
                    self.options.seed_entry_file_scopes
                    and self.scopes[scope_name].module == self.entry_module_name
                )
            if scope_name in self.modules:
                return True
            class_info = self.classes.get(scope_name)
            if class_info is not None:
                return class_info.parent_scope is None
            function_info = self.functions.get(scope_name)
            if function_info is None:
                return True
            return function_info.parent_scope is None

        queue_fifo: deque[Tuple[str, ContextKey]] = deque()
        queue_priority: List[Tuple[Tuple[int, int, int, int, int], Tuple[str, ContextKey]]] = []
        enqueue_seq = 0
        visits: Dict[Tuple[str, ContextKey], int] = {}
        queued_reasons: Dict[Tuple[str, ContextKey], Set[str]] = {}
        in_queue: Set[Tuple[str, ContextKey]] = set()
        iterations = 0
        configured_max = self.options.fixpoint_max_iterations
        max_iterations = (
            max(1, int(configured_max))
            if configured_max is not None
            else min(
                max(256, len(self.scopes) * 256),
                max(1, self.options.default_fixpoint_iteration_budget),
            )
        )
        self.solver_stats = type(self.solver_stats)()
        self.solver_stats.iteration_budget = max_iterations
        self._state_input_fingerprints.clear()
        self._global_module_stamp = 0
        self._global_heap_stamp = 0
        self._global_return_stamp = 0

        if self._fixpoint_time_exhausted():
            self.fixpoint_iterations = 0
            self.fixpoint_truncated = True
            self.fixpoint_stop_reason = "time_limit"
            self.solver_stats.iterations = 0
            if self.options.warn_on_fixpoint_truncation:
                warnings.warn(
                    (
                        "Constraint call graph fixpoint hit the time cap before convergence "
                        "(0 steps); results may be incomplete."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
            return

        def _enqueue(
            scope_name: str,
            scope_context: ContextKey,
            reason_weight: int,
            reason_tag: str,
        ) -> None:
            normalized = self._normalize_context_for_scope(scope_name, scope_context)
            key = (scope_name, normalized)
            if key in in_queue:
                queued_reasons.setdefault(key, set()).add(reason_tag)
                return
            in_queue.add(key)
            queued_reasons[key] = {reason_tag}
            self.solver_stats.states_requeued += 1
            if self.options.requeue_policy == "fifo":
                queue_fifo.append(key)
            else:
                nonlocal enqueue_seq
                enqueue_seq += 1
                priority = self._prioritize_scope_context(key, reason_weight=reason_weight)
                # Advance unvisited scopes tier-by-tier before revisiting already
                # analyzed scopes, breaking ties in FIFO/definition order.
                fair_priority = (
                    visits.get(key, 0),
                    priority[0],
                    priority[1],
                    priority[2],
                    enqueue_seq,
                )
                heapq.heappush(queue_priority, (fair_priority, key))
            self.solver_stats.max_queue_size = max(self.solver_stats.max_queue_size, len(in_queue))

        root_context = self._root_context()
        for scope_name in self.scopes:
            if _is_seed_scope(scope_name):
                scope = self.scopes[scope_name]
                if (
                    not self.options.analyze_reachable_only
                    or (
                        self.options.seed_entry_file_scopes
                        and scope.module == self.entry_module_name
                    )
                ) and (scope.method_self_param or scope.method_cls_param):
                    owner_class = self._owner_class_for_scope(scope_name)
                    if owner_class is not None:
                        normalized = self._normalize_context_for_scope(scope_name, root_context)
                        inputs = self.scope_inputs.setdefault(
                            (scope_name, normalized),
                            {param: set() for param in scope.params},
                        )
                        if scope.method_self_param:
                            self._merge_value_set(
                                inputs.setdefault(scope.method_self_param, set()),
                                {make_instance(owner_class)},
                            )
                        if scope.method_cls_param:
                            self._merge_value_set(
                                inputs.setdefault(scope.method_cls_param, set()),
                                {make_class(owner_class)},
                            )
                _enqueue(
                    scope_name,
                    root_context,
                    reason_weight=4,
                    reason_tag="seed",
                )

        def _has_pending() -> bool:
            return (
                bool(queue_fifo) if self.options.requeue_policy == "fifo" else bool(queue_priority)
            )

        while _has_pending() and iterations < max_iterations:
            if self._fixpoint_time_exhausted():
                self.fixpoint_stop_reason = "time_limit"
                break
            iterations += 1
            if self.options.requeue_policy == "fifo":
                scope_name, scope_context = queue_fifo.popleft()
            else:
                _priority, (scope_name, scope_context) = heapq.heappop(queue_priority)
            reasons = queued_reasons.pop((scope_name, scope_context), {"unknown"})
            in_queue.discard((scope_name, scope_context))
            visits[(scope_name, scope_context)] = visits.get((scope_name, scope_context), 0) + 1
            self._analyzed_scope_contexts.add((scope_name, scope_context))
            scope = self.scopes[scope_name]

            fingerprint = self._scope_state_fingerprint(scope, scope_context)
            if (
                reasons == {"inputs_changed"}
                and self._state_input_fingerprints.get((scope_name, scope_context)) == fingerprint
            ):
                continue
            self._state_input_fingerprints[(scope_name, scope_context)] = fingerprint
            self.solver_stats.states_analyzed += 1

            scope_ctx_key = (scope_name, scope_context)
            result = self._analyze_scope(scope, scope_context)

            previous_returns = self.scope_returns.get(scope_ctx_key, set())
            previous_callees = self.scope_callees.get(scope_ctx_key, set())
            if not result.returns or result.returns.issubset(previous_returns):
                returns_changed = False
            else:
                merged_returns = set(previous_returns)
                merged_returns.update(result.returns)
                capped_returns = self._cap_values(
                    merged_returns,
                    preserve_callables=True,
                )
                returns_changed = previous_returns != capped_returns
                if returns_changed:
                    self.scope_returns[scope_ctx_key] = capped_returns
                    self._global_return_stamp += 1
            # Dynamic summaries describe the latest evaluation, not historical
            # lack of information while the worklist was still propagating.
            merged_callees = {
                callee for callee in previous_callees if not callee.startswith("<dynamic>.")
            }
            merged_callees.update(result.callees)
            callees_changed = previous_callees != merged_callees
            if callees_changed:
                self.scope_callees[scope_ctx_key] = merged_callees

            for callee_scope, callee_context in result.input_changed_scope_contexts:
                _enqueue(
                    callee_scope,
                    callee_context,
                    reason_weight=5,
                    reason_tag="inputs_changed",
                )
            if result.flow_binding_changed:
                _enqueue(
                    scope_name,
                    scope_context,
                    reason_weight=5,
                    reason_tag="flow_changed",
                )

            changed = (
                returns_changed
                or callees_changed
                or result.module_binding_changed
                or bool(result.changed_instance_fields)
                or bool(result.changed_class_fields)
                or bool(result.changed_container_keys)
                or result.nonlocal_binding_changed
                or result.singledispatch_changed
            )
            if changed:
                impacted: Set[Tuple[str, ContextKey]] = set()
                if returns_changed or callees_changed or result.nonlocal_binding_changed:
                    impacted.update(self.call_dependents.get(scope_ctx_key, set()))
                    if result.nonlocal_binding_changed:
                        self._global_module_stamp += 1
                if result.module_binding_changed:
                    self._global_module_stamp += 1
                    impacted.update(self.module_dependents.get(scope.module, set()))
                for field_key in result.changed_instance_fields:
                    impacted.update(self.instance_field_dependents.get(field_key, set()))
                for field_key in result.changed_class_fields:
                    impacted.update(self._class_impacted_scope_contexts(field_key))
                if (
                    result.changed_instance_fields
                    or result.changed_class_fields
                    or result.changed_container_keys
                ):
                    self._global_heap_stamp += 1
                if result.changed_container_keys:
                    impacted.update(
                        self._container_impacted_scope_contexts(result.changed_container_keys)
                    )
                if result.singledispatch_changed:
                    impacted.update(self._known_scope_contexts())
                for candidate in impacted:
                    reason_weight = 1
                    if returns_changed or callees_changed or result.nonlocal_binding_changed:
                        reason_weight = max(reason_weight, 4)
                    if (
                        result.module_binding_changed
                        or result.changed_instance_fields
                        or result.changed_class_fields
                        or result.changed_container_keys
                    ):
                        reason_weight = max(reason_weight, 3)
                    _enqueue(
                        candidate[0],
                        candidate[1],
                        reason_weight=reason_weight,
                        reason_tag=(
                            "global_invalidation"
                            if result.singledispatch_changed
                            else "state_changed"
                        ),
                    )

        self.fixpoint_iterations = iterations
        self.fixpoint_truncated = self.fixpoint_truncated or _has_pending()
        if self.fixpoint_truncated and self.fixpoint_stop_reason != "time_limit":
            self.fixpoint_stop_reason = "iteration_limit"
        self.solver_stats.iterations = iterations
        if self.fixpoint_truncated and self.options.warn_on_fixpoint_truncation:
            warnings.warn(
                (
                    "Constraint call graph fixpoint hit the "
                    f"{self.fixpoint_stop_reason.replace('_limit', ' cap')} before convergence "
                    f"({iterations} steps); results may be incomplete."
                ),
                RuntimeWarning,
                stacklevel=2,
            )

    def _analyze_scope(
        self,
        scope: ScopeInfo,
        scope_context: ContextKey,
    ) -> ScopeResult:
        """
        Analyze one scope instance under one context and return delta summary.

        The returned `ScopeResult` is consumed by `_run_fixpoint` to decide
        which other scope-context states must be revisited.
        """
        scope_ctx_key = (scope.name, scope_context)
        for site in self._dynamic_calls_by_scope.pop(scope_ctx_key, ()):
            self.callsite_callees[site].difference_update(
                {
                    callee
                    for callee in self.callsite_callees[site]
                    if callee.startswith("<dynamic>.")
                }
            )
            if not self.callsite_callees[site]:
                del self.callsite_callees[site]
        module_defaults = self.module_bindings.get(scope.module, {})
        if not scope.referenced_names_computed:
            function_info = self.functions.get(scope.name)
            scope.referenced_names = (
                self._collect_scope_referenced_names(function_info)
                if function_info is not None
                else None
            )
            scope.referenced_names_computed = True
        if scope.referenced_names is not None:
            ref_names = scope.referenced_names
            env = {
                name: set(values) for name, values in module_defaults.items() if name in ref_names
            }
        else:
            env = copy_env(module_defaults)
        self._merge_bindings(
            env,
            self.scope_flow_bindings.get(scope_ctx_key, {}),
        )
        previous_active_scope_context = self._active_scope_context
        previous_active_changed_instance_fields = self._active_changed_instance_fields
        previous_active_changed_class_fields = self._active_changed_class_fields
        previous_active_changed_container_state = self._active_changed_container_state
        previous_active_changed_closure_scopes = self._active_changed_closure_scopes
        previous_active_singledispatch_changed = self._active_singledispatch_changed
        self._active_scope_context = scope_ctx_key
        self._active_changed_instance_fields = set()
        self._active_changed_class_fields = set()
        self._active_changed_container_state = set()
        self._active_changed_closure_scopes = set()
        self._active_singledispatch_changed = False
        self._register_module_dependency(scope.module, scope_ctx_key)
        param_inputs = self.scope_inputs.setdefault(
            scope_ctx_key,
            {
                **{param: set() for param in scope.params},
                **{name: set() for name in scope.closure_vars},
            },
        )
        for param in scope.params:
            # A parameter shadows a same-named module binding; initialize the
            # local slot empty before merging the call-site arguments.
            param_vals = param_inputs.get(param)
            if not param_vals:
                env[param] = set()
            else:
                slot: Set[AbstractValue] = set()
                self._merge_value_set(
                    slot,
                    param_vals,
                    preserve_callables=True,
                )
                env[param] = slot
        for closure_var in scope.closure_vars:
            captured_values = param_inputs.get(closure_var)
            if captured_values:
                self._merge_value_set(
                    env.setdefault(closure_var, set()),
                    captured_values,
                    preserve_callables=True,
                )
        class_definition_env = copy_env(env) if scope.class_owner else None

        try:
            callees: Set[str] = set()
            returns: Set[AbstractValue] = set()
            input_changed_scope_contexts: Set[Tuple[str, ContextKey]] = set()

            ir_result = self._evaluate_ir_scope(
                scope=scope,
                scope_context=scope_context,
                entry_env=env,
                class_definition_env=class_definition_env,
            )
            env = ir_result.env
            block_returns = ir_result.returns
            block_callees = ir_result.callees
            block_inputs = ir_result.input_changed_scope_contexts
            changed_instance_fields = ir_result.changed_instance_fields
            changed_class_fields = ir_result.changed_class_fields
            block_global_writes = ir_result.global_writes
            block_nonlocal_writes = ir_result.nonlocal_writes
            returns.update(block_returns)
            if not returns:
                returns.update(self._stub_return_values_from_annotation(scope))
            callees.update(block_callees)
            input_changed_scope_contexts.update(block_inputs)
            changed_instance_fields.update(self._active_changed_instance_fields)
            changed_class_fields.update(self._active_changed_class_fields)
            input_changed_scope_contexts.update(self._active_changed_closure_scopes)

            flow_bindings = self.scope_flow_bindings.setdefault(scope_ctx_key, {})
            input_names = set(scope.params) | set(scope.closure_vars)
            module_defaults = self.module_bindings.get(scope.module, {})
            derived_bindings = {
                name: values
                for name, values in env.items()
                if name not in input_names
                and (name in flow_bindings or values != module_defaults.get(name))
            }
            flow_binding_changed = self._merge_bindings(flow_bindings, derived_bindings)

            if scope.class_owner is not None:
                class_info = self.classes.get(scope.class_owner)
                class_bindings = self.class_fields[scope.class_owner]
                for name, values in env.items():
                    if (
                        name == "__match_subject__"
                        or name in scope.global_names
                        or name in scope.nonlocal_names
                        or (class_info is not None and name in class_info.methods)
                    ):
                        continue
                    if class_definition_env is not None and values == class_definition_env.get(
                        name, set()
                    ):
                        continue
                    current = class_bindings[name]
                    if self._merge_value_set(
                        current,
                        values,
                        preserve_callables=True,
                    ):
                        changed_class_fields.add((scope.class_owner, name))
                        if name in ("__getattribute__", "__getattr__"):
                            self._written_hook_owners[name].add(scope.class_owner)

            module_binding_changed = False
            if scope.name == scope.module:
                module_bindings = self.module_bindings.setdefault(scope.module, {})
                module_binding_changed = self._merge_bindings(module_bindings, env)
            if block_global_writes:
                module_binding_changed = (
                    self._merge_bindings(self.module_bindings[scope.module], block_global_writes)
                    or module_binding_changed
                )

            stored_global_writes = self.scope_global_writes.setdefault(scope_ctx_key, {})
            stored_nonlocal_writes = self.scope_nonlocal_writes.setdefault(scope_ctx_key, {})
            global_changed = self._merge_bindings(stored_global_writes, block_global_writes)
            nonlocal_changed = self._merge_bindings(stored_nonlocal_writes, block_nonlocal_writes)

            return ScopeResult(
                callees=callees,
                returns=returns,
                input_changed_scope_contexts=input_changed_scope_contexts,
                module_binding_changed=module_binding_changed,
                changed_instance_fields=changed_instance_fields,
                changed_class_fields=changed_class_fields,
                changed_container_keys=set(self._active_changed_container_state),
                nonlocal_binding_changed=global_changed or nonlocal_changed,
                singledispatch_changed=self._active_singledispatch_changed,
                flow_binding_changed=flow_binding_changed,
            )
        finally:
            self._active_scope_context = previous_active_scope_context
            self._active_changed_instance_fields = previous_active_changed_instance_fields
            self._active_changed_class_fields = previous_active_changed_class_fields
            self._active_changed_container_state = previous_active_changed_container_state
            self._active_changed_closure_scopes = previous_active_changed_closure_scopes
            self._active_singledispatch_changed = previous_active_singledispatch_changed
