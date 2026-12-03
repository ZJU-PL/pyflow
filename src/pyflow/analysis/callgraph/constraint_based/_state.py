"""Abstract-state lookup and updates for names, objects, and containers."""

from __future__ import annotations

import ast
from collections import deque
import warnings
from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

from .model import (
    AbstractValue,
    CLASS_KIND,
    CONTAINER_KIND,
    ContextKey,
    FUNC_KIND,
    INSTANCE_KIND,
    MODULE_KIND,
    STRING_KIND,
    ScopeInfo,
    UNKNOWN_VALUE,
    instance_class_name,
    make_bound_class_method,
    make_bound_method,
    make_class,
    make_container,
    make_func,
    make_instance,
    parse_instance_name,
)

_PYSTR_METHODS = frozenset({"join", "split"})
_PYDICT_METHOD_FUNCS = {
    "items": make_func("<**PyDict**>.items"),
    "update": make_func("<**PyDict**>.update"),
    "setdefault": make_func("<**PyDict**>.setdefault"),
    "pop": make_func("<**PyDict**>.pop"),
    "get": make_func("<**PyDict**>.get"),
}
_PYDEQUE_METHOD_FUNCS = {
    "append": make_func("<**PyDeque**>.append"),
    "appendleft": make_func("<**PyDeque**>.appendleft"),
    "extend": make_func("<**PyDeque**>.extend"),
    "extendleft": make_func("<**PyDeque**>.extendleft"),
    "pop": make_func("<**PyDeque**>.pop"),
    "popleft": make_func("<**PyDeque**>.popleft"),
}
_PYLIST_METHOD_FUNCS = {
    "append": make_func("<**PyList**>.append"),
    "extend": make_func("<**PyList**>.extend"),
    "insert": make_func("<**PyList**>.insert"),
    "pop": make_func("<**PyList**>.pop"),
    "sort": make_func("<**PyList**>.sort"),
}
_PYSET_METHOD_FUNCS = {
    "add": make_func("<**PySet**>.add"),
    "update": make_func("<**PySet**>.update"),
    "pop": make_func("<**PySet**>.pop"),
}


class _StateAnalysisMixin:
    """Read and update abstract bindings, fields, containers, and MRO state."""

    def _assign_reflective_attribute(
        self,
        target_values: Set[AbstractValue],
        attr_names: Set[str],
        assigned_values: Set[AbstractValue],
    ) -> None:
        if not attr_names or not assigned_values:
            return

        for target_value in target_values:
            if target_value.kind == INSTANCE_KIND:
                for attr_name in attr_names:
                    current = self.instance_fields[target_value.name][attr_name]
                    before = len(current)
                    current.update(assigned_values)
                    if len(current) != before:
                        if attr_name in ("__getattribute__", "__getattr__"):
                            self._written_hook_owners[attr_name].add(target_value.name)
                        if self._active_changed_instance_fields is not None:
                            self._active_changed_instance_fields.add((target_value.name, attr_name))
            elif target_value.kind == CLASS_KIND:
                for attr_name in attr_names:
                    current = self.class_fields[target_value.name][attr_name]
                    before = len(current)
                    current.update(assigned_values)
                    if len(current) != before:
                        if attr_name in ("__getattribute__", "__getattr__"):
                            self._written_hook_owners[attr_name].add(target_value.name)
                        if self._active_changed_class_fields is not None:
                            self._active_changed_class_fields.add((target_value.name, attr_name))

    def _note_container_state_changed(
        self,
        container_name: str,
        key_name: str = "*",
    ) -> None:
        if self._active_changed_container_state is not None:
            self._active_changed_container_state.add((container_name, key_name))

    def _register_container_read(
        self,
        container_name: str,
        key_names: Set[str] | None = None,
    ) -> None:
        if key_names:
            for key_name in key_names:
                self._register_container_dependency(container_name, key_name)
            return
        self._register_container_dependency(container_name, "*")

    def _mark_container_key_maybe_missing(
        self,
        target_values: Iterable[AbstractValue],
        key_names: Set[str],
    ) -> None:
        normalized_keys = set(key_names) if key_names else {"*"}
        changed = False
        for target_value in target_values:
            if target_value.kind != CONTAINER_KIND:
                continue
            missing_keys = self.container_maybe_missing_keys[target_value.name]
            before = len(missing_keys)
            missing_keys.update(normalized_keys)
            changed = changed or len(missing_keys) != before
        if changed:
            for target_value in target_values:
                if target_value.kind != CONTAINER_KIND:
                    continue
                for key_name in normalized_keys:
                    self._note_container_state_changed(target_value.name, key_name)

    def _clear_container_key_maybe_missing(
        self,
        target_values: Iterable[AbstractValue],
        key_names: Set[str],
    ) -> None:
        # This is a flow-insensitive may-analysis.  Once a key may be missing,
        # a write on another path cannot prove that it is always present.
        # Keeping the flag monotone also prevents delete/write cycles from
        # oscillating the global heap state.
        return

    def _container_key_maybe_missing(
        self,
        container_name: str,
        key_names: Set[str],
    ) -> bool:
        missing_keys = self.container_maybe_missing_keys.get(container_name, set())
        if not key_names:
            return bool(missing_keys)
        return "*" in missing_keys or any(key_name in missing_keys for key_name in key_names)

    def _mark_attribute_maybe_missing(
        self,
        target_values: Iterable[AbstractValue],
        attr_names: Set[str],
    ) -> None:
        for target_value in target_values:
            if target_value.kind == INSTANCE_KIND:
                missing_fields = self.instance_maybe_missing_fields[target_value.name]
                for attr_name in attr_names:
                    if attr_name in missing_fields:
                        continue
                    missing_fields.add(attr_name)
                    self._maybe_missing_attr_names.add(attr_name)
                    if self._active_changed_instance_fields is not None:
                        self._active_changed_instance_fields.add((target_value.name, attr_name))
            elif target_value.kind == CLASS_KIND:
                missing_fields = self.class_maybe_missing_fields[target_value.name]
                for attr_name in attr_names:
                    if attr_name in missing_fields:
                        continue
                    missing_fields.add(attr_name)
                    self._maybe_missing_attr_names.add(attr_name)
                    if self._active_changed_class_fields is not None:
                        self._active_changed_class_fields.add((target_value.name, attr_name))

    def _clear_attribute_maybe_missing(
        self,
        target_values: Iterable[AbstractValue],
        attr_names: Set[str],
    ) -> None:
        for target_value in target_values:
            if target_value.kind == INSTANCE_KIND:
                missing_fields = self.instance_maybe_missing_fields.get(target_value.name)
                if not missing_fields:
                    continue
                for attr_name in attr_names:
                    missing_fields.discard(attr_name)
            elif target_value.kind == CLASS_KIND:
                missing_fields = self.class_maybe_missing_fields.get(target_value.name)
                if not missing_fields:
                    continue
                for attr_name in attr_names:
                    missing_fields.discard(attr_name)

    def _attribute_maybe_missing(
        self,
        target_values: Iterable[AbstractValue],
        attr_name: str,
    ) -> bool:
        if attr_name not in self._maybe_missing_attr_names:
            return False
        for target_value in target_values:
            if target_value.kind == INSTANCE_KIND:
                instance_name = target_value.name
                if attr_name in self.instance_maybe_missing_fields.get(instance_name, set()):
                    return True
                for klass in self._class_lookup_order(instance_class_name(target_value)):
                    if attr_name in self.instance_maybe_missing_fields.get(klass, set()):
                        return True
                    if attr_name in self.class_maybe_missing_fields.get(klass, set()):
                        return True
            elif target_value.kind == CLASS_KIND:
                for klass in self._class_lookup_order(target_value.name):
                    if attr_name in self.class_maybe_missing_fields.get(klass, set()):
                        return True
        return False

    def _has_definite_static_attribute(
        self,
        value: AbstractValue,
        attr_name: str,
    ) -> bool:
        """Return whether *value* statically defines *attr_name* via class definitions."""
        if value.kind not in (INSTANCE_KIND, CLASS_KIND):
            return False
        if self._attribute_maybe_missing((value,), attr_name):
            return False
        class_name = instance_class_name(value) if value.kind == INSTANCE_KIND else value.name
        if class_name not in self.classes or self._uses_conservative_dispatch(class_name):
            return False
        if value.kind == CLASS_KIND and f"{class_name}.{attr_name}" in self.classes:
            return True
        for klass in self._class_lookup_order(class_name):
            class_info = self.classes.get(klass)
            if class_info is not None and attr_name in class_info.methods:
                return True
        return False

    def _assign_target(
        self,
        scope: ScopeInfo,
        target: ast.AST,
        values: Set[AbstractValue],
        env: Dict[str, Set[AbstractValue]],
        weak: bool = False,
        global_writes: Optional[Dict[str, Set[AbstractValue]]] = None,
        nonlocal_writes: Optional[Dict[str, Set[AbstractValue]]] = None,
        changed_instance_fields: Optional[Set[Tuple[str, str]]] = None,
        changed_class_fields: Optional[Set[Tuple[str, str]]] = None,
        scope_context: Optional[ContextKey] = None,
        callees: Optional[Set[str]] = None,
        input_changed_scope_contexts: Optional[Set[Tuple[str, ContextKey]]] = None,
    ) -> bool:
        """
        Assign abstract values into a target (name, destructuring, attr, subscript).

        Returns `True` when heap-like field/container state changed.
        """
        if not values:
            if (
                isinstance(target, ast.Name)
                and target.id not in scope.global_names
                and target.id not in scope.nonlocal_names
            ):
                env.setdefault(target.id, set())
            return False

        if isinstance(target, ast.Name):
            if target.id in scope.global_names:
                self._merge_value_set(
                    env.setdefault(target.id, set()),
                    set(values),
                    preserve_callables=True,
                )
                if global_writes is not None:
                    self._merge_value_set(
                        global_writes.setdefault(target.id, set()),
                        set(values),
                        preserve_callables=True,
                    )
                return False
            if target.id in scope.nonlocal_names:
                self._merge_value_set(
                    env.setdefault(target.id, set()),
                    set(values),
                    preserve_callables=True,
                )
                if nonlocal_writes is not None:
                    self._merge_value_set(
                        nonlocal_writes.setdefault(target.id, set()),
                        set(values),
                        preserve_callables=True,
                    )
                self._propagate_nonlocal_write(target.id, set(values))
                return False
            self._merge_value_set(
                env.setdefault(target.id, set()),
                set(values),
                preserve_callables=True,
            )
            return False

        if isinstance(target, (ast.Tuple, ast.List)):
            starred_indices = [
                index for index, elt in enumerate(target.elts) if isinstance(elt, ast.Starred)
            ]
            indexed_values: Dict[int, Set[AbstractValue]] = {}
            for value in values:
                if value.kind != CONTAINER_KIND:
                    continue
                self._register_container_read(value.name)
                key_map = self.container_key_values.get(value.name, {})
                for key_name, key_values in key_map.items():
                    if not key_name.startswith("#"):
                        continue
                    try:
                        key_index = int(key_name[1:])
                    except ValueError:
                        continue
                    self._merge_value_set(
                        indexed_values.setdefault(key_index, set()),
                        set(key_values),
                        preserve_callables=True,
                    )

            if len(starred_indices) <= 1 and indexed_values:
                changed = False
                max_index = max(indexed_values)
                sequence_len = max_index + 1
                star_index = starred_indices[0] if starred_indices else None
                prefix_len = star_index if star_index is not None else len(target.elts)
                suffix_len = len(target.elts) - star_index - 1 if star_index is not None else 0
                for elt_index, elt in enumerate(target.elts):
                    if isinstance(elt, ast.Starred):
                        start = prefix_len
                        end = max(start, sequence_len - suffix_len)
                        star_container_name = (
                            f"unpack:{scope.name}@{getattr(elt, 'lineno', -1)}:"
                            f"{getattr(elt, 'col_offset', -1)}:{start}:{end}"
                        )
                        star_container = make_container(star_container_name)
                        for src_index in range(start, end):
                            src_values = indexed_values.get(src_index, set())
                            if not src_values:
                                continue
                            if self._merge_value_set(
                                self.container_elements[star_container.name],
                                src_values,
                                preserve_callables=True,
                            ):
                                self._note_container_state_changed(star_container.name, "*")
                            star_key = f"#{src_index - start}"
                            if self._merge_value_set(
                                self.container_key_values[star_container.name][star_key],
                                src_values,
                                preserve_callables=True,
                            ):
                                self._note_container_state_changed(star_container.name, star_key)
                        assign_values = (
                            {star_container}
                            if self.container_elements.get(star_container.name)
                            else {UNKNOWN_VALUE}
                        )
                        changed = (
                            self._assign_target(
                                scope,
                                elt.value,
                                assign_values,
                                env,
                                weak=weak,
                                global_writes=global_writes,
                                nonlocal_writes=nonlocal_writes,
                                changed_instance_fields=changed_instance_fields,
                                changed_class_fields=changed_class_fields,
                                scope_context=scope_context,
                                callees=callees,
                                input_changed_scope_contexts=input_changed_scope_contexts,
                            )
                            or changed
                        )
                        continue

                    if star_index is None or elt_index < star_index:
                        src_index = elt_index
                    else:
                        src_index = sequence_len - (len(target.elts) - elt_index)
                    assign_values = indexed_values.get(src_index, set()) or {UNKNOWN_VALUE}
                    changed = (
                        self._assign_target(
                            scope,
                            elt,
                            assign_values,
                            env,
                            weak=weak,
                            global_writes=global_writes,
                            nonlocal_writes=nonlocal_writes,
                            changed_instance_fields=changed_instance_fields,
                            changed_class_fields=changed_class_fields,
                            scope_context=scope_context,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                        )
                        or changed
                    )
                return changed

            changed = False
            item_values = self._iterable_members(values) or {UNKNOWN_VALUE}
            for elt in target.elts:
                changed = (
                    self._assign_target(
                        scope,
                        elt,
                        item_values,
                        env,
                        weak=weak,
                        global_writes=global_writes,
                        nonlocal_writes=nonlocal_writes,
                        changed_instance_fields=changed_instance_fields,
                        changed_class_fields=changed_class_fields,
                        scope_context=scope_context,
                        callees=callees,
                        input_changed_scope_contexts=input_changed_scope_contexts,
                    )
                    or changed
                )
            return changed

        if isinstance(target, ast.Attribute):
            if isinstance(target.value, ast.Name):
                base_name = target.value.id
                if scope.method_self_param and base_name == scope.method_self_param:
                    receiver_instances = {
                        value.name
                        for value in env.get(base_name, set())
                        if value.kind == INSTANCE_KIND
                    }
                    if receiver_instances:
                        changed = False
                        is_hook = target.attr in ("__getattribute__", "__getattr__")
                        for receiver_instance in receiver_instances:
                            current = self.instance_fields[receiver_instance][target.attr]
                            did_change = self._merge_value_set(
                                current, set(values), preserve_callables=True
                            )
                            changed = changed or did_change
                            if did_change:
                                if is_hook:
                                    self._written_hook_owners[target.attr].add(receiver_instance)
                                if changed_instance_fields is not None:
                                    changed_instance_fields.add((receiver_instance, target.attr))
                        return changed
                    owner = self._owner_class_for_scope(scope.name)
                    if owner:
                        current = self.instance_fields[owner][target.attr]
                        changed = self._merge_value_set(
                            current, set(values), preserve_callables=True
                        )
                        if changed:
                            if target.attr in ("__getattribute__", "__getattr__"):
                                self._written_hook_owners[target.attr].add(owner)
                            if changed_instance_fields is not None:
                                changed_instance_fields.add((owner, target.attr))
                        return changed
                if scope.method_cls_param and base_name == scope.method_cls_param:
                    receiver_classes = {
                        value.name
                        for value in env.get(base_name, set())
                        if value.kind == CLASS_KIND
                    }
                    if receiver_classes:
                        changed = False
                        is_hook = target.attr in ("__getattribute__", "__getattr__")
                        for receiver_class in receiver_classes:
                            current = self.class_fields[receiver_class][target.attr]
                            did_change = self._merge_value_set(
                                current, set(values), preserve_callables=True
                            )
                            changed = changed or did_change
                            if did_change:
                                if is_hook:
                                    self._written_hook_owners[target.attr].add(receiver_class)
                                if changed_class_fields is not None:
                                    changed_class_fields.add((receiver_class, target.attr))
                        return changed
                    owner = self._owner_class_for_scope(scope.name)
                    if owner:
                        current = self.class_fields[owner][target.attr]
                        changed = self._merge_value_set(
                            current, set(values), preserve_callables=True
                        )
                        if changed:
                            if target.attr in ("__getattribute__", "__getattr__"):
                                self._written_hook_owners[target.attr].add(owner)
                            if changed_class_fields is not None:
                                changed_class_fields.add((owner, target.attr))
                        return changed
                base_values = env.get(base_name, set())
            elif (
                scope_context is not None
                and callees is not None
                and input_changed_scope_contexts is not None
            ):
                base_values = self._eval_expr(
                    scope,
                    scope_context,
                    target.value,
                    env,
                    callees,
                    input_changed_scope_contexts,
                )
            else:
                return False
            class_values = {v.name for v in base_values if v.kind == CLASS_KIND}
            instance_values = {v.name for v in base_values if v.kind == INSTANCE_KIND}
            changed = False
            is_hook = target.attr in ("__getattribute__", "__getattr__")
            for class_name in class_values:
                current = self.class_fields[class_name][target.attr]
                did_change = self._merge_value_set(current, set(values), preserve_callables=True)
                changed = changed or did_change
                if did_change:
                    if is_hook:
                        self._written_hook_owners[target.attr].add(class_name)
                    if changed_class_fields is not None:
                        changed_class_fields.add((class_name, target.attr))
            for instance_or_class_name in instance_values:
                current = self.instance_fields[instance_or_class_name][target.attr]
                did_change = self._merge_value_set(current, set(values), preserve_callables=True)
                changed = changed or did_change
                if did_change:
                    if is_hook:
                        self._written_hook_owners[target.attr].add(instance_or_class_name)
                    if changed_instance_fields is not None:
                        changed_instance_fields.add((instance_or_class_name, target.attr))
            return changed

        if isinstance(target, ast.Subscript):
            base_values: Set[AbstractValue] = set()
            if isinstance(target.value, ast.Name):
                base_values = set(env.get(target.value.id, set()))
            elif (
                scope_context is not None
                and callees is not None
                and input_changed_scope_contexts is not None
            ):
                base_values = self._eval_expr(
                    scope,
                    scope_context,
                    target.value,
                    env,
                    callees,
                    input_changed_scope_contexts,
                )
            elif isinstance(target.value, ast.Subscript) and isinstance(
                target.value.value, ast.Name
            ):
                parent_values = set(env.get(target.value.value.id, set()))
                parent_keys = self._subscript_keys(target.value)
                for parent_value in parent_values:
                    if parent_value.kind != CONTAINER_KIND:
                        continue
                    self._register_container_read(parent_value.name, parent_keys)
                    parent_key_map = self.container_key_values.get(parent_value.name, {})
                    nested_values: Set[AbstractValue] = set()
                    if parent_keys:
                        for key_name in parent_keys:
                            nested_values.update(parent_key_map.get(key_name, set()))
                    else:
                        self._register_container_read(parent_value.name)
                        nested_values.update(self.container_elements.get(parent_value.name, set()))
                    base_values.update(
                        value for value in nested_values if value.kind == CONTAINER_KIND
                    )
            key_names = set(self._subscript_keys(target))
            if (
                scope_context is not None
                and callees is not None
                and input_changed_scope_contexts is not None
            ):
                slice_values = self._eval_expr(
                    scope,
                    scope_context,
                    target.slice,
                    env,
                    callees,
                    input_changed_scope_contexts,
                )
                key_names.update(self._string_constants(slice_values))
            changed = False
            for base_value in base_values:
                if base_value.kind != CONTAINER_KIND:
                    continue
                current = self.container_elements[base_value.name]
                container_elements_changed = self._merge_value_set(
                    current, set(values), preserve_callables=True
                )
                changed = container_elements_changed or changed
                if container_elements_changed:
                    self._note_container_state_changed(base_value.name, "*")
                for key_name in key_names:
                    keyed_current = self.container_key_values[base_value.name][key_name]
                    key_changed = self._merge_value_set(
                        keyed_current, set(values), preserve_callables=True
                    )
                    changed = key_changed or changed
                    if key_changed:
                        self._note_container_state_changed(base_value.name, key_name)
            if key_names:
                self._clear_container_key_maybe_missing(base_values, key_names)
            return changed

        return False

    def _uses_conservative_dispatch(self, class_name: str) -> bool:
        """Whether attribute/call dispatch should explore all candidate bases."""
        return class_name in self._invalid_mro_classes or class_name in self._uncertain_mro_classes

    def _class_lookup_order(self, class_name: str) -> Tuple[str, ...]:
        """
        Return class lookup order.

        Uses C3 MRO when available; falls back to conservative BFS order for
        classes with invalid/inconsistent or polymorphic/uncertain MROs.
        """
        if self._uses_conservative_dispatch(class_name):
            return self._conservative_mro(class_name)
        return self._mro(class_name)

    def _lookup_name(
        self,
        module_name: str,
        name: str,
        env: Mapping[str, Set[AbstractValue]],
    ) -> Set[AbstractValue]:
        """Resolve symbol from environment or builtin callable namespace."""
        self._register_module_dependency(module_name)
        if name in env:
            return set(env[name])
        if name in self._builtin_callable_names:
            return {make_func(f"<builtin>.{name}")}
        return set()

    def _descriptor_bind_values(
        self,
        values: Iterable[AbstractValue],
        owner_class: Optional[str],
        instance_class: Optional[str],
    ) -> Set[AbstractValue]:
        """Apply descriptor `__get__`-style binding to attribute values."""
        out: Set[AbstractValue] = set()
        for value in values:
            if value.kind == FUNC_KIND:
                if instance_class is not None:
                    out.add(make_bound_method(value.name, instance_class))
                else:
                    out.add(value)
                continue

            if value.kind == INSTANCE_KIND:
                descriptor_class, _descriptor_alloc = parse_instance_name(value.name)
                descriptor_mro = self._mro(descriptor_class)
                for descriptor_class in descriptor_mro:
                    descriptor_info = self.classes.get(descriptor_class)
                    if not descriptor_info:
                        continue
                    get_method = descriptor_info.methods.get("__get__")
                    if not get_method:
                        continue
                    if instance_class is not None:
                        out.add(make_bound_method(get_method, value.name))
                    else:
                        out.add(make_bound_class_method(get_method, value.name))
                    break
                out.add(value)
                continue

            out.add(value)
        return out

    def _typeinfo_member_values(
        self,
        class_order: Tuple[str, ...],
        attr_name: str,
        bridge,
    ) -> Tuple[AbstractValue, ...]:
        scanned = self._typeinfo_scanned_module_count
        cache = self._typeinfo_member_cache
        classes_map = self.classes
        for klass in class_order:
            if klass not in classes_map:
                continue
            cache_key = (klass, attr_name, scanned)
            cached = cache.get(cache_key)
            if cached is None:
                fact = bridge.member_type(klass, attr_name)
                if fact is None:
                    cached = ()
                else:
                    klass_module = klass.rpartition(".")[0] or None
                    matched_classes = self._resolve_typeinfo_class_names(
                        fact.type_names,
                        module_name=klass_module,
                    )
                    cached = tuple(make_instance(cls_name) for cls_name in matched_classes)
                cache[cache_key] = cached
            if cached:
                return cached
        return ()

    def _resolve_attr_hook(
        self, base_values: Iterable[AbstractValue], hook_name: str
    ) -> Set[AbstractValue]:
        """Fast cached resolver for ``__getattribute__`` and ``__getattr__`` hooks on instances."""
        out: Set[AbstractValue] = set()
        seen_instance_classes: Set[str] = set()
        written_owners = self._written_hook_owners.get(hook_name)
        active_ctx = self._active_scope_context
        reg_set = self._hook_deps_registered[active_ctx] if active_ctx is not None else None
        hook_cache = self._hook_mro_cache
        classes_map = self.classes
        use_typeinfo = self.options.use_typeinfo_facts and self.options.use_type_hints
        bridge_fetched = False
        bridge = None

        for base_value in base_values:
            if base_value.kind != INSTANCE_KIND:
                continue
            base_instance_name = base_value.name
            base_class_name = instance_class_name(base_value)
            entry = hook_cache.get((base_class_name, hook_name))
            if entry is None:
                class_order = self._class_lookup_order(base_class_name)
                stop_after_first = not self._uses_conservative_dispatch(base_class_name)
                bound_methods: List[str] = []
                static_funcs: List[str] = []
                class_methods: List[Tuple[str, str]] = []
                external_funcs: List[str] = []
                method_found = False
                for klass in class_order:
                    class_info = classes_map.get(klass)
                    if not method_found and class_info and hook_name in class_info.methods:
                        method_name = class_info.methods[hook_name]
                        if hook_name in class_info.static_methods:
                            static_funcs.append(method_name)
                        elif hook_name in class_info.class_methods:
                            class_methods.append((method_name, base_class_name))
                        else:
                            bound_methods.append(method_name)
                        if stop_after_first:
                            method_found = True
                    elif class_info is None and "." in klass and not method_found:
                        external_funcs.append(f"{klass}.{hook_name}")
                entry = (
                    class_order,
                    tuple(bound_methods),
                    tuple(static_funcs),
                    tuple(class_methods),
                    tuple(external_funcs),
                )
                hook_cache[(base_class_name, hook_name)] = entry

            class_order, bound_methods, static_funcs, class_methods, external_funcs = entry
            first_for_class = base_class_name not in seen_instance_classes
            if first_for_class:
                seen_instance_classes.add(base_class_name)
                for fn in static_funcs:
                    out.add(make_func(fn))
                for fn, cls_name in class_methods:
                    out.add(make_bound_class_method(fn, cls_name))
                if reg_set is None or (base_class_name, hook_name) not in reg_set:
                    if reg_set is not None:
                        reg_set.add((base_class_name, hook_name))
                    for klass in class_order:
                        self._register_instance_field_dependency(klass, hook_name)
                        self._register_class_field_dependency(klass, hook_name)

            for fn in external_funcs:
                out.add(make_func(fn))
            for fn in bound_methods:
                out.add(make_bound_method(fn, base_instance_name))

            if reg_set is None or (base_instance_name, hook_name) not in reg_set:
                if reg_set is not None:
                    reg_set.add((base_instance_name, hook_name))
                self._register_instance_field_dependency(base_instance_name, hook_name)

            if written_owners:
                if base_instance_name in written_owners:
                    vals = self.instance_fields.get(base_instance_name, {}).get(hook_name)
                    if vals:
                        out.update(vals)
                for klass in class_order:
                    if klass not in written_owners:
                        continue
                    vals = self.instance_fields.get(klass, {}).get(hook_name)
                    if vals:
                        out.update(vals)
                    class_attr_values = self.class_fields.get(klass, {}).get(hook_name)
                    if class_attr_values:
                        out.update(
                            self._descriptor_bind_values(
                                class_attr_values,
                                owner_class=klass,
                                instance_class=base_instance_name,
                            )
                        )

            if not out and use_typeinfo:
                if not bridge_fetched:
                    bridge = self._get_typeinfo_bridge()
                    bridge_fetched = True
                if bridge is not None:
                    vals = self._typeinfo_member_values(class_order, hook_name, bridge)
                    if vals:
                        out.update(vals)

        return out

    def _resolve_attribute(
        self, base_values: Iterable[AbstractValue], attr_name: str
    ) -> Set[AbstractValue]:
        """
        Resolve attribute access over modules/classes/instances/containers.

        Also records dependency edges so future field/module updates can requeue
        impacted scopes.
        """
        out: Set[AbstractValue] = set()
        seen_instance_classes: Set[str] = set()
        seen_klass_deps: Set[str] = set()
        bridge_fetched = False
        bridge = None
        classes_map = self.classes
        inst_fields_map = self.instance_fields
        cls_fields_map = self.class_fields
        use_typeinfo = self.options.use_typeinfo_facts and self.options.use_type_hints

        for base_value in base_values:
            kind = base_value.kind
            if kind == STRING_KIND:
                if attr_name in _PYSTR_METHODS:
                    out.add(make_func(f"<**PyStr**>.{attr_name}"))
                continue

            if kind == MODULE_KIND:
                self._register_module_dependency(base_value.name)
                module_bindings = self.module_bindings.get(base_value.name)
                if module_bindings and attr_name in module_bindings:
                    out.update(module_bindings[attr_name])
                elif base_value.name not in self.modules:
                    out.add(make_func(f"{base_value.name}.{attr_name}"))

            elif kind == CLASS_KIND:
                class_order = self._class_lookup_order(base_value.name)
                stop_after_first = not self._uses_conservative_dispatch(base_value.name)
                found_method = False
                for klass in class_order:
                    if not found_method:
                        class_info = classes_map.get(klass)
                        if class_info and attr_name in class_info.methods:
                            method_name = class_info.methods[attr_name]
                            if attr_name in class_info.static_methods:
                                out.add(make_func(method_name))
                            elif attr_name in class_info.class_methods:
                                out.add(make_bound_class_method(method_name, base_value.name))
                            else:
                                out.add(make_bound_method(method_name, base_value.name))
                            if stop_after_first:
                                found_method = True
                    self._register_class_field_dependency(klass, attr_name)
                    klass_cls = cls_fields_map.get(klass)
                    if klass_cls:
                        class_attr_values = klass_cls.get(attr_name)
                        if class_attr_values:
                            out.update(
                                self._descriptor_bind_values(
                                    class_attr_values,
                                    owner_class=base_value.name,
                                    instance_class=None,
                                )
                            )
                nested_class = f"{base_value.name}.{attr_name}"
                if nested_class in classes_map:
                    out.add(make_class(nested_class))

            elif kind == INSTANCE_KIND:
                base_instance_name = base_value.name
                base_class_name = instance_class_name(base_value)
                class_order = self._class_lookup_order(base_class_name)
                stop_after_first = not self._uses_conservative_dispatch(base_class_name)
                first_for_class = base_class_name not in seen_instance_classes
                if first_for_class:
                    seen_instance_classes.add(base_class_name)
                self._register_instance_field_dependency(base_instance_name, attr_name)
                inst_attrs = inst_fields_map.get(base_instance_name)
                if inst_attrs:
                    vals = inst_attrs.get(attr_name)
                    if vals:
                        out.update(vals)
                found_method = False
                for klass in class_order:
                    class_info = classes_map.get(klass)
                    if not found_method:
                        if class_info and attr_name in class_info.methods:
                            method_name = class_info.methods[attr_name]
                            if attr_name in class_info.static_methods:
                                if first_for_class:
                                    out.add(make_func(method_name))
                            elif attr_name in class_info.class_methods:
                                if first_for_class:
                                    out.add(make_bound_class_method(method_name, base_class_name))
                            else:
                                out.add(make_bound_method(method_name, base_instance_name))
                            if stop_after_first:
                                found_method = True
                        elif class_info is None and "." in klass:
                            out.add(make_func(f"{klass}.{attr_name}"))
                    if klass not in seen_klass_deps:
                        seen_klass_deps.add(klass)
                        self._register_instance_field_dependency(klass, attr_name)
                        self._register_class_field_dependency(klass, attr_name)
                        klass_inst_attrs = inst_fields_map.get(klass)
                        if klass_inst_attrs:
                            vals = klass_inst_attrs.get(attr_name)
                            if vals:
                                out.update(vals)
                    klass_cls_attrs = cls_fields_map.get(klass)
                    if klass_cls_attrs:
                        class_attr_values = klass_cls_attrs.get(attr_name)
                        if class_attr_values:
                            out.update(
                                self._descriptor_bind_values(
                                    class_attr_values,
                                    owner_class=klass,
                                    instance_class=base_instance_name,
                                )
                            )
                if not out and base_class_name.startswith("dict:"):
                    fn = _PYDICT_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)
                if base_class_name == "collections.deque":
                    fn = _PYDEQUE_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)
                if not out and use_typeinfo:
                    if not bridge_fetched:
                        bridge = self._get_typeinfo_bridge()
                        bridge_fetched = True
                    if bridge is not None:
                        vals = self._typeinfo_member_values(class_order, attr_name, bridge)
                        if vals:
                            out.update(vals)

            elif kind == CONTAINER_KIND:
                name = base_value.name
                if name.startswith("dict:"):
                    fn = _PYDICT_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)
                container_kind = name.split(":", 1)[0].lower()
                if container_kind in {"list", "listcomp", "tuple"}:
                    fn = _PYLIST_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)
                elif container_kind == "set":
                    fn = _PYSET_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)
                elif container_kind == "deque":
                    fn = _PYDEQUE_METHOD_FUNCS.get(attr_name)
                    if fn is not None:
                        out.add(fn)

        return out

    def _owner_class_for_scope(self, scope_name: str) -> Optional[str]:
        function_info = self.functions.get(scope_name)
        if not function_info:
            return None
        return function_info.owner_class

    def _mro(self, class_name: str, active: Optional[Set[str]] = None) -> Tuple[str, ...]:
        """Compute and cache class MRO (C3) with conservative fallback on failure."""
        cached = self._mro_cache.get(class_name)
        if cached is not None:
            return cached

        class_info = self.classes.get(class_name)
        if not class_info:
            res = (class_name,)
            self._mro_cache[class_name] = res
            return res

        if any(len(names) > 1 for names in self._class_base_candidates.get(class_name, ())):
            # Alternatives at one base expression are not simultaneous bases.
            # Keep conservative dispatch without claiming the program's C3 is invalid.
            self._uncertain_mro_classes.add(class_name)
            return self._conservative_mro(class_name)

        if active is None:
            active = set()
        if class_name in active:
            cyclic_classes = active | {class_name}
            newly_invalid = cyclic_classes - self._invalid_mro_classes
            self._invalid_mro_classes.update(cyclic_classes)
            if newly_invalid:
                warnings.warn(
                    (
                        f"Inconsistent MRO detected for {class_name}; "
                        "falling back to conservative attribute dispatch."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
            return self._conservative_mro(class_name)

        active.add(class_name)
        try:
            base_mros = [self._mro(base, active) for base in class_info.bases]
        finally:
            active.remove(class_name)

        if any(base in self._uncertain_mro_classes for base in class_info.bases):
            self._uncertain_mro_classes.add(class_name)
            return self._conservative_mro(class_name)

        if class_name in self._invalid_mro_classes:
            return self._conservative_mro(class_name)

        merge_input = [list(seq) for seq in base_mros]
        merge_input.append(list(class_info.bases))

        merged = self._c3_merge(merge_input)
        if merged is None:
            self._invalid_mro_classes.add(class_name)
            warnings.warn(
                (
                    f"Inconsistent MRO detected for {class_name}; "
                    "falling back to conservative attribute dispatch."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            return self._conservative_mro(class_name)
        res = (class_name, *merged)
        self._mro_cache[class_name] = res
        return res

    def _conservative_mro(self, class_name: str) -> Tuple[str, ...]:
        """Return a cycle-safe breadth-first class lookup order."""
        cached = self._mro_cache.get(class_name)
        if cached is not None:
            return cached

        linearized: List[str] = []
        seen: Set[str] = set()
        queue = deque((class_name,))
        while queue:
            current = queue.popleft()
            if current in seen:
                continue
            seen.add(current)
            linearized.append(current)
            class_info = self.classes.get(current)
            if class_info:
                queue.extend(class_info.bases)

        res = tuple(linearized)
        self._mro_cache[class_name] = res
        return res

    def _c3_merge(self, sequences: List[List[str]]) -> Optional[List[str]]:
        """C3 merge step used by `_mro`; returns None when constraints conflict."""
        result: List[str] = []
        pending = [list(seq) for seq in sequences if seq]

        while pending:
            candidate: Optional[str] = None
            for seq in pending:
                head = seq[0]
                if any(head in other[1:] for other in pending):
                    continue
                candidate = head
                break

            if candidate is None:
                return None

            result.append(candidate)
            next_pending: List[List[str]] = []
            for seq in pending:
                filtered = [name for name in seq if name != candidate]
                if filtered:
                    next_pending.append(filtered)
            pending = next_pending

        return result
