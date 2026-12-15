"""Runtime type, annotation, protocol, and dispatch semantics (AST-free)."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Mapping, Optional, Set, Tuple

from .model import (
    AbstractValue,
    BOUND_CLASS_METHOD_KIND,
    BOUND_METHOD_KIND,
    CLASS_KIND,
    FUNC_KIND,
    INSTANCE_KIND,
    NONE_KIND,
    NONE_VALUE,
    PARTIAL_KIND,
    STRING_KIND,
    UNKNOWN_KIND,
    instance_class_name,
    make_class,
    make_string,
)


@lru_cache(maxsize=2048)
def _parse_annotation_cached(
    text: str,
    aliases_items: Tuple[Tuple[str, str], ...] = (),
):
    """Cache normalized annotation syntax trees keyed by annotation string and aliases."""
    from pyflow.language.annotations import parse_annotation_str

    return parse_annotation_str(
        text,
        aliases=dict(aliases_items) if aliases_items else None,
    )


def _unquote_annotation_text(text: str) -> str:
    stripped = text.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1].strip()
    return stripped


_BUILTIN_OR_TYPING_SKIP_BRIDGE = frozenset(
    {
        "Any",
        "BaseException",
        "Callable",
        "ClassVar",
        "Dict",
        "Exception",
        "Final",
        "FrozenSet",
        "Iterable",
        "Iterator",
        "List",
        "Literal",
        "Mapping",
        "Never",
        "NoReturn",
        "None",
        "Optional",
        "Self",
        "Sequence",
        "Set",
        "Tuple",
        "Union",
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "range",
        "set",
        "slice",
        "str",
        "tuple",
        "type",
    }
)
_TYPING_MOD_PREFIXES = ("builtins.", "typing.", "typing_extensions.", "collections.abc.")
_STD_TYPING_MODULES = frozenset({"builtins", "typing", "typing_extensions", "collections.abc"})
_TYPE_GUARD_NAMES = frozenset(
    {
        "TypeGuard",
        "typing.TypeGuard",
        "typing_extensions.TypeGuard",
        "TypeIs",
        "typing.TypeIs",
        "typing_extensions.TypeIs",
    }
)


class _TypeAnalysisMixin:
    """Type-expression, protocol, and registration resolution."""

    _registry_like_names = {"register", "route", "callback", "on"}

    def _annotation_aliases(self, module_name: str) -> Dict[str, str]:
        """Extract simple module-import aliases (e.g. ``t -> typing``) for annotation parsing."""
        bindings = self.module_bindings.get(module_name)
        if not bindings:
            return {}
        cache = self._annotation_aliases_cache
        bindings_id = id(bindings)
        bindings_len = len(bindings)
        stamp = self._global_module_stamp
        cached = cache.get(module_name)
        if (
            cached is not None
            and cached[0] == bindings_id
            and cached[1] == bindings_len
            and cached[2] == stamp
        ):
            return cached[3]
        aliases: Dict[str, str] = {}
        for name, values in bindings.items():
            if len(values) == 1:
                val = next(iter(values))
                if val.kind == "module" and val.name in {
                    "typing",
                    "typing_extensions",
                    "collections.abc",
                    "builtins",
                }:
                    aliases[name] = val.name
        cache[module_name] = (bindings_id, bindings_len, stamp, aliases)
        return aliases

    def _is_unshadowed_builtin_type_name(
        self,
        raw_name: str,
        module_name: str,
        module_bindings: Mapping[str, Set[AbstractValue]],
        lookup_env: Mapping[str, Set[AbstractValue]],
    ) -> bool:
        name = raw_name.strip()
        for prefix in _TYPING_MOD_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        if name not in _BUILTIN_OR_TYPING_SKIP_BRIDGE:
            return False
        head = raw_name.strip().split(".", 1)[0]
        for env in (lookup_env, module_bindings):
            vals = env.get(head)
            if vals:
                if "." in raw_name and all(
                    v.kind == "module" and v.name in _STD_TYPING_MODULES for v in vals
                ):
                    continue
                return False
        return f"{module_name}.{head}" not in self.classes

    def _annotation_may_use_bridge(
        self,
        ann,
        module_name: str,
        module_bindings: Mapping[str, Set[AbstractValue]],
        lookup_env: Mapping[str, Set[AbstractValue]],
    ) -> bool:
        from pyflow.language.annotations import (
            CallableAnnotation,
            EllipsisAnnotation,
            GenericAnnotation,
            LiteralAnnotation,
            NameAnnotation,
            NoneAnnotation,
            TypeObjectAnnotation,
            UnionAnnotation,
            UnpackedAnnotation,
            WrappedAnnotation,
        )

        if ann is None or isinstance(
            ann, (NoneAnnotation, EllipsisAnnotation, LiteralAnnotation, CallableAnnotation)
        ):
            return False
        if isinstance(ann, (WrappedAnnotation, UnpackedAnnotation, TypeObjectAnnotation)):
            return self._annotation_may_use_bridge(
                ann.inner, module_name, module_bindings, lookup_env
            )
        if isinstance(ann, UnionAnnotation):
            return any(
                self._annotation_may_use_bridge(item, module_name, module_bindings, lookup_env)
                for item in ann.items
            )
        if isinstance(ann, NameAnnotation):
            return not self._is_unshadowed_builtin_type_name(
                ann.name, module_name, module_bindings, lookup_env
            )
        if isinstance(ann, GenericAnnotation):
            return not self._is_unshadowed_builtin_type_name(
                ann.base, module_name, module_bindings, lookup_env
            )
        return True

    def _resolve_annotation_via_bridge(
        self,
        module_name: str,
        annotation_text: str,
    ) -> Set[AbstractValue]:
        bridge = self._get_typeinfo_bridge() if module_name in self.modules else None
        if bridge is None or not annotation_text:
            return set()
        fact = bridge.resolve_type_expression(module_name, annotation_text)
        if fact is None:
            return set()
        matched_classes = self._resolve_typeinfo_class_names(
            fact.type_names,
            module_name=module_name,
        )
        if not matched_classes:
            return set()
        out = {make_class(cls_name) for cls_name in matched_classes}
        if fact.is_optional:
            out.add(NONE_VALUE)
        return out

    def _annotation_element_values_text(
        self,
        annotation_text: Optional[str],
        module_name: str,
    ) -> Set[AbstractValue]:
        """Type values named by type arguments of a subscripted annotation string."""
        if not annotation_text:
            return set()
        from pyflow.language.annotations import extract_element_annotations

        aliases = self._annotation_aliases(module_name)
        aliases_key = tuple(sorted(aliases.items())) if aliases else ()
        parsed = _parse_annotation_cached(annotation_text, aliases_key)
        elem_anns = extract_element_annotations(parsed)
        if not elem_anns:
            return set()
        out: Set[AbstractValue] = set()
        for elem in elem_anns:
            out.update(self._resolve_parsed_annotation(elem, module_name))
        return out

    def _annotation_text_is_type_object(
        self,
        annotation_text: Optional[str],
        module_name: str = "",
    ) -> bool:
        if not annotation_text:
            return False
        from pyflow.language.annotations import is_type_object_annotation

        aliases = self._annotation_aliases(module_name) if module_name else {}
        aliases_key = tuple(sorted(aliases.items())) if aliases else ()
        return is_type_object_annotation(_parse_annotation_cached(annotation_text, aliases_key))

    def _resolve_parsed_annotation(
        self,
        ann,
        module_name: str,
        env: Optional[Mapping[str, Set[AbstractValue]]] = None,
    ) -> Set[AbstractValue]:
        from pyflow.language.annotations import (
            GenericAnnotation,
            LiteralAnnotation,
            NameAnnotation,
            NoneAnnotation,
            TypeObjectAnnotation,
            UnionAnnotation,
            UnknownAnnotation,
            unwrap_annotation_wrappers,
        )

        if ann is None:
            return set()
        current = unwrap_annotation_wrappers(ann)
        if isinstance(current, NoneAnnotation):
            return {NONE_VALUE}
        if isinstance(current, UnionAnnotation):
            out: Set[AbstractValue] = set()
            for item in current.items:
                out.update(self._resolve_parsed_annotation(item, module_name, env=env))
            return out
        if isinstance(current, TypeObjectAnnotation):
            if current.inner is None:
                return set()
            return self._resolve_parsed_annotation(current.inner, module_name, env=env)
        if isinstance(current, LiteralAnnotation):
            out = set()
            for val in current.values:
                if val is None:
                    out.add(NONE_VALUE)
                elif isinstance(val, str):
                    out.add(make_string(val))
                elif isinstance(val, int) and not isinstance(val, bool):
                    out.add(make_string(f"#{val}"))
            return out
        if isinstance(current, NameAnnotation):
            module_bindings = self.module_bindings.get(module_name, {})
            lookup_env = env or module_bindings
            resolved = self._eval_expr_text_static(current.name, lookup_env)
            concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
            if concrete:
                return concrete
            if lookup_env is not module_bindings:
                resolved = self._eval_expr_text_static(current.name, module_bindings)
                concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
                if concrete:
                    return concrete
            if self._is_unshadowed_builtin_type_name(
                current.name, module_name, module_bindings, lookup_env
            ):
                return set()
            return self._resolve_annotation_via_bridge(module_name, current.name)
        if isinstance(current, GenericAnnotation):
            module_bindings = self.module_bindings.get(module_name, {})
            lookup_env = env or module_bindings
            resolved = self._eval_expr_text_static(current.base, lookup_env)
            concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
            if concrete:
                return concrete
            if lookup_env is not module_bindings:
                resolved = self._eval_expr_text_static(current.base, module_bindings)
                concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
                if concrete:
                    return concrete
            if self._is_unshadowed_builtin_type_name(
                current.base, module_name, module_bindings, lookup_env
            ):
                return set()
            return self._resolve_annotation_via_bridge(module_name, current.base)
        if isinstance(current, UnknownAnnotation) and current.raw:
            return self._resolve_annotation_via_bridge(module_name, current.raw)
        return set()

    def _resolve_type_expression_text(
        self,
        annotation_text: Optional[str],
        module_name: str,
        env: Optional[Mapping[str, Set[AbstractValue]]] = None,
    ) -> Set[AbstractValue]:
        if not annotation_text:
            return set()
        if env is None:
            stamp = (
                self._global_module_stamp,
                self._mro_epoch,
                self._typeinfo_scanned_module_count,
            )
            cache_key = (module_name, annotation_text)
            cached = self._type_expr_cache.get(cache_key)
            if cached is not None and cached[0] == stamp:
                return cached[1]
        resolved_result = self._resolve_type_expression_text_uncached(
            annotation_text, module_name, env=env
        )
        if env is None:
            stamp = (
                self._global_module_stamp,
                self._mro_epoch,
                self._typeinfo_scanned_module_count,
            )
            self._type_expr_cache[(module_name, annotation_text)] = (stamp, resolved_result)
        return resolved_result

    def _resolve_type_expression_text_uncached(
        self,
        annotation_text: str,
        module_name: str,
        env: Optional[Mapping[str, Set[AbstractValue]]] = None,
    ) -> Set[AbstractValue]:
        from pyflow.language.annotations import (
            GenericAnnotation,
            LiteralAnnotation,
            NameAnnotation,
            NoneAnnotation,
            TypeObjectAnnotation,
            UnionAnnotation,
            WrappedAnnotation,
        )

        aliases = self._annotation_aliases(module_name)
        aliases_key = tuple(sorted(aliases.items())) if aliases else ()
        parsed = _parse_annotation_cached(annotation_text, aliases_key)
        module_bindings = self.module_bindings.get(module_name, {})
        lookup_env = env or module_bindings
        stripped = annotation_text.strip()
        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
            inner_text = _unquote_annotation_text(stripped)
            resolved_str = self._resolve_parsed_annotation(parsed, module_name, env=env)
            if resolved_str:
                return resolved_str
            if not self._annotation_may_use_bridge(
                parsed, module_name, module_bindings, lookup_env
            ):
                return set()
            return self._resolve_annotation_via_bridge(module_name, inner_text)

        if isinstance(
            parsed,
            (
                NoneAnnotation,
                UnionAnnotation,
                TypeObjectAnnotation,
                LiteralAnnotation,
                WrappedAnnotation,
            ),
        ):
            resolved_ann = self._resolve_parsed_annotation(parsed, module_name, env=env)
            if resolved_ann and (
                not isinstance(parsed, UnionAnnotation) or resolved_ann != {NONE_VALUE}
            ):
                return resolved_ann
            if isinstance(parsed, LiteralAnnotation):
                return resolved_ann
            if not self._annotation_may_use_bridge(
                parsed, module_name, module_bindings, lookup_env
            ):
                return resolved_ann
            bridge_vals = self._resolve_annotation_via_bridge(module_name, stripped)
            if bridge_vals:
                return resolved_ann | bridge_vals
            return resolved_ann

        resolved = self._eval_expr_text_static(stripped, lookup_env)
        concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
        if concrete:
            return concrete
        if lookup_env is not module_bindings:
            resolved = self._eval_expr_text_static(stripped, module_bindings)
            concrete = {v for v in resolved if v.kind != UNKNOWN_KIND}
            if concrete:
                return concrete
        if isinstance(parsed, (GenericAnnotation, NameAnnotation)):
            resolved_ann = self._resolve_parsed_annotation(parsed, module_name, env=env)
            if resolved_ann:
                return resolved_ann
        if not self._annotation_may_use_bridge(parsed, module_name, module_bindings, lookup_env):
            return set()
        return self._resolve_annotation_via_bridge(module_name, stripped)

    def _type_guard_refinement_text(
        self,
        annotation_text: Optional[str],
        module_name: str,
        env: Optional[Mapping[str, Set[AbstractValue]]] = None,
    ) -> Set[AbstractValue]:
        if not annotation_text:
            return set()
        from pyflow.language.annotations import GenericAnnotation, unwrap_annotation_wrappers

        aliases = self._annotation_aliases(module_name)
        aliases_key = tuple(sorted(aliases.items())) if aliases else ()
        parsed = _parse_annotation_cached(annotation_text, aliases_key)
        if parsed is None:
            return set()
        current = unwrap_annotation_wrappers(parsed)
        if not isinstance(current, GenericAnnotation):
            return set()
        is_guard = current.base in _TYPE_GUARD_NAMES
        if not is_guard:
            lookup_env = env or self.module_bindings.get(module_name, {})
            resolved_base = self._eval_expr_text_static(current.base, lookup_env)
            is_guard = any(
                val.kind == FUNC_KIND and val.name in _TYPE_GUARD_NAMES for val in resolved_base
            )
        if not is_guard:
            return set()
        out: Set[AbstractValue] = set()
        for arg in current.args:
            out.update(self._resolve_parsed_annotation(arg, module_name, env=env))
        return out

    def _register_singledispatch_implementation(
        self,
        generic_name: str,
        function_name: str,
        dispatch_types: Set[AbstractValue],
    ) -> None:
        registrations = self.singledispatch_registrations[generic_name]
        for index, (existing_name, existing_types) in enumerate(registrations):
            if existing_name == function_name:
                merged_types = set(existing_types)
                merged_types.update(dispatch_types)
                if merged_types != existing_types:
                    registrations[index] = (function_name, merged_types)
                    self._active_singledispatch_changed = True
                return
        registrations.append((function_name, set(dispatch_types)))
        self._active_singledispatch_changed = True

    def _singledispatch_registration_types(self, function_name: str) -> Set[AbstractValue]:
        function_info = self.functions.get(function_name)
        if function_info is None or not function_info.params:
            return set()
        first_param = function_info.params[0]
        return self._resolve_type_expression_text(
            function_info.param_annotations.get(first_param),
            function_info.module,
        )

    def _matches_type_values(self, value: AbstractValue, type_values: Set[AbstractValue]) -> bool:
        allowed_classes = {item.name for item in type_values if item.kind == CLASS_KIND}
        allowed_strings = {item.name for item in type_values if item.kind == STRING_KIND}
        allow_none = any(item.kind == NONE_KIND for item in type_values)

        protocol_classes = [
            class_name for class_name in allowed_classes if self._is_protocol_class(class_name)
        ]

        if value.kind == UNKNOWN_KIND:
            return True
        if value.kind == NONE_KIND:
            return allow_none
        if value.kind == STRING_KIND:
            return value.name in allowed_strings
        if protocol_classes and value.kind in {INSTANCE_KIND, CLASS_KIND}:
            if any(
                self._matches_protocol_structurally(value, protocol_name)
                for protocol_name in protocol_classes
            ):
                return True
        if value.kind == INSTANCE_KIND and allowed_classes:
            value_class = instance_class_name(value)
            order = self._class_lookup_order(value_class)
            return any(class_name in order for class_name in allowed_classes)
        if value.kind == CLASS_KIND and allowed_classes:
            order = self._class_lookup_order(value.name)
            return any(class_name in order for class_name in allowed_classes)
        return False

    def _is_callable_value(self, value: AbstractValue) -> bool:
        kind = value.kind
        if kind in {
            FUNC_KIND,
            BOUND_METHOD_KIND,
            BOUND_CLASS_METHOD_KIND,
            CLASS_KIND,
            PARTIAL_KIND,
            UNKNOWN_KIND,
        }:
            return True
        if kind == INSTANCE_KIND:
            target_class_name = instance_class_name(value)
            cache_key = (kind, target_class_name)
            cached = self._is_callable_cache.get(cache_key)
            if cached is not None:
                return cached
            result = False
            for klass in self._class_lookup_order(target_class_name):
                class_info = self.classes.get(klass)
                if class_info and "__call__" in class_info.methods:
                    result = True
                    break
            self._is_callable_cache[cache_key] = result
            return result
        return False

    def _is_protocol_class(self, class_name: str) -> bool:
        cached = self._is_protocol_class_cache.get(class_name)
        if cached is not None:
            return cached
        protocol_markers = {
            "Protocol",
            "typing.Protocol",
            "typing_extensions.Protocol",
        }
        pending = [class_name]
        seen: Set[str] = set()
        result = False
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            class_info = self.classes.get(current)
            if class_info is None:
                continue
            if class_info.class_meta.is_protocol:
                result = True
                break
            for base in class_info.bases:
                if base in protocol_markers:
                    result = True
                    break
                if base not in seen:
                    pending.append(base)
            if result:
                break
        self._is_protocol_class_cache[class_name] = result
        return result

    def _protocol_required_attrs(self, class_name: str) -> Set[str]:
        out: Set[str] = set()
        for proto in self._class_lookup_order(class_name):
            proto_info = self.classes.get(proto)
            if proto_info is None:
                continue
            if not self._is_protocol_class(proto) and proto != class_name:
                continue
            for method_name in proto_info.methods:
                if method_name.startswith("_") and method_name not in {"__call__"}:
                    continue
                out.add(method_name)
            out.update(self.class_fields.get(proto, {}).keys())
        return out

    def _matches_protocol_structurally(self, value: AbstractValue, protocol_name: str) -> bool:
        required_attrs = self._protocol_required_attrs(protocol_name)
        if not required_attrs:
            return False
        return all(self._resolve_attribute({value}, attr_name) for attr_name in required_attrs)
