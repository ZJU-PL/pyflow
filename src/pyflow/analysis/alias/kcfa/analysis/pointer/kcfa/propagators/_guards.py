"""Type-guard narrowing and callable/isinstance predicate helpers."""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Set, Tuple, TYPE_CHECKING


from ..constraints import GuardNarrowConstraint
from ..context import AbstractContext, Scope
from ..heap_model import attr
from ..object import (
    AbstractObject,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    ClassObject,
    ConstantObject,
    DictObject,
    FrozenSetObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    SetObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..type_ref import TypeRefKind

logger = logging.getLogger(__name__)


_DEFINITE_EXCLUDABLE_BUILTIN_TYPES = frozenset(
    {"str", "bytes", "int", "float", "bool", "list", "tuple", "dict", "set", "frozenset"}
)


class _GuardsMixin:
    """Type-guard narrowing and callable/isinstance predicate helpers."""

    @staticmethod
    def _is_type_builtin(obj):
        # The callable form of type() also denotes the metaclass in isinstance.
        return (isinstance(obj, BuiltinFunctionObject) and obj.function_name == "type") or (
            isinstance(obj, BuiltinClassObject) and obj.builtin_name == "type"
        )

    @staticmethod
    def _is_protocol_class(cls_obj: ClassObject) -> bool:
        ir_cls = cls_obj.ir
        meta = getattr(ir_cls, "class_meta", None)
        if meta is not None:
            return bool(meta.is_protocol)
        return bool(getattr(getattr(ir_cls, "stmt", None), "_pyflow_protocol", False))

    def _class_has_dynamic_instancecheck(self, cls_obj: ClassObject) -> bool:
        """Return True when ``isinstance(x, cls_obj)`` cannot be decided from MRO alone."""
        if cls_obj in self._opaque_isinstance_classes:
            return True
        if self._is_protocol_class(cls_obj):
            return True
        variants = self.state.class_variants(cls_obj)
        if not variants:
            return True
        for variant in variants:
            if variant.widened or variant.metaclass.is_opaque:
                return True
            if variant.metaclass.kind is TypeRefKind.USER and isinstance(
                variant.metaclass.target, ClassObject
            ):
                m_variants = self.state.class_variants(variant.metaclass.target)
                if not m_variants:
                    return True
                for m_var in m_variants:
                    if m_var.widened:
                        return True
                    for m_ref in m_var.mro:
                        if m_ref.kind is TypeRefKind.USER and isinstance(m_ref.target, ClassObject):
                            declared = m_ref.target.ir.get_definitely_declared_names()
                            if "__instancecheck__" in declared or "__subclasscheck__" in declared:
                                return True
            for ref in variant.mro:
                if ref.target is not None and isinstance(ref.target, ClassObject):
                    if self._is_protocol_class(ref.target):
                        return True
                    if "__subclasshook__" in ref.target.ir.get_definitely_declared_names():
                        return True
                ref_name = (
                    ref.target.ir.get_qualname()
                    if ref.target is not None and hasattr(ref.target, "ir")
                    else ref.name
                )
                if ref_name and ref_name.rsplit(".", 1)[-1] == "Protocol":
                    return True
        return False

    def _object_matches_guard_types(
        self, obj: AbstractObject, allowed_types: Tuple[AbstractObject, ...]
    ) -> bool:
        """Conservatively test whether ``obj`` can satisfy ``isinstance(obj, allowed_types)``."""
        if not allowed_types:
            return True
        if not all(
            isinstance(t, (ClassObject, BuiltinClassObject)) or self._is_type_builtin(t)
            for t in allowed_types
        ):
            return True
        if not isinstance(
            obj,
            (
                InstanceObject,
                BuiltinInstanceObject,
                ConstantObject,
                ListObject,
                TupleObject,
                DictObject,
                SetObject,
            ),
        ):
            # Preserve NativeObject, AllocKind.UNKNOWN, AbstractObject, functions, etc.
            return True
        builtin_names = {t.builtin_name for t in allowed_types if isinstance(t, BuiltinClassObject)}
        if any(self._is_type_builtin(t) for t in allowed_types):
            builtin_names.add("type")
        class_objs = {t for t in allowed_types if isinstance(t, ClassObject)}
        if "object" in builtin_names:
            return True
        for cls_obj in class_objs:
            if self._class_has_dynamic_instancecheck(cls_obj):
                return True

        if isinstance(obj, InstanceObject):
            variants = self.state.class_variants(obj.class_obj)
            if not variants:
                return True
            for variant in variants:
                if variant.widened:
                    return True
                for ref in variant.mro:
                    if ref.target in class_objs:
                        return True
                    if ref.kind.name == "BUILTIN" and ref.name in builtin_names:
                        return True
            return False

        obj_builtin: Optional[str] = None
        if isinstance(obj, BuiltinInstanceObject):
            obj_builtin = obj.builtin_type
        elif isinstance(obj, ConstantObject):
            obj_builtin = type(obj.value).__name__
        elif isinstance(obj, ListObject):
            obj_builtin = "bytearray" if isinstance(obj, ByteArrayObject) else "list"
        elif isinstance(obj, TupleObject):
            obj_builtin = "tuple"
        elif isinstance(obj, DictObject):
            obj_builtin = "dict"
        elif isinstance(obj, SetObject):
            obj_builtin = "frozenset" if isinstance(obj, FrozenSetObject) else "set"

        if obj_builtin is None:
            return True
        if obj_builtin in builtin_names:
            return True
        if obj_builtin == "bool" and "int" in builtin_names:
            return True
        return False

    def _object_definitely_matches_type(self, obj: AbstractObject, t_obj: AbstractObject) -> bool:
        """Conservatively test whether ``isinstance(obj, t_obj)`` is definitely True."""
        if self._is_type_builtin(t_obj):
            return isinstance(obj, (ClassObject, BuiltinClassObject)) or self._is_type_builtin(obj)
        if isinstance(t_obj, ClassObject):
            if self._class_has_dynamic_instancecheck(t_obj):
                return False
            if not isinstance(obj, InstanceObject):
                return False
            variants = self.state.class_variants(obj.class_obj)
            if not variants:
                return False
            for variant in variants:
                if variant.widened or variant.metaclass.is_opaque:
                    return False
                if not any(ref.target == t_obj for ref in variant.mro):
                    return False
            return True

        if isinstance(t_obj, BuiltinClassObject):
            bname = t_obj.builtin_name
            if bname not in _DEFINITE_EXCLUDABLE_BUILTIN_TYPES:
                return False
            if isinstance(obj, InstanceObject):
                variants = self.state.class_variants(obj.class_obj)
                if not variants:
                    return False
                for variant in variants:
                    if variant.widened or variant.metaclass.is_opaque:
                        return False
                    if not any(
                        ref.kind.name == "BUILTIN" and ref.name == bname for ref in variant.mro
                    ):
                        return False
                return True

            obj_builtin: Optional[str] = None
            if isinstance(obj, ConstantObject):
                obj_builtin = type(obj.value).__name__
            elif isinstance(obj, ListObject):
                obj_builtin = "bytearray" if isinstance(obj, ByteArrayObject) else "list"
            elif isinstance(obj, TupleObject):
                obj_builtin = "tuple"
            elif isinstance(obj, DictObject):
                obj_builtin = "dict"
            elif isinstance(obj, SetObject):
                obj_builtin = "frozenset" if isinstance(obj, FrozenSetObject) else "set"
            elif isinstance(obj, BuiltinInstanceObject):
                if obj.builtin_type in _DEFINITE_EXCLUDABLE_BUILTIN_TYPES:
                    obj_builtin = obj.builtin_type
            if obj_builtin is None:
                return False
            return obj_builtin == bname or (obj_builtin == "bool" and bname == "int")

        return False

    def _object_excluded_by_guard_types(
        self, obj: AbstractObject, excl_groups: Tuple[Tuple[AbstractObject, ...], ...]
    ) -> bool:
        """Return True when ``obj`` definitely satisfies at least one negated ``isinstance``."""
        if not excl_groups:
            return False
        for t_group in excl_groups:
            if not t_group:
                continue
            if all(self._object_definitely_matches_type(obj, t_obj) for t_obj in t_group):
                return True
        return False

    def _is_callable_object(self, obj: AbstractObject) -> bool:
        """Conservatively test whether ``obj`` can satisfy ``callable(obj)``."""
        if isinstance(
            obj,
            (
                ConstantObject,
                ListObject,
                TupleObject,
                DictObject,
                SetObject,
            ),
        ):
            return False
        if isinstance(obj, BuiltinInstanceObject):
            return obj.builtin_type not in {
                "str",
                "int",
                "float",
                "bool",
                "bytes",
                "slice",
                "range",
                "frozenset",
            }
        if isinstance(obj, InstanceObject):
            if self.state._field_accesses.get((obj.class_obj, attr("__call__"))) is not None:
                return True
            variants = self.state.class_variants(obj.class_obj)
            if not variants:
                return True
            for variant in variants:
                if variant.widened or variant.metaclass.is_opaque:
                    return True
                if variant.metaclass.kind is TypeRefKind.USER and isinstance(
                    variant.metaclass.target, ClassObject
                ):
                    for m_var in self.state.class_variants(variant.metaclass.target):
                        if m_var.widened:
                            return True
                        for m_ref in m_var.mro:
                            if (
                                m_ref.kind is TypeRefKind.USER
                                and isinstance(m_ref.target, ClassObject)
                                and (
                                    "__call__" in m_ref.target.ir.get_definitely_declared_names()
                                    or self.state._field_accesses.get(
                                        (m_ref.target, attr("__call__"))
                                    )
                                    is not None
                                )
                            ):
                                return True
                for ref in variant.mro:
                    if ref.target is not None and isinstance(ref.target, ClassObject):
                        if (
                            "__call__" in ref.target.ir.get_definitely_declared_names()
                            or self.state._field_accesses.get((ref.target, attr("__call__")))
                            is not None
                        ):
                            return True
                    elif ref.kind.name == "BUILTIN":
                        if ref.name in {"type", "function"}:
                            return True
                    else:
                        return True
            return False
        return True

    def _apply_guard_narrow(
        self, scope: "Scope", context: "AbstractContext", c: "GuardNarrowConstraint"
    ) -> None:
        """Propagate source objects through a dominated branch guard filter."""
        src = self.state.get_variable(scope, context, c.source)
        tgt = self.state.get_variable(scope, context, c.target)
        self._guard_target_sources[tgt] = src
        if (
            not c.exclude_none
            and not c.type_vars
            and not c.require_callable
            and not c.excluded_type_vars
        ):
            self.state._add_var_points_flow(src, tgt)
            return

        type_ctxs = tuple(self.state.get_variable(scope, context, tv) for tv in c.type_vars)
        excl_type_ctxs = tuple(
            self.state.get_variable(scope, context, tv) for tv in c.excluded_type_vars
        )
        seen_forwarded: Set[AbstractObject] = set()
        guard_key = ("guard-narrow", scope, context, c)
        watched_variants: Set[Any] = set()
        watched_call_fields: Set[Any] = set()
        pending_registered = False

        def watch_variant(cls_obj: ClassObject) -> None:
            if cls_obj in watched_variants:
                return
            watched_variants.add(cls_obj)
            self.state.dependencies.subscribe(
                ("guard-narrow-variant", guard_key, cls_obj),
                (("class-variants", cls_obj),),
                forward,
                run_initial=False,
            )

        def watch_call_field(cls_obj: ClassObject) -> None:
            if cls_obj in watched_call_fields:
                return
            watched_call_fields.add(cls_obj)
            cls_scope = self.state.get_internal_scope(cls_obj)
            if cls_scope is None:
                return
            call_field = self.state.raw_field(cls_scope, cls_obj.context, cls_obj, attr("__call__"))
            self.state.dependencies.subscribe(
                ("guard-narrow-call", guard_key, cls_obj),
                (call_field,),
                forward,
                run_initial=False,
            )

        def _watch_class_variants(t_obj: AbstractObject, allow_unready: bool) -> bool:
            nonlocal pending_registered
            if not isinstance(t_obj, ClassObject):
                return True
            watch_variant(t_obj)
            t_variants = self.state.class_variants(t_obj)
            if not t_variants and not allow_unready:
                if not pending_registered:
                    pending_registered = True
                    self.schedule_fallback(
                        ("empty-type-guard", guard_key), lambda: forward(True), stratum=1
                    )
                return False
            for tv in t_variants:
                if tv.metaclass.kind is TypeRefKind.USER and isinstance(
                    tv.metaclass.target, ClassObject
                ):
                    watch_variant(tv.metaclass.target)
            return True

        def forward(allow_unready: bool = False) -> bool:
            nonlocal pending_registered
            src_pts = self.state.get_points_to(src)
            if not src_pts:
                return False
            allowed: List[AbstractObject] = []
            types_ready = True
            for t_ctx in type_ctxs:
                t_pts = self.state.get_points_to(t_ctx)
                if not t_pts:
                    types_ready = False
                    break
                allowed.extend(t_pts)
            excl_groups: List[Tuple[AbstractObject, ...]] = []
            excl_ready = True
            for t_ctx in excl_type_ctxs:
                t_pts = self.state.get_points_to(t_ctx)
                if not t_pts:
                    excl_ready = False
                    excl_groups.append(())
                else:
                    excl_groups.append(tuple(t_pts))
            if ((type_ctxs and not types_ready) or (excl_type_ctxs and not excl_ready)) and (
                not allow_unready
            ):
                if not pending_registered:
                    pending_registered = True
                    self.schedule_fallback(
                        ("empty-type-guard", guard_key), lambda: forward(True), stratum=1
                    )
                return False
            allowed_tuple = tuple(allowed) if types_ready else ()
            if allowed_tuple:
                for t_obj in allowed_tuple:
                    if not _watch_class_variants(t_obj, allow_unready):
                        return False
            excl_tuple = tuple(excl_groups)
            for grp in excl_tuple:
                for t_obj in grp:
                    if not _watch_class_variants(t_obj, allow_unready):
                        return False

            batch: List[AbstractObject] = []
            for obj in src_pts:
                if obj in seen_forwarded:
                    continue
                if c.exclude_none and isinstance(obj, ConstantObject) and obj.value is None:
                    continue
                if isinstance(obj, InstanceObject):
                    if c.require_callable or allowed_tuple or excl_tuple:
                        watch_variant(obj.class_obj)
                        obj_variants = self.state.class_variants(obj.class_obj)
                        if not obj_variants and not allow_unready:
                            if not pending_registered:
                                pending_registered = True
                                self.schedule_fallback(
                                    ("empty-type-guard", guard_key),
                                    lambda: forward(True),
                                    stratum=1,
                                )
                            continue
                        if c.require_callable:
                            watch_call_field(obj.class_obj)
                            for ov in obj_variants:
                                for ref in ov.mro:
                                    if ref.target is not None and isinstance(
                                        ref.target, ClassObject
                                    ):
                                        watch_call_field(ref.target)
                rejected = (
                    (c.require_callable and not self._is_callable_object(obj))
                    or (allowed_tuple and not self._object_matches_guard_types(obj, allowed_tuple))
                    or (excl_tuple and self._object_excluded_by_guard_types(obj, excl_tuple))
                )
                if rejected:
                    if not isinstance(obj, InstanceObject):
                        continue
                    # The allocation type alone cannot disprove a branch if
                    # the instance has changed class or reports a proxy type.
                    assigned = self.state.raw_field(scope, context, obj, attr("__class__"))
                    self.state.dependencies.subscribe(
                        ("guard-reassigned-class", guard_key, obj), (assigned,), forward
                    )
                    if not self.state.get_points_to(assigned) and not any(
                        isinstance(ref.target, ClassObject)
                        and {"__class__", "__getattribute__"}.intersection(
                            ref.target.ir.get_definitely_declared_names()
                        )
                        for variant in self.state.class_variants(obj.class_obj)
                        for ref in variant.mro
                    ):
                        continue
                seen_forwarded.add(obj)
                batch.append(obj)
            if batch:
                self._dead_guarded_vars.discard(tgt)
                self.solver.handle_new_points_to(
                    tgt, scope, PointsToSet.from_objects(batch, arena=self.state.arena)
                )
                return True
            if not seen_forwarded:
                self._dead_guarded_vars.add(tgt)
            return False

        extra_deps = (*type_ctxs, *excl_type_ctxs)
        deps = (src, *extra_deps) if extra_deps else (src,)
        self.state.dependencies.subscribe(
            guard_key,
            deps,
            forward,
            run_initial=True,
        )
