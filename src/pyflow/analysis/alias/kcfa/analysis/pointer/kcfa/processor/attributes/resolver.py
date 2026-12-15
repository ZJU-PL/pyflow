"""Core AttributeResolver dispatching field reads, metadata, and attribute constraints."""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.ir.canonical import AllocSlice, ConstOperand, IRScopeGraph

from ..processor import Processor
from ...constraints import AllocConstraint
from ...context import Ctx
from ...heap_model import (
    DYNAMIC_ATTR_NAME,
    Field,
    FieldKind,
    attr,
    dict_keys,
    dynamic_attr,
    elem,
    elem_only,
    key,
    unknown,
)
from ...object import (
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    ObjectFactory,
    SlotDescriptorObject,
    SuperObject,
    TupleObject,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...state.relations import FactStore
from ...type_ref import TypeRef, TypeRefKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...context import AbstractContext, Scope
    from ...object import AbstractObject
    from ...solver import PointerSolver

from .metaclass_and_descriptors import _MetaclassAndDescriptorsMixin
from .super_lookup import _SuperLookupMixin
from .instance_ops import _InstanceAttributeOpsMixin

__all__ = ["AttributeResolver"]


class AttributeResolver(
    _MetaclassAndDescriptorsMixin,
    _SuperLookupMixin,
    _InstanceAttributeOpsMixin,
    Processor,
):
    """Apply Python attribute read and write semantics during solving."""

    _READ_INTERCEPT_SKIP = {"__getattribute__", "__getattr__"}
    # Attributes defined directly on ``object`` never fall back to instance
    # ``__getattr__`` unless the class overrides ``__getattribute__``.
    _OBJECT_OWNED_ATTRS = frozenset(
        {
            "__class__",
            "__delattr__",
            "__dir__",
            "__doc__",
            "__eq__",
            "__format__",
            "__ge__",
            "__getattribute__",
            "__getstate__",
            "__gt__",
            "__hash__",
            "__init__",
            "__init_subclass__",
            "__le__",
            "__lt__",
            "__module__",
            "__ne__",
            "__new__",
            "__reduce__",
            "__reduce_ex__",
            "__repr__",
            "__setattr__",
            "__sizeof__",
            "__str__",
            "__subclasshook__",
            "__dict__",
            "__weakref__",
        }
    )
    _WRITE_INTERCEPT_SKIP = {"__setattr__"}
    _DUNDER_GETATTRIBUTE = attr("__getattribute__")
    _DUNDER_GETATTR = attr("__getattr__")
    _DUNDER_SETATTR = attr("__setattr__")
    _DUNDER_DELATTR = attr("__delattr__")
    _DUNDER_GET = attr("__get__")
    _DUNDER_SET = attr("__set__")
    _DUNDER_DELETE = attr("__delete__")
    _DYNAMIC_ATTR_FIELD = dynamic_attr()

    #: Builtin metamethods that ``super()`` may reach through ``type`` or
    #: the implicit ``object`` base.
    _BUILTIN_METAMETHODS = {"__call__", "__new__", "__init__", "__init_subclass__"}

    _METADATA_NAMES = {"__name__", "__qualname__", "__module__", "__doc__"}

    def __init__(self) -> None:
        self.facts = FactStore()
        self._const_alloc_sites: Dict[str, AllocSite] = self.facts.get_or_create_map(
            "resolver.const_alloc_sites",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._installed_field_lookups = self.facts.get_or_create_set(
            "resolver.installed_field_lookups",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._installed_builtin_super = self.facts.get_or_create_set(
            "resolver.installed_builtin_super",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_lookup_sources = self.facts.get_or_create_map(
            "resolver.class_lookup_sources",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._instance_lookup_sources = self.facts.get_or_create_map(
            "resolver.instance_lookup_sources",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._plain_instance_sources = self.facts.get_or_create_map(
            "resolver.plain_instance_sources",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._active_class_bindings = self.facts.get_or_create_set(
            "resolver.active_class_bindings",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._pending_class_binding_consumers = {}
        self._active_class_hooks = self.facts.get_or_create_set(
            "resolver.active_class_hooks",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_hook_bindings = self.facts.get_or_create_map(
            "resolver.class_hook_bindings",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._pending_class_hook_callbacks = {}
        self._active_getters = self.facts.get_or_create_set(
            "resolver.active_getters",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._pending_getter_callbacks = {}
        self._descriptor_magic_watchers = self.facts.get_or_create_map(
            "resolver.descriptor_magic_watchers",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_hierarchy_tuples: Dict[Tuple[ClassObject, str], TupleObject] = (
            self.facts.get_or_create_map(
                "resolver.class_hierarchy_tuples",
                export_in_summary=False,
                hydrate_in_summary=False,
            )
        )
        self._class_hierarchy_tuple_subscriptions: Set[Tuple[ClassObject, str]] = (
            self.facts.get_or_create_set(
                "resolver.class_hierarchy_tuple_subscriptions",
                export_in_summary=False,
                hydrate_in_summary=False,
            )
        )

    def handle_dunder_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        field: Field,
        target,
    ) -> bool:
        """Resolve Python special-method reads on ``base_obj.class_obj`` only."""
        if field.kind is not FieldKind.ATTRIBUTE or not isinstance(base_obj, InstanceObject):
            return False
        state = solver.state
        target_ctx = (
            target if isinstance(target, Ctx) else state.get_variable(scope, context, target)
        )
        self._install_class_lookup(
            solver,
            scope,
            base_obj.class_obj,
            field,
            target_ctx,
            instance_obj=base_obj,
        )
        return True

    @staticmethod
    def _bind_namedtuple_method(solver, scope, base, name, target):
        """Resolve generated typing.NamedTuple methods absent from the class body."""
        if name not in {"_asdict", "_replace", "__replace__", "_make"}:
            return False
        cls = base.class_obj if isinstance(base, InstanceObject) else base
        if not solver._is_namedtuple_class(cls) or (base is cls and name != "_make"):
            return False
        method = BuiltinMethodObject(
            context=base.context,
            alloc_site=AllocSite.synthetic(AllocKind.BUILTIN, ("namedtuple-method", name)),
            method_name=name,
            receiver=cls if name == "_make" else base,
        )
        solver.handle_new_points_to(
            target, scope, PointsToSet.singleton(method, arena=solver.state.arena)
        )
        return True

    def resolve_special(self, solver, scope, obj, operation):
        """Resolve an implicit operation on the type, including metaclasses."""
        if isinstance(obj, InstanceObject):
            self.apply_instance_access(solver, scope, obj, operation)
            return
        field, _ = self._resolve_attr(operation.attr)
        target = solver.state.get_variable(scope, scope.context, operation.target)
        self._install_metaclass_lookup(solver, scope, obj, field, target, implicit=True)
        self._class_operator_fallback(solver, scope, obj, field, target)

    def _class_operator_fallback(self, solver, scope, base_obj, field, target_ctx):
        """Model type unions and the __class_getitem__ fallback for subscriptions."""
        state = solver.state
        if (
            field.kind is FieldKind.ATTRIBUTE
            and field.name in {"__or__", "__ror__"}
            and not self._metaclass_declares(solver, base_obj, field.name)
        ):
            solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.singleton(
                    BuiltinMethodObject(
                        context=base_obj.context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{field.name}:{stable_token(base_obj)}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=field.name,
                        receiver=base_obj,
                    ),
                    arena=state.arena,
                ),
            )
        if field.kind is FieldKind.ATTRIBUTE and field.name == "__getitem__":
            # ``Box[int]`` invokes ``Box.__class_getitem__`` (a
            # classmethod) rather than the class's own ``__getitem__``.
            # Without this fallback every generic user class subscription
            # produced an empty, "complete" points-to set.
            self._install_class_lookup(
                solver, scope, base_obj, attr("__class_getitem__"), target_ctx
            )
            if (
                not getattr(target_ctx.content, "name", "").startswith(
                    "$optional_callee@in_getitem@"
                )
                and not self._class_mro_declares(solver, base_obj, "__class_getitem__")
                and not self._metaclass_declares(solver, base_obj, "__getitem__")
                and not solver._is_enum_class(base_obj)
            ):
                # ``typing.Generic`` / PEP 585 aliases are native.  A
                # sound over-approximation of ``Box[int]`` is ``Box``;
                # otherwise generic-alias construction produced nothing.
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt="<builtin_method:__class_getitem__>",
                                kind=AllocKind.BUILTIN,
                            ),
                            method_name="__class_getitem__",
                            receiver=base_obj,
                        ),
                        arena=state.arena,
                    ),
                )
                solver.mark_semantic_incomplete(
                    variables=(target_ctx,),
                    scopes=(scope,),
                    kind="class_subscription",
                    message=("class subscription has no modeled " "__class_getitem__/__getitem__"),
                )

    def handle_field_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        field: Field,
        target,
    ) -> bool:
        """Resolve semantic attribute reads over exact raw heap fields."""
        if field.kind is not FieldKind.ATTRIBUTE:
            return False
        state = solver.state
        target_ctx = (
            target if isinstance(target, Ctx) else state.get_variable(scope, context, target)
        )
        if getattr(target_ctx.content, "name", "").startswith(
            "$optional_callee@fstr_"
        ) and not isinstance(base_obj, InstanceObject):
            return True
        if isinstance(base_obj, BuiltinInstanceObject) and base_obj.builtin_type == "slice":
            site = base_obj.alloc_site.stmt
            if isinstance(site, AllocSlice) and field.name in {"start", "stop", "step"}:
                bound = {"start": site.lower, "stop": site.upper, "step": site.step}[field.name]
                if bound is None or isinstance(bound, ConstOperand):
                    value = None if bound is None else bound.value
                    obj = ConstantObject(
                        base_obj.context,
                        AllocSite.constant(value, token=("slice", field.name), site=site),
                        value,
                    )
                    solver.handle_new_points_to(
                        target_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                    )
                    return True
        if isinstance(base_obj, FunctionObject) and field.name in {
            "__defaults__",
            "__kwdefaults__",
            "__closure__",
        }:
            if self._install_function_introspection_attr(
                solver, scope, context, base_obj, field.name, target_ctx
            ):
                return True
        if field.name == "__dict__" and isinstance(
            base_obj, (InstanceObject, ClassObject, FunctionObject)
        ):
            if isinstance(base_obj, MethodObject):
                from ...call_binding import default_owner

                base_obj = default_owner(base_obj)
            # ``obj.__dict__`` / ``Cls.__dict__`` is a live view over the
            # object's attribute cells, not an independent dictionary.
            # Redirecting reads and writes through this view keeps
            # ``obj.__dict__[k] = v`` and ``obj.k = v`` consistent.
            view = DictViewObject(
                context=base_obj.context,
                alloc_site=AllocSite(f"<dict-view:{stable_token(base_obj)}>", AllocKind.DICT),
                instance=base_obj,
            )
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(view, arena=state.arena)
            )
            return True
        if (
            isinstance(base_obj, FunctionObject)
            and not isinstance(base_obj, MethodObject)
            and field.kind is FieldKind.ATTRIBUTE
        ):
            if field.name in {"__call__", "__func__"}:
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(base_obj, arena=state.arena),
                )
                return True
            if field.name == "__get__":
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt=f"<builtin_method:fn_get:{stable_token(base_obj)}>",
                                kind=AllocKind.BUILTIN,
                            ),
                            method_name="__get__",
                            receiver=base_obj,
                        ),
                        arena=state.arena,
                    ),
                )
                return True
        if isinstance(base_obj, BuiltinMethodObject) and field.name in {
            "__self__",
            "__call__",
            "__name__",
        }:
            if field.name == "__self__":
                value = base_obj.receiver
            elif field.name == "__name__":
                value = ConstantObject(
                    context,
                    AllocSite.constant(
                        base_obj.method_name, token=("builtin-method-name", base_obj.method_name)
                    ),
                    base_obj.method_name,
                )
            else:
                value = base_obj
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(value, arena=state.arena)
            )
            return True
        if isinstance(base_obj, MethodObject) and field.kind is FieldKind.ATTRIBUTE:
            if field.name == "__call__":
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(base_obj, arena=state.arena),
                )
                return True
            if field.name == "__get__":
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt=f"<builtin_method:method_get:{stable_token(base_obj)}>",
                                kind=AllocKind.BUILTIN,
                            ),
                            method_name="__get__",
                            receiver=base_obj,
                        ),
                        arena=state.arena,
                    ),
                )
                return True
            if field.name == "__self__":
                holder = (
                    base_obj.class_obj
                    if getattr(base_obj.ir, "is_class_method", False)
                    else base_obj.instance_obj
                )
                if holder is not None:
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(holder, arena=state.arena),
                    )
                    return True
            if field.name == "__func__":
                if getattr(base_obj.ir, "is_class_method", False):
                    unbound = FunctionObject(
                        context=base_obj.context,
                        alloc_site=base_obj.alloc_site,
                        ir=base_obj.ir,
                        container_scope=base_obj.container_scope,
                    )
                else:
                    unbound = (
                        base_obj.inherit_into(base_obj.class_obj)
                        if base_obj.instance_obj is not None
                        else base_obj
                    )
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(unbound, arena=state.arena),
                )
                return True
            if field.name in {"fget", "fset", "fdel"}:
                flag_name = {
                    "fget": "is_getter",
                    "fset": "is_setter",
                    "fdel": "is_deleter",
                }[field.name]
                if getattr(base_obj.ir, flag_name, False):
                    raw_fn = FunctionObject(
                        context=base_obj.context,
                        alloc_site=base_obj.alloc_site,
                        ir=base_obj.ir,
                        container_scope=base_obj.container_scope,
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(raw_fn, arena=state.arena),
                    )
                return True
        if isinstance(base_obj, SlotDescriptorObject) and field.kind is FieldKind.ATTRIBUTE:
            if field.name in {"__get__", "__set__", "__delete__"}:
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt=f"<builtin_method:slot_{field.name}:{stable_token(base_obj)}>",
                                kind=AllocKind.BUILTIN,
                            ),
                            method_name=field.name,
                            receiver=base_obj,
                        ),
                        arena=state.arena,
                    ),
                )
                return True
        if isinstance(base_obj, InstanceObject):
            if self._bind_namedtuple_method(solver, scope, base_obj, field.name, target_ctx):
                return True
            raw_instance = state.raw_field(scope, context, base_obj, field)
            # Instance dictionary entries are already values, including plain
            # functions and explicitly bound methods.  Only values found on
            # the class participate in descriptor binding.  A direct edge is
            # also reusable when this lookup is requested again.
            state._add_var_points_flow(raw_instance, target_ctx)
            self._install_class_lookup(
                solver,
                scope,
                base_obj.class_obj,
                field,
                target_ctx,
                instance_obj=base_obj,
            )
            return True
        if isinstance(base_obj, ClassObject):
            if self._bind_namedtuple_method(solver, scope, base_obj, field.name, target_ctx):
                return True
            if field.kind is FieldKind.ATTRIBUTE and field.name == "__subclasses__":
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt=f"<builtin_method:__subclasses__:{stable_token(base_obj)}>",
                                kind=AllocKind.BUILTIN,
                            ),
                            method_name="__subclasses__",
                            receiver=base_obj,
                        ),
                        arena=state.arena,
                    ),
                )
                return True
            if field.kind is FieldKind.ATTRIBUTE and field.name in {"__bases__", "__mro__"}:
                self._install_class_hierarchy_tuple(solver, scope, base_obj, field.name, target_ctx)
                return True
            if field.kind is FieldKind.ATTRIBUTE and self._install_metadata(
                solver, scope, base_obj, field, target_ctx
            ):
                return True
            if field.kind is FieldKind.ATTRIBUTE and field.name == "__class__":
                # ``Cls.__class__`` is the metaclass, not the class itself.
                state = solver.state
                class_scope = base_obj.container_scope

                def publish_metaclasses():
                    for variant in state.class_variants(base_obj):
                        meta = variant.metaclass
                        if meta.kind is TypeRefKind.BUILTIN and meta.name == "type":
                            ctx = (
                                solver.context_selector.empty_context()
                                if solver.context_selector
                                else context
                            )
                            candidate = ObjectFactory.create_builtin_function("type", ctx)
                        else:
                            candidate = meta.target
                        if candidate is not None:
                            solver.handle_new_points_to(
                                target_ctx,
                                scope,
                                PointsToSet.singleton(candidate, arena=state.arena),
                            )

                state.dependencies.subscribe(
                    ("class-metaclass", scope, base_obj, target_ctx),
                    (("class-variants", base_obj),),
                    publish_metaclasses,
                    run_initial=True,
                )
                for meta_var in base_obj.metaclass_variables:
                    meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
                    for meta_obj in state.get_points_to(meta_ctx):
                        solver.handle_new_points_to(
                            target_ctx,
                            scope,
                            PointsToSet.singleton(meta_obj, arena=state.arena),
                        )
                return True
            self._install_class_lookup(solver, scope, base_obj, field, target_ctx)
            if (
                field.kind is FieldKind.ATTRIBUTE
                and field.name
                and field.name
                not in {
                    "__init__",
                    "__new__",
                    "__call__",
                    "__getattribute__",
                    "__setattr__",
                    "__delattr__",
                }
            ):
                self._install_metaclass_lookup(solver, scope, base_obj, field, target_ctx)
            if field.kind is FieldKind.ATTRIBUTE and field.name:
                if field.name not in self._READ_INTERCEPT_SKIP and not self._class_mro_declares(
                    solver, base_obj, field.name
                ):
                    self._install_metaclass_getattr_hook(
                        solver, scope, base_obj, field.name, target_ctx
                    )
                # Metaclass ``__getattribute__`` may intercept arbitrary class
                # attributes; report the gap rather than returning a complete
                # set without it.
                if self._metaclass_declares(solver, base_obj, "__getattribute__"):
                    solver.mark_semantic_incomplete(
                        variables=(target_ctx,),
                        scopes=(scope,),
                        kind="metaclass_getattr_unmodeled",
                        message=("metaclass __getattribute__ is not modeled"),
                    )
            if field.kind is FieldKind.ATTRIBUTE and field.name == "__new__":
                from ...builtin_types import BUILTIN_EXCEPTION_NAMES

                def sync_builtin_new() -> None:
                    for variant in state.classes.variants(base_obj):
                        has_user_new = any(
                            ref.kind is TypeRefKind.USER
                            and isinstance(ref.target, ClassObject)
                            and self._class_declares(ref.target, "__new__")
                            for ref in variant.mro
                        )
                        if has_user_new:
                            continue
                        builtin_base = next(
                            (
                                ref.name
                                for ref in variant.mro
                                if ref.kind is TypeRefKind.BUILTIN
                                and ref.name
                                in (
                                    {"object"}
                                    | state.BUILTIN_METHOD_BASES
                                    | {"int", "float", "bool"}
                                    | BUILTIN_EXCEPTION_NAMES
                                )
                            ),
                            "object",
                        )
                        solver.handle_new_points_to(
                            target_ctx,
                            scope,
                            PointsToSet.singleton(
                                BuiltinMethodObject(
                                    context=base_obj.context,
                                    alloc_site=AllocSite(
                                        stmt=f"<builtin_method:__new__:{builtin_base}>",
                                        kind=AllocKind.BUILTIN,
                                    ),
                                    method_name="__new__",
                                    receiver=ObjectFactory.create_builtin_function(
                                        builtin_base, base_obj.context
                                    ),
                                ),
                                arena=state.arena,
                            ),
                        )

                state.dependencies.subscribe(
                    ("class-builtin-new", scope, context, base_obj, target_ctx),
                    (("class-variants", base_obj),),
                    sync_builtin_new,
                    run_initial=True,
                )
            if (
                field.kind is FieldKind.ATTRIBUTE
                and field.name == "__call__"
                and not getattr(target_ctx.content, "name", "").startswith("$metaclass_call@")
            ):

                def sync_builtin_call() -> None:
                    for variant in state.classes.variants(base_obj):
                        has_user_call = any(
                            ref.kind is TypeRefKind.USER
                            and isinstance(ref.target, ClassObject)
                            and self._class_declares(ref.target, "__call__")
                            for ref in variant.mro
                        )
                        is_metaclass = any(
                            ref.kind is TypeRefKind.BUILTIN and ref.name == "type"
                            for ref in variant.mro
                        )
                        if has_user_call or is_metaclass:
                            continue
                        solver.handle_new_points_to(
                            target_ctx,
                            scope,
                            PointsToSet.singleton(base_obj, arena=state.arena),
                        )

                state.dependencies.subscribe(
                    ("class-builtin-call", scope, context, base_obj, target_ctx),
                    (("class-variants", base_obj),),
                    sync_builtin_call,
                    run_initial=True,
                )
            if (
                field.kind is FieldKind.ATTRIBUTE
                and field.name
                and field.name
                not in (
                    {
                        "__new__",
                        "__init__",
                        "__call__",
                        "__getitem__",
                        "__class_getitem__",
                        "__or__",
                        "__ror__",
                        "__subclasses__",
                        "__bases__",
                        "__mro__",
                        "__dict__",
                        "__class__",
                    }
                    | self._METADATA_NAMES
                )
            ):

                def sync_inherited_builtin_method() -> None:
                    for variant in state.classes.variants(base_obj):
                        has_user_attr = any(
                            ref.kind is TypeRefKind.USER
                            and isinstance(ref.target, ClassObject)
                            and self._class_declares(ref.target, field.name)
                            for ref in variant.mro
                        )
                        if has_user_attr:
                            continue
                        for ref in variant.mro:
                            if ref.kind is TypeRefKind.BUILTIN and (
                                (
                                    ref.name in state.BUILTIN_METHOD_BASES
                                    and field.name in state._get_builtin_methods_for_type(ref.name)
                                )
                                or (
                                    ref.name == "object"
                                    and field.name
                                    in {"__getattribute__", "__setattr__", "__delattr__"}
                                )
                            ):
                                recv_obj = (
                                    base_obj
                                    if field.name in {"fromkeys", "from_bytes"}
                                    else ObjectFactory.create_builtin_function(
                                        ref.name, base_obj.context
                                    )
                                )
                                solver.handle_new_points_to(
                                    target_ctx,
                                    scope,
                                    PointsToSet.singleton(
                                        BuiltinMethodObject(
                                            context=base_obj.context,
                                            alloc_site=AllocSite(
                                                stmt=f"<builtin_method:{ref.name}.{field.name}:{stable_token(base_obj)}>",
                                                kind=AllocKind.BUILTIN,
                                            ),
                                            method_name=field.name,
                                            receiver=recv_obj,
                                        ),
                                        arena=state.arena,
                                    ),
                                )
                                break

                state.dependencies.subscribe(
                    ("class-builtin-method", scope, context, base_obj, field.name, target_ctx),
                    (("class-variants", base_obj),),
                    sync_inherited_builtin_method,
                    run_initial=True,
                )
            self._class_operator_fallback(solver, scope, base_obj, field, target_ctx)
            return True
        if isinstance(base_obj, SuperObject):
            if (
                field.kind is FieldKind.ATTRIBUTE
                and field.name == "__get__"
                and base_obj.receiver is None
            ):
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(
                        BuiltinMethodObject(
                            context=base_obj.context,
                            alloc_site=AllocSite(
                                stmt="<builtin_method:__get__>", kind=AllocKind.BUILTIN
                            ),
                            method_name="__get__",
                            receiver=base_obj,
                        ),
                        arena=solver.state.arena,
                    ),
                )
                return True
            self._install_super_lookup(solver, scope, base_obj, field, target_ctx)
            return True
        if isinstance(base_obj, FunctionObject):
            if field.kind is FieldKind.ATTRIBUTE and self._install_metadata(
                solver, scope, base_obj, field, target_ctx
            ):
                return True
        return False

    def _install_metadata(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj,
        field: Field,
        target_ctx: "Ctx[Any]",
    ) -> bool:
        """Expose constant ``__name__``/``__qualname__``/``__module__``/``__doc__``."""
        if field.name not in self._METADATA_NAMES:
            return False
        ir = getattr(base_obj, "ir", None)
        if ir is None or not hasattr(ir, "get_qualname"):
            return False
        qualname = ir.get_qualname()
        if field.name == "__name__":
            value = ir.name if hasattr(ir, "name") else qualname.rsplit(".", 1)[-1]
        elif field.name == "__qualname__":
            value = qualname
        elif field.name == "__module__":
            module = getattr(getattr(base_obj, "container_scope", None), "module", None)
            value = module.stmt.get_qualname() if module is not None else None
        else:
            value = ir.lexical.docstring if isinstance(ir, IRScopeGraph) else None
        if value is None:
            return True
        const = ConstantObject(
            base_obj.context,
            AllocSite(
                f"<{type(base_obj).__name__}-{field.name}:{stable_token(base_obj)}>",
                AllocKind.CONSTANT,
            ),
            value,
        )
        solver.handle_new_points_to(
            target_ctx,
            scope,
            PointsToSet.singleton(const, arena=solver.state.arena),
        )
        return True

    def _resolve_type_ref_object(
        self, solver: "PointerSolver", base_obj: ClassObject, type_ref: TypeRef
    ) -> Optional["AbstractObject"]:
        if type_ref.kind is TypeRefKind.USER and isinstance(type_ref.target, ClassObject):
            return type_ref.target
        if type_ref.target is not None:
            return type_ref.target
        if type_ref.kind is TypeRefKind.BUILTIN and type_ref.name:
            if type_ref.name in solver.BUILTIN_FUNCTIONS:
                return ObjectFactory.create_builtin_function(type_ref.name, base_obj.context)
            return ObjectFactory.create_builtin_class(type_ref.name, base_obj.context)
        return None

    def _install_class_hierarchy_tuple(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: ClassObject,
        attr_name: str,
        target_ctx: "Ctx[Any]",
    ) -> None:
        """Expose ``cls.__bases__`` and ``cls.__mro__`` as reactive tuples."""
        state = solver.state
        cache_key = (base_obj, attr_name)
        tuple_obj = self._class_hierarchy_tuples.get(cache_key)
        if tuple_obj is None:
            tuple_obj = TupleObject(
                base_obj.context,
                AllocSite(f"<class-{attr_name}:{stable_token(base_obj)}>", AllocKind.TUPLE),
            )
            self._class_hierarchy_tuples[cache_key] = tuple_obj

        solver.handle_new_points_to(
            target_ctx,
            scope,
            PointsToSet.singleton(tuple_obj, arena=state.arena),
        )

        if cache_key in self._class_hierarchy_tuple_subscriptions:
            return
        self._class_hierarchy_tuple_subscriptions.add(cache_key)
        elem_var = state.get_field(base_obj.container_scope, base_obj.context, tuple_obj, elem())

        def sync() -> None:
            state.classes.refresh_variants(base_obj)
            variants = state.classes.variants(base_obj)
            sequences = []
            for variant in variants:
                if attr_name == "__mro__":
                    sequences.append(variant.mro)
                elif variant.effective_bases:
                    sequences.append(variant.effective_bases)
                elif not base_obj.base_variables:
                    sequences.append((TypeRef.builtin("object"),))
            if not sequences and attr_name == "__mro__":
                sequences.append((TypeRef.user(base_obj), TypeRef.builtin("object")))
            for sequence in sequences:
                for index, ref in enumerate(sequence):
                    obj = self._resolve_type_ref_object(solver, base_obj, ref)
                    if obj is None:
                        continue
                    pts = PointsToSet.singleton(obj, arena=state.arena)
                    idx_var = state.get_field(
                        base_obj.container_scope, base_obj.context, tuple_obj, key(index)
                    )
                    solver.handle_new_points_to(idx_var, base_obj.container_scope, pts)
                    solver.handle_new_points_to(elem_var, base_obj.container_scope, pts)

        state.dependencies.subscribe(
            ("class-hierarchy-tuple", base_obj, attr_name),
            (("class-variants", base_obj),),
            sync,
            run_initial=True,
        )

    @staticmethod
    def _class_declares(class_obj: ClassObject, name: str) -> bool:
        try:
            return name in class_obj.ir.get_definitely_declared_names()
        except Exception:
            return False

    def _install_function_introspection_attr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        func_obj: FunctionObject,
        attr_name: str,
        target_ctx: Ctx,
    ) -> bool:
        """Model ``fn.__defaults__``, ``fn.__kwdefaults__``, and ``fn.__closure__``."""
        from ...call_binding import default_owner

        state = solver.state
        func_obj = default_owner(func_obj)
        func_ir = getattr(func_obj, "ir", None)
        if func_ir is None:
            return False
        call_service = (
            solver.calls.call_service
            if getattr(getattr(solver, "calls", None), "call_service", None) is not None
            else next(
                (
                    getattr(p, "call_service", p)
                    for p in getattr(solver.processor, "processors", ())
                    if hasattr(p, "_materialize_default")
                    or hasattr(getattr(p, "call_service", None), "_materialize_default")
                ),
                None,
            )
        )
        def_scope = func_obj.container_scope
        def_context = def_scope.context
        if attr_name in {"__defaults__", "__kwdefaults__"}:
            # Writes replace the entire tuple/dict. Share the original mapping
            # with call binding as well, since its entries can change in place.
            metadata = state.raw_field(scope, context, func_obj, attr(attr_name))
            state._add_var_points_flow(metadata, target_ctx)
            state.register_dynamic_attr_reader(scope, context, func_obj, target_ctx)

        if attr_name == "__defaults__":
            func_args = getattr(func_ir, "args", None)
            defaults = tuple(getattr(func_args, "defaults", None) or ())
            if not defaults or call_service is None:
                none_obj = ConstantObject(
                    func_obj.context,
                    AllocSite(f"<func-defaults-none:{stable_token(func_obj)}>", AllocKind.CONSTANT),
                    None,
                )
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(none_obj, arena=state.arena)
                )
                return True
            positional_params = list(getattr(func_args, "posonlyargs", ()) or ()) + list(
                getattr(func_args, "args", ()) or ()
            )
            first_default_idx = len(positional_params) - len(defaults)
            tup_obj = TupleObject(
                func_obj.context,
                AllocSite.synthetic(
                    AllocKind.TUPLE,
                    ("func-defaults", stable_token(func_obj)),
                    site=func_ir,
                    literal_length=len(defaults),
                    positions_complete=True,
                ),
            )
            state._precise_container_objects.add(tup_obj)
            tup_elem = state.raw_field(scope, context, tup_obj, elem())
            for idx, default_expr in enumerate(defaults):
                param_name = positional_params[first_default_idx + idx].arg
                default_ctx = call_service._materialize_default(
                    solver=solver,
                    func_ir=func_ir,
                    def_scope=def_scope,
                    def_context=def_context,
                    param_name=param_name,
                    default_index=first_default_idx + idx,
                    default_expr=default_expr,
                    callee_obj=func_obj,
                )
                slot_field = state.raw_field(scope, context, tup_obj, key(idx))
                state._add_var_points_flow(default_ctx, slot_field)
                state._add_var_points_flow(default_ctx, tup_elem)
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(tup_obj, arena=state.arena)
            )
            return True

        if attr_name == "__kwdefaults__":
            func_args = getattr(func_ir, "args", None)
            kwonlyargs = tuple(getattr(func_args, "kwonlyargs", ()) or ())
            kw_defaults = tuple(getattr(func_args, "kw_defaults", ()) or ())
            kw_pairs = [
                (param.arg, expr, idx)
                for idx, (param, expr) in enumerate(zip(kwonlyargs, kw_defaults))
                if expr is not None
            ]
            if not kw_pairs or call_service is None:
                none_obj = ConstantObject(
                    func_obj.context,
                    AllocSite(
                        f"<func-kwdefaults-none:{stable_token(func_obj)}>", AllocKind.CONSTANT
                    ),
                    None,
                )
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(none_obj, arena=state.arena)
                )
                return True
            dict_obj = DictObject(
                func_obj.context,
                AllocSite(f"<func-kwdefaults:{stable_token(func_obj)}>", AllocKind.DICT),
            )
            state._precise_container_objects.add(dict_obj)
            dict_elem = state.raw_field(scope, context, dict_obj, elem())
            dict_key_field = state.raw_field(scope, context, dict_obj, dict_keys())
            for param_name, default_expr, idx in kw_pairs:
                default_ctx = call_service._materialize_default(
                    solver=solver,
                    func_ir=func_ir,
                    def_scope=def_scope,
                    def_context=def_context,
                    param_name=param_name,
                    default_index=idx,
                    default_expr=default_expr,
                    callee_obj=func_obj,
                )
                val_field = state.raw_field(scope, context, dict_obj, key(param_name))
                state._add_var_points_flow(default_ctx, val_field)
                state._add_var_points_flow(default_ctx, dict_elem)
                key_const = ConstantObject(
                    func_obj.context,
                    AllocSite(
                        f"<func-kwdefault-key:{stable_token(func_obj)}:{param_name}>",
                        AllocKind.CONSTANT,
                    ),
                    param_name,
                )
                solver.handle_new_points_to(
                    dict_key_field, scope, PointsToSet.singleton(key_const, arena=state.arena)
                )
            solver.handle_new_points_to(
                metadata, scope, PointsToSet.singleton(dict_obj, arena=state.arena)
            )
            return True

        if attr_name == "__closure__":
            captured = {}
            for name, outer_ctx in state.get_cell_vars(func_obj).items():
                if getattr(outer_ctx.content, "kind", None) is not VariableKind.GLOBAL:
                    captured[name] = outer_ctx
            for name, outer_ctx in state.get_nonlocal_vars(func_obj).items():
                if getattr(outer_ctx.content, "kind", None) is not VariableKind.GLOBAL:
                    captured.setdefault(name, outer_ctx)
            if not captured:
                none_obj = ConstantObject(
                    func_obj.context,
                    AllocSite(f"<func-closure-none:{stable_token(func_obj)}>", AllocKind.CONSTANT),
                    None,
                )
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(none_obj, arena=state.arena)
                )
                return True
            closure_tuple = TupleObject(
                func_obj.context,
                AllocSite(f"<func-closure:{stable_token(func_obj)}>", AllocKind.TUPLE),
            )
            tup_elem = state.raw_field(scope, context, closure_tuple, elem())
            tup_elem_only = state.raw_field(scope, context, closure_tuple, elem_only())
            ordered_items = sorted(captured.items())
            if len(ordered_items) == 1:
                state._precise_container_objects.add(closure_tuple)
            for idx, (var_name, outer_ctx) in enumerate(ordered_items):
                cell_obj = BuiltinInstanceObject(
                    context=func_obj.context,
                    alloc_site=AllocSite(
                        f"<closure-cell:{stable_token(outer_ctx)}:{var_name}>",
                        AllocKind.OBJECT,
                    ),
                    builtin_type="cell",
                )
                contents_field = state.raw_field(scope, context, cell_obj, attr("cell_contents"))
                state._add_var_points_flow(outer_ctx, contents_field)
                state._add_var_points_flow(contents_field, outer_ctx)
                cell_pts = PointsToSet.singleton(cell_obj, arena=state.arena)
                solver.handle_new_points_to(
                    state.raw_field(scope, context, closure_tuple, key(idx)),
                    scope,
                    cell_pts,
                )
                solver.handle_new_points_to(tup_elem, scope, cell_pts)
                if len(ordered_items) > 1:
                    solver.handle_new_points_to(tup_elem_only, scope, cell_pts)
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(closure_tuple, arena=state.arena)
            )
            return True

        return False

    def _class_mro_declares(
        self, solver: "PointerSolver", class_obj: ClassObject, name: str
    ) -> bool:
        for type_ref in solver.state.types.mro(solver.state.types.ref(class_obj)):
            if (
                type_ref.kind is TypeRefKind.USER
                and isinstance(type_ref.target, ClassObject)
                and self._class_declares(type_ref.target, name)
            ):
                return True
        return False

    def _metaclass_declares(
        self, solver: "PointerSolver", class_obj: ClassObject, name: str
    ) -> bool:
        state = solver.state
        scope = class_obj.container_scope
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = state.get_variable(scope, scope.context, meta_var)
            for meta_obj in state.get_points_to(meta_ctx):
                if not isinstance(meta_obj, ClassObject):
                    continue
                for type_ref in state.types.mro(state.types.ref(meta_obj)):
                    if (
                        type_ref.kind is TypeRefKind.USER
                        and isinstance(type_ref.target, ClassObject)
                        and self._class_declares(type_ref.target, name)
                    ):
                        return True
        return False

    @staticmethod
    def _is_dataclass_class(class_obj: ClassObject) -> bool:
        """Whether ``class_obj`` has a ``@dataclass`` style decorator."""
        stmt = getattr(getattr(class_obj, "alloc_site", None), "stmt", None)
        return isinstance(stmt, IRScopeGraph) and bool(
            stmt.class_meta and stmt.class_meta.is_dataclass
        )

    @staticmethod
    def _resolve_attr(attr_value: Any) -> Tuple[Field, str]:
        if isinstance(attr_value, Field) and attr_value.kind == FieldKind.UNKNOWN:
            # Dynamic attribute names share one cell so that a read of any
            # name can observe a write of an unknown name.
            field = dynamic_attr()
        elif isinstance(attr_value, Field):
            field = attr_value
        elif isinstance(attr_value, str):
            field = attr(attr_value if attr_value else DYNAMIC_ATTR_NAME)
        else:
            field = unknown()
        if field.kind == FieldKind.ATTRIBUTE and field.name:
            return field, field.name
        return field, DYNAMIC_ATTR_NAME

    def _make_const_name_var(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        name: str,
        call_site,
    ) -> Variable:
        token = self._attr_token(name)
        var_name = f"$const_attr_{call_site.short_id()}_{token}"
        var = Variable(name=var_name, kind=VariableKind.TEMPORARY)
        alloc_site = self._const_alloc_sites.get(var_name)
        if alloc_site is None:
            alloc_site = AllocSite.constant(name, token=var_name, site=call_site.statement)
            self._const_alloc_sites[var_name] = alloc_site
        solver.add_constraint(
            scope,
            scope.context,
            AllocConstraint(target=var, alloc_site=alloc_site),
        )
        return var

    @staticmethod
    def _attr_token(name: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._") else "_" for ch in name)

    @staticmethod
    def _make_temp_var(prefix: str, call_site, token: Optional[str] = None) -> Variable:
        suffix = f"@{token}" if token else ""
        return Variable(
            name=f"${prefix}@{call_site.short_id()}{suffix}",
            kind=VariableKind.TEMPORARY,
        )

    @staticmethod
    def _make_object_var(
        solver: "PointerSolver",
        scope: "Scope",
        obj: "AbstractObject",
        prefix: str,
        call_site,
        token: str,
    ) -> Variable:
        var = Variable(
            name=f"${prefix}@{call_site.short_id()}@{token}",
            kind=VariableKind.TEMPORARY,
        )
        ctx_var = solver.state.get_variable(scope, scope.context, var)
        solver.handle_new_points_to(
            ctx_var, scope, PointsToSet.singleton(obj, arena=solver.state.arena)
        )
        return var

    def _get_class_field(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: "ClassObject",
        field: Field,
        *,
        instance_obj: Optional[InstanceObject] = None,
    ) -> "Ctx[Any]":
        lookup_var = Variable(
            name=(
                f"$class_lookup@{stable_token(class_obj)}@"
                f"{stable_token(field)}@"
                f"{stable_token(instance_obj) if instance_obj else 'class'}"
            ),
            kind=VariableKind.TEMPORARY,
        )
        lookup_ctx = solver.state.get_variable(scope, scope.context, lookup_var)
        self._install_class_lookup(
            solver,
            scope,
            class_obj,
            field,
            lookup_ctx,
            instance_obj=instance_obj,
        )
        return lookup_ctx
