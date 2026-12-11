"""Translate Python attribute operations into pointer-flow constraints.

The processor models instance and class lookup, inheritance, descriptors, and
the interception hooks used by ``__getattribute__``, ``__getattr__``, and
``__setattr__``.
"""

import ast
import zlib
from typing import TYPE_CHECKING, Any, Dict, Optional, Set, Tuple

from .processor import Processor
from ..constraints import (
    AttrReadConstraint,
    AttrWriteConstraint,
    AttrDeleteConstraint,
    LoadConstraint,
    StoreConstraint,
    CallConstraint,
    AllocConstraint,
)
from ..context import Ctx, CallSite
from ..heap_model import (
    DYNAMIC_ATTR_NAME,
    Field,
    FieldKind,
    attr,
    dynamic_attr,
    elem,
    is_dunder_name,
    key,
    unknown,
)
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictViewObject,
    FunctionObject,
    ObjectFactory,
    InstanceObject,
    MethodObject,
    ModuleObject,
    NativeObject,
    SlotDescriptorObject,
    SuperObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..type_ref import TypeRef, TypeRefKind
from ..stable_key import stable_token
from ..pointer_flow_graph import (
    ClassBindingNode,
    GuardNode,
    InstanceBindingNode,
    NormalNode,
    PointerFlowEdge,
    PointerFlowKind,
    SelectorNode,
)
from ..variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign

if TYPE_CHECKING:
    from ..context import Scope, AbstractContext
    from ..solver import PointerSolver
    from ..constraints import Constraint
    from ..object import AbstractObject, ClassObject

__all__ = ["AttributeResolver", "AttributeSemanticsProcessor"]


class AttributeResolver(Processor):
    """Apply Python attribute read and write semantics during solving.

    Constant attribute names are resolved precisely.  Dynamic names fall back
    to conservative unknown fields so that dataflow is retained when the
    concrete attribute cannot be determined statically.
    """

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

    def __init__(self) -> None:
        self._const_alloc_sites: Dict[str, AllocSite] = {}
        self._installed_field_lookups = set()
        self._installed_builtin_super = set()
        self._class_lookup_sources = {}
        self._instance_lookup_sources = {}
        self._plain_instance_sources = {}
        self._active_class_bindings = set()
        self._pending_class_binding_consumers = {}
        self._active_class_hooks = set()
        self._class_hook_bindings = {}
        self._pending_class_hook_callbacks = {}
        self._active_getters = set()
        self._pending_getter_callbacks = {}
        self._descriptor_magic_watchers = {}
        self._class_hierarchy_tuples: Dict[Tuple[ClassObject, str], TupleObject] = {}
        self._class_hierarchy_tuple_subscriptions: Set[Tuple[ClassObject, str]] = set()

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
        if isinstance(base_obj, InstanceObject) and field.name == "__dict__":
            # ``obj.__dict__`` is a live view over the instance's attribute
            # cells, not an independent dictionary.  Redirecting reads and
            # writes through this view keeps ``obj.__dict__[k] = v`` and
            # ``obj.k = v`` consistent.
            view = DictViewObject(
                context=base_obj.context,
                alloc_site=AllocSite(f"<dict-view:{stable_token(base_obj)}>", AllocKind.DICT),
                instance=base_obj,
            )
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(view, arena=state.arena)
            )
            return True
        if isinstance(base_obj, InstanceObject):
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
                # A metaclass may intercept missing (or all) class attributes.
                # Report the gap rather than returning an empty "complete" set.
                intercepted = self._metaclass_declares(solver, base_obj, "__getattribute__") or (
                    not self._class_mro_declares(solver, base_obj, field.name)
                    and self._metaclass_declares(solver, base_obj, "__getattr__")
                )
                if intercepted:
                    solver.mark_semantic_incomplete(
                        variables=(target_ctx,),
                        scopes=(scope,),
                        kind="metaclass_getattr_unmodeled",
                        message=("metaclass __getattr__/__getattribute__ is not modeled"),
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
                    not self._class_mro_declares(solver, base_obj, "__class_getitem__")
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
                        message=(
                            "class subscription has no modeled " "__class_getitem__/__getitem__"
                        ),
                    )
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

    _METADATA_NAMES = {"__name__", "__qualname__", "__module__", "__doc__"}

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
            ast_node = ir.get_ast() if hasattr(ir, "get_ast") else None
            value = ast.get_docstring(ast_node) if ast_node is not None else None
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

    def _install_metaclass_lookup(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: ClassObject,
        field: Field,
        target_ctx: "Ctx[Any]",
    ) -> None:
        """Expose metaclass attributes/operators (for example ``_CDataMeta.__mul__``) on classes."""
        state = solver.state
        class_scope = class_obj.container_scope
        installed_metas: set = set()

        def sync_metaclasses() -> None:
            if field.name and self._class_mro_declares(solver, class_obj, field.name):
                return
            candidates = []
            for variant in state.class_variants(class_obj):
                meta_ref = variant.metaclass
                if meta_ref.kind is TypeRefKind.USER and isinstance(meta_ref.target, ClassObject):
                    candidates.append(meta_ref.target)
            for meta_var in class_obj.metaclass_variables:
                meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
                for meta_obj in state.get_points_to(meta_ctx):
                    if isinstance(meta_obj, ClassObject):
                        candidates.append(meta_obj)
            for meta_obj in candidates:
                if meta_obj in installed_metas:
                    continue
                installed_metas.add(meta_obj)
                meta_binding = self._class_lookup_source(solver, meta_obj, field)
                bind_guard = GuardNode(
                    lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(meta_binding, bind_guard, PointerFlowKind.NORMAL)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        bind_guard,
                        state.normal_node(target_ctx),
                        PointerFlowKind.NORMAL,
                    )
                )

        sync_metaclasses()
        state.dependencies.subscribe(
            ("metaclass-attr-lookup-variants", class_obj, field, target_ctx),
            (("class-variants", class_obj),),
            sync_metaclasses,
            run_initial=False,
        )
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
            state.dependencies.subscribe(
                ("metaclass-attr-lookup", class_obj, field, target_ctx, meta_ctx),
                (meta_ctx,),
                sync_metaclasses,
                run_initial=False,
            )

    def _class_lookup_source(self, solver, class_obj, field):
        """Share raw class/MRO flow across read sites and bound receivers."""
        key = (class_obj, field)
        cached = self._class_lookup_sources.get(key)
        if cached is not None:
            return cached
        state = solver.state
        selector = SelectorNode()
        own_field = state.raw_field(
            class_obj.container_scope,
            class_obj.container_scope.context,
            class_obj,
            field,
        )
        enum_members = getattr(solver, "_enum_member_names", {}).get(class_obj, set())
        if field.kind.value == "attribute" and field.name in enum_members:
            # Enum member names also carry their raw class-body value in the
            # class namespace.  ``E.A`` is the member object, not that value.
            member_guard = GuardNode(
                lambda _edge, pts: PointsToSet.from_objects(
                    (obj for obj in pts if isinstance(obj, InstanceObject)),
                    arena=state.arena,
                )
            )
            state._add_points_flow_edge(
                PointerFlowEdge(state.normal_node(own_field), member_guard, PointerFlowKind.NORMAL)
            )
            own_edge = PointerFlowEdge(member_guard, selector, PointerFlowKind.NORMAL)
        else:
            own_edge = PointerFlowEdge(
                state.normal_node(own_field), selector, PointerFlowKind.NORMAL
            )
        selector.add_edge(own_edge, 0)
        state._add_points_flow_edge(own_edge)

        class_binding = ClassBindingNode(class_obj, ("class-field", class_obj, field))
        state._add_points_flow_edge(
            PointerFlowEdge(selector, class_binding, PointerFlowKind.NORMAL)
        )
        self._class_lookup_sources[key] = class_binding
        if state.get_attribute_presence(class_obj, field).must_exist:
            return class_binding
        state.register_class_inheritance_lookup(class_obj, field, selector)
        state.refresh_class_inheritance(class_obj, field, selector)
        base_sources = tuple(
            state.get_variable(
                class_obj.container_scope,
                class_obj.container_scope.context,
                base_var,
            )
            for base_var in class_obj.base_variables
        )
        if base_sources:
            state.dependencies.subscribe(
                ("class-lookup-bases", class_obj, field),
                base_sources,
                lambda: state.refresh_class_inheritance(class_obj, field, selector),
            )
        return class_binding

    def _defer_on_class_binding(
        self,
        solver: "PointerSolver",
        class_obj: ClassObject,
        field: Field,
        callback,
    ) -> None:
        """Invoke ``callback(class_binding)`` once ``class_binding`` is non-empty."""
        class_binding = self._class_lookup_source(solver, class_obj, field)
        if (
            class_binding in self._active_class_bindings
            or not solver.state.get_points_to(class_binding).is_empty()
        ):
            self._active_class_bindings.add(class_binding)
            callback(class_binding)
            return
        pending = self._pending_class_binding_consumers.get(class_binding)
        if pending is None:
            pending = []
            self._pending_class_binding_consumers[class_binding] = pending

            def flush() -> None:
                if solver.state.get_points_to(class_binding).is_empty():
                    return
                self._active_class_bindings.add(class_binding)
                callbacks = self._pending_class_binding_consumers.pop(class_binding, ())
                for cb in callbacks:
                    cb(class_binding)

            solver.state.dependencies.subscribe(
                ("class-binding-consumers", class_binding),
                (class_binding,),
                flush,
            )
        pending.append(callback)

    def _defer_instance_hook(
        self,
        solver: "PointerSolver",
        base_obj: InstanceObject,
        hook_field: Field,
        callback,
    ) -> None:
        """Invoke ``callback()`` only if ``hook_field`` exists on class or instance."""
        state = solver.state
        class_obj = base_obj.class_obj
        class_hook_key = (class_obj, hook_field)
        if class_hook_key in self._active_class_hooks or state.is_protocol_field_populated(
            base_obj, hook_field
        ):
            callback()
            return

        activated = False

        def activate_once() -> None:
            nonlocal activated
            if activated:
                return
            activated = True
            callback()

        state.register_protocol_field_listener(base_obj, hook_field, activate_once)

        class_binding = self._class_hook_bindings.get(class_hook_key)
        if class_binding is None:
            class_binding = self._class_lookup_source(solver, class_obj, hook_field)
            self._class_hook_bindings[class_hook_key] = class_binding
        if not state.get_points_to(class_binding).is_empty():
            self._active_class_hooks.add(class_hook_key)
            activate_once()
            return

        pending = self._pending_class_hook_callbacks.get(class_hook_key)
        if pending is None:
            pending = []
            self._pending_class_hook_callbacks[class_hook_key] = pending

            def flush_hook() -> None:
                if state.get_points_to(class_binding).is_empty():
                    return
                self._active_class_hooks.add(class_hook_key)
                callbacks = self._pending_class_hook_callbacks.pop(class_hook_key, ())
                for cb in callbacks:
                    cb()

            state.dependencies.subscribe(
                ("deferred-class-hook", class_hook_key),
                (class_binding,),
                flush_hook,
            )
        pending.append(activate_once)

    def _defer_on_getters(
        self,
        state,
        getters: GuardNode,
        lookup_key,
        apply_getters,
    ) -> None:
        """Subscribe ``apply_getters`` only after ``getters`` becomes non-empty."""
        if getters in self._active_getters or not state.get_points_to(getters).is_empty():
            self._active_getters.add(getters)
            state.dependencies.subscribe(
                ("property-getters", lookup_key),
                (getters,),
                apply_getters,
                run_initial=not state.get_points_to(getters).is_empty(),
            )
            return

        pending = self._pending_getter_callbacks.get(getters)
        if pending is None:
            pending = []
            self._pending_getter_callbacks[getters] = pending

            def flush_getters() -> None:
                if state.get_points_to(getters).is_empty():
                    return
                self._active_getters.add(getters)
                items = self._pending_getter_callbacks.pop(getters, ())
                for key, cb in items:
                    state.dependencies.subscribe(
                        ("property-getters", key),
                        (getters,),
                        cb,
                        run_initial=True,
                    )

            state.dependencies.subscribe(
                ("getters-active", getters),
                (getters,),
                flush_getters,
            )
        pending.append((lookup_key, apply_getters))

    @staticmethod
    def _is_builtin_property_descriptor(obj: "AbstractObject") -> bool:
        if not isinstance(obj, InstanceObject):
            return False
        qualname = getattr(getattr(obj.class_obj, "ir", None), "get_qualname", lambda: "")()
        return qualname == "_kcfa_descriptors.property"

    def _is_class_descriptor_candidate(
        self, solver: "PointerSolver", obj: "AbstractObject"
    ) -> bool:
        if self._is_builtin_property_descriptor(obj):
            return False
        if isinstance(obj, SuperObject):
            return True
        if isinstance(obj, InstanceObject):
            if solver.state.is_protocol_field_populated(obj, self._DUNDER_GET):
                return True
            if self._class_mro_declares(solver, obj.class_obj, "__get__"):
                return True
            provider = self._class_lookup_source(solver, obj.class_obj, self._DUNDER_GET)
            return not solver.state.get_points_to(provider).is_empty()
        return False

    def _watch_class_descriptor_magic(
        self,
        solver: "PointerSolver",
        class_obj: ClassObject,
        attr_field: Field,
        magic_field: Field,
        callback,
        *,
        instances_only: bool = False,
    ) -> None:
        """Invoke ``callback()`` only if a class-binding object may expose ``magic_field``."""
        state = solver.state
        class_binding = self._class_lookup_source(solver, class_obj, attr_field)
        watch_key = (class_binding, magic_field, instances_only)
        entry = self._descriptor_magic_watchers.get(watch_key)
        if entry is None:
            entry = {
                "active": False,
                "observed": set(),
                "watched_providers": set(),
                "callbacks": [],
            }
            self._descriptor_magic_watchers[watch_key] = entry

            def activate() -> None:
                if entry["active"]:
                    return
                entry["active"] = True
                callbacks = entry["callbacks"]
                entry["callbacks"] = []
                for cb in callbacks:
                    cb()

            def inspect_binding() -> None:
                if entry["active"]:
                    return
                for obj in state.get_points_to(class_binding):
                    if obj in entry["observed"]:
                        continue
                    entry["observed"].add(obj)
                    if instances_only:
                        if self._is_builtin_property_descriptor(obj):
                            continue
                        if isinstance(obj, SuperObject):
                            activate()
                            return
                        if not isinstance(obj, InstanceObject):
                            continue
                    else:
                        if isinstance(
                            obj, (NativeObject, SuperObject, DictViewObject, ModuleObject)
                        ):
                            activate()
                            return
                    if state.is_protocol_field_populated(obj, magic_field):
                        activate()
                        return
                    state.register_protocol_field_listener(obj, magic_field, activate)
                    target_cls = (
                        obj.class_obj
                        if isinstance(obj, InstanceObject)
                        else obj if isinstance(obj, ClassObject) else None
                    )
                    if target_cls is not None and target_cls not in entry["watched_providers"]:
                        entry["watched_providers"].add(target_cls)
                        provider_binding = self._class_lookup_source(
                            solver, target_cls, magic_field
                        )
                        if not state.get_points_to(provider_binding).is_empty():
                            activate()
                            return
                        state.dependencies.subscribe(
                            (
                                "desc-magic-provider",
                                class_binding,
                                magic_field,
                                instances_only,
                                target_cls,
                            ),
                            (provider_binding,),
                            lambda pb=provider_binding: (
                                activate() if not state.get_points_to(pb).is_empty() else None
                            ),
                        )

            inspect_binding()
            if not entry["active"]:
                state.dependencies.subscribe(
                    ("desc-magic-binding", class_binding, magic_field, instances_only),
                    (class_binding,),
                    inspect_binding,
                )

        if entry["active"]:
            callback()
        else:
            entry["callbacks"].append(callback)

    def _ensure_instance_binding_nodes(
        self,
        state,
        class_binding: ClassBindingNode,
        class_obj: ClassObject,
        field: Field,
        instance_obj: InstanceObject,
    ):
        binding_key = (class_obj, field, instance_obj)
        cached = self._instance_lookup_sources.get(binding_key)
        if cached is not None:
            return cached
        instance_binding = InstanceBindingNode(instance_obj, (class_obj, field))
        state._add_points_flow_edge(
            PointerFlowEdge(class_binding, instance_binding, PointerFlowKind.NORMAL)
        )
        ordinary = GuardNode(
            lambda _edge, pts: PointsToSet.from_objects(
                (
                    obj
                    for obj in pts
                    if not (
                        isinstance(obj, MethodObject)
                        and (obj.ir.is_getter or obj.ir.is_setter or obj.ir.is_deleter)
                    )
                ),
                arena=state.arena,
            )
        )
        state._add_points_flow_edge(
            PointerFlowEdge(instance_binding, ordinary, PointerFlowKind.NORMAL)
        )
        getters = GuardNode(
            lambda _edge, pts: PointsToSet.from_objects(
                (obj for obj in pts if isinstance(obj, MethodObject) and obj.ir.is_getter),
                arena=state.arena,
            )
        )
        state._add_points_flow_edge(
            PointerFlowEdge(instance_binding, getters, PointerFlowKind.NORMAL)
        )
        result = (instance_binding, ordinary, getters)
        self._instance_lookup_sources[binding_key] = result
        return result

    def _watch_property_accessor(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        base_obj: InstanceObject,
        class_obj: ClassObject,
        attr_field: Field,
        class_binding: ClassBindingNode,
        call_site,
        *,
        flag_name: str,
        args_factory,
        hook_tag: str,
    ) -> None:
        """Invoke ``@prop.setter`` or ``@prop.deleter`` methods when present on ``class_binding``."""
        state = solver.state
        applied = set()
        subscribed_instance = False

        def apply_instance_methods(instance_binding: InstanceBindingNode) -> None:
            for method in state.get_points_to(instance_binding):
                if not isinstance(method, MethodObject) or not getattr(method.ir, flag_name, False):
                    continue
                if method in applied:
                    continue
                applied.add(method)
                callee_var = self._make_temp_var(
                    hook_tag, call_site, stable_token(base_obj, method)
                )
                callee_ctx = state.get_variable(scope, context, callee_var)
                solver.handle_new_points_to(
                    callee_ctx, scope, PointsToSet.singleton(method, arena=state.arena)
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=callee_var,
                        args=args_factory(),
                        kwargs=(),
                        target=None,
                        call_site=call_site,
                    ),
                )

        def inspect_class_binding() -> None:
            nonlocal subscribed_instance
            if not any(
                isinstance(obj, (FunctionObject, MethodObject))
                and getattr(getattr(obj, "ir", None), flag_name, False)
                for obj in state.get_points_to(class_binding)
            ):
                return
            instance_binding, _ordinary, _getters = self._ensure_instance_binding_nodes(
                state, class_binding, class_obj, attr_field, base_obj
            )
            apply_instance_methods(instance_binding)
            if not subscribed_instance:
                subscribed_instance = True
                state.dependencies.subscribe(
                    (hook_tag, scope, context, base_obj, attr_field, call_site),
                    (instance_binding,),
                    lambda ib=instance_binding: apply_instance_methods(ib),
                )

        inspect_class_binding()
        state.dependencies.subscribe(
            (f"{hook_tag}-cls", scope, context, base_obj, attr_field, call_site),
            (class_binding,),
            inspect_class_binding,
        )

    def _ensure_plain_instance_source(
        self,
        solver: "PointerSolver",
        class_obj: ClassObject,
        attr_field: Field,
        attr_name: str,
        instance_obj: InstanceObject,
        class_binding: ClassBindingNode,
    ):
        state = solver.state
        instance_binding, ordinary, getters = self._ensure_instance_binding_nodes(
            state, class_binding, class_obj, attr_field, instance_obj
        )
        plain_key = (class_obj, attr_field, instance_obj)
        plain_class_values = self._plain_instance_sources.get(plain_key)
        if plain_class_values is None:
            owner_is_dataclass = self._is_dataclass_class(class_obj)

            def plain_class_objects(pts):
                dataclass_fields = getattr(solver, "_dataclass_field_names", {}).get(
                    class_obj, set()
                )
                for obj in pts:
                    if isinstance(obj, SlotDescriptorObject):
                        continue
                    if attr_name in dataclass_fields:
                        continue
                    if owner_is_dataclass and isinstance(obj, InstanceObject):
                        owner_name = getattr(obj.class_obj.ir, "get_qualname", lambda: "")()
                        if owner_name.rsplit(".", 1)[-1] == "Field":
                            continue
                    yield obj

            plain_class_values = GuardNode(
                lambda _edge, pts: PointsToSet.from_objects(
                    plain_class_objects(pts),
                    arena=state.arena,
                )
            )
            state._add_points_flow_edge(
                PointerFlowEdge(ordinary, plain_class_values, PointerFlowKind.NORMAL)
            )
            self._plain_instance_sources[plain_key] = plain_class_values
        return instance_binding, ordinary, getters, plain_class_values

    def _install_class_lookup(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: ClassObject,
        field: Field,
        target_ctx: "Ctx[Any]",
        *,
        instance_obj: Optional[InstanceObject] = None,
    ) -> None:
        state = solver.state
        lookup_key = (
            "class-lookup",
            class_obj,
            field,
            target_ctx,
            instance_obj,
        )
        if lookup_key in self._installed_field_lookups:
            return
        self._installed_field_lookups.add(lookup_key)

        if instance_obj is None:
            class_binding = self._class_lookup_source(solver, class_obj, field)
            plain_class_edge = GuardNode(
                lambda _edge, pts: PointsToSet.from_objects(
                    (obj for obj in pts if not self._is_class_descriptor_candidate(solver, obj)),
                    arena=state.arena,
                )
            )
            state._add_points_flow_edge(
                PointerFlowEdge(class_binding, plain_class_edge, PointerFlowKind.NORMAL)
            )
            state._add_points_flow_edge(
                PointerFlowEdge(
                    plain_class_edge,
                    state.normal_node(target_ctx),
                    PointerFlowKind.NORMAL,
                )
            )

            def install_class_descriptor_get() -> None:
                attr_tok = self._attr_token(field.name if field.name is not None else "<dynamic>")
                field_index = zlib.crc32(repr(field).encode("utf-8"))
                call_site = CallSite(
                    class_obj.ir,
                    scope_name=scope.stmt.get_qualname(),
                    index=field_index,
                )
                tok = f"{attr_tok}@{stable_token(class_obj, target_ctx)}"
                descriptor_var = self._make_temp_var("cls_descriptor", call_site, tok)
                descriptor_ctx = state.get_variable(scope, target_ctx.context, descriptor_var)
                desc_guard = GuardNode(
                    lambda _edge, pts: PointsToSet.from_objects(
                        (obj for obj in pts if self._is_class_descriptor_candidate(solver, obj)),
                        arena=state.arena,
                    )
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(class_binding, desc_guard, PointerFlowKind.NORMAL)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        desc_guard,
                        state.normal_node(descriptor_ctx),
                        PointerFlowKind.NORMAL,
                    )
                )
                descriptor_get_var = self._make_temp_var("cls_descriptor_get", call_site, tok)
                solver.add_constraint(
                    scope,
                    target_ctx.context,
                    LoadConstraint(
                        base=descriptor_var,
                        field=self._DUNDER_GET,
                        target=descriptor_get_var,
                    ),
                )
                none_var = self._make_temp_var("cls_desc_none", call_site, tok)
                none_ctx = state.get_variable(scope, target_ctx.context, none_var)
                none_obj = ConstantObject(
                    class_obj.context,
                    AllocSite(
                        f"<class-descriptor-none:{stable_token(class_obj, field)}>",
                        AllocKind.CONSTANT,
                    ),
                    None,
                )
                solver.handle_new_points_to(
                    none_ctx,
                    scope,
                    PointsToSet.singleton(none_obj, arena=state.arena),
                )
                cls_var = self._make_object_var(
                    solver,
                    scope,
                    class_obj,
                    "cls_desc_owner",
                    call_site,
                    tok,
                )
                solver._schedule_optional_call(
                    scope,
                    target_ctx.context,
                    state.get_variable(scope, target_ctx.context, descriptor_get_var),
                    ("class-descriptor-read", lookup_key),
                    lambda _callee: (none_var, cls_var),
                    (),
                    target_ctx.content,
                    call_site,
                )

            self._watch_class_descriptor_magic(
                solver,
                class_obj,
                field,
                self._DUNDER_GET,
                install_class_descriptor_get,
                instances_only=True,
            )
            return

        def connect_instance_lookup(class_binding: ClassBindingNode) -> None:
            _instance_binding, ordinary, getters = self._ensure_instance_binding_nodes(
                state, class_binding, class_obj, field, instance_obj
            )
            applied = set()

            def apply_getters():
                for method in state.get_points_to(getters):
                    if not isinstance(method, MethodObject) or not method.ir.is_getter:
                        continue
                    if method in applied:
                        continue
                    applied.add(method)
                    callee = Variable(
                        f"$getter@{stable_token(lookup_key, method)}", VariableKind.TEMPORARY
                    )
                    callee_ctx = state.get_variable(scope, target_ctx.context, callee)
                    solver.handle_new_points_to(
                        callee_ctx,
                        scope,
                        PointsToSet.singleton(method, arena=state.arena),
                    )
                    solver.add_constraint(
                        scope,
                        target_ctx.context,
                        CallConstraint(
                            callee=callee,
                            args=(),
                            kwargs=(),
                            target=target_ctx.content,
                            call_site=CallSite(method.ir, scope_name=scope.stmt.get_qualname()),
                        ),
                    )

            self._defer_on_getters(state, getters, lookup_key, apply_getters)
            state._add_points_flow_edge(
                PointerFlowEdge(
                    ordinary,
                    state.normal_node(target_ctx),
                    PointerFlowKind.NORMAL,
                )
            )

        self._defer_on_class_binding(solver, class_obj, field, connect_instance_lookup)

    def _install_super_lookup(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        super_obj: SuperObject,
        field: Field,
        target_ctx: "Ctx[Any]",
    ) -> None:
        if super_obj.start_type is None or super_obj.receiver_type is None:
            # Pending allocation marker; resolved variants arrive
            # incrementally from SuperResolveProcessor.
            return
        key = ("super-lookup", super_obj, field, target_ctx)
        if key in self._installed_field_lookups:
            return
        self._installed_field_lookups.add(key)
        selector = SelectorNode()
        source_node = selector
        if super_obj.instance_obj is not None:
            binding = InstanceBindingNode(super_obj.instance_obj, key)
            solver.state._add_points_flow_edge(
                PointerFlowEdge(selector, binding, PointerFlowKind.NORMAL)
            )
            source_node = binding
        solver.state._add_points_flow_edge(
            PointerFlowEdge(
                source_node,
                NormalNode(target_ctx),
                PointerFlowKind.NORMAL,
            )
        )
        self._refresh_super_lookup(solver, super_obj, field, selector, scope)
        receiver_type = super_obj.receiver_type
        if receiver_type is None:
            return
        if receiver_type.kind is TypeRefKind.USER and isinstance(receiver_type.target, ClassObject):
            receiver_class = receiver_type.target
            sources = [("class-variants", receiver_class)]
            sources.extend(
                solver.state.get_variable(
                    receiver_class.container_scope,
                    receiver_class.container_scope.context,
                    base_var,
                )
                for base_var in receiver_class.base_variables
            )
            solver.state.dependencies.subscribe(
                ("super-lookup-mro", *key),
                sources,
                lambda: self._refresh_super_lookup(solver, super_obj, field, selector, scope),
            )

    def _refresh_super_lookup(
        self,
        solver: "PointerSolver",
        super_obj: SuperObject,
        field: Field,
        selector: SelectorNode,
        scope: "Scope",
    ) -> None:
        """Install candidates after ``start_type`` in each receiver MRO."""
        state = solver.state
        start_type = super_obj.start_type
        receiver_type = super_obj.receiver_type
        if start_type is None or receiver_type is None:
            return
        mro_alternatives = []
        if receiver_type.kind is TypeRefKind.USER and isinstance(receiver_type.target, ClassObject):
            variants = state.class_variants(receiver_type.target)
            for variant in variants:
                if variant.metaclass == start_type:
                    # ``super()`` inside a metaclass method: the receiver is an
                    # *instance* of the start type, so Python searches the
                    # metaclass's own MRO (``type(A).__mro__``), not A's class
                    # MRO.  Without this ``super().__call__`` found nothing.
                    mro_alternatives.append(state.types.mro(variant.metaclass))
                else:
                    mro_alternatives.append(variant.mro)
        if not mro_alternatives:
            mro_alternatives.append(state.types.mro(receiver_type))

        for mro in mro_alternatives:
            try:
                start_index = mro.index(start_type)
            except ValueError:
                # This concrete alternative raises TypeError at runtime.
                continue
            candidate_index = 0
            for type_ref in mro[start_index + 1 :]:
                if type_ref.kind is not TypeRefKind.USER or not isinstance(
                    type_ref.target, ClassObject
                ):
                    if self._install_builtin_super_candidate(
                        solver, super_obj, type_ref, field, selector, scope
                    ):
                        break
                    # Builtin/native member summaries are not yet expressible
                    # as PFG cells. Preserve completeness metadata instead of
                    # silently treating them as absent.
                    solver.mark_semantic_incomplete(scopes=(scope,))
                    continue
                candidate = type_ref.target
                state._add_inherited_field_candidate(candidate, field, selector, candidate_index)
                candidate_index += 1
                if state.get_attribute_presence(candidate, field).must_exist:
                    break

    def _install_builtin_super_candidate(
        self,
        solver: "PointerSolver",
        super_obj: SuperObject,
        type_ref,
        field: Field,
        selector: SelectorNode,
        scope: "Scope",
    ) -> bool:
        """Expose builtin ``super()`` candidates that have no PFG cells.

        ``type.__call__`` covers metaclass delegation, while
        ``object.__new__`` / ``object.__init__`` cover the implicit ``object``
        base every class has.  Without the latter, ``super().__new__(cls)``
        (the idiomatic form used by singletons and metaclasses) left the
        constructed instance unbound.
        """
        if field.kind is not FieldKind.ATTRIBUTE or type_ref.kind is not TypeRefKind.BUILTIN:
            return False
        state = solver.state
        receiver = super_obj.receiver
        self_var = None
        if (
            type_ref.name in state.BUILTIN_METHOD_BASES
            and field.name in state._get_builtin_methods_for_type(type_ref.name)
            and receiver is not None
        ):
            method_receiver = receiver
        elif (
            type_ref.name == "object"
            and field.name in {"__init__", "__getattribute__", "__setattr__", "__delattr__"}
            and isinstance(receiver, InstanceObject)
        ):
            method_receiver = receiver
        elif (
            type_ref.name in BUILTIN_EXCEPTION_NAMES
            and field.name in {"__init__", "__new__"}
            and isinstance(receiver, InstanceObject)
        ):
            method_receiver = ObjectFactory.create_builtin_function(
                type_ref.name, super_obj.context
            )
            key = (super_obj, field, type_ref)
            self_var = Variable(f"$super_exc_self@{stable_token(key)}", VariableKind.TEMPORARY)
            self_ctx = state.get_variable(scope, scope.context, self_var)
            solver.handle_new_points_to(
                self_ctx, scope, PointsToSet.singleton(receiver, arena=state.arena)
            )
        elif field.name in self._BUILTIN_METAMETHODS and isinstance(receiver, ClassObject):
            if type_ref.name == "type":
                if field.name == "__call__":
                    method_receiver = receiver
                elif field.name in {"__new__", "__init__"}:
                    method_receiver = ObjectFactory.create_builtin_function(
                        "type", super_obj.context
                    )
                else:
                    return False
            elif type_ref.name in (
                {"object"}
                | state.BUILTIN_METHOD_BASES
                | {"int", "float", "bool"}
                | BUILTIN_EXCEPTION_NAMES
            ):
                allowed = {"__new__", "__init__"}
                if type_ref.name == "object":
                    allowed.add("__init_subclass__")
                if field.name not in allowed:
                    return False
                method_receiver = ObjectFactory.create_builtin_function(
                    type_ref.name, super_obj.context
                )
            else:
                return False
        else:
            return False
        key = (super_obj, field, type_ref)
        if key in self._installed_builtin_super:
            return True
        self._installed_builtin_super.add(key)
        state = solver.state
        method_obj = BuiltinMethodObject(
            context=super_obj.context,
            alloc_site=AllocSite(stmt=f"<builtin_method:{field.name}>", kind=AllocKind.BUILTIN),
            method_name=field.name,
            receiver=method_receiver,
            receiver_var=self_var,
        )
        method_var = Variable(f"$super_builtin@{stable_token(key)}", VariableKind.TEMPORARY)
        method_ctx = state.get_variable(scope, scope.context, method_var)
        solver.handle_new_points_to(
            method_ctx, scope, PointsToSet.singleton(method_obj, arena=state.arena)
        )
        edge = PointerFlowEdge(state.normal_node(method_ctx), selector, PointerFlowKind.NORMAL)
        selector.add_edge(edge, 1 << 20)
        state._add_points_flow_edge(edge)
        return True

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        state = solver.state
        if isinstance(constraint, AttrReadConstraint):
            base_ctx = state.get_variable(scope, scope.context, constraint.base)
            state.constraints.add(scope, base_ctx, constraint)
            base_pts = state.get_points_to(base_ctx)
            if not base_pts.is_empty():
                self._apply_attr_read(solver, scope, base_ctx, constraint, base_pts)
            return True
        if isinstance(constraint, AttrWriteConstraint):
            base_ctx = state.get_variable(scope, scope.context, constraint.base)
            state.constraints.add(scope, base_ctx, constraint)
            base_pts = state.get_points_to(base_ctx)
            if not base_pts.is_empty():
                self._apply_attr_write(solver, scope, base_ctx, constraint, base_pts)
            return True
        if isinstance(constraint, AttrDeleteConstraint):
            base_ctx = state.get_variable(scope, scope.context, constraint.base)
            state.constraints.add(scope, base_ctx, constraint)
            base_pts = state.get_points_to(base_ctx)
            if not base_pts.is_empty():
                self._apply_attr_delete(solver, scope, base_ctx, constraint, base_pts)
            return True
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        if isinstance(constraint, AttrReadConstraint):
            self._apply_attr_read(solver, scope, target, constraint, pts)
            return True
        if isinstance(constraint, AttrWriteConstraint):
            self._apply_attr_write(solver, scope, target, constraint, pts)
            return True
        if isinstance(constraint, AttrDeleteConstraint):
            self._apply_attr_delete(solver, scope, target, constraint, pts)
            return True
        return False

    def _apply_attr_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_ctx: "Ctx[Any]",
        constraint: AttrReadConstraint,
        pts: "PointsToSet",
    ) -> None:
        attr_field, attr_name = self._resolve_attr(constraint.attr)
        non_instances = []
        target_name = getattr(constraint.target, "name", "")
        skip_non_instances = target_name.startswith("$optional_callee@fstr_")
        for base_obj in pts:
            if isinstance(base_obj, InstanceObject):
                self._apply_instance_attr_read(
                    solver=solver,
                    scope=scope,
                    base_obj=base_obj,
                    attr_field=attr_field,
                    attr_name=attr_name,
                    target_var=constraint.target,
                    call_site=constraint.call_site,
                )
            elif not skip_non_instances:
                non_instances.append(base_obj)
        if non_instances:
            solver._apply_load(
                scope,
                base_ctx,
                LoadConstraint(
                    base=constraint.base,
                    field=attr_field,
                    target=constraint.target,
                    site=constraint.call_site.statement,
                ),
                PointsToSet.from_objects(non_instances, arena=solver.state.arena),
            )

    def _apply_attr_write(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_ctx: "Ctx[Any]",
        constraint: AttrWriteConstraint,
        pts: "PointsToSet",
    ) -> None:
        attr_field, attr_name = self._resolve_attr(constraint.attr)
        non_instances = []
        for base_obj in pts:
            if isinstance(base_obj, InstanceObject):
                self._apply_instance_attr_write(
                    solver=solver,
                    scope=scope,
                    base_obj=base_obj,
                    attr_field=attr_field,
                    attr_name=attr_name,
                    source_var=constraint.source,
                    call_site=constraint.call_site,
                )
            else:
                non_instances.append(base_obj)
        if non_instances:
            site = getattr(constraint.call_site, "statement", constraint.call_site)
            solver._apply_store(
                scope,
                base_ctx,
                StoreConstraint(
                    base=constraint.base,
                    field=attr_field,
                    source=constraint.source,
                    site=site,
                ),
                PointsToSet.from_objects(non_instances, arena=solver.state.arena),
            )

    def _apply_attr_delete(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_ctx: "Ctx[Any]",
        constraint: AttrDeleteConstraint,
        pts: "PointsToSet",
    ) -> None:
        attr_field, attr_name = self._resolve_attr(constraint.attr)
        for base_obj in pts:
            if isinstance(base_obj, InstanceObject):
                self._apply_instance_attr_delete(
                    solver,
                    scope,
                    base_obj,
                    attr_field,
                    attr_name,
                    constraint.call_site,
                )
            # A union-only heap cannot retract a raw cell for class/module
            # deletion.  Retaining the old value is the sound may-analysis
            # result; instance protocol effects are modeled below.

    def _apply_instance_attr_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: InstanceObject,
        attr_field: Field,
        attr_name: str,
        target_var: Variable,
        call_site,
    ) -> None:
        state = solver.state
        context = scope.context
        target_ctx = state.get_variable(scope, context, target_var)
        class_obj = base_obj.class_obj
        lookup_key = ("instance-read", scope, base_obj, attr_field, target_ctx, call_site)
        if lookup_key in self._installed_field_lookups:
            return
        # The edges and subscriptions below observe future field growth.
        # Reinstalling them creates fresh identity-based selectors/guards,
        # even though the semantic lookup itself has not changed.
        self._installed_field_lookups.add(lookup_key)
        if attr_name == "__class__":
            state._worklist.add(
                (
                    scope,
                    state.normal_node(target_ctx),
                    PointsToSet.singleton(class_obj, arena=state.arena),
                )
            )
            return
        if attr_name == "__getitem__":
            # ``dict.__getitem__`` raises for a missing key; a dict subclass
            # that defines ``__missing__`` then calls it.  Add it as a second
            # callee candidate (a may-over-approximation), otherwise
            # ``D()["x"]`` silently returned an empty, "complete" set.
            self._install_class_lookup(
                solver,
                scope,
                class_obj,
                attr("__missing__"),
                target_ctx,
                instance_obj=base_obj,
            )
        if attr_name == "__dict__":
            # ``obj.__dict__`` is a live view over the instance's attribute
            # cells, not an independent dictionary.  Redirecting reads and
            # writes through this view keeps ``obj.__dict__[k] = v`` and
            # ``obj.k = v`` consistent.
            view = DictViewObject(
                context=base_obj.context,
                alloc_site=AllocSite(f"<dict-view:{stable_token(base_obj)}>", AllocKind.DICT),
                instance=base_obj,
            )
            state._worklist.add(
                (
                    scope,
                    state.normal_node(target_ctx),
                    PointsToSet.singleton(view, arena=state.arena),
                )
            )
            return
        attr_token = None

        def get_attr_token() -> str:
            nonlocal attr_token
            if attr_token is None:
                attr_token = self._attr_token(attr_name)
            return attr_token

        def instance_var():
            return self._make_object_var(
                solver,
                scope,
                base_obj,
                "attr_self",
                call_site,
                f"{get_attr_token()}@{stable_token(base_obj)}",
            )

        def class_var():
            return self._make_object_var(
                solver,
                scope,
                class_obj,
                "attr_cls",
                call_site,
                f"{get_attr_token()}@{stable_token(class_obj)}",
            )

        def hook_args(_callee):
            return (self._make_const_name_var(solver, scope, attr_name, call_site),)

        builtin_base = state.builtin_base_name(class_obj)
        if builtin_base and attr_name in state._get_builtin_methods_for_type(builtin_base):
            # ``class B(list)`` instances expose the list method table.
            method_obj = BuiltinMethodObject(
                context=context,
                alloc_site=AllocSite(stmt=f"<builtin_method:{attr_name}>", kind=AllocKind.BUILTIN),
                method_name=attr_name,
                receiver=base_obj,
                receiver_var=instance_var(),
            )
            state._worklist.add(
                (
                    scope,
                    state.normal_node(target_ctx),
                    PointsToSet.singleton(method_obj, arena=state.arena),
                )
            )
        if attr_name not in self._READ_INTERCEPT_SKIP:
            self._defer_instance_hook(
                solver,
                base_obj,
                self._DUNDER_GETATTRIBUTE,
                lambda: solver._install_optional_object_method_call(
                    scope,
                    context,
                    owner=base_obj,
                    field=self._DUNDER_GETATTRIBUTE,
                    key_=("attribute-hook", lookup_key, "__getattribute__"),
                    args_factory=hook_args,
                    kwargs=(),
                    target=target_var,
                    call_site=call_site,
                ),
            )

        # These candidates are all may-values; no priority filtering occurs.
        # Join directly into the result instead of scheduling an extra union node.
        result_node = state.normal_node(target_ctx)

        if state.instance_field_allowed(class_obj, attr_field):
            instance_field = state.raw_field(scope, context, base_obj, attr_field)
            # Suppressing an instance value requires proving that the class
            # field is a data descriptor on every abstract execution.  Until
            # descriptor-kind facts carry their own may/must lattice, retain
            # the instance value whenever an instance-dict cell is possible.
            # Instance ``__dict__`` entries are plain values: unlike class
            # attributes they do not get descriptor binding.
            instance_edge = PointerFlowEdge(
                state.normal_node(instance_field), result_node, PointerFlowKind.NORMAL
            )
            state._add_points_flow_edge(instance_edge)

        if attr_field == self._DYNAMIC_ATTR_FIELD:
            state.register_dynamic_attr_wildcard_reader(base_obj, target_ctx)
        elif not is_dunder_name(attr_field.name):
            # ``setattr(obj, <non-constant name>, value)`` writes the dynamic
            # cell; any named read may observe it.
            state.register_dynamic_attr_reader(scope, context, base_obj, target_ctx)

        def install_class_and_descriptor_flow(class_binding: ClassBindingNode) -> None:
            _instance_binding, ordinary, getters, plain_class_values = (
                self._ensure_plain_instance_source(
                    solver,
                    class_obj,
                    attr_field,
                    attr_name,
                    base_obj,
                    class_binding,
                )
            )
            getter_lookup_key = ("class-lookup", class_obj, attr_field, target_ctx, base_obj)
            applied = set()

            def apply_getters():
                for method in state.get_points_to(getters):
                    if not isinstance(method, MethodObject) or not method.ir.is_getter:
                        continue
                    if method in applied:
                        continue
                    applied.add(method)
                    callee = Variable(
                        f"$getter@{stable_token(getter_lookup_key, method)}",
                        VariableKind.TEMPORARY,
                    )
                    callee_ctx = state.get_variable(scope, target_ctx.context, callee)
                    solver.handle_new_points_to(
                        callee_ctx,
                        scope,
                        PointsToSet.singleton(method, arena=state.arena),
                    )
                    solver.add_constraint(
                        scope,
                        target_ctx.context,
                        CallConstraint(
                            callee=callee,
                            args=(),
                            kwargs=(),
                            target=target_ctx.content,
                            call_site=CallSite(method.ir, scope_name=scope.stmt.get_qualname()),
                        ),
                    )

            self._defer_on_getters(state, getters, getter_lookup_key, apply_getters)
            state._add_points_flow_edge(
                PointerFlowEdge(plain_class_values, result_node, PointerFlowKind.NORMAL)
            )

            def install_descriptor_get() -> None:
                tok = f"{get_attr_token()}@{stable_token(base_obj)}"
                descriptor_var = self._make_temp_var("descriptor", call_site, tok)
                descriptor_ctx = state.get_variable(scope, context, descriptor_var)
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        ordinary,
                        state.normal_node(descriptor_ctx),
                        PointerFlowKind.NORMAL,
                    )
                )
                descriptor_get_var = self._make_temp_var("descriptor_get", call_site, tok)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=descriptor_var,
                        field=self._DUNDER_GET,
                        target=descriptor_get_var,
                    ),
                )
                solver._schedule_optional_call(
                    scope,
                    context,
                    state.get_variable(scope, context, descriptor_get_var),
                    ("descriptor-read", lookup_key),
                    lambda _callee: (instance_var(), class_var()),
                    (),
                    target_var,
                    call_site,
                )

            self._watch_class_descriptor_magic(
                solver,
                class_obj,
                attr_field,
                self._DUNDER_GET,
                install_descriptor_get,
            )

        self._defer_on_class_binding(
            solver, class_obj, attr_field, install_class_and_descriptor_flow
        )

        if attr_name not in self._READ_INTERCEPT_SKIP and attr_name not in self._OBJECT_OWNED_ATTRS:

            def install_getattr_if_missing() -> None:
                if attr_field != self._DYNAMIC_ATTR_FIELD and self._class_mro_declares(
                    solver, class_obj, attr_name
                ):
                    return
                solver._install_optional_object_method_call(
                    scope,
                    context,
                    owner=base_obj,
                    field=self._DUNDER_GETATTR,
                    key_=("attribute-hook", lookup_key, "__getattr__"),
                    args_factory=hook_args,
                    kwargs=(),
                    target=target_var,
                    call_site=call_site,
                )

            self._defer_instance_hook(
                solver,
                base_obj,
                self._DUNDER_GETATTR,
                install_getattr_if_missing,
            )

    def _apply_instance_attr_write(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: InstanceObject,
        attr_field: Field,
        attr_name: str,
        source_var: Variable,
        call_site,
    ) -> None:
        state = solver.state
        context = scope.context
        source_ctx = state.get_variable(scope, context, source_var)
        class_obj = base_obj.class_obj
        write_key = ("instance-write", scope, base_obj, attr_field, source_ctx, call_site)
        if write_key in self._installed_field_lookups:
            return
        self._installed_field_lookups.add(write_key)

        attr_token = None

        def get_attr_token() -> str:
            nonlocal attr_token
            if attr_token is None:
                attr_token = self._attr_token(attr_name)
            return attr_token

        def inst_var():
            return self._make_object_var(
                solver,
                scope,
                base_obj,
                "attr_self",
                call_site,
                f"{get_attr_token()}@{stable_token(base_obj)}",
            )

        # Keep the ordinary instance write unless a data descriptor is known on
        # every abstract execution.  The PFG cannot retract a write that escaped
        # before descriptor discovery.
        if state.instance_field_allowed(class_obj, attr_field):
            if attr_field == self._DYNAMIC_ATTR_FIELD:
                instance_field = state.activate_dynamic_attr_writer(scope, context, base_obj)
            else:
                instance_field = state.raw_field(scope, context, base_obj, attr_field)
                if not is_dunder_name(attr_field.name):
                    state.register_named_attr_writer(base_obj, instance_field)
            state._add_var_points_flow(source_ctx, instance_field)

        # Route every current and future descriptor candidate through __set__
        # lazily when the class attribute becomes non-empty and may provide __set__.
        def install_descriptor_set(class_binding: ClassBindingNode) -> None:
            def wire_set() -> None:
                tok = f"{get_attr_token()}@{stable_token(base_obj)}"
                descriptor_var = self._make_temp_var("descriptor", call_site, tok)
                descriptor_ctx = state.get_variable(scope, context, descriptor_var)
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        class_binding,
                        state.normal_node(descriptor_ctx),
                        PointerFlowKind.NORMAL,
                    )
                )
                set_var = self._make_temp_var("descriptor_set", call_site, tok)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=descriptor_var,
                        field=self._DUNDER_SET,
                        target=set_var,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=set_var,
                        args=(inst_var(), source_var),
                        kwargs=(),
                        target=None,
                        call_site=call_site,
                    ),
                )

            self._watch_class_descriptor_magic(
                solver,
                class_obj,
                attr_field,
                self._DUNDER_SET,
                wire_set,
            )
            self._watch_property_accessor(
                solver,
                scope,
                context,
                base_obj,
                class_obj,
                attr_field,
                class_binding,
                call_site,
                flag_name="is_setter",
                args_factory=lambda: (source_var,),
                hook_tag="property-setter",
            )

        self._defer_on_class_binding(solver, class_obj, attr_field, install_descriptor_set)

        if attr_name not in self._WRITE_INTERCEPT_SKIP:

            def wire_setattr() -> None:
                tok = f"{get_attr_token()}@{stable_token(base_obj)}"
                setattr_var = self._make_temp_var("setattr", call_site, tok)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=inst_var(),
                        field=self._DUNDER_SETATTR,
                        target=setattr_var,
                    ),
                )
                name_var = self._make_const_name_var(solver, scope, attr_name, call_site)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=setattr_var,
                        args=(name_var, source_var),
                        kwargs=(),
                        target=None,
                        call_site=call_site,
                    ),
                )

            self._defer_instance_hook(solver, base_obj, self._DUNDER_SETATTR, wire_setattr)

    def _apply_instance_attr_delete(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: InstanceObject,
        attr_field: Field,
        attr_name: str,
        call_site,
    ) -> None:
        context = scope.context
        state = solver.state
        class_obj = base_obj.class_obj
        del_key = ("instance-delete", scope, base_obj, attr_field, call_site)
        if del_key in self._installed_field_lookups:
            return
        self._installed_field_lookups.add(del_key)

        token_val = None

        def get_token() -> str:
            nonlocal token_val
            if token_val is None:
                token_val = f"{self._attr_token(attr_name)}@{stable_token(base_obj)}"
            return token_val

        def inst_var():
            return self._make_object_var(
                solver, scope, base_obj, "attr_delete_self", call_site, get_token()
            )

        def install_descriptor_delete(class_binding: ClassBindingNode) -> None:
            def wire_delete() -> None:
                tok = get_token()
                descriptor_var = self._make_temp_var("delete_descriptor", call_site, tok)
                descriptor_ctx = state.get_variable(scope, context, descriptor_var)
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        class_binding,
                        state.normal_node(descriptor_ctx),
                        PointerFlowKind.NORMAL,
                    )
                )
                delete_var = self._make_temp_var("descriptor_delete", call_site, tok)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=descriptor_var,
                        field=self._DUNDER_DELETE,
                        target=delete_var,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=delete_var,
                        args=(inst_var(),),
                        kwargs=(),
                        target=None,
                        call_site=call_site,
                    ),
                )

            self._watch_class_descriptor_magic(
                solver,
                class_obj,
                attr_field,
                self._DUNDER_DELETE,
                wire_delete,
            )
            self._watch_property_accessor(
                solver,
                scope,
                context,
                base_obj,
                class_obj,
                attr_field,
                class_binding,
                call_site,
                flag_name="is_deleter",
                args_factory=lambda: (),
                hook_tag="property-deleter",
            )

        self._defer_on_class_binding(solver, class_obj, attr_field, install_descriptor_delete)

        def wire_delattr() -> None:
            delattr_var = self._make_temp_var("delattr", call_site, get_token())
            solver.add_constraint(
                scope,
                context,
                LoadConstraint(
                    base=inst_var(),
                    field=self._DUNDER_DELATTR,
                    target=delattr_var,
                ),
            )
            name_var = self._make_const_name_var(solver, scope, attr_name, call_site)
            solver.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=delattr_var,
                    args=(name_var,),
                    kwargs=(),
                    target=None,
                    call_site=call_site,
                ),
            )

        self._defer_instance_hook(solver, base_obj, self._DUNDER_DELATTR, wire_delattr)

    @staticmethod
    def _is_dataclass_class(class_obj: ClassObject) -> bool:
        """Whether ``class_obj`` has a ``@dataclass`` style decorator."""
        stmt = getattr(getattr(class_obj, "alloc_site", None), "stmt", None)
        if stmt is None:
            return False
        for decorator in getattr(stmt, "decorator_list", ()) or ():
            expr = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(expr, ast.Name) and expr.id == "dataclass":
                return True
            if isinstance(expr, ast.Attribute) and expr.attr == "dataclass":
                return True
        return False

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
            assign = ast.Assign(
                targets=[ast.Name(id=var_name, ctx=ast.Store())],
                value=ast.Constant(value=name),
            )
            const_assign = IRAssign(assign)
            alloc_site = AllocSite.from_ir_node(const_assign, AllocKind.CONSTANT)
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


# Compatibility alias for the pre-service migration name.
AttributeSemanticsProcessor = AttributeResolver
