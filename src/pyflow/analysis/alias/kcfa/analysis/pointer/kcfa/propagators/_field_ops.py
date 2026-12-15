"""Inheritance edges, field loads/stores, module __getattr__, and hashable-store hooks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Set, TYPE_CHECKING


from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..call_binding import default_owner
from ..constraints import (
    AttrReadConstraint,
    CallConstraint,
    InheritanceConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import AbstractContext, CallSite, Ctx, Scope
from ..events import PointerEvent, PointerEventKind
from ..heap_model import (
    Field,
    FieldKind,
    attr,
    dict_keys,
    dynamic_attr,
    elem,
    elem_only,
    is_dunder_name,
    key,
)
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    DictObject,
    FrozenSetObject,
    DictViewObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    MethodObject,
    ModuleObject,
    NativeObject,
    SetObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode, PointerFlowEdge, PointerFlowKind
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _FieldOperationsMixin:
    """Inheritance edges, field loads/stores, module __getattr__, and hashable-store hooks."""

    @staticmethod
    def _dict_view_field(field: Optional["Field"]) -> "Field":
        """Map a ``__dict__`` view field to the owning instance's field."""
        if field is None:
            return dynamic_attr()
        if field == dict_keys():
            return field
        if field.kind in (FieldKind.KEY, FieldKind.ATTRIBUTE) and isinstance(field.name, str):
            return attr(field.name)
        if field.kind is FieldKind.KEY:
            # Keep non-string dict keys isolated instead of triggering wildcard
            # dynamic-attribute pollution on all instance attributes.
            return field
        if field.kind is FieldKind.ELEMENT:
            return field
        # elem_only()/value()/dynamic_attr() represent unknown keys; route them
        # through the dynamic attribute cell so unknown-key writes stay sound.
        return dynamic_attr()

    def _install_module_getattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_obj: "ModuleObject",
        module_scope: "Scope",
        attr_name: str,
        target: "Variable",
    ) -> None:
        """Model PEP 562 module-level ``__getattr__(name)`` fallbacks."""
        getattr_var = Variable(name="__getattr__", kind=VariableKind.GLOBAL)
        getattr_ctx = self.state.get_variable(module_scope, module_scope.context, getattr_var)
        token = stable_token((scope, context, module_obj, target))
        installed: set = set()

        def emit() -> None:
            if self.state.get_points_to(getattr_ctx).is_empty():
                return
            if attr_name in installed:
                return
            installed.add(attr_name)
            name_var = Variable(
                name=f"$module_getattr_name@{token}:{attr_name}",
                kind=VariableKind.TEMPORARY,
            )
            name_ctx = self.state.get_variable(scope, context, name_var)
            const = ConstantObject(
                context,
                AllocSite(f"<module-getattr-name:{token}:{attr_name}>", AllocKind.CONSTANT),
                attr_name,
            )
            self.solver.handle_new_points_to(
                name_ctx, scope, PointsToSet.singleton(const, arena=self.state.arena)
            )
            callee_var = Variable(
                name=f"$module_getattr_callee@{token}:{attr_name}",
                kind=VariableKind.TEMPORARY,
            )
            callee_ctx = self.state.get_variable(scope, context, callee_var)
            self.state._add_var_points_flow(getattr_ctx, callee_ctx)
            self.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=callee_var,
                    args=(name_var,),
                    kwargs=(),
                    target=target,
                    call_site=CallSite(
                        statement=module_scope.stmt,
                        scope_name=module_scope.stmt.get_qualname(),
                        index=60,
                    ),
                ),
            )

        if not self.state.get_points_to(getattr_ctx).is_empty():
            emit()
            return

        self.state.dependencies.subscribe_once_nonempty(
            ("module-getattr", scope, context, module_obj, attr_name, target),
            (getattr_ctx,),
            emit,
        )

    def _apply_load(self, scope: "Scope", variable: "Ctx", c: "LoadConstraint", pts: "PointsToSet"):
        """Apply load constraint: target = base.field or target = base[index]."""
        context = scope.context
        target_var = self.state.get_variable(scope, context, c.target)

        for base_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.LOAD, scope, context, c, base_obj)
            )
            if c.field == attr("__class__"):
                builtin = self.state.types.runtime_builtin_class(
                    base_obj,
                    self.context_selector.empty_context() if self.context_selector else context,
                )
                if builtin is not None:
                    self.solver.handle_new_points_to(
                        target_var, scope, PointsToSet.singleton(builtin, arena=self.state.arena)
                    )
                    if not isinstance(base_obj, BuiltinInstanceObject):
                        continue

            if (
                c.field is not None
                and c.field.kind == FieldKind.ATTRIBUTE
                and not is_dunder_name(c.field.name)
            ):
                # ``setattr(obj, <non-constant name>, value)`` stores into the
                # unknown-attribute cell.  Any attribute read on such an object
                # may observe that value; without this join a dynamically
                # populated object (``__init__(**kwargs)``, dataclasses,
                # config/ORM models) lost every field it was given.
                self.state.register_dynamic_attr_reader(scope, context, base_obj, target_var)

            if isinstance(base_obj, DictViewObject):
                if (
                    c.field is not None
                    and c.field.kind is FieldKind.ATTRIBUTE
                    and c.field.name
                    and c.field.name in self.state._get_builtin_methods_for_type("dict")
                ):
                    method_obj = BuiltinMethodObject(
                        context=context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{c.field.name}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=c.field.name,
                        receiver=base_obj,
                        receiver_var=c.base,
                    )
                    self.state._worklist.add(
                        (
                            scope,
                            NormalNode(target_var),
                            PointsToSet.singleton(method_obj, self.state.arena),
                        )
                    )
                    continue
                view_field = self._dict_view_field(c.field)
                if view_field in (dict_keys(), elem()) and self.builtin_manager is not None:
                    handler = self.builtin_manager.get_handler()
                    handler.connect_attribute_mapping(scope, context, base_obj.instance, base_obj)
                    if view_field == elem():
                        self.state._add_var_points_flow(
                            self.state.raw_field(scope, context, base_obj, elem()), target_var
                        )
                field_access = self.state.raw_field(scope, context, base_obj.instance, view_field)
                self.state._add_var_points_flow(field_access, target_var)
                if view_field.kind is FieldKind.ATTRIBUTE and not is_dunder_name(view_field.name):
                    self.state.register_dynamic_attr_reader(
                        scope, context, base_obj.instance, target_var
                    )
                elif view_field.kind is FieldKind.KEY:
                    self.state.register_dynamic_attr_reader(
                        scope, context, base_obj.instance, target_var
                    )
                elif view_field.kind is FieldKind.ELEMENT:
                    dyn_access = self.state.raw_field(
                        scope, context, base_obj.instance, self._DYNAMIC_ATTR_FIELD
                    )
                    self.state._add_var_points_flow(dyn_access, target_var)
                    self.state.register_dynamic_attr_wildcard_reader(base_obj.instance, target_var)
                elif view_field == self._DYNAMIC_ATTR_FIELD:
                    self.state.register_dynamic_attr_wildcard_reader(base_obj.instance, target_var)
                continue

            if isinstance(base_obj, NativeObject):
                if c.field is None:
                    child_name = "*"
                elif c.field.kind in (FieldKind.ATTRIBUTE, FieldKind.KEY):
                    child_name = c.field.name or "*"
                else:
                    child_name = "*"
                child = base_obj.child(child_name)
                self.state._worklist.add(
                    (
                        scope,
                        NormalNode(target_var),
                        PointsToSet.singleton(child, self.state.arena),
                    )
                )
                continue

            # Special handling for module imports: from module import name
            # Instead of using field access, directly copy from module's variable
            if (
                isinstance(base_obj, ModuleObject)
                and c.field
                and c.field.kind == FieldKind.ATTRIBUTE
            ):
                # Get the module's internal scope
                module_scope = self.state.get_internal_scope(base_obj)
                if module_scope:
                    imported_var_name = c.field.name  # e.g., "foo" from module.foo
                    if imported_var_name == "__dict__" and self.builtin_manager is not None:
                        namespace = self.builtin_manager.get_handler().module_namespace(
                            module_scope
                        )
                        self.solver.handle_new_points_to(
                            target_var,
                            scope,
                            PointsToSet.singleton(namespace, arena=self.state.arena),
                        )
                        continue
                    if imported_var_name == "__path__":
                        mod_file = getattr(getattr(base_obj, "ir", None), "filename", None)
                        if isinstance(mod_file, str) and mod_file.endswith("__init__.py"):
                            path_list = self._module_path_lists.get(base_obj)
                            if path_list is None:
                                pkg_dir = str(Path(mod_file).parent)
                                path_list = ListObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path:{base_obj.ir.get_qualname()}>",
                                        AllocKind.LIST,
                                    ),
                                )
                                path_const = ConstantObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path-str:{base_obj.ir.get_qualname()}>",
                                        AllocKind.CONSTANT,
                                    ),
                                    pkg_dir,
                                )
                                pkg_pts = PointsToSet.singleton(path_const, arena=self.state.arena)
                                path_k0 = self.state.get_field(
                                    module_scope, module_scope.context, path_list, key(0)
                                )
                                path_elem = self.state.get_field(
                                    module_scope, module_scope.context, path_list, elem()
                                )
                                self.solver.handle_new_points_to(path_k0, module_scope, pkg_pts)
                                self.solver.handle_new_points_to(path_elem, module_scope, pkg_pts)
                                self._module_path_lists[base_obj] = path_list
                                self._module_for_path_list[path_list] = base_obj
                            self.solver.handle_new_points_to(
                                target_var,
                                scope,
                                PointsToSet.singleton(path_list, arena=self.state.arena),
                            )
                            continue
                    if imported_var_name == "*" or c.field == self._DYNAMIC_ATTR_FIELD:
                        # Reflective ``getattr(module, dynamic_name)`` reads
                        # from the module's exported globals/subscopes instead
                        # of failing on the literal synthetic name ``"*"``.
                        mod_ir = getattr(module_scope, "stmt", None)
                        bound_names = set(self.solver._module_bound_names(module_scope))
                        if mod_ir is not None and self.state.scope_manager is not None:
                            canon = self.state.scope_manager.get_ir(mod_ir, "canonical_ir")
                            subs = (
                                canon.subscopes
                                if canon is not None
                                else self.state.scope_manager.get_subscopes(mod_ir)
                            )
                            for sub in subs:
                                sub_name = getattr(sub, "name", None)
                                if sub_name:
                                    bound_names.add(sub_name)
                        for export_name in sorted(bound_names):
                            if export_name.startswith("__") and export_name.endswith("__"):
                                continue
                            mod_global = self.state.get_variable(
                                module_scope,
                                module_scope.context,
                                Variable(name=export_name, kind=VariableKind.GLOBAL),
                            )
                            self.state._add_var_points_flow(mod_global, target_var)
                        self.state.register_dynamic_attr_wildcard_reader(base_obj, target_var)
                        if self.builtin_manager is not None:
                            namespace = self.builtin_manager.get_handler().module_namespace(
                                module_scope
                            )
                            self.state._add_var_points_flow(
                                self.state.raw_field(scope, context, namespace, elem()), target_var
                            )
                        self._install_module_getattr(
                            scope, context, base_obj, module_scope, imported_var_name, c.target
                        )
                        continue
                    # Create variable in module scope for the imported name
                    imported_var = Variable(name=imported_var_name, kind=VariableKind.GLOBAL)
                    # Get the contextualized variable from module scope
                    module_var = self.state.get_variable(
                        module_scope, module_scope.context, imported_var
                    )
                    # Direct copy: module.var -> local.var (bypass field mechanism)
                    self.state._add_var_points_flow(module_var, target_var)
                    if c.field.name != "__getattr__":
                        # PEP 562: a module-level ``__getattr__`` supplies
                        # attributes that are not defined as globals.  A may
                        # analysis cannot prove absence, so always route the
                        # read through it when the module defines one.
                        self._install_module_getattr(
                            scope,
                            context,
                            base_obj,
                            module_scope,
                            c.field.name,
                            c.target,
                        )
                    continue

            # Special handling for builtin methods on container objects
            if c.field and c.field.kind == FieldKind.ATTRIBUTE and c.field.name:
                if isinstance(base_obj, (GeneratorObject, CoroutineObject)) and c.field.name == (
                    "cr_frame"
                    if isinstance(base_obj, CoroutineObject)
                    else "ag_frame" if base_obj.func_obj.ir.is_async else "gi_frame"
                ):
                    frame_scope = self.state.obj_scope.get(base_obj)
                    if frame_scope is not None:
                        frame = BuiltinInstanceObject(
                            frame_scope.context,
                            AllocSite.synthetic(
                                AllocKind.OBJECT, ("frame", stable_token(base_obj))
                            ),
                            "frame",
                        )
                        self.state.obj_scope[frame] = frame_scope
                        self.solver.handle_new_points_to(
                            target_var, scope, PointsToSet.singleton(frame, arena=self.state.arena)
                        )
                        continue
                elif (
                    isinstance(base_obj, BuiltinInstanceObject)
                    and base_obj.builtin_type == "frame"
                    and c.field.name in {"f_locals", "f_globals"}
                    and self.builtin_manager is not None
                ):
                    frame_scope = self.state.obj_scope.get(base_obj)
                    if frame_scope is not None:
                        handler = self.builtin_manager.get_handler()
                        namespace = (
                            handler.module_namespace(frame_scope.module)
                            if c.field.name == "f_globals" or frame_scope is frame_scope.module
                            else handler.frame_namespace(base_obj, frame_scope)
                        )
                        self.solver.handle_new_points_to(
                            target_var,
                            scope,
                            PointsToSet.singleton(namespace, arena=self.state.arena),
                        )
                        continue
                builtin_type = None
                if isinstance(base_obj, ListObject):
                    builtin_type = "bytearray" if isinstance(base_obj, ByteArrayObject) else "list"
                elif isinstance(base_obj, DictObject):
                    builtin_type = "dict"
                elif isinstance(base_obj, TupleObject):
                    builtin_type = "tuple"
                elif isinstance(base_obj, SetObject):
                    builtin_type = "frozenset" if isinstance(base_obj, FrozenSetObject) else "set"
                elif isinstance(base_obj, BuiltinInstanceObject):
                    builtin_type = base_obj.builtin_type
                elif isinstance(base_obj, InstanceObject):
                    builtin_type = self.state.builtin_base_name(base_obj.class_obj)
                    if builtin_type is None:
                        self.state.dependencies.subscribe(
                            ("load-builtin-base", scope, context, c, base_obj),
                            (("class-variants", base_obj.class_obj),),
                            lambda scope=scope, context=context, c=c, base_obj=base_obj: (
                                self._apply_load(
                                    scope,
                                    self.state.get_variable(scope, context, c.base),
                                    c,
                                    PointsToSet.singleton(base_obj, arena=self.state.arena),
                                )
                                if self.state.builtin_base_name(base_obj.class_obj) is not None
                                else None
                            ),
                        )
                elif base_obj.alloc_site.site_name in BUILTIN_EXCEPTION_NAMES:
                    builtin_type = base_obj.alloc_site.site_name
                elif isinstance(base_obj, GeneratorObject):
                    builtin_type = (
                        "async_generator" if base_obj.func_obj.ir.is_async else "generator"
                    )
                elif isinstance(base_obj, CoroutineObject) or (
                    isinstance(base_obj, AbstractObject)
                    and getattr(getattr(base_obj, "alloc_site", None), "kind", None)
                    is AllocKind.COROUTINE
                ):
                    builtin_type = "generator"
                elif c.field.name == "__call__" and (
                    isinstance(base_obj, BuiltinMethodObject)
                    or (
                        isinstance(base_obj, BuiltinFunctionObject)
                        and base_obj.function_name != "type"
                    )
                    or (
                        isinstance(base_obj, BuiltinClassObject) and base_obj.builtin_name != "type"
                    )
                ):
                    self.state._worklist.add(
                        (
                            scope,
                            NormalNode(target_var),
                            PointsToSet.singleton(base_obj, self.state.arena),
                        )
                    )
                    continue
                elif (
                    isinstance(base_obj, BuiltinFunctionObject)
                    and (
                        (
                            base_obj.function_name
                            in (
                                {"object", "type"}
                                | self.state.BUILTIN_METHOD_BASES
                                | {"int", "float", "bool", "complex"}
                                | BUILTIN_EXCEPTION_NAMES
                            )
                            and c.field.name
                            in {"__new__", "__init__", "__class_getitem__", "__or__", "__ror__"}
                        )
                        or (base_obj.function_name == "type" and c.field.name == "__call__")
                        or (
                            base_obj.function_name
                            in {"list", "dict", "tuple", "set", "frozenset", "type"}
                            and c.field.name == "__getitem__"
                        )
                        or (
                            base_obj.function_name in {"object", "type"}
                            and c.field.name
                            in {
                                "__getattribute__",
                                "__setattr__",
                                "__delattr__",
                                "__init_subclass__",
                            }
                        )
                        or (
                            base_obj.function_name == "dict"
                            and c.field.name in {"fromkeys", "__init__"}
                        )
                        or (
                            base_obj.function_name in self.state.BUILTIN_METHOD_BASES
                            and c.field.name
                            in self.state._get_builtin_methods_for_type(base_obj.function_name)
                        )
                    )
                ) or (
                    isinstance(base_obj, BuiltinClassObject)
                    and (
                        (
                            base_obj.builtin_name in {"object", "type"}
                            and c.field.name
                            in {
                                "__new__",
                                "__init__",
                                "__getattribute__",
                                "__setattr__",
                                "__delattr__",
                                "__init_subclass__",
                                "__or__",
                                "__ror__",
                            }
                        )
                        or (
                            base_obj.builtin_name == "type"
                            and c.field.name
                            in {"__call__", "__new__", "__init__", "__or__", "__ror__"}
                        )
                        or (
                            base_obj.builtin_name
                            in (
                                self.state.BUILTIN_METHOD_BASES
                                | {"int", "float", "bool", "complex"}
                                | BUILTIN_EXCEPTION_NAMES
                            )
                            and (
                                c.field.name
                                in {"__new__", "__init__", "__class_getitem__", "__or__", "__ror__"}
                                or (
                                    base_obj.builtin_name in self.state.BUILTIN_METHOD_BASES
                                    and c.field.name
                                    in self.state._get_builtin_methods_for_type(
                                        base_obj.builtin_name
                                    )
                                )
                            )
                        )
                    )
                ):
                    # ``object.__new__(cls)`` / ``type.__new__(...)`` / ``type.__call__(...)`` /
                    # unbound builtin container methods / PEP 585 & PEP 604 hooks.
                    resolved_method_name = (
                        "__class_getitem__"
                        if isinstance(base_obj, BuiltinFunctionObject)
                        and c.field.name == "__getitem__"
                        and base_obj.function_name == "type"
                        else c.field.name
                    )
                    method_obj = BuiltinMethodObject(
                        context=context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{resolved_method_name}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=resolved_method_name,
                        receiver=base_obj,
                        receiver_var=c.base,
                    )
                    self.state._worklist.add(
                        (
                            scope,
                            NormalNode(target_var),
                            PointsToSet.singleton(method_obj, self.state.arena),
                        )
                    )
                    continue
                elif isinstance(base_obj, AbstractObject) and (
                    getattr(getattr(base_obj, "alloc_site", None), "kind", None)
                    in (AllocKind.INTEGER, AllocKind.FLOAT, AllocKind.BOOLEAN)
                ):
                    # Numeric results (``len(x)``, ``3``, ``2.5``, ``True``)
                    # must expose their arithmetic dunders; otherwise
                    # ``n - 1`` produced an empty points-to set.
                    builtin_type = {
                        AllocKind.INTEGER: "int",
                        AllocKind.FLOAT: "float",
                        AllocKind.BOOLEAN: "bool",
                    }[base_obj.alloc_site.kind]
                elif isinstance(base_obj, ConstantObject) and isinstance(
                    base_obj.value, (int, float)
                ):
                    if isinstance(base_obj.value, bool):
                        builtin_type = "bool"
                    elif isinstance(base_obj.value, int):
                        builtin_type = "int"
                    else:
                        builtin_type = "float"
                elif isinstance(base_obj, ConstantObject) and isinstance(
                    base_obj.value, (str, bytes)
                ):
                    # String/bytes literals must expose their method tables;
                    # otherwise ``s.split(",")`` or ``b"\x00" * 32`` was unresolved.
                    builtin_type = "bytes" if isinstance(base_obj.value, bytes) else "str"
                elif (
                    isinstance(base_obj, BuiltinInstanceObject)
                    and base_obj.builtin_type in self.state._BUILTIN_METHODS_BY_TYPE
                ):
                    builtin_type = base_obj.builtin_type
                elif (
                    isinstance(base_obj, AbstractObject)
                    and base_obj.alloc_site.kind is AllocKind.STRING
                ):
                    builtin_type = "str"

                if builtin_type:
                    builtin_methods = self.state._get_builtin_methods_for_type(builtin_type)
                    if c.field.name in builtin_methods:
                        method_alloc = AllocSite(
                            stmt=f"<builtin_method:{c.field.name}>",
                            kind=AllocKind.BUILTIN,
                        )
                        method_obj = BuiltinMethodObject(
                            context=context,
                            alloc_site=method_alloc,
                            method_name=c.field.name,
                            receiver=base_obj,
                            receiver_var=c.base,
                        )
                        self.state._worklist.add(
                            (
                                scope,
                                NormalNode(target_var),
                                PointsToSet.singleton(method_obj, self.state.arena),
                            )
                        )
                        if not isinstance(base_obj, InstanceObject):
                            continue

                if self.processor.handle_field_read(
                    self.solver,
                    scope,
                    context,
                    base_obj,
                    c.field,
                    target_var,
                ):
                    continue
                if self.solver._custom_processor and self.handle_field_read(
                    self.solver,
                    scope,
                    context,
                    base_obj,
                    c.field,
                    target_var,
                ):
                    continue

            if isinstance(base_obj, MethodObject) and c.field.kind is FieldKind.ATTRIBUTE:
                base_obj = default_owner(base_obj)
                self.state.register_dynamic_attr_reader(scope, context, base_obj, target_var)
            field_access = self.state.raw_field(scope, context, base_obj, c.field)
            self.state._add_var_points_flow(field_access, target_var)

    def _apply_store(
        self, scope: "Scope", variable: "Ctx", c: "StoreConstraint", pts: "PointsToSet"
    ):
        """Apply store constraint: base.field = source or base[index] = source."""
        context = scope.context
        source_var = self.state.get_variable(scope, context, c.source)

        for base_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.STORE, scope, context, c, base_obj)
            )
            if (
                isinstance(base_obj, ModuleObject)
                and c.field
                and c.field.kind == FieldKind.ATTRIBUTE
            ):
                module_scope = self.state.get_internal_scope(base_obj)
                if module_scope is not None:
                    if c.field == self._DYNAMIC_ATTR_FIELD:
                        if self.builtin_manager is not None:
                            self.builtin_manager.get_handler().module_namespace(module_scope)
                        self.state._add_var_points_flow(
                            source_var,
                            self.state.activate_dynamic_attr_writer(scope, context, base_obj),
                        )
                        continue
                    module_var = self.state.get_variable(
                        module_scope,
                        module_scope.context,
                        Variable(name=c.field.name, kind=VariableKind.GLOBAL),
                    )
                    self.state._add_var_points_flow(source_var, module_var)
                    self.state.register_named_attr_writer(base_obj, module_var)
                    if self.builtin_manager is not None:
                        handler = self.builtin_manager.get_handler()
                        namespace = handler.module_namespace(module_scope)
                        handler.publish_module_key(module_scope, namespace, c.field.name)
                    continue
            if isinstance(base_obj, DictViewObject):
                view_field = self._dict_view_field(c.field)
                if view_field == self._DYNAMIC_ATTR_FIELD:
                    field_access = self.state.activate_dynamic_attr_writer(
                        scope, context, base_obj.instance
                    )
                else:
                    field_access = self.state.raw_field(
                        scope, context, base_obj.instance, view_field
                    )
                    if (
                        view_field.kind is FieldKind.ATTRIBUTE
                        and isinstance(view_field.name, str)
                        and not is_dunder_name(view_field.name)
                    ):
                        self.state.register_named_attr_writer(base_obj.instance, field_access)
                self.state._add_var_points_flow(source_var, field_access)
                continue
            if c.field == self._DYNAMIC_ATTR_FIELD:
                field_access = self.state.activate_dynamic_attr_writer(scope, context, base_obj)
                if isinstance(base_obj, MethodObject):
                    owner = default_owner(base_obj)
                    if owner != base_obj:
                        self.state._add_var_points_flow(
                            source_var,
                            self.state.activate_dynamic_attr_writer(scope, context, owner),
                        )
            elif isinstance(base_obj, FunctionObject) and c.field.kind is FieldKind.ATTRIBUTE:
                owner = default_owner(base_obj)
                field_access = self.state.raw_field(scope, context, owner, c.field)
                if not is_dunder_name(c.field.name) and not c.field.name.startswith("$"):
                    self.state.register_named_attr_writer(owner, field_access)
            else:
                field_access = self.state.raw_field(scope, context, base_obj, c.field)
            self.state._add_var_points_flow(source_var, field_access)
            if c.field == elem_only():
                # Preserve the soundness invariant ``elem_only ⊆ elem`` so
                # switching between precise (elem_only) and generic (elem)
                # container loads is always worklist-order invariant.
                self.state._add_var_points_flow(
                    source_var, self.state.raw_field(scope, context, base_obj, elem())
                )
            if (isinstance(base_obj, DictObject) and c.field == dict_keys()) or (
                isinstance(base_obj, SetObject) and c.field == elem()
            ):
                self._watch_hashable_store(scope, context, c, source_var, base_obj)

    def _watch_hashable_store(
        self,
        scope: "Scope",
        context: "AbstractContext",
        c: "StoreConstraint",
        source_ctx: "Ctx",
        container: AbstractObject,
    ) -> None:
        """Invoke user-defined ``__hash__`` when instances are used as dict keys or set elements."""
        state = self.state
        watch_key = ("hashable-store", scope, context, c, source_ctx, container)
        if watch_key in self._scheduled_optional_calls:
            return
        self._scheduled_optional_calls.add(watch_key)
        dispatched: Set[AbstractObject] = set()
        watched_classes: Set[ClassObject] = set()

        def sync_hash() -> None:
            for val in state.get_points_to(source_ctx):
                if not isinstance(val, InstanceObject) or val in dispatched:
                    continue
                val_cls = getattr(val, "class_obj", None)
                if not isinstance(val_cls, ClassObject):
                    continue
                if self.builtin_manager is not None:
                    self.builtin_manager.get_handler().watch_key_comparisons(scope, container)
                if val_cls not in watched_classes:
                    watched_classes.add(val_cls)
                    state.dependencies.subscribe(
                        ("hashable-store-cls", watch_key, val_cls),
                        (("class-variants", val_cls),),
                        sync_hash,
                        run_initial=False,
                    )
                has_hash = False
                for type_ref in state.types.mro(state.types.ref(val_cls)):
                    target = getattr(type_ref, "target", None)
                    if isinstance(target, ClassObject):
                        try:
                            if "__hash__" in target.ir.get_definitely_declared_names():
                                has_hash = True
                                break
                        except Exception:
                            continue
                if not has_hash:
                    continue
                dispatched.add(val)
                tok = stable_token((watch_key, val))
                recv_var = Variable(f"$hash_recv@{tok}", VariableKind.TEMPORARY)
                recv_ctx = state.get_variable(scope, context, recv_var)
                self.solver.handle_new_points_to(
                    recv_ctx, scope, PointsToSet.singleton(val, arena=state.arena)
                )
                fn_var = Variable(f"$hash_fn@{tok}", VariableKind.TEMPORARY)
                call_site = CallSite(
                    statement=c.site if c.site is not None else val_cls.ir,
                    scope_name=scope.stmt.get_qualname(),
                )
                self.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=recv_var,
                        attr="__hash__",
                        target=fn_var,
                        call_site=call_site,
                    ),
                )
                self.classes._schedule_optional_call(
                    scope,
                    context,
                    state.get_variable(scope, context, fn_var),
                    ("hash-call", watch_key, val),
                    lambda _callee: (),
                    (),
                    None,
                    call_site,
                )

        state.dependencies.subscribe(watch_key, (source_ctx,), sync_hash, run_initial=True)
