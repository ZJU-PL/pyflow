"""Type checks, dynamic attribute access, scope dicts, super(), and class match helpers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

from pyflow.ir.canonical import IRScopeGraph

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    CallConstraint,
    ContainerPreciseConstraint,
    CopyConstraint,
    LoadConstraint,
    StoreConstraint,
    SuperResolveConstraint,
)
from ..heap_model import Field, attr, dict_keys, dynamic_attr, elem, elem_only, key, unknown
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    FunctionObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    NativeObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..type_ref import TypeRefKind
from ..variable import Variable, VariableKind

if TYPE_CHECKING:
    from ..config import Config
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject
    from ..solver import PointerSolver
    from ..state import PointerAnalysisState
    from ..variable import FieldAccess

logger = logging.getLogger(__name__)
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES


class _ReflectionBuiltinsMixin:
    """Type checks, dynamic attribute access, scope dicts, super(), and class match helpers."""

    _SELF_MATCHING_BUILTINS = frozenset(
        {
            "bool",
            "bytearray",
            "bytes",
            "dict",
            "float",
            "frozenset",
            "int",
            "list",
            "set",
            "str",
            "tuple",
        }
    )

    def _handle_class_subclasses(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``cls.__subclasses__()`` as a reactive list of direct subclasses."""
        if not call.target:
            return []
        base_cls = getattr(method_obj, "receiver", None)
        if not isinstance(base_cls, ClassObject):
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
                )
            ]
        solver = self._solver
        if solver is None:
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
                )
            ]

        solver.summary_dependencies.watch_call(scope, call)
        target_ctx = self.state.get_variable(scope, context, call.target)
        list_obj = ListObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(list_obj, arena=self.state.arena)
        )
        elem_var = self.state.get_field(scope, context, list_obj, elem())
        elem_only_var = self.state.get_field(scope, context, list_obj, elem_only())

        def sync() -> None:
            for candidate, variants in tuple(self.state._class_variants.items()):
                if candidate is base_cls:
                    continue
                if any(
                    ref.kind is TypeRefKind.USER and ref.target == base_cls
                    for variant in variants
                    for ref in variant.effective_bases
                ):
                    pts = PointsToSet.singleton(candidate, arena=self.state.arena)
                    solver.handle_new_points_to(elem_var, scope, pts)
                    solver.handle_new_points_to(elem_only_var, scope, pts)

        self.state.dependencies.subscribe(
            ("class-subclasses", scope, context, call, base_cls),
            (("class-variants-any",),),
            sync,
            run_initial=True,
        )
        return []

    def _handle_class_getitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model builtin/generic ``cls[item]`` subscription returning ``cls``."""
        if not call.target:
            return []
        if method_obj.receiver_var is not None:
            return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
        if method_obj.receiver is not None and self._solver is not None:
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.singleton(method_obj.receiver, arena=self.state.arena),
            )
        return []

    def _dispatch_type_check_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        *,
        is_subclass: bool,
    ) -> None:
        """Dispatch user-defined __instancecheck__ / __subclasscheck__ / __subclasshook__."""
        solver = self._solver
        if solver is None or len(call.args) < 2:
            return
        lhs_var = call.args[0]
        cls_var = call.args[1]
        lhs_ctx = self.state.get_variable(scope, context, lhs_var)
        cls_ctx = self.state.get_variable(scope, context, cls_var)
        dispatched: Set[Tuple[Any, ...]] = set()
        watched_tuples: Set[Any] = set()
        watched_variants: Set[Any] = set()
        meta_hook = "__subclasscheck__" if is_subclass else "__instancecheck__"
        tag = "issubclass" if is_subclass else "isinstance"

        _STDLIB_META_MODS = frozenset({"abc", "typing", "collections.abc"})

        def _is_user_defined_hook(owner_cls: ClassObject, hook_name: str) -> bool:
            if hook_name not in owner_cls.ir.get_definitely_declared_names():
                return False
            qn = getattr(owner_cls.ir, "get_qualname", lambda: "")()
            mod_prefix = qn.split(".", 1)[0]
            return mod_prefix not in _STDLIB_META_MODS and not qn.startswith(
                ("collections.abc.", "_collections_abc.")
            )

        def inspect_class(cls_obj: ClassObject) -> None:
            if cls_obj not in watched_variants:
                watched_variants.add(cls_obj)
                self.state.dependencies.subscribe(
                    (f"{tag}-cls-variants", scope, context, call, cls_obj),
                    (("class-variants", cls_obj),),
                    sync_hooks,
                    run_initial=False,
                )
            for variant in self.state.class_variants(cls_obj):
                meta_ref = variant.metaclass
                if meta_ref.kind is TypeRefKind.USER and isinstance(meta_ref.target, ClassObject):
                    meta_cls = meta_ref.target
                    if _is_user_defined_hook(meta_cls, meta_hook):
                        key_mc = (meta_hook, cls_obj, meta_cls)
                        if key_mc not in dispatched:
                            dispatched.add(key_mc)
                            tok = stable_token((tag, scope, context, call, cls_obj, meta_cls))
                            cls_holder = self._make_temp_var(f"{tag}_cls_{tok}", call)
                            cls_holder_ctx = self.state.get_variable(scope, context, cls_holder)
                            solver.handle_new_points_to(
                                cls_holder_ctx,
                                scope,
                                PointsToSet.singleton(cls_obj, arena=self.state.arena),
                            )
                            fn_var = self._make_temp_var(f"{tag}_fn_{tok}", call)
                            fn_ctx = self.state.get_variable(scope, context, fn_var)
                            meta_field = self.state.raw_field(
                                meta_cls.container_scope,
                                meta_cls.container_scope.context,
                                meta_cls,
                                attr(meta_hook),
                            )
                            self.state._add_var_points_flow(meta_field, fn_ctx)
                            solver.special_methods.schedule(
                                scope,
                                context,
                                fn_ctx,
                                (f"{tag}-meta", scope, context, call, cls_obj, meta_cls),
                                lambda _callee, ch=cls_holder: (ch, lhs_var),
                                (),
                                None,
                                call.call_site,
                            )
                for mro_ref in variant.mro:
                    if mro_ref.kind is not TypeRefKind.USER or not isinstance(
                        mro_ref.target, ClassObject
                    ):
                        continue
                    hook_cls = mro_ref.target
                    if _is_user_defined_hook(hook_cls, "__subclasshook__"):
                        key_sh = ("sh", cls_obj, hook_cls)
                        if key_sh not in dispatched:
                            dispatched.add(key_sh)
                            tok = stable_token((tag, scope, context, call, cls_obj, hook_cls))
                            if is_subclass:
                                sub_arg_var = lhs_var
                            else:
                                sub_arg_var = self._make_temp_var(f"sh_type_{tok}", call)
                                sub_arg_ctx = self.state.get_variable(scope, context, sub_arg_var)

                                def sync_obj_types(ot_ctx=sub_arg_ctx) -> None:
                                    type_objs = []
                                    for inst in self.state.get_points_to(lhs_ctx):
                                        if isinstance(inst, InstanceObject):
                                            type_objs.append(inst.class_obj)
                                    if type_objs:
                                        solver.handle_new_points_to(
                                            ot_ctx,
                                            scope,
                                            PointsToSet.from_objects(
                                                type_objs, arena=self.state.arena
                                            ),
                                        )

                                self.state.dependencies.subscribe(
                                    (f"{tag}-sh-obj", scope, context, call, cls_obj, hook_cls),
                                    (lhs_ctx,),
                                    sync_obj_types,
                                    run_initial=True,
                                )
                            sh_fn_var = self._make_temp_var(f"{tag}_sh_fn_{tok}", call)
                            sh_fn_ctx = self.state.get_variable(scope, context, sh_fn_var)
                            hook_field = self.state.raw_field(
                                hook_cls.container_scope,
                                hook_cls.container_scope.context,
                                hook_cls,
                                attr("__subclasshook__"),
                            )
                            self.state._add_var_points_flow(hook_field, sh_fn_ctx)
                            solver.special_methods.schedule(
                                scope,
                                context,
                                sh_fn_ctx,
                                (f"{tag}-sh", scope, context, call, cls_obj, hook_cls),
                                lambda _callee, sa=sub_arg_var: (sa,),
                                (),
                                None,
                                call.call_site,
                            )

        def inspect_target(target_obj: "AbstractObject", visited: Set["AbstractObject"]) -> None:
            if target_obj in visited:
                return
            visited.add(target_obj)
            if isinstance(target_obj, ClassObject):
                inspect_class(target_obj)
            elif isinstance(target_obj, TupleObject) or (
                isinstance(target_obj, BuiltinInstanceObject)
                and target_obj.builtin_type == "UnionType"
            ):
                elem_ctx = self.state.raw_field(scope, context, target_obj, elem())
                if target_obj not in watched_tuples:
                    watched_tuples.add(target_obj)
                    self.state.dependencies.subscribe(
                        (f"{tag}-tuple", scope, context, call, target_obj),
                        (elem_ctx,),
                        sync_hooks,
                        run_initial=False,
                    )
                for item in self.state.get_points_to(elem_ctx):
                    inspect_target(item, visited)
            elif (
                isinstance(target_obj, InstanceObject)
                and getattr(target_obj.class_obj.ir, "get_qualname", lambda: "")()
                == "typing._UnionAlias"
            ):
                args_ctx = self.state.raw_field(scope, context, target_obj, attr("__args__"))
                if target_obj not in watched_tuples:
                    watched_tuples.add(target_obj)
                    self.state.dependencies.subscribe(
                        (f"{tag}-union-alias", scope, context, call, target_obj),
                        (args_ctx,),
                        sync_hooks,
                        run_initial=False,
                    )
                for item in self.state.get_points_to(args_ctx):
                    inspect_target(item, visited)

        def sync_hooks() -> None:
            visited: Set["AbstractObject"] = set()
            for target_obj in self.state.get_points_to(cls_ctx):
                inspect_target(target_obj, visited)

        self.state.dependencies.subscribe(
            (f"{tag}-hooks", scope, context, call),
            (cls_ctx,),
            sync_hooks,
            run_initial=True,
        )

    def _handle_isinstance(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle isinstance(obj, type), including custom __instancecheck__ / __subclasshook__."""
        constraints = []

        if call.target:
            # Create bool object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        self._dispatch_type_check_hooks(scope, context, call, is_subclass=False)
        # A failed direct type check can consult a proxy's __class__
        # descriptor. The result is boolean but the getter can have effects.
        if call.args:
            constraints.append(
                AttrReadConstraint(
                    base=call.args[0],
                    attr="__class__",
                    target=self._make_temp_var("isinstance_class", call),
                    call_site=call.call_site,
                )
            )
        return constraints

    def _handle_issubclass(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle issubclass(cls, classinfo), including custom __subclasscheck__ / __subclasshook__."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        self._dispatch_type_check_hooks(scope, context, call, is_subclass=True)
        return constraints

    def _handle_type(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle type(obj)."""
        constraints = []

        if call.target and len(call.args) == 1:
            arg_var = call.args[0]
            arg_ctx = self.state.get_variable(scope, context, arg_var)
            target_ctx = self.state.get_variable(scope, context, call.target)

            def emit_type_of(obj: "AbstractObject") -> None:
                if isinstance(obj, InstanceObject):
                    # type(x) reads the real type, bypassing a spoofed
                    # __class__ property, but follows actual reassignment.
                    self._solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(obj.class_obj, arena=self.state.arena),
                    )
                    self.state._add_var_points_flow(
                        self.state.raw_field(scope, context, obj, attr("__class__")), target_ctx
                    )
                else:
                    self._solver._apply_load(
                        scope,
                        arg_ctx,
                        LoadConstraint(arg_var, attr("__class__"), call.target),
                        PointsToSet.singleton(obj, arena=self.state.arena),
                    )

            if self._solver is not None:
                self.state.on_each_object(
                    ("builtin-type-arg", scope, context, call, arg_ctx),
                    arg_ctx,
                    emit_type_of,
                )
            else:
                constraints.append(LoadConstraint(arg_var, attr("__class__"), call.target))
        return constraints

    def _handle_object(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle object()."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_match_class_attr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Resolve positional ``MatchClass`` captures from ``__match_args__`` at solve time."""
        if not call.target or len(call.args) < 3:
            return []
        subject_var, cls_var, idx_var = call.args[0], call.args[1], call.args[2]
        solver = self._solver
        if solver is None:
            return []

        emitted: Set[Tuple[Any, ...]] = set()
        target_ctx = self.state.get_variable(scope, context, call.target)

        def emit_copy() -> None:
            marker = ("copy",)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.add_constraint(
                scope,
                context,
                CopyConstraint(source=subject_var, target=call.target),
            )

        def emit_attr_read(attr_name: str) -> None:
            marker = ("attr", attr_name)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.add_constraint(
                scope,
                context,
                AttrReadConstraint(
                    base=subject_var,
                    attr=attr_name,
                    target=call.target,
                    call_site=call.call_site,
                ),
            )

        def emit_unknown(message: str) -> None:
            marker = ("unknown", message)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.mark_semantic_incomplete(
                variables=(target_ctx,),
                scopes=(scope,),
                kind="match_class_unmodeled",
                message=message,
            )
            solver.add_constraint(
                scope,
                context,
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
                ),
            )

        def resolve_tuple_attr(tuple_obj: "AbstractObject", index: int) -> bool:
            if not isinstance(tuple_obj, (TupleObject, ListObject)):
                return False
            idx_field = self.state.get_field(scope, context, tuple_obj, key(index))
            self.state.dependencies.subscribe(
                ("match-args-idx", scope, context, call, tuple_obj, index),
                (idx_field,),
                resolve,
            )
            found = False
            for item in self.state.get_points_to(idx_field):
                if isinstance(item, ConstantObject):
                    if item.value is None:
                        emit_copy()
                        found = True
                    elif isinstance(item.value, str):
                        emit_attr_read(item.value)
                        found = True
            return found

        def resolve() -> None:
            idx_ctx = self.state.get_variable(scope, context, idx_var)
            indices = {
                obj.value
                for obj in self.state.get_points_to(idx_ctx)
                if isinstance(obj, ConstantObject) and isinstance(obj.value, int)
            }
            if not indices:
                return
            cls_ctx = self.state.get_variable(scope, context, cls_var)
            cls_objs = self.state.get_points_to(cls_ctx)
            if not cls_objs:
                return
            for cls_obj in cls_objs:
                if isinstance(cls_obj, BuiltinClassObject):
                    if cls_obj.builtin_name in self._SELF_MATCHING_BUILTINS and 0 in indices:
                        emit_copy()
                    else:
                        emit_unknown(
                            f"builtin class {cls_obj.builtin_name} has no modeled __match_args__"
                        )
                    continue
                if isinstance(cls_obj, BuiltinFunctionObject):
                    if cls_obj.function_name in self._SELF_MATCHING_BUILTINS and 0 in indices:
                        emit_copy()
                    else:
                        emit_unknown(
                            f"builtin {cls_obj.function_name} has no modeled __match_args__"
                        )
                    continue
                if not isinstance(cls_obj, ClassObject):
                    emit_unknown("match class pattern target has unmodeled __match_args__")
                    continue

                resolved_for_cls = False
                for type_ref in self.state.types.mro(self.state.types.ref(cls_obj)):
                    if type_ref.kind is TypeRefKind.USER and isinstance(
                        type_ref.target, ClassObject
                    ):
                        mro_cls = type_ref.target
                        match_args_field = self.state.raw_field(
                            mro_cls.container_scope,
                            mro_cls.container_scope.context,
                            mro_cls,
                            attr("__match_args__"),
                        )
                        self.state.dependencies.subscribe(
                            ("match-args-cls", scope, context, call, mro_cls),
                            (match_args_field,),
                            resolve,
                        )
                        for tuple_obj in self.state.get_points_to(match_args_field):
                            for index in indices:
                                if resolve_tuple_attr(tuple_obj, index):
                                    resolved_for_cls = True
                        if resolved_for_cls:
                            break
                if resolved_for_cls:
                    continue

                declares_match_args = any(
                    type_ref.kind is TypeRefKind.USER
                    and isinstance(type_ref.target, ClassObject)
                    and "__match_args__" in type_ref.target.ir.get_definitely_declared_names()
                    for type_ref in self.state.types.mro(self.state.types.ref(cls_obj))
                )
                if declares_match_args:
                    continue

                if solver._is_dataclass_class(cls_obj) or solver._is_namedtuple_class(cls_obj):
                    specs = solver._dataclass_field_specs(cls_obj)
                    positional = [
                        spec["name"]
                        for spec in specs
                        if spec.get("init") and not spec.get("kw_only")
                    ]
                    matched_dc = False
                    for index in indices:
                        if 0 <= index < len(positional):
                            emit_attr_read(positional[index])
                            matched_dc = True
                    if matched_dc or any(index < len(positional) for index in indices):
                        continue

                emit_unknown(f"class {cls_obj.ir.name} __match_args__ is not statically modeled")

        self.state.dependencies.subscribe(
            ("match-class-attr", scope, context, call),
            (
                self.state.get_variable(scope, context, cls_var),
                self.state.get_variable(scope, context, idx_var),
            ),
            resolve,
        )
        resolve()
        return []

    def _emit_dynamic_attr_constraints(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        name_var: "Variable",
        build_constraint,
        op_tag: str,
    ) -> List["Constraint"]:
        """Subscribe dynamic attribute operations to growing ``name_var`` values."""
        solver = self._solver
        if solver is None:
            const_names, has_non_const = self._resolve_attr_names(scope, context, name_var)
            constraints = [build_constraint(name) for name in sorted(const_names)]
            if has_non_const or not const_names:
                constraints.append(build_constraint(unknown()))
            return constraints

        name_ctx = self.state.get_variable(scope, context, name_var)
        emitted_names: Set[str] = set()
        emitted_unknown = False
        pending_registered = False

        def emit(allow_empty: bool = False) -> bool:
            nonlocal emitted_unknown, pending_registered
            if self.state.get_points_to(name_ctx).is_empty() and not allow_empty:
                if not pending_registered:
                    pending_registered = True
                    flush_key = ("dynamic-attr-empty", op_tag, scope, context, call)
                    solver.schedule_fallback(flush_key, lambda: emit(True), stratum=1)
                return False
            const_names, has_non_const = self._resolve_attr_names(scope, context, name_var)
            added = False
            for name in sorted(const_names):
                if name in emitted_names:
                    continue
                emitted_names.add(name)
                solver.add_constraint(scope, context, build_constraint(name))
                added = True
            if not emitted_unknown and (has_non_const or (allow_empty and not emitted_names)):
                emitted_unknown = True
                solver.add_constraint(scope, context, build_constraint(unknown()))
                added = True
            return added

        self._defer_on_source((op_tag, scope, context, call), scope, context, name_var, emit)
        return []

    def _handle_getattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle getattr(obj, name, default=None)."""
        constraints = []

        if not call.target or len(call.args) < 2:
            return constraints

        base_var = call.args[0]
        name_var = call.args[1]
        constraints.extend(
            self._emit_dynamic_attr_constraints(
                scope,
                context,
                call,
                name_var,
                lambda attr_name: AttrReadConstraint(
                    base=base_var,
                    attr=attr_name,
                    target=call.target,
                    call_site=call.call_site,
                ),
                "dynamic-getattr",
            )
        )

        if len(call.args) > 2:
            default_var = call.args[2]
            constraints.append(
                CopyConstraint(
                    source=default_var,
                    target=call.target,
                )
            )

        return constraints

    def _handle_setattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle setattr(obj, name, value)."""
        if len(call.args) < 3:
            return []

        base_var = call.args[0]
        name_var = call.args[1]
        value_var = call.args[2]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: AttrWriteConstraint(
                base=base_var,
                attr=attr_name,
                source=value_var,
                call_site=call.call_site,
            ),
            "dynamic-setattr",
        )

    def _handle_hasattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle hasattr(obj, name)."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        if len(call.args) < 2:
            return constraints

        base_var = call.args[0]
        name_var = call.args[1]
        temp_var = self._make_temp_var("hasattr_value", call)
        constraints.extend(
            self._emit_dynamic_attr_constraints(
                scope,
                context,
                call,
                name_var,
                lambda attr_name: AttrReadConstraint(
                    base=base_var,
                    attr=attr_name,
                    target=temp_var,
                    call_site=call.call_site,
                ),
                "dynamic-hasattr",
            )
        )

        return constraints

    def _handle_delattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle delattr(obj, name)."""
        if len(call.args) < 2:
            return []

        base_var = call.args[0]
        name_var = call.args[1]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: AttrDeleteConstraint(
                base=base_var,
                attr=attr_name,
                call_site=call.call_site,
            ),
            "dynamic-delattr",
        )

    def _resolve_object_attr_hook_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> Optional[Tuple["Variable", Tuple["Variable", ...]]]:
        """Resolve ``(base_var, hook_args)`` for ``object.__*attr__`` or ``super()`` hooks."""
        recv = method_obj.receiver
        if isinstance(recv, (BuiltinFunctionObject, BuiltinClassObject)):
            name = (
                recv.function_name if isinstance(recv, BuiltinFunctionObject) else recv.builtin_name
            )
            if name in {"object", "type"} and call.args:
                return call.args[0], tuple(call.args[1:])
            return None
        if method_obj.receiver_var is not None:
            return method_obj.receiver_var, tuple(call.args)
        base_var = self._make_temp_var("super_attr_recv", call)
        base_ctx = self.state.get_variable(scope, context, base_var)
        self.state._worklist.add(
            (
                scope,
                NormalNode(base_ctx),
                PointsToSet.singleton(recv, arena=self.state.arena),
            )
        )
        return base_var, tuple(call.args)

    def _dispatch_object_attr_hook(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        *,
        min_args: int,
        needs_target: bool,
        build_constraint,
        op_tag: str,
    ) -> List["Constraint"]:
        """Dispatch ``object.__*attr__`` or ``super().__*attr__`` via dynamic attr constraints."""
        resolved = self._resolve_object_attr_hook_args(scope, context, call, method_obj)
        if resolved is None:
            return self._handle_generic_method(scope, context, call, method_obj)
        base_var, hook_args = resolved
        if (needs_target and not call.target) or len(hook_args) < min_args:
            return []
        name_var = hook_args[0]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: build_constraint(base_var, attr_name, hook_args),
            op_tag,
        )

    def _handle_object_getattribute(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__getattribute__(obj, name)`` and ``super().__getattribute__(name)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=1,
            needs_target=True,
            build_constraint=lambda base_var, attr_name, _args: AttrReadConstraint(
                base=base_var,
                attr=attr_name,
                target=call.target,
                call_site=call.call_site,
                direct=True,
            ),
            op_tag="object-getattribute",
        )

    def _handle_object_setattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__setattr__(obj, name, value)`` and ``super().__setattr__(name, value)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=2,
            needs_target=False,
            build_constraint=lambda base_var, attr_name, hook_args: AttrWriteConstraint(
                base=base_var,
                attr=attr_name,
                source=hook_args[1],
                call_site=call.call_site,
                direct=True,
            ),
            op_tag="object-setattr",
        )

    def _handle_object_delattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__delattr__(obj, name)`` and ``super().__delattr__(name)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=1,
            needs_target=False,
            build_constraint=lambda base_var, attr_name, _args: AttrDeleteConstraint(
                base=base_var,
                attr=attr_name,
                call_site=call.call_site,
                direct=True,
            ),
            op_tag="object-delattr",
        )

    def _collect_scope_names(self, target_scope: "Scope") -> Set[str]:
        ir_node = getattr(target_scope, "stmt", None)
        if not isinstance(ir_node, IRScopeGraph) and ir_node is not None:
            scope_mgr = getattr(self.state, "scope_manager", None)
            if scope_mgr is not None:
                ir_node = scope_mgr.get_ir(ir_node, "canonical_ir")
        if not isinstance(ir_node, IRScopeGraph):
            return set()
        lex = ir_node.lexical
        names = (
            set(lex.loaded_names)
            | set(lex.locals)
            | set(lex.arg_names)
            | set(lex.globals)
            | set(lex.nonlocals)
            | set(lex.free_vars)
            | set(lex.cell_vars)
        )
        if lex.kind == "module":
            for sub in ir_node.iter_all_scopes():
                names.update(sub.lexical.loaded_names)
                names.update(sub.lexical.globals)
        return {name for name in names if name.isidentifier() and not name.startswith("$")}

    def frame_namespace(self, frame, scope):
        """Expose a suspended frame's own bindings, including captured cells."""
        state = self.state
        context = scope.context
        namespace = DictObject(
            context, AllocSite.synthetic(AllocKind.DICT, ("frame-locals", stable_token(frame)))
        )
        if namespace in state._precise_container_objects:
            return namespace
        state._precise_container_objects.add(namespace)
        lex = scope.stmt.lexical
        names = (
            set(lex.locals)
            | set(lex.arg_names)
            | set(lex.cell_vars)
            | set(lex.free_vars)
            | set(lex.nonlocals)
        )
        values = state.raw_field(scope, context, namespace, elem())
        dynamic = state.raw_field(scope, context, namespace, elem_only())
        # A frame may be observed at any suspension point. Exit bindings
        # alone miss assignments superseded after an earlier yield.
        versions = {}
        for binding in state._heap.get_all_variables(scope, context):
            var = binding.content
            if var.ssa_version is not None and var.kind == VariableKind.LOCAL:
                versions.setdefault(var.name, set()).add(binding)
        for name in sorted(names):
            if not name.isidentifier():
                continue
            kind = VariableKind.LOCAL
            if name in lex.nonlocals or name in lex.free_vars:
                kind = VariableKind.NONLOCAL
            elif name in lex.cell_vars:
                kind = VariableKind.CELL
            source = state.get_variable(scope, context, Variable(name, kind))
            cell = state.raw_field(scope, context, namespace, key(name))
            state._add_var_points_flow(cell, values)
            # Python 3.13 exposes a write-through proxy for optimized scopes.
            for binding in (source, *versions.get(name, ())):
                state._add_var_points_flow(binding, cell)
                state._add_var_points_flow(cell, binding)
                state._add_var_points_flow(dynamic, binding)
            self.publish_module_key(scope, namespace, name)
        return namespace

    def module_namespace(self, module_scope):
        """Share one live mapping between globals(), vars(module) and module.__dict__."""
        state = self.state
        context = module_scope.context
        namespace = state._module_globals_dicts.get(module_scope)
        if namespace is not None:
            return namespace
        namespace = DictObject(context, AllocSite(module_scope.stmt, AllocKind.DICT))
        state._module_globals_dicts[module_scope] = namespace
        state.obj_scope[namespace] = module_scope
        state._precise_container_objects.add(namespace)
        self.connect_module_namespace(module_scope, namespace)
        return namespace

    def connect_module_namespace(self, module_scope, namespace):
        """Wire both existing globals and keys created later by another module."""
        state = self.state
        context = module_scope.context
        keys = state.raw_field(module_scope, context, namespace, dict_keys())
        values = state.raw_field(module_scope, context, namespace, elem())
        dynamic = state.raw_field(module_scope, context, namespace, elem_only())
        if module_scope.obj is not None:
            unknown_name = state.raw_field(module_scope, context, module_scope.obj, dynamic_attr())
            state._add_var_points_flow(dynamic, unknown_name)
            state._add_var_points_flow(unknown_name, dynamic)
        state._add_var_points_flow(dynamic, values)

        def bind(name):
            source = state.get_variable(module_scope, context, Variable(name, VariableKind.GLOBAL))
            cell = state.raw_field(module_scope, context, namespace, key(name))
            state._add_var_points_flow(source, cell)
            state._add_var_points_flow(cell, source)
            state._add_var_points_flow(source, values)
            # Unknown-key writes can also supply a later bare global load.
            state._add_var_points_flow(dynamic, source)

        declared = self._collect_scope_names(module_scope)
        for name in sorted(declared):
            bind(name)
            self.publish_module_key(module_scope, namespace, name)

        def bind_new_key(item):
            if (
                isinstance(item, ConstantObject)
                and isinstance(item.value, str)
                and item.value not in declared
            ):
                bind(item.value)

        state.on_each_object(("module-namespace-keys", module_scope), keys, bind_new_key)

    def publish_module_key(self, module_scope, namespace, name):
        context = module_scope.context
        name_obj = ConstantObject(
            context,
            AllocSite.constant(name, token=("module-key", name), site=module_scope.stmt),
            name,
        )
        self._solver.handle_new_points_to(
            self.state.raw_field(module_scope, context, namespace, dict_keys()),
            module_scope,
            PointsToSet.singleton(name_obj, arena=self.state.arena),
        )

    def _scope_dict(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        *,
        globals_only: bool,
    ) -> List["Constraint"]:
        if not call.target:
            return []
        target_scope = scope.module if globals_only else scope
        solver = self._solver
        if solver is not None and target_scope is not None and target_scope is scope.module:
            state = solver.state
            globals_dict = self.module_namespace(target_scope)
            target_ctx = state.get_variable(scope, context, call.target)
            solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.singleton(globals_dict, arena=state.arena),
            )
            return []

        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.DICT),
            )
        ]
        for name in sorted(self._collect_scope_names(target_scope)):
            source_globals = globals_only or target_scope is scope.module
            source = Variable(
                name,
                VariableKind.GLOBAL if source_globals else VariableKind.LOCAL,
            )
            key_name = f"$scope_key@{call.call_site.short_id()}@{name}"
            key_var = Variable(key_name, VariableKind.TEMPORARY)
            constraints.append(
                AllocConstraint(
                    target=key_var,
                    alloc_site=AllocSite.constant(name, token=key_name, site=call.stmt),
                )
            )
            constraints.append(StoreConstraint(base=call.target, field=key(name), source=source))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=source))
            constraints.append(StoreConstraint(base=call.target, field=dict_keys(), source=key_var))
        constraints.append(ContainerPreciseConstraint(target=call.target))
        return constraints

    def _handle_globals(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        return self._scope_dict(scope, context, call, globals_only=True)

    def _handle_locals(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        return self._scope_dict(scope, context, call, globals_only=False)

    def connect_attribute_mapping(self, scope, context, obj, plain_dict):
        """Expose own attributes to vars() and live __dict__ views."""
        solver = self._solver
        view = isinstance(plain_dict, DictViewObject)
        if view:
            solver.summary_dependencies.namespace_view(scope, context, plain_dict)
        plain_elem = self.state.raw_field(scope, context, plain_dict, elem())
        plain_keys = self.state.raw_field(scope, context, obj if view else plain_dict, dict_keys())

        wired_obj_attrs: Set[str] = set()
        emitted_key_names: Set[str] = set()

        def emit_key_name(name: str) -> None:
            if name in emitted_key_names:
                return
            emitted_key_names.add(name)
            key_const = ConstantObject(
                context, AllocSite(f"<vars-key:{name}>", AllocKind.CONSTANT), name
            )
            solver.handle_new_points_to(
                plain_keys, scope, PointsToSet.singleton(key_const, arena=self.state.arena)
            )

        def sync_own_attrs() -> None:
            for name in sorted(self.state._object_attr_fields.get(obj, ())):
                if name in wired_obj_attrs:
                    continue
                wired_obj_attrs.add(name)
                src_field = self.state.raw_field(scope, context, obj, attr(name))
                self.state._add_var_points_flow(src_field, plain_elem)
                if view and not isinstance(obj, ClassObject) and not name.startswith("__"):
                    # Named instance writers already publish these names.
                    continue
                if not view:
                    dst_key = self.state.raw_field(scope, context, plain_dict, key(name))
                    self.state._add_var_points_flow(src_field, dst_key)

                def publish_key(sf=src_field, n=name) -> None:
                    if not self.state.get_points_to(sf).is_empty():
                        emit_key_name(n)

                self.state.dependencies.subscribe(
                    ("vars-attr-key", plain_dict, obj, name),
                    (src_field,),
                    publish_key,
                    run_initial=True,
                )

        dyn_src = self.state.raw_field(scope, context, obj, dynamic_attr())
        self.state._add_var_points_flow(dyn_src, plain_elem)
        self.state.dependencies.subscribe(
            ("vars-own-attrs", plain_dict, obj),
            (("object-attr-fields", obj),),
            sync_own_attrs,
            run_initial=True,
        )

    def _handle_vars(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``vars()`` and ``vars(obj)`` reactively without MRO pollution."""
        if not call.args:
            return self._handle_locals(scope, context, call)
        if not call.target:
            return []

        base_var = call.args[0]
        solver = self._solver
        if solver is None:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
            return [AllocConstraint(target=call.target, alloc_site=alloc_site)]

        solver.summary_dependencies.watch_call(scope, call)
        plain_dict = DictObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.DICT))
        target_ctx = self.state.get_variable(scope, context, call.target)
        plain_elem = self.state.raw_field(scope, context, plain_dict, elem())
        base_ctx = self.state.get_variable(scope, context, base_var)

        def on_base_obj(obj: "AbstractObject") -> None:
            if isinstance(obj, ModuleObject):
                mod_scope = self.state.get_internal_scope(obj)
                if mod_scope is not None:
                    namespace = self.module_namespace(mod_scope)
                    solver.handle_new_points_to(
                        target_ctx, scope, PointsToSet.singleton(namespace, arena=self.state.arena)
                    )
                    return
            solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(plain_dict, arena=self.state.arena)
            )
            if isinstance(obj, (InstanceObject, FunctionObject)):
                if isinstance(obj, FunctionObject):
                    from ..call_binding import default_owner

                    obj = default_owner(obj)
                # ``vars(obj)`` is a live view of the object's own
                # ``__dict__``; writes through ``vars(inst)`` reach the
                # instance's attribute cells, while reads from
                # ``plain_dict`` expose own instance attributes only (never
                # class methods via MRO).
                view = DictViewObject(
                    context=context,
                    alloc_site=AllocSite(f"<dict-view:{stable_token(obj)}>", AllocKind.DICT),
                    instance=obj,
                )
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(view, arena=self.state.arena),
                )
                self.connect_attribute_mapping(scope, context, obj, plain_dict)
            elif isinstance(obj, ClassObject):
                self.connect_attribute_mapping(scope, context, obj, plain_dict)
            elif isinstance(obj, NativeObject):
                solver.handle_new_points_to(
                    plain_elem,
                    scope,
                    PointsToSet.singleton(obj.child("*"), arena=self.state.arena),
                )
            else:
                dyn_src = self.state.raw_field(scope, context, obj, dynamic_attr())
                self.state._add_var_points_flow(dyn_src, plain_elem)

        self.state.on_each_object(("vars-view", scope, context, call), base_ctx, on_base_obj)
        return []

    def _handle_dir(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle dir(obj): expose module/object attribute names as string constants."""
        if not call.target:
            return []
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
        constraints: List["Constraint"] = [
            AllocConstraint(target=call.target, alloc_site=alloc_site)
        ]
        elem_var = self._make_temp_var("dir_elem", call)
        constraints.append(
            AllocConstraint(
                target=elem_var,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
            )
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        solver = self._solver
        if solver is None or not call.args:
            return constraints
        self._install_user_special_method_call(scope, context, call, call.args[0], "__dir__")

        arg_ctx = self.state.get_variable(scope, context, call.args[0])
        target_ctx = self.state.get_variable(scope, context, call.target)
        emitted_names: Set[str] = set()
        watched_field_objs: Set[object] = set()

        def populate_dir() -> None:
            list_objs = [
                obj for obj in self.state.get_points_to(target_ctx) if isinstance(obj, ListObject)
            ]
            if not list_objs:
                return
            discovered: Set[str] = set()
            for obj in self.state.get_points_to(arg_ctx):
                if isinstance(obj, ModuleObject):
                    mod_scope = self.state.get_internal_scope(obj)
                    if mod_scope is not None:
                        discovered.update(solver._module_bound_names(mod_scope))
                        mod_ir = getattr(mod_scope, "stmt", None)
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
                                    discovered.add(sub_name)
                elif isinstance(obj, (InstanceObject, ClassObject)):
                    if obj not in watched_field_objs:
                        watched_field_objs.add(obj)
                        self.state.dependencies.subscribe(
                            ("dir-obj-fields", scope, context, call, obj),
                            (("object-attr-fields", obj),),
                            populate_dir,
                            run_initial=False,
                        )
                    discovered.update(self.state._object_attr_fields.get(obj, ()))
            new_names = sorted(
                n
                for n in discovered
                if n and n not in emitted_names and n != "<unknown>" and not n.startswith("$")
            )
            if not new_names:
                return
            emitted_names.update(new_names)
            const_objs = [
                ConstantObject(
                    context,
                    AllocSite(f"<dir-name:{n}>", AllocKind.CONSTANT),
                    n,
                )
                for n in new_names
            ]
            pts = PointsToSet.from_objects(const_objs, arena=self.state.arena)
            for list_obj in list_objs:
                list_elem = self.state.get_field(scope, context, list_obj, elem())
                solver.handle_new_points_to(list_elem, scope, pts)

        self.state.dependencies.subscribe(
            ("dir-names", scope, context, call),
            (arg_ctx, target_ctx),
            populate_dir,
        )
        populate_dir()
        return constraints

    def _handle_super(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle super() builtin for MRO-based method resolution.

        Creates a SuperObject that enables parent class field access:

        Supported forms:
        - super() - no args, uses __class__ cell var and first param
        - super(Class, instance) - explicit class and instance

        The SuperObject is created via AllocConstraint. A SuperResolveConstraint
        then populates it with current_class and instance_obj. When fields are
        accessed on the SuperObject, state.get_field() uses InheritanceConstraint
        to resolve through parent classes via PFG edges.

        Design:
        1. AllocConstraint creates SuperObject allocation
        2. SuperResolveConstraint resolves class/instance from args
        3. Field access on SuperObject triggers InheritanceConstraint
        4. Parent class fields flow to super field via PFG edges
        5. Methods are bound to instance_obj when called
        """
        constraints = []

        if not call.target:
            return constraints

        # Create SuperObject allocation
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        # Add SuperResolveConstraint to populate current_class and instance_obj
        # This constraint applies when the target's points-to set contains SuperObject
        if len(call.args) >= 2:
            # super(Class, instance) - explicit form
            class_var = call.args[0]
            instance_var = call.args[1]
            constraints.append(
                SuperResolveConstraint(
                    target=call.target,
                    class_var=class_var,
                    instance_var=instance_var,
                    implicit=False,
                )
            )
        elif len(call.args) == 1:
            # super(Class) - unbound descriptor form
            constraints.append(
                SuperResolveConstraint(
                    target=call.target,
                    class_var=call.args[0],
                    instance_var=None,
                    implicit=False,
                )
            )
        else:
            # super() - implicit form, needs to look up __class__ and first param
            # The constraint examines the enclosing scope when applied
            constraints.append(
                SuperResolveConstraint(
                    target=call.target, class_var=None, instance_var=None, implicit=True
                )
            )

        return constraints

    def _handle_type_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``type.__call__(cls, *args)`` as default instantiation.

        Reached either through ``super().__call__(...)`` in a metaclass
        ``__call__`` (where ``method_obj.receiver`` is the concrete
        ``ClassObject``) or directly via ``type.__call__(Cls, *args)``
        (where ``method_obj.receiver`` is ``type`` and ``call.args[0]``
        holds ``Cls``).
        """
        solver = self._solver
        receiver = method_obj.receiver
        if solver is not None and isinstance(receiver, ClassObject):
            solver._handle_class_instantiation(scope, context, call, receiver)
            return []
        if (
            solver is not None
            and isinstance(receiver, (BuiltinFunctionObject, BuiltinClassObject))
            and (
                getattr(receiver, "function_name", None) == "type"
                or getattr(receiver, "builtin_name", None) == "type"
            )
            and len(call.args) >= 1
            and not (call.starred and call.starred[0])
        ):
            cls_ctx = self.state.get_variable(scope, context, call.args[0])
            shifted_call = CallConstraint(
                callee=call.callee,
                args=call.args[1:],
                kwargs=call.kwargs,
                target=call.target,
                call_site=call.call_site,
                starred=call.starred[1:] if call.starred else (),
            )

            def on_cls(cls_obj: "AbstractObject") -> None:
                if isinstance(cls_obj, ClassObject):
                    solver._handle_class_instantiation(scope, context, shifted_call, cls_obj)
                elif isinstance(cls_obj, (BuiltinFunctionObject, BuiltinClassObject)):
                    solver._handle_builtin_call(scope, context, shifted_call, cls_obj)

            self.state.on_each_object(
                ("type-dunder-call", scope, context, call, method_obj),
                cls_ctx,
                on_cls,
            )
            return []
        return self._handle_generic_method(scope, context, call, method_obj)
