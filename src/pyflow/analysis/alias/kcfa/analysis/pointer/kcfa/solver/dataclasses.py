"""Dataclass and typing.NamedTuple field synthesis, defaults, __post_init__, and conversions."""

from __future__ import annotations

import ast
import logging
from typing import Any, Dict, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign, IRCall, IRClass, IRCopy

from ..constraints import AllocConstraint, CallConstraint, LoadConstraint, StoreConstraint
from ..context import AbstractContext, CallSite, Scope
from ..heap_model import Field, attr, dict_keys, elem, elem_only, key
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    DictObject,
    FunctionObject,
    InstanceObject,
    ListObject,
    MethodObject,
    NativeObject,
    SetObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..unknown_tracker import UnknownKind
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _SolverDataclassesMixin:
    """Dataclass and typing.NamedTuple field synthesis, defaults, __post_init__, and conversions."""

    def _handle_dataclass_conversion(
        self,
        scope: Scope,
        context: AbstractContext,
        call: CallConstraint,
        callee: FunctionObject,
    ) -> bool:
        """Model ``dataclasses.asdict`` / ``astuple`` field values."""
        if not call.target or not call.args:
            return False
        as_dict = callee.ir.get_qualname() == "dataclasses.asdict"
        target = self.state.get_variable(scope, context, call.target)
        factory_kw_name = "dict_factory" if as_dict else "tuple_factory"
        factory_var = None
        if len(call.args) >= 2:
            factory_var = call.args[1]
        else:
            for kw_name, kw_val in call.kwargs:
                if kw_name == factory_kw_name:
                    factory_var = kw_val
                    break
        alloc_kind = AllocKind.DICT if as_dict else AllocKind.TUPLE
        obj = (DictObject if as_dict else TupleObject)(
            context, AllocSite(call.call_site.statement, alloc_kind)
        )
        self.handle_new_points_to(target, scope, PointsToSet.singleton(obj, arena=self.state.arena))
        self.state._precise_container_objects.add(obj)

        factory_list_var = None
        if factory_var is not None:
            factory_list_name = (
                f"$dataclass_factory_arg@{call.call_site.short_id()}@{stable_token(callee)}"
            )
            factory_list_var = self.variable_factory.make_variable(
                factory_list_name, VariableKind.TEMPORARY
            )
            list_assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=factory_list_name, ctx=ast.Store())],
                    value=ast.List(elts=[], ctx=ast.Load()),
                )
            )
            self.add_constraint(
                scope,
                context,
                AllocConstraint(
                    target=factory_list_var,
                    alloc_site=AllocSite.from_ir_node(list_assign, AllocKind.LIST),
                ),
            )
            self.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=factory_var,
                    args=(factory_list_var,),
                    kwargs=(),
                    target=call.target,
                    call_site=call.call_site,
                ),
            )

        source_ctx = self.state.get_variable(scope, context, call.args[0])
        converted_nested: Dict[Tuple[bool, InstanceObject], AbstractObject] = {}
        populated_pairs: Set[Tuple[AbstractObject, InstanceObject]] = set()
        factory_emitted: Set[Tuple[InstanceObject, str]] = set()

        def populate_instance(target_container: AbstractObject, instance: InstanceObject) -> None:
            pair = (target_container, instance)
            if pair in populated_pairs:
                return
            populated_pairs.add(pair)
            specs = [
                spec
                for spec in self._dataclass_field_specs(instance.class_obj)
                if not spec.get("initvar")
            ]
            instance_scope = self.state.get_internal_scope(instance) or scope
            elem_field = self.state.get_field(scope, context, target_container, elem())
            for index, spec in enumerate(specs):
                name = spec["name"]
                source_field = self.state.get_field(
                    instance_scope, instance.context, instance, attr(name)
                )
                field = key(name) if as_dict else key(index)
                target_field = self.state.get_field(scope, context, target_container, field)
                self.state._add_var_points_flow(source_field, target_field)
                self.state._add_var_points_flow(source_field, elem_field)

                def convert_nested(sf=source_field, tf=target_field, ef=elem_field) -> None:
                    for sub_obj in self.state.get_points_to(sf):
                        if not isinstance(sub_obj, InstanceObject) or not self._is_dataclass_class(
                            sub_obj.class_obj
                        ):
                            continue
                        n_key = (as_dict, sub_obj)
                        nested_container = converted_nested.get(n_key)
                        if nested_container is None:
                            nested_container = (DictObject if as_dict else TupleObject)(
                                context,
                                AllocSite(
                                    f"<dataclass-conv:{call.call_site.short_id()}:{stable_token(sub_obj)}>",
                                    alloc_kind,
                                ),
                            )
                            converted_nested[n_key] = nested_container
                            self.state._precise_container_objects.add(nested_container)
                        pts_nested = PointsToSet.singleton(nested_container, arena=self.state.arena)
                        self.handle_new_points_to(tf, scope, pts_nested)
                        self.handle_new_points_to(ef, scope, pts_nested)
                        populate_instance(nested_container, sub_obj)

                self.state.dependencies.subscribe(
                    (
                        "dataclass-nested-conv",
                        scope,
                        context,
                        call,
                        target_container,
                        instance,
                        name,
                    ),
                    (source_field,),
                    convert_nested,
                    run_initial=True,
                )
                if as_dict:
                    key_name = f"$dataclass_asdict_key@{call.call_site.short_id()}@{stable_token(target_container)}@{name}"
                    key_var = self.variable_factory.make_variable(key_name, VariableKind.TEMPORARY)
                    key_assign = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=key_name, ctx=ast.Store())],
                            value=ast.Constant(value=name),
                        )
                    )
                    self.add_constraint(
                        scope,
                        context,
                        AllocConstraint(
                            target=key_var,
                            alloc_site=AllocSite.from_ir_node(key_assign, AllocKind.CONSTANT),
                        ),
                    )
                    keys_field = self.state.get_field(scope, context, target_container, dict_keys())
                    key_ctx = self.state.get_variable(scope, context, key_var)
                    self.state._add_var_points_flow(key_ctx, keys_field)
                    if (
                        factory_list_var is not None
                        and target_container is obj
                        and (instance, name) not in factory_emitted
                    ):
                        factory_emitted.add((instance, name))
                        pair_name = f"$dataclass_asdict_pair@{call.call_site.short_id()}@{stable_token(instance)}@{name}"
                        pair_var = self.variable_factory.make_variable(
                            pair_name, VariableKind.TEMPORARY
                        )
                        pair_assign = IRAssign(
                            ast.Assign(
                                targets=[ast.Name(id=pair_name, ctx=ast.Store())],
                                value=ast.Tuple(elts=[], ctx=ast.Load()),
                            )
                        )
                        val_var = self.variable_factory.make_variable(
                            f"$dataclass_asdict_val@{call.call_site.short_id()}@{stable_token(instance)}@{name}",
                            VariableKind.TEMPORARY,
                        )
                        val_ctx = self.state.get_variable(scope, context, val_var)
                        self.state._add_var_points_flow(target_field, val_ctx)
                        self.add_constraint(
                            scope,
                            context,
                            AllocConstraint(
                                target=pair_var,
                                alloc_site=AllocSite.from_ir_node(pair_assign, AllocKind.TUPLE),
                            ),
                        )
                        self.add_constraint(
                            scope, context, StoreConstraint(pair_var, key(0), key_var)
                        )
                        self.add_constraint(
                            scope, context, StoreConstraint(pair_var, key(1), val_var)
                        )
                        self.add_constraint(
                            scope, context, StoreConstraint(pair_var, elem(), key_var)
                        )
                        self.add_constraint(
                            scope, context, StoreConstraint(pair_var, elem(), val_var)
                        )
                        self.add_constraint(
                            scope, context, StoreConstraint(factory_list_var, elem(), pair_var)
                        )
                elif (
                    factory_list_var is not None
                    and target_container is obj
                    and (instance, name) not in factory_emitted
                ):
                    factory_emitted.add((instance, name))
                    val_var = self.variable_factory.make_variable(
                        f"$dataclass_astuple_val@{call.call_site.short_id()}@{stable_token(instance)}@{name}",
                        VariableKind.TEMPORARY,
                    )
                    val_ctx = self.state.get_variable(scope, context, val_var)
                    self.state._add_var_points_flow(target_field, val_ctx)
                    self.add_constraint(
                        scope, context, StoreConstraint(factory_list_var, elem(), val_var)
                    )

        def populate() -> None:
            for instance in self.state.get_points_to(source_ctx):
                if not isinstance(instance, InstanceObject):
                    continue
                populate_instance(obj, instance)

        self.state.dependencies.subscribe(
            ("dataclass-conversion", scope, context, call, callee),
            (source_ctx,),
            populate,
            run_initial=True,
        )
        return True

    @staticmethod
    def _is_dataclass_class(class_obj: AbstractObject) -> bool:
        """Return whether ``class_obj`` was declared with ``@dataclass``."""
        if not isinstance(class_obj, ClassObject):
            return False
        stmt = class_obj.alloc_site.stmt
        if not isinstance(stmt, IRClass):
            return False
        for decorator in getattr(stmt, "decorator_list", ()) or ():
            expr = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(expr, ast.Name) and expr.id == "dataclass":
                return True
            if isinstance(expr, ast.Attribute) and expr.attr == "dataclass":
                return True
        return False

    @staticmethod
    def _is_namedtuple_class(class_obj: AbstractObject) -> bool:
        """Whether the class uses the ``typing.NamedTuple`` class syntax."""
        if not isinstance(class_obj, ClassObject):
            return False
        stmt = class_obj.alloc_site.stmt
        if not isinstance(stmt, IRClass):
            return False
        ast_node = stmt.get_ast()
        if getattr(ast_node, "_pyflow_namedtuple", False):
            return True
        for base in getattr(ast_node, "bases", ()) or ():
            if isinstance(base, ast.Name) and base.id == "NamedTuple":
                return True
            if isinstance(base, ast.Attribute) and base.attr == "NamedTuple":
                return True
        return False

    def _class_defines_init(self, class_obj: ClassObject) -> bool:
        """Whether the class or a base declares a Python-level ``__init__``."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        for owner in owners:
            body = getattr(owner.ir.get_ast(), "body", ()) or ()
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "__init__"
                for node in body
            ):
                return True
        return False

    @staticmethod
    def _dataclass_field_defaults(value: Optional[ast.expr]):
        """Return ``(default, default_factory, init, kw_only)`` for a field."""
        default = None
        default_factory = None
        init = True
        kw_only = False
        if isinstance(value, ast.Call):
            func = value.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name == "field":
                for keyword in value.keywords:
                    if keyword.arg == "default":
                        default = keyword.value
                    elif keyword.arg == "default_factory":
                        default_factory = keyword.value
                    elif keyword.arg == "init" and isinstance(keyword.value, ast.Constant):
                        init = bool(keyword.value.value)
                    elif keyword.arg == "kw_only" and isinstance(keyword.value, ast.Constant):
                        kw_only = bool(keyword.value.value)
                return default, default_factory, init, kw_only
        return value, None, init, kw_only

    @staticmethod
    def _dataclass_annotation_terminal(annotation: Optional[ast.expr]) -> str:
        """Return the outermost terminal name (e.g. ``ClassVar`` or ``InitVar``)."""
        if annotation is None:
            return ""
        expr: ast.expr = annotation
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                expr = ast.parse(expr.value, mode="eval").body
            except SyntaxError:
                return ""
        while isinstance(expr, ast.Subscript):
            expr = expr.value
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            return expr.attr
        return ""

    def _dataclass_field_specs(self, class_obj: ClassObject):
        """Collect dataclass fields in MRO order, including inherited fields."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        specs = []
        seen = set()
        for owner in reversed(owners):
            body = getattr(owner.ir.get_ast(), "body", ()) or ()
            assigned_values = {}
            for statement in body:
                if isinstance(statement, ast.Assign):
                    for target in statement.targets:
                        if isinstance(target, ast.Name):
                            assigned_values[target.id] = statement.value
            field_calls = {}
            class_ir = self.state.scope_manager.get_ir(owner.ir, "ir") or ()
            calls = {
                statement.get_target(): statement
                for statement in class_ir
                if isinstance(statement, IRCall) and statement.get_target()
            }
            copies = {
                statement.get_lval().id: statement.get_rval().id
                for statement in class_ir
                if isinstance(statement, IRCopy)
            }
            class_scope_for_consts = self.state.get_internal_scope(owner)
            if class_scope_for_consts is None:
                class_scope_for_consts = owner.container_scope

            def const_value(name):
                ctx = self.state.get_variable(
                    class_scope_for_consts,
                    class_scope_for_consts.context,
                    Variable(name, VariableKind.TEMPORARY),
                )
                values = list(self.state.get_points_to(ctx))
                if len(values) == 1 and isinstance(values[0], ConstantObject):
                    return values[0].value
                return None

            for field_name, temp_name in copies.items():
                call = calls.get(temp_name)
                if call is None or call.get_func_name().rsplit(".", 1)[-1] != "field":
                    continue
                ir_spec = {
                    "factory_name": None,
                    "default_name": None,
                    "init": True,
                    "kw_only": False,
                    "has_dynamic_args": bool(call.get_args())
                    or any(keyword is None for keyword, _ in call.get_keywords()),
                }
                for keyword, argument in call.get_keywords():
                    if keyword == "default_factory":
                        ir_spec["factory_name"] = argument
                    elif keyword == "default":
                        ir_spec["default_name"] = argument
                    elif keyword == "init":
                        value = const_value(argument)
                        if isinstance(value, bool):
                            ir_spec["init"] = value
                    elif keyword == "kw_only":
                        value = const_value(argument)
                        if isinstance(value, bool):
                            ir_spec["kw_only"] = value
                field_calls[field_name] = ir_spec
            for node in body:
                if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                    continue
                name = node.target.id
                if name in seen:
                    continue
                terminal = self._dataclass_annotation_terminal(node.annotation)
                if terminal == "ClassVar":
                    continue
                is_initvar = terminal == "InitVar"
                seen.add(name)
                value = node.value if node.value is not None else assigned_values.get(name)
                default, factory, init, kw_only = self._dataclass_field_defaults(value)
                ir_spec = field_calls.get(name, {})
                if ir_spec.get("factory_name"):
                    factory = ast.Name(id=ir_spec["factory_name"], ctx=ast.Load())
                specs.append(
                    {
                        "name": name,
                        "default": default,
                        "factory": factory,
                        "factory_name": ir_spec.get("factory_name"),
                        "init": ir_spec.get("init", init),
                        "kw_only": ir_spec.get("kw_only", kw_only),
                        "default_name": ir_spec.get("default_name"),
                        "is_field_call": (name in field_calls)
                        and not ir_spec.get("has_dynamic_args"),
                        "initvar": is_initvar,
                        "owner": owner,
                        "node": node,
                    }
                )
        return specs

    def _dataclass_default_points(
        self,
        spec: dict,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
    ) -> Optional[PointsToSet]:
        """Materialize a dataclass field default for the abstract heap."""
        expr = spec.get("factory") or spec.get("default")
        if expr is None:
            return None
        token = stable_token(class_obj) + ":" + spec["name"]
        if isinstance(expr, ast.Constant):
            obj = ConstantObject(
                instance_ctx,
                AllocSite(f"<dataclass-default:{token}>", AllocKind.CONSTANT),
                expr.value,
            )
            return PointsToSet.singleton(obj, self.state.arena)
        factory_name = None
        if isinstance(expr, ast.Name):
            factory_name = expr.id
        elif isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Name):
                factory_name = func.id
            elif isinstance(func, ast.Attribute):
                factory_name = func.attr
        kind = {
            "list": (ListObject, AllocKind.LIST),
            "dict": (DictObject, AllocKind.DICT),
            "set": (SetObject, AllocKind.SET),
            "tuple": (TupleObject, AllocKind.TUPLE),
            "frozenset": (SetObject, AllocKind.SET),
        }.get(factory_name or "")
        if kind is not None:
            object_type, alloc_kind = kind
            obj = object_type(
                instance_ctx,
                AllocSite(f"<dataclass-default:{token}>", alloc_kind),
            )
            return PointsToSet.singleton(obj, self.state.arena)
        # A user-provided default expression or factory is not evaluated here.
        # Keep a conservative object and mark the field incomplete.
        field_ctx = self.state.get_field(
            instance_scope, instance_ctx, instance_obj, attr(spec["name"])
        )
        self.mark_semantic_incomplete(
            variables=(field_ctx,),
            kind="dataclass_default",
            message=f"dataclass field {spec['name']} default was not modeled",
        )
        return None

    def _dataclass_state_defaults(
        self,
        class_obj: ClassObject,
        name: str,
        spec: dict,
        instance_ctx: AbstractContext,
        target_vars: Tuple[Any, ...] = (),
        target_scope: Optional[Scope] = None,
        instance_obj: Optional[InstanceObject] = None,
        on_field_change: Optional[Any] = None,
    ) -> Optional[PointsToSet]:
        """Read a dataclass field default from the analyzed class namespace.

        Class-body defaults have already been lowered to temporaries (for
        example ``items = $tmp_2`` where ``$tmp_2 = field(default_factory=list)``).
        Reading the class field's abstract value is more reliable than trying to
        recover the original AST expression again.
        """
        state = self.state
        factory_name = spec.get("factory_name")
        object_type = {
            "list": (ListObject, AllocKind.LIST),
            "dict": (DictObject, AllocKind.DICT),
            "set": (SetObject, AllocKind.SET),
            "tuple": (TupleObject, AllocKind.TUPLE),
            "frozenset": (SetObject, AllocKind.SET),
        }.get(factory_name or "")
        if object_type is not None:
            obj_type, alloc_kind = object_type
            return PointsToSet.singleton(
                obj_type(
                    instance_ctx,
                    AllocSite(
                        f"<dataclass-factory:{stable_token(class_obj)}:{name}>",
                        alloc_kind,
                    ),
                ),
                state.arena,
            )
        default_owner = spec.get("owner", class_obj)
        class_scope = state.get_internal_scope(default_owner)
        is_field_call = bool(spec.get("is_field_call"))
        default_name = spec.get("default_name")

        def _invoke_or_collect_factories(factory_values) -> None:
            for factory in factory_values:
                if isinstance(factory, InstanceObject) and (
                    getattr(factory.class_obj.ir, "get_qualname", lambda: "")().rsplit(".", 1)[-1]
                    == "_DataclassSentinel"
                ):
                    continue
                f_name = getattr(factory, "builtin_name", None)
                f_name = f_name or getattr(factory, "function_name", None)
                obj_type_pair = {
                    "list": (ListObject, AllocKind.LIST),
                    "dict": (DictObject, AllocKind.DICT),
                    "set": (SetObject, AllocKind.SET),
                    "tuple": (TupleObject, AllocKind.TUPLE),
                    "frozenset": (SetObject, AllocKind.SET),
                }.get(f_name or "")
                if obj_type_pair is not None:
                    obj_type, alloc_kind = obj_type_pair
                    defaults.append(
                        obj_type(
                            instance_ctx,
                            AllocSite(
                                f"<dataclass-factory:{stable_token(class_obj)}:{name}>",
                                alloc_kind,
                            ),
                        )
                    )
                elif (
                    target_vars
                    and target_scope is not None
                    and isinstance(
                        factory,
                        (
                            FunctionObject,
                            MethodObject,
                            ClassObject,
                            InstanceObject,
                            NativeObject,
                        ),
                    )
                ):
                    call_key = (
                        "dataclass-factory-call",
                        class_obj,
                        name,
                        instance_obj,
                        factory,
                        tuple(target_vars),
                    )
                    if call_key not in self._scheduled_optional_calls:
                        self._scheduled_optional_calls.add(call_key)
                        call_ctx = target_scope.context
                        callee_var = Variable(
                            name=(
                                f"$dataclass_factory_fn@{stable_token(class_obj)}:{name}"
                                f"@{stable_token(instance_obj)}@{stable_token(factory)}"
                            ),
                            kind=VariableKind.TEMPORARY,
                        )
                        callee_ctx = state.get_variable(target_scope, call_ctx, callee_var)
                        self.handle_new_points_to(
                            callee_ctx,
                            target_scope,
                            PointsToSet.singleton(factory, arena=state.arena),
                        )
                        result_var = Variable(
                            name=(
                                f"$dataclass_factory_res@{stable_token(class_obj)}:{name}"
                                f"@{stable_token(instance_obj)}@{stable_token(factory)}"
                            ),
                            kind=VariableKind.TEMPORARY,
                        )
                        result_ctx = state.get_variable(target_scope, call_ctx, result_var)
                        for dst in target_vars:
                            state._add_var_points_flow(result_ctx, dst)
                        self.add_constraint(
                            target_scope,
                            call_ctx,
                            CallConstraint(
                                callee=callee_var,
                                args=(),
                                kwargs=(),
                                target=result_var,
                                call_site=CallSite(
                                    statement=class_obj.ir,
                                    scope_name=class_obj.ir.get_qualname(),
                                    index=41,
                                ),
                            ),
                        )
                else:
                    fallback_scope = target_scope or class_scope
                    self.mark_semantic_incomplete(
                        variables=target_vars,
                        scopes=(
                            ()
                            if target_vars
                            else ((fallback_scope,) if fallback_scope is not None else ())
                        ),
                        kind="dataclass_default",
                        message=(f"dataclass field {name} default_factory " "was not modeled"),
                    )

        defaults = []
        if is_field_call:
            owner_scope = class_scope or default_owner.container_scope
            if factory_name:
                factory_var_kind = (
                    VariableKind.TEMPORARY if factory_name.startswith("$") else VariableKind.GLOBAL
                )
                factory_ctxs = [
                    state.get_variable(
                        owner_scope,
                        owner_scope.context,
                        Variable(factory_name, factory_var_kind),
                    )
                ]
                if class_scope is not None:
                    local_ctx = state.get_variable(
                        class_scope,
                        class_scope.context,
                        Variable(factory_name, VariableKind.LOCAL),
                    )
                    if local_ctx not in factory_ctxs:
                        factory_ctxs.append(local_ctx)
                if on_field_change is not None:
                    state.dependencies.subscribe(
                        ("dataclass-factory-var", class_obj, name, instance_obj),
                        tuple(factory_ctxs),
                        on_field_change,
                        run_initial=False,
                    )
                direct_factories = []
                for f_ctx in factory_ctxs:
                    direct_factories.extend(state.get_points_to(f_ctx))
                if direct_factories:
                    _invoke_or_collect_factories(dict.fromkeys(direct_factories))
                if not defaults:
                    return None
                return PointsToSet.from_objects(defaults, arena=state.arena)
            if default_name:
                default_var = Variable(
                    default_name,
                    VariableKind.TEMPORARY if default_name.startswith("$") else VariableKind.GLOBAL,
                )
                default_ctx = state.get_variable(owner_scope, owner_scope.context, default_var)
                direct_defaults = state.get_points_to(default_ctx)
                if direct_defaults.is_empty():
                    return None
                return direct_defaults
            # ``field(...)`` with neither ``default`` nor ``default_factory`` (e.g. ``field(init=False)``)
            return None

        candidate_values = []
        if default_name:
            owner_scope = class_scope or default_owner.container_scope
            default_var = Variable(
                default_name,
                VariableKind.TEMPORARY if default_name.startswith("$") else VariableKind.GLOBAL,
            )
            default_ctx = state.get_variable(owner_scope, owner_scope.context, default_var)
            candidate_values.extend(state.get_points_to(default_ctx))
        if class_scope is not None:
            class_field = state.raw_field(
                class_scope, default_owner.context, default_owner, attr(name)
            )
            candidate_values.extend(state.get_points_to(class_field))
        if not candidate_values:
            return None

        for obj in dict.fromkeys(candidate_values):
            if isinstance(obj, InstanceObject):
                owner_name = getattr(obj.class_obj.ir, "get_qualname", lambda: "")()
                short_name = owner_name.rsplit(".", 1)[-1]
                if short_name == "_DataclassSentinel":
                    continue
                if short_name == "Field":
                    field_scope = state.get_internal_scope(obj) or class_scope
                    default_field = state.raw_field(field_scope, obj.context, obj, attr("default"))
                    factory_field = state.raw_field(
                        field_scope, obj.context, obj, attr("default_factory")
                    )
                    if on_field_change is not None:
                        state.dependencies.subscribe(
                            ("dataclass-field-attrs", class_obj, name, instance_obj, obj),
                            (default_field, factory_field),
                            on_field_change,
                            run_initial=False,
                        )
                    factory_values = [
                        value
                        for value in state.get_points_to(factory_field)
                        if not (
                            isinstance(value, InstanceObject)
                            and getattr(value.class_obj.ir, "get_qualname", lambda: "")().rsplit(
                                ".", 1
                            )[-1]
                            == "_DataclassSentinel"
                        )
                    ]
                    if factory_values:
                        _invoke_or_collect_factories(factory_values)
                    for default in state.get_points_to(default_field):
                        if (
                            isinstance(default, InstanceObject)
                            and getattr(default.class_obj.ir, "get_qualname", lambda: "")().rsplit(
                                ".", 1
                            )[-1]
                            == "_DataclassSentinel"
                        ):
                            continue
                        defaults.append(default)
                    continue
            defaults.append(obj)

        if not defaults:
            return None
        return PointsToSet.from_objects(defaults, arena=state.arena)

    def _install_dataclass_post_init(
        self,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
        initvar_vars,
        call: CallConstraint,
    ) -> None:
        """Invoke a dataclass ``__post_init__`` with its InitVar values."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        post_fields = []
        for owner in owners:
            owner_scope = self.state.get_internal_scope(owner)
            if owner_scope is None:
                continue
            post_fields.append(
                self.state.raw_field(owner_scope, owner.context, owner, attr("__post_init__"))
            )
        if not post_fields:
            return

        def schedule() -> None:
            for post_field in post_fields:
                for method in self.state.get_points_to(post_field):
                    if not isinstance(method, MethodObject):
                        continue
                    key = ("dataclass-post-init", instance_obj, method)
                    if key in self._scheduled_optional_calls:
                        continue
                    self._scheduled_optional_calls.add(key)
                    bound = method.deliver_into(instance_obj)
                    callee = Variable(
                        name=(
                            f"$dataclass_post_init@{stable_token(class_obj)}"
                            f"@{stable_token(instance_obj)}@{stable_token(method)}"
                        ),
                        kind=VariableKind.TEMPORARY,
                    )
                    callee_ctx = self.state.get_variable(instance_scope, instance_ctx, callee)
                    self.handle_new_points_to(
                        callee_ctx,
                        instance_scope,
                        PointsToSet.singleton(bound, arena=self.state.arena),
                    )
                    self.add_constraint(
                        instance_scope,
                        instance_ctx,
                        CallConstraint(
                            callee=callee,
                            args=tuple(initvar_vars),
                            kwargs=(),
                            target=None,
                            call_site=CallSite(
                                statement=class_obj.ir,
                                scope_name=class_obj.ir.get_qualname(),
                                index=40,
                            ),
                        ),
                    )

        self.state.dependencies.subscribe(
            ("dataclass-post-init", class_obj, instance_obj),
            tuple(post_fields),
            schedule,
            run_initial=True,
        )

    def _install_dataclass_fields(
        self,
        scope: Scope,
        context: AbstractContext,
        call: CallConstraint,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
    ) -> None:
        """Bind constructor arguments and defaults to dataclass instance fields."""
        specs = self._dataclass_field_specs(class_obj)
        self._dataclass_field_names[class_obj].update(
            spec["name"] for spec in specs if not spec.get("initvar")
        )
        positional = [
            (self.state.get_variable(scope, context, arg), starred)
            for arg, starred in call.iter_args()
        ]
        starred_args = [arg for arg, starred in call.iter_args() if starred]
        keywords = {
            name: self.state.get_variable(scope, context, arg)
            for name, arg in call.kwargs
            if name is not None
        }
        dstar_args = [arg for name, arg in call.kwargs if name is None]
        arg_index = 0
        saw_starred = False
        tuple_index = 0
        is_namedtuple = self._is_namedtuple_class(class_obj)
        initvar_vars = []
        for spec in specs:
            name = spec["name"]
            source = None
            from_starred = False
            if (
                spec["init"]
                and not spec["kw_only"]
                and not saw_starred
                and arg_index < len(positional)
            ):
                candidate, starred = positional[arg_index]
                arg_index += 1
                if not starred:
                    source = candidate
                else:
                    saw_starred = True
            if spec["init"] and not spec["kw_only"] and saw_starred:
                from_starred = True
            if source is None and name in keywords:
                source = keywords[name]
            if spec.get("initvar"):
                temp = Variable(
                    name=f"$dataclass_initvar@{stable_token(class_obj)}:{name}",
                    kind=VariableKind.TEMPORARY,
                )
                temp_ctx = self.state.get_variable(instance_scope, instance_ctx, temp)
                initvar_vars.append(temp)
                if source is not None:
                    self.state._add_var_points_flow(source, temp_ctx)
                else:
                    defaults = self._dataclass_state_defaults(
                        class_obj,
                        name,
                        spec,
                        instance_ctx,
                        target_vars=(temp_ctx,),
                        target_scope=instance_scope,
                    )
                    if defaults is not None:
                        self.handle_new_points_to(temp_ctx, instance_scope, defaults)
                    else:
                        default_owner = spec.get("owner", class_obj)
                        class_scope = self.state.get_internal_scope(default_owner)
                        source_cells = []
                        if spec.get("default_name"):
                            source_scope = class_scope or default_owner.container_scope
                            source_cells.append(
                                self.state.get_variable(
                                    source_scope,
                                    source_scope.context,
                                    Variable(
                                        spec["default_name"],
                                        (
                                            VariableKind.TEMPORARY
                                            if spec["default_name"].startswith("$")
                                            else VariableKind.GLOBAL
                                        ),
                                    ),
                                )
                            )
                        if class_scope is not None:
                            source_cells.append(
                                self.state.raw_field(
                                    class_scope, default_owner.context, default_owner, attr(name)
                                )
                            )

                        def _make_fill_initvar(
                            field_name: str,
                            field_spec: dict,
                            target_ctx,
                        ):
                            def _fill_initvar() -> None:
                                values = self._dataclass_state_defaults(
                                    class_obj,
                                    field_name,
                                    field_spec,
                                    instance_ctx,
                                    target_vars=(target_ctx,),
                                    target_scope=instance_scope,
                                    instance_obj=instance_obj,
                                    on_field_change=_fill_initvar,
                                )
                                if values is not None:
                                    self.handle_new_points_to(target_ctx, instance_scope, values)

                            return _fill_initvar

                        self.state.dependencies.subscribe(
                            ("dataclass-initvar", class_obj, name, instance_obj),
                            tuple(source_cells),
                            _make_fill_initvar(name, spec, temp_ctx),
                            run_initial=True,
                        )
                continue
            field_ctx = self.state.get_field(instance_scope, instance_ctx, instance_obj, attr(name))
            if is_namedtuple:
                # Mirror positional NamedTuple fields into tuple indexing and
                # iteration cells so ``p[i]``, ``for x in p``, and unpacking work.
                key_ctx = self.state.get_field(
                    instance_scope, instance_ctx, instance_obj, key(tuple_index)
                )
                elem_ctx = self.state.get_field(instance_scope, instance_ctx, instance_obj, elem())
                self.state._add_var_points_flow(field_ctx, key_ctx)
                self.state._add_var_points_flow(field_ctx, elem_ctx)
                tuple_index += 1
            if source is not None:
                self.state._add_var_points_flow(source, field_ctx)
                continue
            if from_starred and starred_args:
                for star_idx, star_arg in enumerate(starred_args):
                    star_elem = Variable(
                        name=(
                            f"$dataclass_star@{stable_token(class_obj)}:{name}"
                            f"@{stable_token(instance_obj)}@{star_idx}"
                        ),
                        kind=VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=star_arg, field=elem(), target=star_elem),
                    )
                    self.state._add_var_points_flow(
                        self.state.get_variable(scope, context, star_elem), field_ctx
                    )
            if spec["init"] and dstar_args:
                for dstar_idx, dstar_arg in enumerate(dstar_args):
                    dstar_val = Variable(
                        name=(
                            f"$dataclass_dstar@{stable_token(class_obj)}:{name}"
                            f"@{stable_token(instance_obj)}@{dstar_idx}"
                        ),
                        kind=VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=dstar_arg, field=key(name), target=dstar_val),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=dstar_arg, field=elem_only(), target=dstar_val),
                    )
                    self.state._add_var_points_flow(
                        self.state.get_variable(scope, context, dstar_val), field_ctx
                    )
            default_owner = spec.get("owner", class_obj)
            class_scope = self.state.get_internal_scope(default_owner)
            source_cells = []
            if spec.get("default_name"):
                default_name = spec["default_name"]
                source_scope = class_scope or default_owner.container_scope
                source_cells.append(
                    self.state.get_variable(
                        source_scope,
                        source_scope.context,
                        Variable(
                            default_name,
                            (
                                VariableKind.TEMPORARY
                                if default_name.startswith("$")
                                else VariableKind.GLOBAL
                            ),
                        ),
                    )
                )
            if class_scope is not None:
                source_cells.append(
                    self.state.raw_field(
                        class_scope, default_owner.context, default_owner, attr(name)
                    )
                )

            def _make_fill_default(
                field_name: str,
                field_spec: dict,
                target_field_ctx,
            ):
                def _fill_default() -> None:
                    defaults = self._dataclass_state_defaults(
                        class_obj,
                        field_name,
                        field_spec,
                        instance_ctx,
                        target_vars=(target_field_ctx,),
                        target_scope=instance_scope,
                        instance_obj=instance_obj,
                        on_field_change=_fill_default,
                    )
                    if defaults is None:
                        return
                    temp = Variable(
                        name=f"$dataclass_default@{stable_token(class_obj)}:{field_name}",
                        kind=VariableKind.TEMPORARY,
                    )
                    temp_ctx = self.state.get_variable(instance_scope, instance_ctx, temp)
                    self.handle_new_points_to(temp_ctx, instance_scope, defaults)
                    self.state._add_var_points_flow(temp_ctx, target_field_ctx)

                return _fill_default

            self.state.dependencies.subscribe(
                ("dataclass-default", class_obj, name, instance_obj),
                tuple(source_cells),
                _make_fill_default(name, spec, field_ctx),
                run_initial=True,
            )
            if not source_cells and spec.get("init"):
                self._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"dataclass field {name} was not provided and has no modeled default",
                    context=class_obj.ir.get_qualname(),
                )
        self._install_dataclass_post_init(
            class_obj,
            instance_obj,
            instance_scope,
            instance_ctx,
            initvar_vars,
            call,
        )
