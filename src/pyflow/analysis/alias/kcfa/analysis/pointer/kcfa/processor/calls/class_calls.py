"""Class/metaclass instantiation calls, callable objects, and default-arg materialization."""

from __future__ import annotations

import ast
import logging
from itertools import product
from typing import Any, Optional, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.canonical import (
    ConstOperand,
    IRScopeGraph,
    Reg,
    StorageKind,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign, IRClass, IRFunc

from ...builtin_types import BUILTIN_EXCEPTION_NAMES
from ...constraints import AllocConstraint, CallConstraint, LoadConstraint, StoreConstraint
from ...context import AbstractContext, Ctx, Scope
from ...heap_model import attr, dict_keys, elem, key, value
from ...object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    DictObject,
    InstanceObject,
    ListObject,
    TupleObject,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...type_ref import ClassConstructionKind, TypeRefKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...pointer_flow_graph import NormalNode
    from ...solver import PointerSolver

logger = logging.getLogger(__name__)


class _ClassCallsMixin:
    """Class/metaclass instantiation calls, callable objects, and default-arg materialization."""

    def _handle_class_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        class_obj: "ClassObject",
    ) -> bool:
        base_variables = self._effective_base_variables(class_obj)
        construction = solver.state.classes.construction_state(class_obj)
        if construction.kind is ClassConstructionKind.INVALID:
            return True
        if construction.kind is ClassConstructionKind.PENDING:
            sources = [("class-variants", class_obj)]
            sources.extend(
                solver.state.get_variable(
                    class_obj.container_scope,
                    class_obj.container_scope.context,
                    source_var,
                )
                for source_var in (
                    *class_obj.metaclass_variables,
                    *base_variables,
                )
            )
            solver.state.dependencies.subscribe(
                ("pending-class-call", scope, context, class_obj, call),
                sources,
                lambda: self._handle_class_call(solver, scope, context, call, class_obj),
            )
            return True
        if construction.kind is ClassConstructionKind.UNKNOWN:
            affected = (
                (solver.state.get_variable(scope, context, call.target),) if call.target else ()
            )
            solver.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
                message="; ".join(construction.reasons),
            )
            self._store_exception_args(
                solver, scope, context, call, class_obj, construction.variants
            )
            self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return True
        if construction.kind is ClassConstructionKind.FEASIBLE:
            self._store_exception_args(
                solver, scope, context, call, class_obj, construction.variants
            )
            for variant in construction.variants:
                metaclass = variant.metaclass
                if metaclass.kind is TypeRefKind.USER and isinstance(metaclass.target, ClassObject):
                    self._apply_metaclass_object(
                        solver,
                        scope,
                        class_obj,
                        call,
                        metaclass.target,
                    )
                elif metaclass.kind is TypeRefKind.BUILTIN:
                    self._apply_default_metaclass_call(solver, scope, call, class_obj)
                else:
                    affected = (
                        (solver.state.get_variable(scope, context, call.target),)
                        if call.target
                        else ()
                    )
                    solver.mark_semantic_incomplete(
                        variables=affected,
                        scopes=() if affected else (scope,),
                    )
                    self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return True
        raise AssertionError(f"unknown class construction state: {construction.kind}")

    @staticmethod
    def _store_exception_args(solver, scope, context, call, class_obj, variants) -> None:
        """Model BaseException.args for user-defined exception subclasses."""
        is_exception = any(
            ref.kind is TypeRefKind.BUILTIN and ref.name in BUILTIN_EXCEPTION_NAMES
            for variant in variants
            for ref in variant.mro
        )
        if not is_exception or call.target is None:
            return

        arguments = tuple(call.args) + tuple(argument for _, argument in call.kwargs)
        args_var = solver.variable_factory.make_variable(
            f"$exception_args@{call.call_site.short_id()}", VariableKind.TEMPORARY
        )
        solver.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=args_var,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.TUPLE),
            ),
        )
        for index, argument in enumerate(arguments):
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=key(index), source=argument),
            )
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=elem(), source=argument),
            )
        solver.add_constraint(
            scope,
            context,
            StoreConstraint(base=call.target, field=attr("args"), source=args_var),
        )

    def _apply_metaclass_object(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: "ClassObject",
        call: "CallConstraint",
        meta_obj: "AbstractObject",
    ) -> None:
        context = scope.context
        if not isinstance(meta_obj, ClassObject):
            affected = (
                (solver.state.get_variable(scope, context, call.target),) if call.target else ()
            )
            solver.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
            )
            self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return

        receiver_var = Variable(
            name=(f"$metaclass_receiver@{call.call_site.short_id()}@" f"{stable_token(class_obj)}"),
            kind=VariableKind.TEMPORARY,
        )
        receiver_ctx = solver.state.get_variable(scope, context, receiver_var)
        solver.handle_new_points_to(
            receiver_ctx, scope, PointsToSet.singleton(class_obj, arena=solver.state.arena)
        )

        edge_key = (class_obj, call, meta_obj)
        if edge_key not in self._installed_metaclass_call_edges:
            self._installed_metaclass_call_edges.add(edge_key)
            meta_scope = solver.state.get_internal_scope(meta_obj)
            if meta_scope is None:
                affected = (
                    (solver.state.get_variable(scope, context, call.target),) if call.target else ()
                )
                solver.mark_semantic_incomplete(
                    variables=affected,
                    scopes=() if affected else (scope,),
                )
                self._apply_default_metaclass_call(solver, scope, call, class_obj)
            else:
                call_var = Variable(
                    name=(
                        f"$metaclass_call@{call.call_site.short_id()}@" f"{stable_token(meta_obj)}"
                    ),
                    kind=VariableKind.TEMPORARY,
                )
                call_ctx = solver.state.get_variable(scope, context, call_var)
                if not solver.processor.handle_field_read(
                    solver,
                    scope,
                    context,
                    meta_obj,
                    attr("__call__"),
                    call_var,
                ):
                    call_field = solver.state.raw_field(
                        meta_scope,
                        meta_scope.context,
                        meta_obj,
                        attr("__call__"),
                    )
                    solver.state._add_var_points_flow(call_field, call_ctx)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=call_var,
                        args=(receiver_var, *call.args),
                        kwargs=call.kwargs,
                        target=call.target,
                        call_site=call.call_site,
                        starred=(False, *call.starred),
                    ),
                )

            for base_var in self._effective_base_variables(meta_obj):
                base_ctx = solver.state.get_variable(
                    meta_obj.container_scope,
                    meta_obj.container_scope.context,
                    base_var,
                )
                solver.state.dependencies.subscribe(
                    ("metaclass-mro", scope, context, class_obj, call, meta_obj, base_var),
                    (base_ctx,),
                    lambda meta_obj=meta_obj: self._apply_metaclass_object(
                        solver, scope, class_obj, call, meta_obj
                    ),
                )

        default_possible = self._metaclass_default_call_possible(solver, meta_obj)
        if default_possible is True:
            self._apply_default_metaclass_call(solver, scope, call, class_obj)

    def _metaclass_default_call_possible(
        self,
        solver: "PointerSolver",
        meta_obj: "ClassObject",
        seen: Optional[set["ClassObject"]] = None,
    ) -> Optional[bool]:
        """Return whether some current MRO alternative reaches type.__call__."""
        if "__call__" in meta_obj.ir.get_definitely_declared_names():
            return False
        if seen is None:
            seen = set()
        if meta_obj in seen:
            return True
        seen.add(meta_obj)
        base_variables = self._effective_base_variables(meta_obj)
        if not base_variables:
            return True

        position_options = []
        for base_var in base_variables:
            base_ctx = solver.state.get_variable(
                meta_obj.container_scope,
                meta_obj.container_scope.context,
                base_var,
            )
            options = tuple(solver.state.get_points_to(base_ctx))
            if not options:
                return None
            position_options.append(options)

        count = 1
        for options in position_options:
            count *= len(options)
        if count > solver.state.MAX_BASE_COMBINATIONS:
            return True

        for bases in product(*position_options):
            tuple_has_custom_call = False
            for base_obj in bases:
                if not isinstance(base_obj, ClassObject):
                    continue
                base_default = self._metaclass_default_call_possible(solver, base_obj, set(seen))
                if base_default is None:
                    return None
                if base_default is False:
                    tuple_has_custom_call = True
                    break
            if not tuple_has_custom_call:
                return True
        return False

    @staticmethod
    def _effective_base_variables(
        class_obj: "ClassObject",
    ) -> tuple[Variable, ...]:
        return class_obj.effective_base_variables or class_obj.base_variables

    def _apply_default_metaclass_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        call: "CallConstraint",
        class_obj: "ClassObject",
    ) -> None:
        # The same translated constructor constraint can be activated in
        # several calling contexts.  Deduplicating without the caller scope
        # silently drops every allocation after the first context.
        key = (scope, class_obj, call)
        if key in self._applied_default_metaclass_calls:
            return
        self._applied_default_metaclass_calls.add(key)
        if len(call.args) >= 2 and getattr(class_obj.ir, "get_qualname", lambda: "")() in {
            "enum.Enum",
            "enum.IntEnum",
            "enum.StrEnum",
            "enum.Flag",
            "enum.IntFlag",
        }:
            self._handle_functional_enum_call(solver, scope, call, class_obj)
            return
        if solver._is_enum_class(class_obj):
            class_scope = solver.state.get_internal_scope(class_obj)
            if class_scope is not None:
                solver._install_enum_members(class_obj, class_scope, class_scope.context)
                if call.target is not None:
                    members_cell = solver.state.raw_field(
                        class_scope, class_scope.context, class_obj, elem()
                    )
                    target_ctx = solver.state.get_variable(scope, scope.context, call.target)
                    solver.state._add_var_points_flow(members_cell, target_ctx)
            # In Python, calling an Enum subclass ``MyEnum(value)`` performs a
            # member lookup rather than calling ``MyEnum.__init__(self, value)``.
            # Only fall through to generic instantiation when no members are
            # installed or a custom ``__new__`` (e.g. ``IntFlag``/``IntEnum``)
            # may construct combined values.
            if solver._enum_member_names.get(class_obj) and not solver._enum_class_defines_new(
                class_obj
            ):
                return
        if len(call.args) == 3 and not any(call.starred):
            is_metaclass_subclass = any(
                ref.kind is TypeRefKind.BUILTIN and ref.name == "type"
                for variant in solver.state.classes.variants(class_obj)
                for ref in variant.mro
            )
            if is_metaclass_subclass:
                has_custom_new = any(
                    ref.kind is TypeRefKind.USER
                    and isinstance(ref.target, ClassObject)
                    and "__new__" in ref.target.ir.get_definitely_declared_names()
                    for variant in solver.state.classes.variants(class_obj)
                    for ref in variant.mro
                )
                if not has_custom_new:
                    solver._handle_dynamic_type_call(
                        scope, scope.context, call, metaclass_obj=class_obj
                    )
                    return
        solver._handle_class_instantiation(scope, scope.context, call, class_obj)

    def _handle_functional_enum_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        call: "CallConstraint",
        enum_base_cls: "ClassObject",
    ) -> None:
        """Model the functional Enum API ``Enum(name, members)`` reactively."""
        if call.target is None or len(call.args) < 2:
            return
        state = solver.state
        context = scope.context
        tok = stable_token((scope, context, call.call_site, enum_base_cls))
        base_var = Variable(f"$func_enum_base@{tok}", VariableKind.TEMPORARY)
        base_ctx = state.get_variable(scope, context, base_var)
        solver.handle_new_points_to(
            base_ctx, scope, PointsToSet.singleton(enum_base_cls, arena=state.arena)
        )
        cls_name = f"FunctionalEnum_{tok[:8]}"
        name_ctx = state.get_variable(scope, context, call.args[0])
        for obj in state.get_points_to(name_ctx):
            if isinstance(obj, ConstantObject) and isinstance(obj.value, str) and obj.value:
                cls_name = obj.value
                break
        ast_cls = ast.ClassDef(
            name=cls_name,
            bases=[],
            keywords=[],
            body=[ast.Pass()],
            decorator_list=[],
        )
        ir_cls = IRClass(f"{scope.stmt.get_qualname()}.{cls_name}", ast_cls)
        dyn_cls = ClassObject(
            context=context,
            alloc_site=AllocSite(stmt=ir_cls, kind=AllocKind.CLASS),
            container_scope=scope,
            ir=ir_cls,
            base_variables=(base_var,),
            effective_base_variables=(base_var,),
        )
        cls_scope = Scope(ir_cls, dyn_cls, context, scope, scope.module)
        state.set_internal_scope(dyn_cls, cls_scope)
        state.obj_scope[dyn_cls] = scope
        state.refresh_class_variants(dyn_cls)
        target_ctx = state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(dyn_cls, arena=state.arena)
        )

        members_elem = state.raw_field(cls_scope, context, dyn_cls, elem())
        installed_members: dict[str, InstanceObject] = {}
        watched_cells: set = set()

        def ensure_member(member_name: str, val_src=None) -> None:
            member = installed_members.get(member_name)
            if member is None:
                member = InstanceObject(
                    context=context,
                    alloc_site=AllocSite(
                        stmt=f"<func_enum_member:{tok}:{member_name}>",
                        kind=AllocKind.INSTANCE,
                    ),
                    class_obj=dyn_cls,
                )
                installed_members[member_name] = member
                member_scope = Scope(ir_cls, member, context, scope, scope.module)
                state.set_internal_scope(member, member_scope)
                state.obj_scope[member] = cls_scope
                name_const = ConstantObject(
                    context,
                    AllocSite(
                        stmt=f"<func_enum_name:{tok}:{member_name}>", kind=AllocKind.CONSTANT
                    ),
                    member_name,
                )
                solver.handle_new_points_to(
                    state.raw_field(member_scope, context, member, attr("_name_")),
                    member_scope,
                    PointsToSet.singleton(name_const, arena=state.arena),
                )
                m_pts = PointsToSet.singleton(member, arena=state.arena)
                solver.handle_new_points_to(
                    state.raw_field(cls_scope, context, dyn_cls, attr(member_name)),
                    cls_scope,
                    m_pts,
                )
                solver.handle_new_points_to(
                    state.raw_field(cls_scope, context, dyn_cls, key(member_name)),
                    cls_scope,
                    m_pts,
                )
                solver.handle_new_points_to(members_elem, cls_scope, m_pts)
                solver._enum_member_names[dyn_cls].add(member_name)
            member_scope = state.get_internal_scope(member) or cls_scope
            val_field = state.raw_field(member_scope, context, member, attr("_value_"))
            if val_src is not None:
                state._add_var_points_flow(val_src, val_field)

        names_ctx = state.get_variable(scope, context, call.args[1])

        def watch(cell) -> None:
            if cell not in watched_cells:
                watched_cells.add(cell)
                state.dependencies.subscribe(
                    ("func-enum-cell", tok, cell),
                    (cell,),
                    sync_members,
                    run_initial=False,
                )

        def sync_members() -> None:
            for spec_obj in state.get_points_to(names_ctx):
                if isinstance(spec_obj, ConstantObject) and isinstance(spec_obj.value, str):
                    for part in spec_obj.value.replace(",", " ").split():
                        if part.isidentifier():
                            ensure_member(part)
                elif isinstance(spec_obj, DictObject):
                    dk_cell = state.raw_field(scope, context, spec_obj, dict_keys())
                    watch(dk_cell)
                    for k_obj in state.get_points_to(dk_cell):
                        if isinstance(k_obj, ConstantObject) and isinstance(k_obj.value, str):
                            ensure_member(
                                k_obj.value,
                                state.raw_field(scope, context, spec_obj, key(k_obj.value)),
                            )
                elif isinstance(spec_obj, (ListObject, TupleObject)):
                    el_cell = state.raw_field(scope, context, spec_obj, elem())
                    watch(el_cell)
                    for item in state.get_points_to(el_cell):
                        if isinstance(item, ConstantObject) and isinstance(item.value, str):
                            ensure_member(item.value)
                        elif isinstance(item, (ListObject, TupleObject)):
                            k0_cell = state.raw_field(scope, context, item, key(0))
                            v1_cell = state.raw_field(scope, context, item, key(1))
                            watch(k0_cell)
                            for k_obj in state.get_points_to(k0_cell):
                                if isinstance(k_obj, ConstantObject) and isinstance(
                                    k_obj.value, str
                                ):
                                    ensure_member(k_obj.value, v1_cell)

        state.dependencies.subscribe(
            ("func-enum-names", tok),
            (names_ctx,),
            sync_members,
            run_initial=True,
        )

    def _handle_object_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        if call.callee.name.startswith("$call@"):
            return False
        call_tok = stable_token(call.callee, call.args, call.kwargs, call.target, call.starred)
        call_var = solver.variable_factory.make_variable(
            f"$call@{call.call_site.short_id()}@{call_tok}"
        )
        ctx_call_var = solver.state.get_variable(scope, context, call_var)
        if not solver.processor.handle_field_read(
            solver,
            scope,
            context,
            callee_obj,
            attr("__call__"),
            call_var,
        ):
            call_field = solver.state.raw_field(scope, context, callee_obj, attr("__call__"))
            solver.state._add_var_points_flow(call_field, ctx_call_var)
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=call_var,
                args=call.args,
                kwargs=call.kwargs,
                target=call.target,
                call_site=call.call_site,
                starred=call.starred,
            ),
        )
        return True

    def _make_default_alloc_site(
        self,
        func_ir: IRFunc,
        param_name: str,
        default_index: int,
        kind: AllocKind,
        value: Any,
    ) -> AllocSite:
        key = (func_ir, param_name, default_index, kind)
        alloc_site = self._default_alloc_sites.get(key)
        if alloc_site is None:
            default_var_name = self._default_var_name(func_ir, param_name, default_index, kind)
            if kind is AllocKind.CONSTANT:
                alloc_site = AllocSite.constant(value, token=default_var_name, site=func_ir)
            else:
                alloc_site = AllocSite.synthetic(kind, default_var_name, site=func_ir)
            self._default_alloc_sites[key] = alloc_site
        return alloc_site

    @staticmethod
    def _default_var_name(
        func_ir: IRFunc, param_name: str, default_index: int, kind: AllocKind
    ) -> str:
        return f"$default_{kind.value}_{stable_token(func_ir)}_" f"{param_name}_{default_index}"

    def _materialize_default(
        self,
        solver: "PointerSolver",
        func_ir: IRFunc,
        def_scope: Scope,
        def_context: AbstractContext,
        param_name: str,
        default_index: int,
        default_expr: ast.expr,
        callee_obj: Optional["AbstractObject"] = None,
    ) -> "Ctx[Variable]":
        default_var_name = self._default_var_name(
            func_ir, param_name, default_index, AllocKind.CONSTANT
        )
        default_var = solver.variable_factory.make_variable(default_var_name)
        default_ctx_var = solver.state.get_variable(def_scope, def_context, default_var)

        if isinstance(default_expr, ConstOperand):
            alloc_site = self._make_default_alloc_site(
                func_ir=func_ir,
                param_name=param_name,
                default_index=default_index,
                kind=AllocKind.CONSTANT,
                value=default_expr.value,
            )
            solver.add_constraint(
                def_scope,
                def_context,
                AllocConstraint(target=default_var, alloc_site=alloc_site),
            )
            return default_ctx_var

        if isinstance(default_expr, ast.Constant):
            alloc_site = self._make_default_alloc_site(
                func_ir=func_ir,
                param_name=param_name,
                default_index=default_index,
                kind=AllocKind.CONSTANT,
                value=default_expr.value,
            )
            solver.add_constraint(
                def_scope,
                def_context,
                AllocConstraint(target=default_var, alloc_site=alloc_site),
            )
            return default_ctx_var

        # Non-constant defaults on class methods (such as ``args=()``) are
        # lowered to temporaries inside the defining class scope rather than
        # ``def_scope``.
        owner_class = getattr(callee_obj, "defining_class", None) or getattr(
            callee_obj, "class_obj", None
        )
        class_scope = (
            solver.state.get_internal_scope(owner_class)
            if isinstance(owner_class, ClassObject)
            else None
        )
        eval_scope = class_scope if class_scope is not None else def_scope
        eval_context = eval_scope.context if class_scope is not None else def_context

        # A default such as ``def f(x=module_value): ...`` is evaluated in the
        # scope containing the definition.  ``variable_factory.make_variable``
        # defaults to LOCAL, which silently pointed at ``[local]name`` in a
        # module scope while the module binding was ``[global]name``.
        if isinstance(default_expr, Reg):
            is_temp = default_expr.storage is StorageKind.TEMPORARY or default_expr.name.startswith(
                "$"
            )
            target_scope = eval_scope if is_temp else def_scope
            target_context = eval_context if is_temp else def_context
            def_stmt = getattr(target_scope, "stmt", None)
            is_module_scope = (
                getattr(getattr(def_stmt, "lexical", None), "kind", None) == "module"
                or def_scope.kind == "module"
            )
            ssa_ver = None
            if default_expr.storage is StorageKind.TEMPORARY:
                vkind = VariableKind.TEMPORARY
            elif default_expr.storage is StorageKind.GLOBAL_SLOT:
                vkind = VariableKind.GLOBAL
            elif default_expr.storage is StorageKind.LOCAL_SSA:
                vkind = VariableKind.GLOBAL if is_module_scope else VariableKind.LOCAL
                if getattr(solver.config, "flow_sensitive_ssa", True):
                    ssa_ver = default_expr.version
            elif default_expr.storage in (StorageKind.PARAM, StorageKind.CLASS_SLOT):
                vkind = VariableKind.LOCAL
            else:
                vkind = self._default_variable_kind(target_scope, default_expr.name)
            source_var = solver.variable_factory.make_variable(
                default_expr.name, vkind, ssa_version=ssa_ver
            )
            source_ctx = solver.state.get_variable(target_scope, target_context, source_var)
            solver.state._add_var_points_flow(source_ctx, default_ctx_var)
            if not is_temp and class_scope is not None:
                cls_var = solver.variable_factory.make_variable(
                    default_expr.name, VariableKind.LOCAL
                )
                cls_ctx = solver.state.get_variable(class_scope, class_scope.context, cls_var)
                solver.state._add_var_points_flow(cls_ctx, default_ctx_var)
            return default_ctx_var

        if isinstance(default_expr, ast.Name):
            target_scope = eval_scope if default_expr.id.startswith("$") else def_scope
            target_context = eval_context if default_expr.id.startswith("$") else def_context
            source_var = solver.variable_factory.make_variable(
                default_expr.id,
                self._default_variable_kind(target_scope, default_expr.id),
            )
            source_ctx = solver.state.get_variable(target_scope, target_context, source_var)
            solver.state._add_var_points_flow(source_ctx, default_ctx_var)
            if not default_expr.id.startswith("$") and class_scope is not None:
                cls_var = solver.variable_factory.make_variable(default_expr.id, VariableKind.LOCAL)
                cls_ctx = solver.state.get_variable(class_scope, class_scope.context, cls_var)
                solver.state._add_var_points_flow(cls_ctx, default_ctx_var)
            return default_ctx_var

        if isinstance(default_expr, ast.Attribute) and isinstance(default_expr.value, ast.Name):
            target_scope = eval_scope if default_expr.value.id.startswith("$") else def_scope
            target_context = eval_context if default_expr.value.id.startswith("$") else def_context
            base_kind = self._default_variable_kind(target_scope, default_expr.value.id)
            base_var = solver.variable_factory.make_variable(default_expr.value.id, base_kind)
            solver.add_constraint(
                target_scope,
                target_context,
                LoadConstraint(
                    base=base_var,
                    field=attr(default_expr.attr),
                    target=default_var,
                ),
            )
            if target_scope is not def_scope:
                solver.state._add_var_points_flow(
                    solver.state.get_variable(target_scope, target_context, default_var),
                    default_ctx_var,
                )
            return default_ctx_var

        alloc_site = self._make_default_alloc_site(
            func_ir=func_ir,
            param_name=param_name,
            default_index=default_index,
            kind=AllocKind.UNKNOWN,
            value=None,
        )
        solver.add_constraint(
            def_scope,
            def_context,
            AllocConstraint(target=default_var, alloc_site=alloc_site),
        )
        return default_ctx_var

    @staticmethod
    def _default_variable_kind(def_scope: "Scope", name: str) -> VariableKind:
        """Return the variable kind used by a name in a definition scope."""
        from pyflow.analysis.alias.kcfa.ir.ir_statements import IRModule

        if name.startswith("$"):
            return VariableKind.TEMPORARY
        stmt = getattr(def_scope, "stmt", None)
        is_mod = isinstance(stmt, IRModule) or (
            isinstance(stmt, IRScopeGraph) and stmt.lexical.kind == "module"
        )
        return VariableKind.GLOBAL if is_mod else VariableKind.LOCAL
