"""Class allocation, enum members, slots, metaclass/owner hooks, and class namespaces."""

from __future__ import annotations

import ast
import logging
from typing import Any, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.canonical import (
    AllocSequence,
    AssignConst,
    ContainerKind,
    Copy,
    IRScopeGraph,
    LoadAttr,
    Reg,
    StorageKind,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign, IRClass, IRCopy, IRFunc

from ..constraints import (
    AllocConstraint,
    BaseResolutionConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import AbstractContext, CallSite, Ctx, Scope
from ..heap_model import attr, dict_keys, elem, key
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    DictObject,
    InstanceObject,
    ListObject,
    MethodObject,
    SlotDescriptorObject,
    TupleObject,
    TypeNewObject,
)
from ..pointer_flow_graph import (
    ClassBindingNode,
    NormalNode,
    PointerFlowEdge,
    PointerFlowKind,
    SelectorNode,
)
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..type_ref import TypeRefKind
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _ClassConstructionMixin:
    """Class allocation, enum members, slots, metaclass/owner hooks, and class namespaces."""

    def _alloc_class(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ClassObject":
        ir_cls = c.alloc_site.stmt
        # logger.info(f"alloc class {c}")
        assert isinstance(
            ir_cls, (IRClass, IRScopeGraph)
        ), f"AllocSite to be allocated as class {c.alloc_site} should be IRClass, {type(ir_cls)} got!"

        base_variables = self.ir_translator.get_class_base_variables(ir_cls)
        effective_base_variables = tuple(
            Variable(
                name=f"$effective_base@{stable_token(ir_cls)}@{index}",
                kind=VariableKind.TEMPORARY,
            )
            for index in range(len(base_variables))
        )
        obj = ClassObject(
            context=context,
            alloc_site=c.alloc_site,
            container_scope=scope,
            ir=c.alloc_site.stmt,
            base_variables=base_variables,
            metaclass_variables=(self.ir_translator.get_class_metaclass_variables(ir_cls)),
            class_keyword_variables=(self.ir_translator.get_class_keyword_variables(ir_cls)),
            effective_base_variables=effective_base_variables,
        )
        if self.class_hierarchy is not None:
            self.class_hierarchy.add_class(obj)

        cls_context = self.context_selector.select_alloc_context(context, obj)

        # process cell vars into the closure
        cell_vars = {}
        for var_name in ir_cls.get_cell_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.CELL)
            cell_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_cls.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_cls.get_nonlocal_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.NONLOCAL)
            nonlocal_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_nonlocal_vars(obj, nonlocal_vars)

        # resolve the content of module
        ctx_scope = Scope.new(obj, scope.module, cls_context, ir_cls, scope)
        self.state.set_internal_scope(obj, ctx_scope)

        # inner_var = self.state.get_variable(ctx_scope, context, self.variable_factory.make_variable("$class", VariableKind.LOCAL))
        # self.state._worklist.add((scope, NormalNode(inner_var), PointsToSet.singleton(obj)))

        # translate the IRs in the imported module
        for constraint in self.ir_translator.translate_class(ir_cls):
            self.add_constraint(ctx_scope, cls_context, constraint)

        for inner_var in self.ir_translator.get_class_used_variables(ir_cls):
            field = attr(inner_var.name)
            ctx_field = self.state.get_field(scope, context, obj, field)
            self.state.mark_field_presence(
                obj,
                field,
                must_exist=inner_var.name in ir_cls.get_definitely_declared_names(),
            )
            ctx_inner_var = self.state.get_variable(ctx_scope, cls_context, inner_var)
            self.state._add_var_points_flow(ctx_inner_var, ctx_field)
            if self.config.debug_inheritance:
                logger.info(
                    f"[CLASS] Storing field {obj.alloc_site.stmt.name}.{inner_var.name}: {ctx_inner_var} -> {ctx_field}"
                )

        self._install_class_base_resolution(scope, context, obj)
        self._install_class_namespace(scope, context, obj, ctx_scope, cls_context)
        self._install_class_slots(scope, context, obj)
        self._install_enum_members(obj, ctx_scope, cls_context)
        self.state.refresh_class_variants(obj)

        meta_sources = tuple(
            self.state.get_variable(scope, context, meta_var)
            for meta_var in obj.metaclass_variables
        )
        if meta_sources:
            self.state.dependencies.subscribe(
                ("class-variant-metaclass", obj),
                meta_sources,
                lambda: self._refresh_class_construction(scope, context, obj, c.target),
            )

        effective_sources = tuple(
            self.state.get_variable(scope, context, base_var)
            for base_var in obj.effective_base_variables
        )
        if effective_sources:
            self.state.dependencies.subscribe(
                ("class-construction-bases", obj),
                effective_sources,
                lambda: self._refresh_class_construction(scope, context, obj, c.target),
            )

        self.state.dependencies.subscribe(
            ("class-construction-variants", obj),
            (("class-variants", obj),),
            lambda: self._refresh_class_construction(scope, context, obj, c.target),
        )

        self._refresh_class_construction(scope, context, obj, c.target)

        return obj

    def _is_enum_class(self, class_obj: ClassObject) -> bool:
        """Whether ``class_obj`` directly inherits from an enum base."""
        stmt = class_obj.alloc_site.stmt
        enum_bases = {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
        if isinstance(stmt, IRScopeGraph) and stmt.class_meta is not None:
            parent_scope = getattr(class_obj, "container_scope", None)
            parent_ir = getattr(parent_scope, "stmt", None)
            parent_canon = (
                parent_ir
                if isinstance(parent_ir, IRScopeGraph)
                else (
                    self.state.scope_manager.get_ir(parent_ir, "canonical_ir")
                    if parent_ir is not None
                    else None
                )
            )
            load_attrs = {}
            if isinstance(parent_canon, IRScopeGraph):
                for _, ins in parent_canon.iter_instrs():
                    if isinstance(ins, LoadAttr):
                        load_attrs[ins.target] = ins.attr
            for base_op, _ in stmt.class_meta.bases:
                if isinstance(base_op, Reg):
                    if base_op.name in enum_bases or load_attrs.get(base_op) in enum_bases:
                        return True
        elif isinstance(stmt, IRClass):
            for base in stmt.get_bases():
                name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
                if name in enum_bases:
                    return True
        else:
            return False
        for base_var in class_obj.base_variables:
            scope = class_obj.container_scope
            base_ctx = self.state.get_variable(scope, scope.context, base_var)
            for base_obj in self.state.get_points_to(base_ctx):
                if isinstance(base_obj, ClassObject):
                    name = base_obj.ir.get_qualname().rsplit(".", 1)[-1]
                    if name in enum_bases:
                        return True
        return False

    def _bind_enum_class(
        self,
        class_obj: ClassObject,
        scope: Scope,
        target: "Ctx[Any]",
        pts: PointsToSet,
    ) -> None:
        """Bind an enum class and install its member objects once."""
        if class_obj not in self._enum_bound_classes:
            self._enum_bound_classes.add(class_obj)
            class_scope = self.state.get_internal_scope(class_obj)
            if class_scope is not None:
                self._install_enum_members(class_obj, class_scope, class_scope.context)
        self.solver.handle_new_points_to(target, scope, pts)

    def _watch_enum_bases(
        self,
        class_obj: ClassObject,
        scope: Scope,
        target: "Ctx[Any]",
        pts: PointsToSet,
    ) -> None:
        """Re-check enum status when a class base is resolved later."""
        if not class_obj.base_variables:
            return
        container = class_obj.container_scope
        sources = tuple(
            self.state.get_variable(container, container.context, base_var)
            for base_var in class_obj.base_variables
        )
        self.state.dependencies.subscribe(
            ("enum-class-bases", class_obj),
            sources,
            lambda: (
                self._bind_enum_class(class_obj, scope, target, pts)
                if self._is_enum_class(class_obj)
                else None
            ),
            run_initial=True,
        )

    def _enum_class_defines_new(self, class_obj: "ClassObject") -> bool:
        for type_ref in self.state.types.mro(self.state.types.ref(class_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if isinstance(target, ClassObject) and "__new__" in (
                target.ir.get_definitely_declared_names()
            ):
                return True
        return False

    def _install_enum_members(
        self,
        class_obj: ClassObject,
        class_scope: Scope,
        class_context: AbstractContext,
    ) -> None:
        """Create abstract enum member objects for simple class-body names."""
        if class_obj in self._enum_members_installed:
            return
        if not self._is_enum_class(class_obj):
            return
        self._enum_members_installed.add(class_obj)
        state = self.state
        if isinstance(class_obj.ir, IRScopeGraph):
            meta = class_obj.ir.class_meta
            if meta is None:
                return
            copies_canon = {
                ins.target.name: ins.src.name
                for _, ins in class_obj.ir.iter_instrs()
                if isinstance(ins, Copy) and ins.target.storage is StorageKind.CLASS_SLOT
            }
            const_by_reg = {}
            const_by_name = {}
            for _, ins in class_obj.ir.iter_instrs():
                if isinstance(ins, AssignConst):
                    const_by_reg[ins.target] = ins.value.value
                    const_by_name.setdefault(ins.target.name, ins.value.value)
                elif isinstance(ins, Copy) and ins.src in const_by_reg:
                    const_by_name.setdefault(ins.target.name, const_by_reg[ins.src])

            entries = []
            for spec in meta.fields:
                if (
                    spec.has_annotation
                    or spec.name.startswith("_")
                    or spec.name.startswith("$")
                    or spec.name.startswith("__pyflow_comp_")
                ):
                    continue
                alias_target = spec.alias_of
                if alias_target is None and copies_canon.get(spec.name) in {e[0] for e in entries}:
                    alias_target = copies_canon[spec.name]
                entries.append(
                    (
                        spec.name,
                        alias_target,
                        const_by_name.get(spec.name),
                        spec.name in const_by_name,
                        spec.enum_value_tuple_len,
                    )
                )
        else:
            body = getattr(class_obj.ir.get_ast(), "body", ()) or ()
            class_ir = self.state.scope_manager.get_ir(class_obj.ir, "ir") or ()
            copies_legacy = {
                statement.get_lval().id: statement.get_rval().id
                for statement in class_ir
                if isinstance(statement, IRCopy)
            }
            entries = []
            for node in body:
                if not isinstance(node, ast.Assign):
                    continue
                value_node = getattr(node, "value", None)
                for target in node.targets:
                    if (
                        not isinstance(target, ast.Name)
                        or target.id.startswith("_")
                        or target.id.startswith("$")
                        or target.id.startswith("__pyflow_comp_")
                    ):
                        continue
                    alias_target = None
                    if (
                        isinstance(value_node, ast.Name)
                        and value_node.id in self._enum_member_names[class_obj]
                    ):
                        alias_target = value_node.id
                    elif copies_legacy.get(target.id) in self._enum_member_names[class_obj]:
                        alias_target = copies_legacy[target.id]
                    entries.append(
                        (
                            target.id,
                            alias_target,
                            value_node.value if isinstance(value_node, ast.Constant) else None,
                            isinstance(value_node, ast.Constant),
                            value_node,
                        )
                    )
                    copies_canon = copies_legacy

        member_fields = []
        copies = copies_canon if isinstance(class_obj.ir, IRScopeGraph) else copies_legacy
        for name, alias_target, const_val, has_const_val, tuple_spec in entries:
            class_field = state.raw_field(class_scope, class_context, class_obj, attr(name))
            if alias_target is None and copies.get(name) in self._enum_member_names[class_obj]:
                alias_target = copies[name]
            if alias_target is not None and alias_target in self._enum_member_names[class_obj]:
                orig_field = state.raw_field(
                    class_scope, class_context, class_obj, attr(alias_target)
                )
                state._add_var_points_flow(orig_field, class_field)
                state._add_var_points_flow(
                    orig_field,
                    state.raw_field(class_scope, class_context, class_obj, key(name)),
                )
                self._enum_member_names[class_obj].add(name)
                continue
            values = list(state.get_points_to(class_field))
            source_ctx = None
            if not values:
                source = copies.get(name)
                if source is not None:
                    source_var = self.variable_factory.make_variable(source, VariableKind.TEMPORARY)
                    source_ctx = state.get_variable(class_scope, class_context, source_var)
                    values = list(state.get_points_to(source_ctx))
            if not values:
                enum_value_name = self.ir_translator.get_enum_value_variable(class_obj.ir, name)
                if enum_value_name is not None:
                    enum_var = self.variable_factory.make_variable(
                        enum_value_name, VariableKind.TEMPORARY
                    )
                    source_ctx = state.get_variable(class_scope, class_context, enum_var)
                    values = list(state.get_points_to(source_ctx))
            if not values and has_const_val:
                values = [
                    ConstantObject(
                        class_context,
                        AllocSite(
                            f"<enum-value:{class_obj.ir.get_qualname()}:{name}>",
                            AllocKind.CONSTANT,
                        ),
                        const_val,
                    )
                ]
            member = InstanceObject(
                class_context,
                AllocSite(
                    f"<enum-member:{class_obj.ir.get_qualname()}:{name}>",
                    AllocKind.INSTANCE,
                ),
                class_obj,
            )
            value_field = state.get_field(class_scope, class_context, member, attr("_value_"))
            member_fields.append(class_field)
            if values:
                self.solver.handle_new_points_to(
                    value_field,
                    class_scope,
                    PointsToSet.from_objects(values, arena=state.arena),
                )
            value_sources = (
                (class_field, source_ctx)
                if source_ctx is not None and source_ctx != class_field
                else (class_field,)
            )

            def sync_enum_value(
                value_field=value_field,
                value_sources=value_sources,
                member=member,
            ) -> None:
                objs = [
                    obj
                    for src in value_sources
                    for obj in state.get_points_to(src)
                    if obj != member
                ]
                if objs:
                    self.solver.handle_new_points_to(
                        value_field,
                        class_scope,
                        PointsToSet.from_objects(objs, arena=state.arena),
                    )

            state.dependencies.subscribe(
                ("enum-member-value", class_obj, name),
                value_sources,
                sync_enum_value,
                run_initial=True,
            )
            self._install_enum_member_init(
                class_obj,
                member,
                class_scope,
                class_context,
                tuple_spec,
                value_field,
            )
            name_field = state.get_field(class_scope, class_context, member, attr("_name_"))
            name_obj = ConstantObject(
                class_context,
                AllocSite(
                    f"<enum-name:{class_obj.ir.get_qualname()}:{name}>",
                    AllocKind.CONSTANT,
                ),
                name,
            )
            self.solver.handle_new_points_to(
                name_field,
                class_scope,
                PointsToSet.singleton(name_obj, state.arena),
            )
            self._enum_member_names[class_obj].add(name)
            member_pts = PointsToSet.singleton(member, state.arena)
            self.solver.handle_new_points_to(
                class_field,
                class_scope,
                member_pts,
            )
            self.solver.handle_new_points_to(
                state.raw_field(class_scope, class_context, class_obj, key(name)),
                class_scope,
                member_pts,
            )
            self.solver.handle_new_points_to(
                state.raw_field(class_scope, class_context, class_obj, elem()),
                class_scope,
                member_pts,
            )

        if member_fields:
            new_marked = False

            def sync_enum_new() -> None:
                nonlocal new_marked
                if new_marked or not self._enum_class_defines_new(class_obj):
                    return
                new_marked = True
                # Re-check across all MRO updates so FIFO vs LIFO worklist ordering
                # cannot miss an inherited enum ``__new__`` (e.g. ``IntEnum``).
                self.mark_semantic_incomplete(
                    variables=tuple(member_fields),
                    kind="enum_member_new_unmodeled",
                    message="enum member __new__ is not modeled",
                )

            sync_enum_new()
            state.dependencies.subscribe(
                ("enum-member-new-check", class_obj),
                (("class-variants", class_obj),),
                sync_enum_new,
                run_initial=False,
            )

    def _install_enum_member_init(
        self,
        class_obj: "ClassObject",
        member: "InstanceObject",
        class_scope: "Scope",
        class_context: "AbstractContext",
        value_node,
        value_field,
    ) -> None:
        """Run a user-defined enum ``__init__`` on a synthesized member.

        ``class Color(Enum): RED = (1, [1]); def __init__(self, code, payload)``
        stores per-member payloads.  Without this call, attributes set by an
        enum ``__init__`` were empty while the query still claimed to be
        complete.
        """
        init_ir = None
        for type_ref in self.state.types.mro(self.state.types.ref(class_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if not isinstance(target, ClassObject):
                continue
            if isinstance(target.ir, IRScopeGraph):
                ir = next(
                    (
                        sub
                        for sub in target.ir.subscopes
                        if sub.lexical.kind == "function" and sub.name == "__init__"
                    ),
                    None,
                )
            else:
                ir = self.ir_translator.scope_manager.get_subscope(target.ir, "__init__")
            if isinstance(ir, (IRFunc, IRScopeGraph)):
                init_ir = ir
                break
        if init_ir is None:
            return
        token = stable_token(member)
        method_obj = MethodObject(
            context=class_context,
            alloc_site=AllocSite(init_ir, AllocKind.METHOD),
            container_scope=class_scope,
            ir=init_ir,
            class_obj=class_obj,
            instance_obj=member,
        )
        callee_var = Variable(name=f"$enum_init@{token}", kind=VariableKind.TEMPORARY)
        callee_ctx = self.state.get_variable(class_scope, class_context, callee_var)
        self.solver.handle_new_points_to(
            callee_ctx, class_scope, PointsToSet.singleton(method_obj, arena=self.state.arena)
        )
        value_var = Variable(name=f"$enum_value@{token}", kind=VariableKind.TEMPORARY)
        value_ctx = self.state.get_variable(class_scope, class_context, value_var)
        self.state._add_var_points_flow(value_field, value_ctx)
        arg_vars = []
        tuple_len = (
            value_node
            if isinstance(value_node, int)
            else (len(value_node.elts) if isinstance(value_node, ast.Tuple) else None)
        )
        if tuple_len is not None:
            for index in range(tuple_len):
                arg_var = Variable(name=f"$enum_arg@{token}:{index}", kind=VariableKind.TEMPORARY)
                self.add_constraint(
                    class_scope,
                    class_context,
                    LoadConstraint(base=value_var, field=key(index), target=arg_var),
                )
                arg_vars.append(arg_var)
        else:
            arg_vars.append(value_var)
        self.add_constraint(
            class_scope,
            class_context,
            CallConstraint(
                callee=callee_var,
                args=tuple(arg_vars),
                kwargs=(),
                target=None,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=70,
                ),
            ),
        )

    def _install_class_slots(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        class_scope = self.state.get_internal_scope(class_obj)
        slot_var = next(
            (
                variable
                for variable in self.ir_translator.get_class_used_variables(class_obj.ir)
                if variable.name == "__slots__"
            ),
            None,
        )
        if class_scope is None or slot_var is None:
            return
        slot_ctx = self.state.get_variable(class_scope, class_obj.context, slot_var)

        def resolve_slots() -> None:
            for slot_obj in self.state.get_points_to(slot_ctx):
                if isinstance(slot_obj, ConstantObject) and isinstance(slot_obj.value, str):
                    self._publish_class_slots(scope, context, class_obj, (slot_obj.value,))
                    continue
                if not isinstance(slot_obj, (TupleObject, ListObject)):
                    continue
                site = getattr(slot_obj, "alloc_site", None)
                elem_count = getattr(site, "literal_length", None)
                if getattr(site, "positions_complete", None) is False:
                    elem_count = None
                elif elem_count is None:
                    statement = getattr(site, "stmt", None)
                    if (
                        isinstance(statement, AllocSequence)
                        and statement.kind in (ContainerKind.TUPLE, ContainerKind.LIST)
                        and not any(starred for _, starred in statement.elements)
                    ):
                        elem_count = len(statement.elements)
                    else:
                        value_ast = (
                            statement.get_rval() if isinstance(statement, IRAssign) else None
                        )
                        if isinstance(value_ast, (ast.Tuple, ast.List)):
                            elem_count = len(value_ast.elts)
                if elem_count is None:
                    continue
                if elem_count == 0:
                    self._publish_class_slots(scope, context, class_obj, ())
                    continue
                element_fields = tuple(
                    self.state.raw_field(
                        class_scope,
                        class_obj.context,
                        slot_obj,
                        key(index) if self.config.index_sensitive else elem(),
                    )
                    for index in range(elem_count)
                )

                def resolve_elements(
                    element_fields=element_fields,
                    slot_obj=slot_obj,
                ) -> None:
                    names = []
                    for element_field in element_fields:
                        element_pts = self.state.get_points_to(element_field)
                        if element_pts.is_empty():
                            return
                        constants = {
                            obj.value
                            for obj in element_pts
                            if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                        }
                        if len(constants) != len(element_pts):
                            return
                        names.extend(constants)
                    self._publish_class_slots(scope, context, class_obj, names)

                self.state.dependencies.subscribe(
                    ("class-slot-elements", class_obj, slot_obj),
                    element_fields,
                    resolve_elements,
                )
                resolve_elements()

        self.state.dependencies.subscribe(("class-slots", class_obj), (slot_ctx,), resolve_slots)
        resolve_slots()

    def _publish_class_slots(self, scope, context, class_obj, slot_names) -> None:
        self.state.record_class_slots(class_obj, slot_names)
        for slot_name in slot_names:
            if slot_name in {"__dict__", "__weakref__"}:
                continue
            descriptor_key = (class_obj, slot_name)
            if descriptor_key in self._installed_slot_descriptors:
                continue
            self._installed_slot_descriptors.add(descriptor_key)
            descriptor = SlotDescriptorObject(
                context=class_obj.context,
                alloc_site=AllocSite(
                    f"<slot:{class_obj.ir.get_qualname()}.{slot_name}>",
                    AllocKind.OBJECT,
                ),
                owner=class_obj,
                slot_name=slot_name,
            )
            field = attr(slot_name)
            field_ctx = self.state.raw_field(scope, context, class_obj, field)
            self.state.mark_field_presence(class_obj, field, must_exist=True)
            self.state.obj_scope[descriptor] = scope
            self.solver.handle_new_points_to(
                field_ctx, scope, PointsToSet.singleton(descriptor, arena=self.state.arena)
            )

    def _refresh_class_construction(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
    ) -> None:
        """Publish type variants or invoke arbitrary callable metaclasses."""
        before = self.state.class_variants(class_obj)
        self.state.refresh_class_variants(class_obj)
        if self.state.class_variants(class_obj) != before:
            self.state.notify_class_variants_growth(class_obj)
        self.state.release_class_binding_if_feasible(class_obj)
        for variant in self.state.class_variants(class_obj):
            self._install_class_variant_hooks(scope, context, class_obj, result_var, variant)
            if not self.state.classes.variant_has_custom_metaclass_new(variant):
                self._install_class_owner_hooks(scope, context, class_obj)
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = self.state.get_variable(scope, context, meta_var)
            for meta_obj in self.state.get_points_to(meta_ctx):
                type_ref = self.state._type_ref(meta_obj)
                if type_ref.kind is not TypeRefKind.OPAQUE:
                    continue
                key_ = (class_obj, meta_obj, result_var)
                if key_ in self._dispatched_class_factories:
                    continue
                self._dispatched_class_factories.add(key_)
                self._dispatch_class_factory(scope, context, class_obj, result_var, meta_obj)

    def _metaclass_keyword_arguments(
        self,
        meta_obj: "ClassObject",
        method_name: str,
        class_obj: "ClassObject",
    ):
        """Class keywords safe to forward to a metaclass method.

        ``type.__new__`` receives class keywords through ``**kwds`` and does
        not bind them to its ``name``/``bases``/``namespace`` parameters.  The
        generic argument binder cannot express that, so omit keywords that
        collide with the resolved method's parameter names.
        """
        params = self._metaclass_parameter_names(meta_obj, method_name)
        return tuple(
            (name, var)
            for name, var in class_obj.class_keyword_variables
            if name is None or name not in params
        )

    def _metaclass_parameter_names(self, meta_obj: "ClassObject", method_name: str) -> set:
        state = self.state
        for type_ref in state.types.mro(state.types.ref(meta_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if not isinstance(target, ClassObject):
                continue
            if isinstance(target.ir, IRScopeGraph):
                ir = next(
                    (
                        sub
                        for sub in target.ir.subscopes
                        if sub.lexical.kind == "function" and sub.name == method_name
                    ),
                    None,
                )
            else:
                ir = self.ir_translator.scope_manager.get_subscope(target.ir, method_name)
            if isinstance(ir, (IRFunc, IRScopeGraph)):
                return {
                    arg.arg
                    for arg in (
                        *ir.args.posonlyargs,
                        *ir.args.args,
                        *ir.args.kwonlyargs,
                    )
                }
        return set()

    def _install_class_variant_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
        variant,
    ) -> None:
        hook_key = (class_obj, variant)
        if hook_key in self._installed_class_variant_hooks:
            return
        self._installed_class_variant_hooks.add(hook_key)
        metaclass = variant.metaclass
        if metaclass.kind is not TypeRefKind.USER or not isinstance(metaclass.target, ClassObject):
            return

        meta_obj = metaclass.target
        token = stable_token(class_obj.ir)
        name_var = self._class_name_variable(scope, context, class_obj)
        bases_var = self._original_bases_variable(scope, context, class_obj)
        synthetic_namespace = self._class_namespaces[class_obj]
        prepare_result = Variable(
            name=f"$prepared_namespace@{token}@{stable_token(meta_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        prepared_ctx = self.state.get_variable(scope, context, prepare_result)
        if self._variant_has_custom_metaclass_method(variant, "__prepare__"):
            self._install_optional_object_method_call(
                scope,
                context,
                owner=meta_obj,
                field=attr("__prepare__"),
                key_=("class-prepare", class_obj, variant),
                args_factory=lambda _callee: (name_var, bases_var),
                kwargs=class_obj.class_keyword_variables,
                target=prepare_result,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=10,
                ),
            )
        else:
            synthetic_ctx = self.state.get_variable(scope, context, synthetic_namespace)
            self.state._add_var_points_flow(synthetic_ctx, prepared_ctx)
        self.state.dependencies.subscribe(
            ("prepared-namespace-result", class_obj, variant),
            (prepared_ctx,),
            lambda: self._populate_class_namespace_objects(
                scope,
                context,
                class_obj,
                self.state.get_points_to(prepared_ctx),
            ),
        )

        if self.state.classes.variant_has_custom_metaclass_new(variant):
            meta_var = self._class_object_variable(scope, context, meta_obj, "metaclass")
            self._install_optional_object_method_call(
                scope,
                context,
                owner=meta_obj,
                field=attr("__new__"),
                key_=("class-metaclass-new", class_obj, variant),
                args_factory=lambda _callee: (meta_var, name_var, bases_var, prepare_result),
                # Class keywords are also passed to ``__init_subclass__``.
                # Forward them to ``__new__`` only when they do not collide
                # with its positional parameter names: a class keyword such as
                # ``name=...`` otherwise looked like a duplicate argument and
                # dropped the class entirely.
                kwargs=self._metaclass_keyword_arguments(meta_obj, "__new__", class_obj),
                target=result_var,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=11,
                ),
            )
            result_ctx = self.state.get_variable(scope, context, result_var)
            synced_namespaces = set()

            def install_type_new_hooks() -> None:
                points = self.state.get_points_to(result_ctx)
                for obj in points:
                    if (
                        isinstance(obj, TypeNewObject)
                        and obj.namespace_ctx is not None
                        and obj.namespace_ctx not in synced_namespaces
                    ):
                        synced_namespaces.add(obj.namespace_ctx)
                        ns_ctx = obj.namespace_ctx
                        self.state.dependencies.subscribe(
                            ("type-new-namespace", class_obj, ns_ctx),
                            (ns_ctx,),
                            lambda nc=ns_ctx: self._sync_namespace_entries_to_class(
                                scope,
                                context,
                                class_obj,
                                self.state.get_points_to(nc),
                                forward_class_vars=False,
                            ),
                            run_initial=True,
                        )
                if class_obj in points:
                    self._install_class_owner_hooks(scope, context, class_obj)
                    return
                # ``type.__new__(...)`` is the standard way for a metaclass
                # ``__new__`` to delegate.  Substitute the class object the
                # construction machinery is publishing for its marker; a
                # metaclass that returns an unrelated sentinel is unaffected.
                if any(isinstance(obj, TypeNewObject) for obj in points):
                    if class_obj not in self._published_type_new:
                        self._published_type_new.add(class_obj)
                        self.solver.handle_new_points_to(
                            result_ctx,
                            scope,
                            PointsToSet.singleton(class_obj, arena=self.state.arena),
                        )
                    self._install_class_owner_hooks(scope, context, class_obj)

            self.state.dependencies.subscribe(
                ("type-new-owner-hooks", class_obj, variant),
                (result_ctx,),
                install_type_new_hooks,
            )

        created_class_var = self._class_object_variable(scope, context, class_obj, "created_class")
        self._install_optional_object_method_call(
            scope,
            context,
            owner=meta_obj,
            field=attr("__init__"),
            key_=("class-metaclass-init", class_obj, variant),
            args_factory=lambda _callee: (created_class_var, name_var, bases_var, prepare_result),
            kwargs=self._metaclass_keyword_arguments(meta_obj, "__init__", class_obj),
            target=None,
            call_site=CallSite(
                statement=class_obj.ir,
                scope_name=class_obj.ir.get_qualname(),
                index=12,
            ),
        )

    def _variant_has_custom_metaclass_method(self, variant, method_name: str) -> bool:
        metaclass = variant.metaclass
        if metaclass.kind is not TypeRefKind.USER or not isinstance(metaclass.target, ClassObject):
            return False
        for type_ref in self.state.types.mro(metaclass):
            if (
                type_ref.kind is TypeRefKind.USER
                and isinstance(type_ref.target, ClassObject)
                and method_name in type_ref.target.ir.get_definitely_declared_names()
            ):
                return True
        return False

    def _install_class_owner_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        if class_obj in self._installed_class_owner_hooks:
            return
        self._installed_class_owner_hooks.add(class_obj)
        owner_var = self._class_object_variable(scope, context, class_obj, "class_hook_owner")
        for index, inner_var in enumerate(
            self.ir_translator.get_class_used_variables(class_obj.ir)
        ):
            method_var = Variable(
                name=(f"$set_name@{stable_token(class_obj.ir)}@" f"{stable_token(inner_var)}"),
                kind=VariableKind.TEMPORARY,
            )
            self.add_constraint(
                self.state.get_internal_scope(class_obj),
                class_obj.context,
                LoadConstraint(
                    base=inner_var,
                    field=attr("__set_name__"),
                    target=method_var,
                ),
            )
            name_var = self._constant_string_variable(
                scope,
                context,
                f"$set_name_field@{stable_token(class_obj.ir)}@{index}",
                inner_var.name,
            )
            method_ctx = self.state.get_variable(
                self.state.get_internal_scope(class_obj),
                class_obj.context,
                method_var,
            )
            self._schedule_optional_call(
                scope,
                context,
                method_ctx,
                ("set-name", class_obj, inner_var),
                lambda _callee, owner_var=owner_var, name_var=name_var: (owner_var, name_var),
                (),
                None,
                CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=20 + index,
                ),
                callee_filter=lambda callee: not (
                    isinstance(callee, MethodObject)
                    and callee.instance_obj is None
                    and not callee.ir.is_class_method
                    and not callee.ir.is_static_method
                ),
            )

        if not class_obj.base_variables:
            return
        init_subclass_var = Variable(
            name=f"$init_subclass@{stable_token(class_obj.ir)}",
            kind=VariableKind.TEMPORARY,
        )
        init_subclass_ctx = self.state.get_variable(scope, context, init_subclass_var)
        selector = SelectorNode()
        binding = ClassBindingNode(class_obj, ("init-subclass", class_obj))
        self.state._add_points_flow_edge(PointerFlowEdge(selector, binding, PointerFlowKind.NORMAL))
        self.state._add_points_flow_edge(
            PointerFlowEdge(binding, NormalNode(init_subclass_ctx), PointerFlowKind.NORMAL)
        )
        self.state.register_class_inheritance_lookup(class_obj, attr("__init_subclass__"), selector)
        self.state.refresh_class_inheritance(class_obj, attr("__init_subclass__"), selector)
        effective_sources = tuple(
            self.state.get_variable(scope, context, base_var)
            for base_var in class_obj.effective_base_variables
        )
        if effective_sources:
            self.state.dependencies.subscribe(
                ("init-subclass-bases", class_obj),
                effective_sources,
                lambda: self.state.refresh_class_inheritance(
                    class_obj, attr("__init_subclass__"), selector
                ),
            )
        self._schedule_optional_call(
            scope,
            context,
            init_subclass_ctx,
            ("init-subclass", class_obj),
            lambda callee: (
                ()
                if (isinstance(callee, MethodObject) and callee.ir.is_class_method)
                else (owner_var,)
            ),
            class_obj.class_keyword_variables,
            None,
            CallSite(
                statement=class_obj.ir,
                scope_name=class_obj.ir.get_qualname(),
                index=30,
            ),
        )

    def _install_optional_object_method_call(
        self,
        scope,
        context,
        *,
        owner,
        field,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
    ) -> None:
        method_var = Variable(
            name=f"$optional_method@{stable_token(key_)}",
            kind=VariableKind.TEMPORARY,
        )
        method_ctx = self.state.get_variable(scope, context, method_var)
        if not (
            self.processor.handle_field_read(self.solver, scope, context, owner, field, method_var)
            or (
                self.solver._custom_processor
                and self.attributes.handle_field_read(
                    self.solver, scope, context, owner, field, method_var
                )
            )
        ):
            owner_scope = self.state.get_internal_scope(owner) or scope
            raw = self.state.raw_field(owner_scope, owner.context, owner, field)
            self.state._add_var_points_flow(raw, method_ctx)
        self._schedule_optional_call(
            scope,
            context,
            method_ctx,
            key_,
            args_factory,
            kwargs,
            target,
            call_site,
        )

    def _schedule_optional_call(
        self,
        scope,
        context,
        callee_ctx,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
        *,
        callee_filter=None,
    ) -> None:
        def dispatch_callee(callee) -> None:
            if callee_filter is not None and not callee_filter(callee):
                return
            isolated = Variable(
                name=f"$optional_callee@{stable_token(key_)}@{stable_token(callee)}",
                kind=VariableKind.TEMPORARY,
            )
            isolated_ctx = self.state.get_variable(scope, context, isolated)
            self.solver.handle_new_points_to(
                isolated_ctx, scope, PointsToSet.singleton(callee, arena=self.state.arena)
            )
            self.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=isolated,
                    args=tuple(args_factory(callee)),
                    kwargs=tuple(kwargs),
                    target=target,
                    call_site=call_site,
                ),
            )

        self.state.on_each_object(("optional-call", key_), callee_ctx, dispatch_callee)

    def _class_object_variable(self, scope, context, class_obj, prefix) -> "Variable":
        key_ = (scope, context, class_obj, prefix)
        existing = self._class_object_variables.get(key_)
        if existing is not None:
            return existing
        variable = Variable(
            name=f"${prefix}@{stable_token(class_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        ctx_var = self.state.get_variable(scope, context, variable)
        self.solver.handle_new_points_to(
            ctx_var, scope, PointsToSet.singleton(class_obj, arena=self.state.arena)
        )
        self._class_object_variables[key_] = variable
        return variable

    def _constant_string_variable(self, scope, context, variable_name, value) -> "Variable":
        variable = Variable(name=variable_name, kind=VariableKind.TEMPORARY)
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=variable,
                alloc_site=AllocSite.constant(value, token=variable_name),
            ),
        )
        return variable

    def _populate_class_namespace_objects(
        self, scope, context, class_obj, namespace_points
    ) -> None:
        self._sync_namespace_entries_to_class(
            scope,
            context,
            class_obj,
            namespace_points,
            forward_class_vars=True,
        )

    def _sync_namespace_entries_to_class(
        self,
        scope,
        context,
        class_obj,
        namespace_points,
        *,
        forward_class_vars: bool,
    ) -> None:
        class_scope = self.state.get_internal_scope(class_obj)
        if class_scope is None:
            return
        for namespace_obj in namespace_points:
            if forward_class_vars:
                if not isinstance(namespace_obj, DictObject):
                    self.mark_semantic_incomplete(
                        scopes=(class_scope,),
                        message=(
                            "custom prepared namespace writes are modeled as "
                            "raw mapping entries; __setitem__ effects are unknown"
                        ),
                    )
                for inner_var in self.ir_translator.get_class_used_variables(class_obj.ir):
                    inner_ctx = self.state.get_variable(class_scope, class_obj.context, inner_var)
                    field_ctx = self.state.raw_field(
                        scope,
                        context,
                        namespace_obj,
                        key(inner_var.name),
                    )
                    self.state._add_var_points_flow(inner_ctx, field_ctx)
            dict_keys_ctx = self.state.raw_field(scope, context, namespace_obj, dict_keys())

            def sync_namespace_keys(ns_obj=namespace_obj, keys_ctx=dict_keys_ctx) -> None:
                for key_obj in self.state.get_points_to(keys_ctx):
                    if not isinstance(key_obj, ConstantObject) or not isinstance(
                        key_obj.value, str
                    ):
                        continue
                    attr_name = key_obj.value
                    ns_key_field = self.state.raw_field(scope, context, ns_obj, key(attr_name))
                    cls_attr_field = self.state.raw_field(
                        class_obj.container_scope,
                        class_obj.container_scope.context,
                        class_obj,
                        attr(attr_name),
                    )
                    self.state._add_var_points_flow(ns_key_field, cls_attr_field)

            self.state.dependencies.subscribe(
                ("class-namespace-sync", class_obj, namespace_obj),
                (dict_keys_ctx,),
                sync_namespace_keys,
            )
            sync_namespace_keys()

    def _dispatch_class_factory(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
        metaclass_obj: "AbstractObject",
    ) -> None:
        token = stable_token(class_obj.ir)
        callee_var = Variable(
            name=f"$class_factory@{token}@{stable_token(metaclass_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        callee_ctx = self.state.get_variable(scope, context, callee_var)
        self.solver.handle_new_points_to(
            callee_ctx, scope, PointsToSet.singleton(metaclass_obj, arena=self.state.arena)
        )
        self.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=callee_var,
                args=(
                    self._class_name_variable(scope, context, class_obj),
                    self._original_bases_variable(scope, context, class_obj),
                    self._class_namespaces[class_obj],
                ),
                kwargs=class_obj.class_keyword_variables,
                target=result_var,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=(
                        class_obj.container_scope.stmt.get_qualname()
                        if hasattr(class_obj.container_scope.stmt, "get_qualname")
                        else str(class_obj.container_scope.stmt)
                    ),
                ),
            ),
        )

    def _class_name_variable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> "Variable":
        existing = self._class_name_variables.get(class_obj)
        if existing is not None:
            return existing
        name = f"$class_name@{stable_token(class_obj.ir)}"
        variable = Variable(name=name, kind=VariableKind.TEMPORARY)
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=variable,
                alloc_site=AllocSite.constant(class_obj.ir.name, token=name, site=class_obj.ir),
            ),
        )
        self._class_name_variables[class_obj] = variable
        return variable

    def _original_bases_variable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> "Variable":
        existing = self._class_original_bases.get(class_obj)
        if existing is not None:
            return existing
        tuple_name = f"$original_bases@{stable_token(class_obj.ir)}"
        original_bases = Variable(
            name=tuple_name,
            kind=VariableKind.TEMPORARY,
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=original_bases,
                alloc_site=AllocSite.synthetic(
                    AllocKind.TUPLE,
                    ("original-bases", tuple_name),
                    site=class_obj.ir,
                    literal_length=len(class_obj.base_variables),
                    positions_complete=True,
                ),
            ),
        )
        for index, base_var in enumerate(class_obj.base_variables):
            self.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=original_bases,
                    field=key(index),
                    source=base_var,
                ),
            )
            self.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=original_bases,
                    field=elem(),
                    source=base_var,
                ),
            )
        self._class_original_bases[class_obj] = original_bases
        return original_bases

    def _install_class_namespace(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        class_scope: "Scope",
        class_context: "AbstractContext",
    ) -> None:
        token = stable_token(class_obj.ir)
        name = f"$class_namespace@{token}"
        namespace = Variable(name=name, kind=VariableKind.TEMPORARY)
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=namespace,
                alloc_site=AllocSite.synthetic(
                    AllocKind.DICT,
                    ("class-namespace", name),
                    site=class_obj.ir,
                    positions_complete=False,
                ),
            ),
        )
        namespace_ctx = self.state.get_variable(scope, context, namespace)

        def populate_namespace() -> None:
            for namespace_obj in self.state.get_points_to(namespace_ctx):
                for inner_var in self.ir_translator.get_class_used_variables(class_obj.ir):
                    inner_ctx = self.state.get_variable(class_scope, class_context, inner_var)
                    namespace_field = self.state.raw_field(
                        scope,
                        context,
                        namespace_obj,
                        key(inner_var.name),
                    )
                    self.state._add_var_points_flow(inner_ctx, namespace_field)

        self.state.dependencies.subscribe(
            ("class-namespace", class_obj),
            (namespace_ctx,),
            populate_namespace,
        )
        self._class_namespaces[class_obj] = namespace

    def _install_class_base_resolution(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        """Install PEP 560 effective-base expansion for a new class."""
        original_bases = self._original_bases_variable(scope, context, class_obj)
        for index, base_var in enumerate(class_obj.base_variables):
            self.add_constraint(
                scope,
                context,
                BaseResolutionConstraint(
                    base=base_var,
                    owner=class_obj,
                    position=index,
                    original_bases=original_bases,
                ),
            )
