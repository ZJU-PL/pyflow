"""Constraint entrypoints and instance attribute read/write/delete protocol hooks."""

from __future__ import annotations

from typing import Any, Set, Tuple, TYPE_CHECKING


from ...constraints import (
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ...context import CallSite, Ctx
from ...heap_model import Field, attr, dict_keys, elem, elem_only, is_dunder_name, key
from ...object import (
    AllocKind,
    AllocSite,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    InstanceObject,
    MethodObject,
)
from ...pointer_flow_graph import ClassBindingNode, PointerFlowEdge, PointerFlowKind
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...context import AbstractContext, Scope
    from ...object import AbstractObject
    from ...solver import PointerSolver


class _InstanceAttributeOpsMixin:
    """Constraint entrypoints and instance attribute read/write/delete protocol hooks."""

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
        skip_non_instances = target_name.startswith(
            ("$optional_callee@fstr_", "$optional_callee@in_getitem@")
        )
        for base_obj in pts:
            if isinstance(base_obj, InstanceObject):
                self.apply_instance_access(solver, scope, base_obj, constraint)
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
                self.apply_instance_access(solver, scope, base_obj, constraint)
            else:
                if isinstance(base_obj, ClassObject):
                    self._apply_class_metaclass_setattr(
                        solver=solver,
                        scope=scope,
                        class_obj=base_obj,
                        attr_field=attr_field,
                        attr_name=attr_name,
                        source_var=constraint.source,
                        call_site=constraint.call_site,
                        direct=constraint.direct,
                    )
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
                self.apply_instance_access(solver, scope, base_obj, constraint)
            elif isinstance(base_obj, ClassObject):
                self._apply_class_metaclass_delete(
                    solver=solver,
                    scope=scope,
                    class_obj=base_obj,
                    attr_field=attr_field,
                    attr_name=attr_name,
                    call_site=constraint.call_site,
                    direct=constraint.direct,
                )

    def apply_instance_access(self, solver, scope, obj, operation, lookup_class=None):
        """Install or replay an operation for one possible runtime class."""
        if lookup_class is None:
            self._watch_reassigned_class(solver, scope, obj, operation)
        if isinstance(operation, tuple):
            # Implicit special-method lookup has no source attribute instruction.
            field, target = operation
            self._install_class_lookup(
                solver, scope, lookup_class or obj.class_obj, field, target, instance_obj=obj
            )
            return
        field, name = self._resolve_attr(operation.attr)
        args = (solver, scope, obj, field, name)
        options = (operation.call_site, operation.direct, lookup_class)
        if isinstance(operation, AttrReadConstraint):
            self._apply_instance_attr_read(*args, operation.target, *options)
            hooks = (self._DUNDER_GETATTRIBUTE, self._DUNDER_GETATTR)
        elif isinstance(operation, AttrWriteConstraint):
            self._apply_instance_attr_write(*args, operation.source, *options)
            hooks = (self._DUNDER_SETATTR,)
        else:
            self._apply_instance_attr_delete(*args, *options)
            hooks = (self._DUNDER_DELATTR,)

        if solver._is_summary_solver:
            # A sibling can install a class field, descriptor or interceptor
            # after the summary's solver (and its callbacks) has gone away.
            cls = lookup_class or obj.class_obj
            access = (scope, obj, operation, lookup_class)
            for candidate in ((field,) if operation.direct else (field, *hooks)):
                binding = self._class_lookup_source(solver, cls, candidate)
                solver.state._summary_class_accesses.add(binding, access)

    def _watch_reassigned_class(self, solver, scope, obj, operation):
        """Keep ordinary and implicit attribute operations live across __class__ writes."""
        access = (scope, operation)
        if solver.state._class_reassignment_accesses.add(obj, access):
            self.connect_reassigned_class_accesses(solver, obj, (access,))

    def connect_reassigned_class_accesses(self, solver, obj, accesses):
        """Attach one watcher per receiver, including operations from imported summaries."""
        state = solver.state
        source = state.raw_field(obj.class_obj.container_scope, obj.context, obj, attr("__class__"))

        def bind(cls, pending):
            if cls != obj.class_obj:
                for scope, operation in pending:
                    self.apply_instance_access(solver, scope, obj, operation, cls)

        for cls in state.get_points_to(source):
            if isinstance(cls, ClassObject):
                bind(cls, accesses)
        state.on_each_object(
            ("instance-reassigned-class", obj),
            source,
            lambda cls: bind(cls, state._class_reassignment_accesses[obj]),
            obj_types=ClassObject,
            run_initial=False,
        )

    def _apply_instance_attr_read(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: InstanceObject,
        attr_field: Field,
        attr_name: str,
        target_var: Variable,
        call_site,
        direct: bool = False,
        lookup_class: ClassObject | None = None,
    ) -> None:
        state = solver.state
        context = scope.context
        target_ctx = state.get_variable(scope, context, target_var)
        class_obj = lookup_class or base_obj.class_obj
        lookup_key = (
            "instance-read",
            scope,
            base_obj,
            class_obj,
            attr_field,
            target_ctx,
            call_site,
            direct,
        )
        if lookup_key in self._installed_field_lookups:
            return
        # The edges and subscriptions below observe future field growth.
        # Reinstalling them creates fresh identity-based selectors/guards,
        # even though the semantic lookup itself has not changed.
        self._installed_field_lookups.add(lookup_key)
        if self._bind_namedtuple_method(solver, scope, base_obj, attr_name, target_ctx):
            return
        if attr_name == "__class__":
            state._worklist.add(
                (
                    scope,
                    state.normal_node(target_ctx),
                    PointsToSet.singleton(class_obj, arena=state.arena),
                )
            )
            reassigned_cls_field = state.raw_field(scope, context, base_obj, attr("__class__"))
            state._add_var_points_flow(reassigned_cls_field, target_ctx)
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
        if (builtin_base and attr_name in state._get_builtin_methods_for_type(builtin_base)) or (
            attr_name in {"__getattribute__", "__setattr__", "__delattr__"}
            and not self._class_mro_declares(solver, class_obj, attr_name)
        ):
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
        if not direct and attr_name not in self._READ_INTERCEPT_SKIP:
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
                class_obj=class_obj,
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
        elif state.instance_field_allowed(class_obj, attr_field):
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

        if (
            not direct
            and attr_name not in self._READ_INTERCEPT_SKIP
            and attr_name not in self._OBJECT_OWNED_ATTRS
        ):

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
                class_obj=class_obj,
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
        direct: bool = False,
        lookup_class: ClassObject | None = None,
    ) -> None:
        state = solver.state
        context = scope.context
        source_ctx = state.get_variable(scope, context, source_var)
        class_obj = lookup_class or base_obj.class_obj
        write_key = (
            "instance-write",
            scope,
            base_obj,
            class_obj,
            attr_field,
            source_ctx,
            call_site,
            direct,
        )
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

        if attr_name == "__dict__":
            seen_dicts: Set[DictObject] = set()
            wired_dict_keys: Set[Tuple[DictObject, str]] = set()
            wired_views: Set[Any] = set()

            def sync_dunder_dict() -> None:
                for src_obj in state.get_points_to(source_ctx):
                    if isinstance(src_obj, DictViewObject):
                        if src_obj in wired_views:
                            continue
                        wired_views.add(src_obj)
                        dyn_writer = state.activate_dynamic_attr_writer(scope, context, base_obj)
                        state._add_var_points_flow(
                            state.raw_field(scope, context, src_obj.instance, elem()),
                            dyn_writer,
                        )
                        state._add_var_points_flow(
                            state.raw_field(
                                scope, context, src_obj.instance, self._DYNAMIC_ATTR_FIELD
                            ),
                            dyn_writer,
                        )
                        state.register_dynamic_attr_wildcard_reader(src_obj.instance, dyn_writer)
                        continue
                    if not isinstance(src_obj, DictObject):
                        continue
                    if src_obj not in seen_dicts:
                        seen_dicts.add(src_obj)
                        keys_ctx = state.raw_field(scope, context, src_obj, dict_keys())

                        def copy_dict_keys(
                            d_obj: DictObject = src_obj, kc: "Ctx[Any]" = keys_ctx
                        ) -> None:
                            for k_obj in state.get_points_to(kc):
                                if not isinstance(k_obj, ConstantObject) or not isinstance(
                                    k_obj.value, str
                                ):
                                    continue
                                edge_id = (d_obj, k_obj.value)
                                if edge_id in wired_dict_keys:
                                    continue
                                wired_dict_keys.add(edge_id)
                                src_kf = state.raw_field(scope, context, d_obj, key(k_obj.value))
                                dst_af = state.raw_field(
                                    scope, context, base_obj, attr(k_obj.value)
                                )
                                state._add_var_points_flow(src_kf, dst_af)
                                if not is_dunder_name(k_obj.value):
                                    state.register_named_attr_writer(base_obj, dst_af)

                        state.dependencies.subscribe(
                            ("instance-dict-keys", scope, context, base_obj, src_obj, call_site),
                            (keys_ctx,),
                            copy_dict_keys,
                            run_initial=True,
                        )
                    unk_field = (
                        elem_only() if src_obj in state._precise_container_objects else elem()
                    )
                    unk_ctx = state.raw_field(scope, context, src_obj, unk_field)

                    def sync_unknown(uc: "Ctx[Any]" = unk_ctx) -> None:
                        if not state.get_points_to(uc):
                            return
                        dyn_writer = state.activate_dynamic_attr_writer(scope, context, base_obj)
                        state._add_var_points_flow(uc, dyn_writer)

                    state.dependencies.subscribe(
                        ("instance-dict-unk", scope, context, base_obj, src_obj, call_site),
                        (unk_ctx,),
                        sync_unknown,
                        run_initial=True,
                    )

            state.dependencies.subscribe(
                ("instance-dict-assign", scope, context, base_obj, source_ctx, call_site),
                (source_ctx,),
                sync_dunder_dict,
                run_initial=True,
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

        if not direct and attr_name not in self._WRITE_INTERCEPT_SKIP:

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

            self._defer_instance_hook(
                solver, base_obj, self._DUNDER_SETATTR, wire_setattr, class_obj=class_obj
            )

    def _apply_instance_attr_delete(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        base_obj: InstanceObject,
        attr_field: Field,
        attr_name: str,
        call_site,
        direct: bool = False,
        lookup_class: ClassObject | None = None,
    ) -> None:
        context = scope.context
        state = solver.state
        class_obj = lookup_class or base_obj.class_obj
        del_key = ("instance-delete", scope, base_obj, class_obj, attr_field, call_site, direct)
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

        if not direct:
            self._defer_instance_hook(
                solver, base_obj, self._DUNDER_DELATTR, wire_delattr, class_obj=class_obj
            )
