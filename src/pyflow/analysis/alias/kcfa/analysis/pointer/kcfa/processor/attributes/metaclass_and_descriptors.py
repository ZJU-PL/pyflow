"""Metaclass lookup/hooks, class lookup, descriptors, and property accessors."""

from __future__ import annotations

import zlib
from typing import Any, Optional, Set, TYPE_CHECKING


from ...constraints import CallConstraint, LoadConstraint
from ...context import CallSite, Ctx
from ...heap_model import Field, key
from ...object import (
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    DictViewObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    ModuleObject,
    NativeObject,
    SlotDescriptorObject,
    SuperObject,
)
from ...pointer_flow_graph import (
    ClassBindingNode,
    GuardNode,
    InstanceBindingNode,
    PointerFlowEdge,
    PointerFlowKind,
    SelectorNode,
)
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...type_ref import TypeRefKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...context import AbstractContext, Scope
    from ...object import AbstractObject
    from ...solver import PointerSolver


class _MetaclassAndDescriptorsMixin:
    """Metaclass lookup/hooks, class lookup, descriptors, and property accessors."""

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
                    PointerFlowEdge(bind_guard, ordinary, PointerFlowKind.NORMAL)
                )
                getters = GuardNode(
                    lambda _edge, pts: PointsToSet.from_objects(
                        (obj for obj in pts if isinstance(obj, MethodObject) and obj.ir.is_getter),
                        arena=state.arena,
                    )
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(bind_guard, getters, PointerFlowKind.NORMAL)
                )
                meta_key = ("meta-attr", class_obj, meta_obj, field, target_ctx)
                applied_getters = set()

                def apply_meta_getters(
                    g_node=getters, m_key=meta_key, seen=applied_getters
                ) -> None:
                    for method in state.get_points_to(g_node):
                        if not isinstance(method, MethodObject) or not method.ir.is_getter:
                            continue
                        if method in seen:
                            continue
                        seen.add(method)
                        callee = Variable(
                            f"$meta_getter@{stable_token(m_key, method)}", VariableKind.TEMPORARY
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

                self._defer_on_getters(state, getters, meta_key, apply_meta_getters)
                applied_descs: Set[AbstractObject] = set()

                def apply_meta_descriptors(
                    o_node=ordinary, m_obj=meta_obj, m_key=meta_key, seen=applied_descs
                ) -> None:
                    for desc_obj in state.get_points_to(o_node):
                        if not isinstance(desc_obj, InstanceObject) or desc_obj in seen:
                            continue
                        if not (
                            self._is_class_descriptor_candidate(solver, desc_obj)
                            or self._is_builtin_property_descriptor(desc_obj)
                        ):
                            continue
                        seen.add(desc_obj)
                        desc_tok = stable_token(m_key, desc_obj)
                        desc_call_site = CallSite(
                            desc_obj.class_obj.ir,
                            scope_name=scope.stmt.get_qualname(),
                            index=zlib.crc32(repr(field).encode("utf-8")),
                        )
                        desc_var = self._make_temp_var("meta_desc", desc_call_site, desc_tok)
                        desc_ctx = state.get_variable(scope, target_ctx.context, desc_var)
                        solver.handle_new_points_to(
                            desc_ctx,
                            scope,
                            PointsToSet.singleton(desc_obj, arena=state.arena),
                        )
                        desc_get_var = self._make_temp_var(
                            "meta_desc_get", desc_call_site, desc_tok
                        )
                        solver.add_constraint(
                            scope,
                            target_ctx.context,
                            LoadConstraint(
                                base=desc_var,
                                field=self._DUNDER_GET,
                                target=desc_get_var,
                            ),
                        )
                        cls_inst_var = self._make_object_var(
                            solver,
                            scope,
                            class_obj,
                            "meta_desc_cls",
                            desc_call_site,
                            desc_tok,
                        )
                        meta_owner_var = self._make_object_var(
                            solver,
                            scope,
                            m_obj,
                            "meta_desc_owner",
                            desc_call_site,
                            desc_tok,
                        )
                        solver._schedule_optional_call(
                            scope,
                            target_ctx.context,
                            state.get_variable(scope, target_ctx.context, desc_get_var),
                            ("meta-descriptor-read", m_key, desc_obj),
                            lambda _callee, ci=cls_inst_var, mo=meta_owner_var: (ci, mo),
                            (),
                            target_ctx.content,
                            desc_call_site,
                        )

                state.dependencies.subscribe(
                    ("meta-descriptors", meta_key),
                    (ordinary,),
                    apply_meta_descriptors,
                    run_initial=True,
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(
                        ordinary,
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

    def _metaclass_candidates(self, solver: "PointerSolver", class_obj: ClassObject) -> list:
        state = solver.state
        class_scope = class_obj.container_scope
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
        return candidates

    def _install_metaclass_getattr_hook(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: ClassObject,
        attr_name: str,
        target_ctx: "Ctx[Any]",
    ) -> None:
        """Dispatch metaclass ``__getattr__(cls, name)`` when ``cls.<attr>`` is missing."""
        state = solver.state
        class_scope = class_obj.container_scope
        dispatched: set = set()

        def sync() -> None:
            if self._class_mro_declares(solver, class_obj, attr_name):
                return
            for meta_obj in self._metaclass_candidates(solver, class_obj):
                if meta_obj in dispatched:
                    continue
                if not self._class_mro_declares(solver, meta_obj, "__getattr__"):
                    continue
                dispatched.add(meta_obj)
                tok = stable_token((scope, target_ctx, class_obj, meta_obj, attr_name))
                call_site = CallSite(
                    meta_obj.ir,
                    scope_name=scope.stmt.get_qualname(),
                    index=zlib.crc32(f"meta_getattr:{attr_name}".encode("utf-8")),
                )
                fn_var = self._make_temp_var("meta_getattr_fn", call_site, tok)
                fn_ctx = state.get_variable(scope, target_ctx.context, fn_var)
                meta_binding = self._class_lookup_source(solver, meta_obj, self._DUNDER_GETATTR)
                bind_guard = GuardNode(
                    lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(meta_binding, bind_guard, PointerFlowKind.NORMAL)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(bind_guard, state.normal_node(fn_ctx), PointerFlowKind.NORMAL)
                )
                name_var = self._make_const_name_var(solver, scope, attr_name, call_site)
                solver._schedule_optional_call(
                    scope,
                    target_ctx.context,
                    fn_ctx,
                    ("meta-getattr", scope, target_ctx, class_obj, meta_obj, attr_name),
                    lambda _callee, nv=name_var: (nv,),
                    (),
                    target_ctx.content,
                    call_site,
                )

        sync()
        state.dependencies.subscribe(
            ("meta-getattr-variants", class_obj, attr_name, target_ctx),
            (("class-variants", class_obj),),
            sync,
            run_initial=False,
        )
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
            state.dependencies.subscribe(
                ("meta-getattr-meta", class_obj, attr_name, target_ctx, meta_ctx),
                (meta_ctx,),
                sync,
                run_initial=False,
            )

    def _apply_class_metaclass_setattr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: ClassObject,
        attr_field: Field,
        attr_name: str,
        source_var: Variable,
        call_site,
        direct: bool = False,
    ) -> None:
        """Dispatch metaclass ``__setattr__``, property setters, and descriptor ``__set__``."""
        if attr_name in self._WRITE_INTERCEPT_SKIP:
            return
        state = solver.state
        context = scope.context
        class_scope = class_obj.container_scope
        dispatched_setattr: set = set()
        dispatched_desc_write: set = set()

        def sync() -> None:
            for meta_obj in self._metaclass_candidates(solver, class_obj):
                if (
                    not direct
                    and meta_obj not in dispatched_setattr
                    and self._class_mro_declares(solver, meta_obj, "__setattr__")
                ):
                    dispatched_setattr.add(meta_obj)
                    tok = stable_token((scope, context, class_obj, meta_obj, attr_name, call_site))
                    fn_var = self._make_temp_var("meta_setattr_fn", call_site, tok)
                    fn_ctx = state.get_variable(scope, context, fn_var)
                    meta_binding = self._class_lookup_source(solver, meta_obj, self._DUNDER_SETATTR)
                    bind_guard = GuardNode(
                        lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                    )
                    state._add_points_flow_edge(
                        PointerFlowEdge(meta_binding, bind_guard, PointerFlowKind.NORMAL)
                    )
                    state._add_points_flow_edge(
                        PointerFlowEdge(
                            bind_guard, state.normal_node(fn_ctx), PointerFlowKind.NORMAL
                        )
                    )
                    name_var = self._make_const_name_var(solver, scope, attr_name, call_site)
                    solver._schedule_optional_call(
                        scope,
                        context,
                        fn_ctx,
                        ("meta-setattr", scope, context, class_obj, meta_obj, attr_name, call_site),
                        lambda _callee, nv=name_var, sv=source_var: (nv, sv),
                        (),
                        None,
                        call_site,
                    )
                if meta_obj in dispatched_desc_write:
                    continue
                dispatched_desc_write.add(meta_obj)
                meta_attr_binding = self._class_lookup_source(solver, meta_obj, attr_field)
                bind_guard = GuardNode(
                    lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(meta_attr_binding, bind_guard, PointerFlowKind.NORMAL)
                )
                applied_setters: set = set()
                applied_descs: Set[AbstractObject] = set()
                write_key = (
                    "meta-write",
                    scope,
                    context,
                    class_obj,
                    meta_obj,
                    attr_field,
                    call_site,
                )

                def apply_meta_write(
                    bg=bind_guard,
                    m_obj=meta_obj,
                    w_key=write_key,
                    seen_setters=applied_setters,
                    seen_descs=applied_descs,
                ) -> None:
                    for obj in state.get_points_to(bg):
                        if isinstance(obj, MethodObject) and obj.ir.is_setter:
                            if obj in seen_setters:
                                continue
                            seen_setters.add(obj)
                            tok = stable_token(w_key, obj)
                            callee_var = self._make_temp_var("meta_prop_setter", call_site, tok)
                            callee_ctx = state.get_variable(scope, context, callee_var)
                            solver.handle_new_points_to(
                                callee_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                            )
                            solver.add_constraint(
                                scope,
                                context,
                                CallConstraint(
                                    callee=callee_var,
                                    args=(source_var,),
                                    kwargs=(),
                                    target=None,
                                    call_site=call_site,
                                ),
                            )
                        elif isinstance(obj, InstanceObject):
                            if obj in seen_descs:
                                continue
                            if not (
                                state.is_protocol_field_populated(obj, self._DUNDER_SET)
                                or self._class_mro_declares(solver, obj.class_obj, "__set__")
                            ):
                                continue
                            seen_descs.add(obj)
                            tok = stable_token(w_key, obj)
                            desc_var = self._make_temp_var("meta_desc_set_obj", call_site, tok)
                            desc_ctx = state.get_variable(scope, context, desc_var)
                            solver.handle_new_points_to(
                                desc_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                            )
                            set_fn_var = self._make_temp_var("meta_desc_set_fn", call_site, tok)
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(
                                    base=desc_var, field=self._DUNDER_SET, target=set_fn_var
                                ),
                            )
                            cls_inst_var = self._make_object_var(
                                solver, scope, class_obj, "meta_desc_set_cls", call_site, tok
                            )
                            solver._schedule_optional_call(
                                scope,
                                context,
                                state.get_variable(scope, context, set_fn_var),
                                ("meta-descriptor-write", w_key, obj),
                                lambda _callee, ci=cls_inst_var, sv=source_var: (ci, sv),
                                (),
                                None,
                                call_site,
                            )

                state.dependencies.subscribe(
                    ("meta-write-binding", write_key),
                    (bind_guard,),
                    apply_meta_write,
                    run_initial=True,
                )

        sync()
        state.dependencies.subscribe(
            ("meta-setattr-variants", scope, context, class_obj, attr_name, call_site),
            (("class-variants", class_obj),),
            sync,
            run_initial=False,
        )
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
            state.dependencies.subscribe(
                ("meta-setattr-meta", scope, context, class_obj, attr_name, call_site, meta_ctx),
                (meta_ctx,),
                sync,
                run_initial=False,
            )

    def _apply_class_metaclass_delete(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: ClassObject,
        attr_field: Field,
        attr_name: str,
        call_site,
        direct: bool = False,
    ) -> None:
        """Dispatch metaclass ``__delattr__``, property deleters, and descriptor ``__delete__``."""
        state = solver.state
        context = scope.context
        class_scope = class_obj.container_scope
        dispatched_delattr: set = set()
        dispatched_desc_del: set = set()

        def sync() -> None:
            for meta_obj in self._metaclass_candidates(solver, class_obj):
                if (
                    not direct
                    and meta_obj not in dispatched_delattr
                    and self._class_mro_declares(solver, meta_obj, "__delattr__")
                ):
                    dispatched_delattr.add(meta_obj)
                    tok = stable_token((scope, context, class_obj, meta_obj, attr_name, call_site))
                    fn_var = self._make_temp_var("meta_delattr_fn", call_site, tok)
                    fn_ctx = state.get_variable(scope, context, fn_var)
                    meta_binding = self._class_lookup_source(solver, meta_obj, self._DUNDER_DELATTR)
                    bind_guard = GuardNode(
                        lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                    )
                    state._add_points_flow_edge(
                        PointerFlowEdge(meta_binding, bind_guard, PointerFlowKind.NORMAL)
                    )
                    state._add_points_flow_edge(
                        PointerFlowEdge(
                            bind_guard, state.normal_node(fn_ctx), PointerFlowKind.NORMAL
                        )
                    )
                    name_var = self._make_const_name_var(solver, scope, attr_name, call_site)
                    solver._schedule_optional_call(
                        scope,
                        context,
                        fn_ctx,
                        ("meta-delattr", scope, context, class_obj, meta_obj, attr_name, call_site),
                        lambda _callee, nv=name_var: (nv,),
                        (),
                        None,
                        call_site,
                    )
                if meta_obj in dispatched_desc_del:
                    continue
                dispatched_desc_del.add(meta_obj)
                meta_attr_binding = self._class_lookup_source(solver, meta_obj, attr_field)
                bind_guard = GuardNode(
                    lambda _edge, pts, m=meta_obj: pts.bind_to_holder(m, class_obj)
                )
                state._add_points_flow_edge(
                    PointerFlowEdge(meta_attr_binding, bind_guard, PointerFlowKind.NORMAL)
                )
                applied_deleters: set = set()
                applied_descs: Set[AbstractObject] = set()
                del_key = (
                    "meta-delete",
                    scope,
                    context,
                    class_obj,
                    meta_obj,
                    attr_field,
                    call_site,
                )

                def apply_meta_delete(
                    bg=bind_guard,
                    d_key=del_key,
                    seen_deleters=applied_deleters,
                    seen_descs=applied_descs,
                ) -> None:
                    for obj in state.get_points_to(bg):
                        if isinstance(obj, MethodObject) and obj.ir.is_deleter:
                            if obj in seen_deleters:
                                continue
                            seen_deleters.add(obj)
                            tok = stable_token(d_key, obj)
                            callee_var = self._make_temp_var("meta_prop_deleter", call_site, tok)
                            callee_ctx = state.get_variable(scope, context, callee_var)
                            solver.handle_new_points_to(
                                callee_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                            )
                            solver.add_constraint(
                                scope,
                                context,
                                CallConstraint(
                                    callee=callee_var,
                                    args=(),
                                    kwargs=(),
                                    target=None,
                                    call_site=call_site,
                                ),
                            )
                        elif isinstance(obj, InstanceObject):
                            if obj in seen_descs:
                                continue
                            if not (
                                state.is_protocol_field_populated(obj, self._DUNDER_DELETE)
                                or self._class_mro_declares(solver, obj.class_obj, "__delete__")
                            ):
                                continue
                            seen_descs.add(obj)
                            tok = stable_token(d_key, obj)
                            desc_var = self._make_temp_var("meta_desc_del_obj", call_site, tok)
                            desc_ctx = state.get_variable(scope, context, desc_var)
                            solver.handle_new_points_to(
                                desc_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                            )
                            del_fn_var = self._make_temp_var("meta_desc_del_fn", call_site, tok)
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(
                                    base=desc_var, field=self._DUNDER_DELETE, target=del_fn_var
                                ),
                            )
                            cls_inst_var = self._make_object_var(
                                solver, scope, class_obj, "meta_desc_del_cls", call_site, tok
                            )
                            solver._schedule_optional_call(
                                scope,
                                context,
                                state.get_variable(scope, context, del_fn_var),
                                ("meta-descriptor-delete", d_key, obj),
                                lambda _callee, ci=cls_inst_var: (ci,),
                                (),
                                None,
                                call_site,
                            )

                state.dependencies.subscribe(
                    ("meta-delete-binding", del_key),
                    (bind_guard,),
                    apply_meta_delete,
                    run_initial=True,
                )

        sync()
        state.dependencies.subscribe(
            ("meta-delattr-variants", scope, context, class_obj, attr_name, call_site),
            (("class-variants", class_obj),),
            sync,
            run_initial=False,
        )
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = state.get_variable(class_scope, class_scope.context, meta_var)
            state.dependencies.subscribe(
                ("meta-delattr-meta", scope, context, class_obj, attr_name, call_site, meta_ctx),
                (meta_ctx,),
                sync,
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
        state.connect_dynamic_class_candidates(class_obj, field, selector, 0)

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

            solver.state.dependencies.subscribe_once_nonempty(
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
        *,
        class_obj: ClassObject,
    ) -> None:
        """Invoke ``callback()`` only if ``hook_field`` exists on class or instance."""
        state = solver.state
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

            state.dependencies.subscribe_once_nonempty(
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

            state.dependencies.subscribe_once_nonempty(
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
        subscribed_instance = False

        def emit_instance_method(method: "AbstractObject") -> None:
            if not getattr(method.ir, flag_name, False):
                return
            callee_var = self._make_temp_var(hook_tag, call_site, stable_token(base_obj, method))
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

        def inspect_class_obj(obj: "AbstractObject") -> None:
            nonlocal subscribed_instance
            if subscribed_instance or not getattr(getattr(obj, "ir", None), flag_name, False):
                return
            subscribed_instance = True
            instance_binding, _ordinary, _getters = self._ensure_instance_binding_nodes(
                state, class_binding, class_obj, attr_field, base_obj
            )
            state.on_each_object(
                (hook_tag, scope, context, base_obj, attr_field, call_site),
                instance_binding,
                emit_instance_method,
                obj_types=MethodObject,
                immediate=True,
            )

        state.on_each_object(
            (f"{hook_tag}-cls", scope, context, base_obj, attr_field, call_site),
            class_binding,
            inspect_class_obj,
            obj_types=(FunctionObject, MethodObject),
            immediate=True,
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

        if instance_obj is not None and class_obj == instance_obj.class_obj:
            self._watch_reassigned_class(solver, scope, instance_obj, (field, target_ctx))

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

        if solver._is_summary_solver:
            # An implicit protocol call has no AttrReadConstraint to replay
            # when a sibling module installs the method after this solve.
            binding = self._class_lookup_source(solver, class_obj, field)
            state._summary_class_accesses.add(
                binding, (scope, instance_obj, (field, target_ctx), class_obj)
            )
        self._defer_on_class_binding(solver, class_obj, field, connect_instance_lookup)
