"""MRO-based super() lookup and builtin super candidate resolution."""

from __future__ import annotations

import zlib
from typing import Any, Set, TYPE_CHECKING


from ...builtin_types import BUILTIN_EXCEPTION_NAMES
from ...constraints import CallConstraint, LoadConstraint
from ...context import CallSite, Ctx
from ...heap_model import Field, FieldKind, key
from ...object import (
    AllocKind,
    AllocSite,
    BuiltinMethodObject,
    ClassObject,
    InstanceObject,
    MethodObject,
    ObjectFactory,
    SuperObject,
)
from ...pointer_flow_graph import (
    ClassBindingNode,
    GuardNode,
    InstanceBindingNode,
    NormalNode,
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


class _SuperLookupMixin:
    """MRO-based super() lookup and builtin super candidate resolution."""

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
        state = solver.state
        selector = SelectorNode()
        is_class_bound_super = False
        if isinstance(super_obj.instance_obj, ClassObject):
            start_cls = (
                super_obj.start_type.target
                if super_obj.start_type is not None
                and super_obj.start_type.kind is TypeRefKind.USER
                and isinstance(super_obj.start_type.target, ClassObject)
                else None
            )
            is_metaclass_start = start_cls is not None and any(
                ref.kind is TypeRefKind.BUILTIN and ref.name == "type"
                for ref in state.types.mro(state.types.ref(start_cls))
            )
            is_class_bound_super = not is_metaclass_start
        if super_obj.instance_obj is not None and not is_class_bound_super:
            binding = InstanceBindingNode(super_obj.instance_obj, key)
            state._add_points_flow_edge(PointerFlowEdge(selector, binding, PointerFlowKind.NORMAL))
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
            state._add_points_flow_edge(PointerFlowEdge(binding, ordinary, PointerFlowKind.NORMAL))
            getters = GuardNode(
                lambda _edge, pts: PointsToSet.from_objects(
                    (obj for obj in pts if isinstance(obj, MethodObject) and obj.ir.is_getter),
                    arena=state.arena,
                )
            )
            state._add_points_flow_edge(PointerFlowEdge(binding, getters, PointerFlowKind.NORMAL))
            applied_getters = set()

            def apply_super_getters() -> None:
                for method in state.get_points_to(getters):
                    if not isinstance(method, MethodObject) or not method.ir.is_getter:
                        continue
                    if method in applied_getters:
                        continue
                    applied_getters.add(method)
                    callee = Variable(
                        f"$super_getter@{stable_token(key, method)}", VariableKind.TEMPORARY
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

            self._defer_on_getters(state, getters, key, apply_super_getters)
            applied_descs: Set[AbstractObject] = set()

            def apply_super_descriptors() -> None:
                for desc_obj in state.get_points_to(ordinary):
                    if not isinstance(desc_obj, InstanceObject) or desc_obj in applied_descs:
                        continue
                    if not self._is_class_descriptor_candidate(solver, desc_obj):
                        continue
                    applied_descs.add(desc_obj)
                    desc_tok = stable_token(key, desc_obj)
                    desc_call_site = CallSite(
                        desc_obj.class_obj.ir,
                        scope_name=scope.stmt.get_qualname(),
                        index=zlib.crc32(repr(field).encode("utf-8")),
                    )
                    desc_var = self._make_temp_var("super_desc", desc_call_site, desc_tok)
                    desc_ctx = state.get_variable(scope, target_ctx.context, desc_var)
                    solver.handle_new_points_to(
                        desc_ctx,
                        scope,
                        PointsToSet.singleton(desc_obj, arena=state.arena),
                    )
                    desc_get_var = self._make_temp_var("super_desc_get", desc_call_site, desc_tok)
                    solver.add_constraint(
                        scope,
                        target_ctx.context,
                        LoadConstraint(
                            base=desc_var,
                            field=self._DUNDER_GET,
                            target=desc_get_var,
                        ),
                    )
                    inst_var = self._make_object_var(
                        solver,
                        scope,
                        super_obj.instance_obj,
                        "super_desc_inst",
                        desc_call_site,
                        desc_tok,
                    )
                    owner_cls = (
                        super_obj.receiver_type.target
                        if super_obj.receiver_type is not None
                        and super_obj.receiver_type.kind is TypeRefKind.USER
                        and isinstance(super_obj.receiver_type.target, ClassObject)
                        else super_obj.instance_obj.class_obj
                    )
                    cls_var = self._make_object_var(
                        solver,
                        scope,
                        owner_cls,
                        "super_desc_owner",
                        desc_call_site,
                        desc_tok,
                    )
                    solver.special_methods.schedule(
                        scope,
                        target_ctx.context,
                        state.get_variable(scope, target_ctx.context, desc_get_var),
                        ("super-descriptor-read", key, desc_obj),
                        lambda _callee, iv=inst_var, cv=cls_var: (iv, cv),
                        (),
                        target_ctx.content,
                        desc_call_site,
                    )

            state.dependencies.subscribe(
                ("super-descriptors", key),
                (ordinary,),
                apply_super_descriptors,
                run_initial=True,
            )
            source_node = ordinary
        elif is_class_bound_super and isinstance(super_obj.instance_obj, ClassObject):
            binding = ClassBindingNode(super_obj.instance_obj, key)
            state._add_points_flow_edge(PointerFlowEdge(selector, binding, PointerFlowKind.NORMAL))
            source_node = binding
        else:
            source_node = selector
        state._add_points_flow_edge(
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
            if isinstance(receiver, ClassObject):
                method_receiver = ObjectFactory.create_builtin_function(
                    type_ref.name, super_obj.context
                )
            else:
                method_receiver = receiver
                key = (super_obj, field, type_ref)
                self_var = Variable(
                    f"$super_builtin_self@{stable_token(key)}", VariableKind.TEMPORARY
                )
                self_ctx = state.get_variable(scope, scope.context, self_var)
                solver.handle_new_points_to(
                    self_ctx, scope, PointsToSet.singleton(receiver, arena=state.arena)
                )
        elif (
            type_ref.name in {"object", "type"}
            and field.name in {"__init__", "__getattribute__", "__setattr__", "__delattr__"}
            and isinstance(receiver, (InstanceObject, ClassObject))
        ):
            if field.name == "__init__" and isinstance(receiver, ClassObject):
                method_receiver = ObjectFactory.create_builtin_function(
                    type_ref.name, super_obj.context
                )
            else:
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
