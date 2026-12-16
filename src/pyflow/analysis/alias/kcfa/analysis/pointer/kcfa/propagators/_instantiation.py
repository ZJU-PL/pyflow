"""Class instantiation (__new__/__init__), dynamic type(), and eval/exec/compile handling."""

from __future__ import annotations

import logging
from itertools import product
from typing import List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.ir.canonical import (
    AllocSequence,
    ConstOperand,
    ContainerKind,
    Exit,
    IRScopeGraph,
    Return,
)

from ..call_binding import bind_arguments
from ..constraints import (
    AllocConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
    argument_source_signature,
)
from ..context import AbstractContext, Scope
from ..heap_model import attr, dict_keys, elem, elem_only, key
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    ClassObject,
    ConstantObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    TupleObject,
)
from ..pointer_flow_graph import GuardNode, NormalNode, PointerFlowEdge, PointerFlowKind
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..type_ref import TypeRef
from ..unknown_tracker import UnknownKind
from ..variable import VariableKind

logger = logging.getLogger(__name__)


class _ClassInstantiationMixin:
    """Class instantiation (__new__/__init__), dynamic type(), and eval/exec/compile handling."""

    def _handle_class_instantiation(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        class_obj: "AbstractObject",
    ) -> bool:
        """Handle class instantiation: call __new__, then __init__ conditionally."""
        # logger.info(f"Handling class instantiation: {call.call_site} -> {class_obj.alloc_site.stmt}")

        cls_scope = self.state.get_internal_scope(class_obj)
        if cls_scope is None:
            # A class whose body was never lowered (e.g. a synthesized or
            # opaque class object) cannot run __new__/__init__.  Yield a fresh
            # instance and report the gap instead of crashing.
            alloc_site = AllocSite(call.call_site.statement, AllocKind.INSTANCE)
            instance = InstanceObject(context, alloc_site, class_obj)
            self.state.instance_origins.add((scope, instance))
            if call.target is not None:
                target = self.state.get_variable(scope, context, call.target)
                self.solver.handle_new_points_to(
                    target, scope, PointsToSet.singleton(instance, arena=self.state.arena)
                )
                self.mark_semantic_incomplete(
                    variables=(target,),
                    kind="class_body_unavailable",
                    message=(f"class {class_obj.ir.get_qualname()} has no analyzed body"),
                )
            return True
        constructor_owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                constructor_owners = self.class_hierarchy.get_mro(class_obj)
            except Exception:
                pass

        def _owner_defines_new(owner) -> bool:
            return (
                isinstance(owner, ClassObject)
                and isinstance(owner.ir, IRScopeGraph)
                and any(
                    sub.lexical.kind == "function" and sub.name == "__new__"
                    for sub in owner.ir.subscopes
                )
            )

        has_custom_new = any(_owner_defines_new(owner) for owner in constructor_owners)

        def special_irs(special_name):
            special_var = self.state._get_variable_direct(
                cls_scope,
                cls_scope.context,
                special_name,
                VariableKind.LOCAL,
            )
            candidate_irs = set()
            if special_var is not None:
                candidate_irs.update(
                    obj.ir
                    for obj in self.state.get_points_to(special_var)
                    if isinstance(obj, FunctionObject)
                )
            for owner in constructor_owners:
                if not isinstance(owner, ClassObject):
                    continue
                if isinstance(owner.ir, IRScopeGraph):
                    for sub in owner.ir.subscopes:
                        if sub.lexical.kind == "function" and sub.name == special_name:
                            candidate_irs.add(sub)
            return candidate_irs

        def check_constructor(name, candidate_irs, on_valid):
            """Do not reject a constructor before its callable and defaults settle."""
            if not candidate_irs:
                return None
            state = self.state
            dep_key = ("constructor-signature", scope, context, class_obj, call, name)
            sources = set()
            recovered = False

            def problem():
                bindings = [
                    bind_arguments(state, scope, context, ir.args, call, leading_positional=1)
                    for ir in candidate_irs
                ]
                if not all(binding.definitely_invalid for binding in bindings):
                    return None
                # The actual __new__/__init__ may be inherited, rebound or
                # have its defaults replaced after the definition was lowered.
                for owner in constructor_owners:
                    if not isinstance(owner, ClassObject):
                        continue
                    cell = state.raw_field(scope, context, owner, attr(name))
                    sources.add(cell)
                    for func in state.get_points_to(cell):
                        if not isinstance(func, FunctionObject):
                            continue
                        binding = bind_arguments(
                            state, scope, context, func.ir.args, call, leading_positional=1
                        )
                        if not binding.definitely_invalid:
                            return None
                        if binding.missing:
                            slots = self.calls.call_service.runtime_default_slots(
                                self.solver, func, binding.missing
                            )
                            sources.update(slots)
                            if all(state.get_points_to(slot) for slot in slots):
                                return None
                return bindings[0]

            invalid = problem()
            if invalid is None:
                return None
            sources.update(
                state.get_variable(scope, context, arg)
                for arg, starred in call.iter_args()
                if starred
            )

            def retry():
                nonlocal recovered
                if recovered:
                    return
                if problem() is None:
                    recovered = True
                    on_valid()
                else:
                    state.dependencies.add_sources(dep_key, sources)

            state.dependencies.subscribe(dep_key, sources, retry)

            def report():
                if not recovered:
                    if invalid.missing and self.solver.summary_dependencies.retry_call(
                        scope, context, call, class_obj
                    ):
                        return
                    self._unknown_tracker.record(
                        UnknownKind.INVALID_CALL,
                        str(call.call_site),
                        "; ".join(invalid.diagnostics) or f"invalid constructor {name} arguments",
                        context=class_obj.ir.get_qualname(),
                    )

            return report

        def retry_construction():
            self._handle_class_instantiation(scope, context, call, class_obj)

        new_error = check_constructor("__new__", special_irs("__new__"), retry_construction)
        if new_error is not None:
            self.solver.register_post_fixpoint_check(new_error)
            return True
        init_irs = special_irs("__init__")
        init_error = check_constructor("__init__", init_irs, retry_construction)
        init_invalid = init_error is not None
        if init_invalid and not has_custom_new:
            self.solver.register_post_fixpoint_check(init_error)
            return True

        def init_may_return_none(func_ir):
            if not isinstance(func_ir, IRScopeGraph):
                return True
            if func_ir.deferred:
                func_ir = self.ir_translator._get_canonical_graph(func_ir) or func_ir
            bmap = func_ir.block_map()
            visited = set()
            stack = [func_ir.entry_block]
            while stack:
                bid = stack.pop()
                if bid in visited:
                    continue
                visited.add(bid)
                blk = bmap.get(bid)
                if blk is None:
                    continue
                term = blk.terminator
                if isinstance(term, Exit):
                    return True
                if isinstance(term, Return):
                    if term.value is None or (
                        isinstance(term.value, ConstOperand) and term.value.value is None
                    ):
                        return True
                else:
                    for succ in func_ir.normal_successors(bid):
                        stack.append(succ)
                    for succ in func_ir.exception_successors(bid):
                        stack.append(succ)
            return False

        init_return_valid = not init_irs or any(
            init_may_return_none(func_ir) for func_ir in init_irs
        )
        if not init_return_valid:
            self._unknown_tracker.record(
                UnknownKind.INVALID_CALL,
                str(call.call_site),
                "__init__ returned a non-None value",
                context=class_obj.ir.get_qualname(),
            )

        instance_alloc = AllocSite(call.call_site.statement, AllocKind.INSTANCE)
        if self.context_selector:
            alloc_context = self.context_selector.select_alloc_context(
                context, instance_alloc, class_obj
            )
        else:
            alloc_context = context
        instance_obj = InstanceObject(alloc_context, instance_alloc, class_obj)
        self.state.instance_origins.add((scope, instance_obj))

        contextual_args = tuple(
            (self.state.get_variable(scope, context, arg), is_starred)
            for arg, is_starred in call.iter_args()
        )
        contextual_kwargs = tuple(
            (name, self.state.get_variable(scope, context, arg)) for name, arg in call.kwargs
        )

        instance_parent = cls_scope.parent
        assert instance_parent, f"{cls_scope} : {class_obj} has no parent"
        instance_ctx = self.context_selector.select_call_context(
            call.call_site,
            context,
            instance_obj,
            argument_source_signature(
                contextual_args,
                contextual_kwargs,
                receiver=instance_obj,
            ),
        )
        instance_scope = Scope.new(
            instance_obj,
            instance_parent.module,
            instance_ctx,
            class_obj.alloc_site.stmt,
            instance_parent,
        )
        self.state.set_internal_scope(instance_obj, instance_scope)

        # A subclass of ``tuple``/``list``/``set`` is constructed with the
        # builtin base's initial contents.  Without copying them, indexing the
        # instance returned nothing even though the base builtin would have
        # been populated by its own constructor.
        builtin_base = self.state.builtin_base_name(class_obj)
        if (
            builtin_base in {"tuple", "list", "set", "frozenset"}
            and call.args
            and call.target is not None
        ):
            source_var = call.args[0]
            base_elem_var = self.variable_factory.make_variable(
                f"$builtin_base_elem@{call.call_site.short_id()}",
                VariableKind.TEMPORARY,
            )
            self.add_constraint(
                scope,
                context,
                LoadConstraint(base=source_var, field=elem(), target=base_elem_var),
            )
            self.add_constraint(
                scope,
                context,
                StoreConstraint(base=call.target, field=elem(), source=base_elem_var),
            )
            self.add_constraint(
                scope,
                context,
                StoreConstraint(base=call.target, field=elem_only(), source=base_elem_var),
            )
        elif (
            builtin_base == "dict"
            and not has_custom_new
            and not self._class_defines_init(class_obj)
            and self.builtin_manager is not None
            and (call.args or call.kwargs)
        ):
            dict_recv_var = (
                call.target
                if call.target is not None
                else self.variable_factory.make_variable(
                    f"$dict_sub_inst@{call.call_site.short_id()}",
                    VariableKind.TEMPORARY,
                )
            )
            dict_recv_ctx = self.state.get_variable(scope, context, dict_recv_var)
            self.solver.handle_new_points_to(
                dict_recv_ctx,
                scope,
                PointsToSet.singleton(instance_obj, arena=self.state.arena),
            )
            handler = self.builtin_manager.get_handler()
            for constraint in handler.populate_dict_from_call_args(
                scope, context, call, dict_recv_var
            ):
                self.add_constraint(scope, context, constraint)

        if (
            not has_custom_new
            and (self._is_dataclass_class(class_obj) or self._is_namedtuple_class(class_obj))
            and not self._class_defines_init(class_obj)
        ):
            self._install_dataclass_fields(
                scope,
                context,
                call,
                class_obj,
                instance_obj,
                instance_scope,
                instance_ctx,
            )
            if call.target:
                target_var = self.state.get_variable(scope, context, call.target)
                self.solver.handle_new_points_to(
                    target_var,
                    scope,
                    PointsToSet.singleton(instance_obj, arena=self.state.arena),
                )
            return True

        new_result_var = self.variable_factory.make_variable(
            f"$new_result@{call.call_site.short_id()}"
        )
        ctx_new_result_var = self.state.get_variable(scope, context, new_result_var)

        # A fresh C instance is only the fallback for an unresolved/default
        # ``__new__``.  Pre-seeding it would pollute precise user-defined
        # ``__new__`` returns (which may be arbitrary objects).
        new_field = self.state.get_field(cls_scope, cls_scope.context, class_obj, attr("__new__"))
        if not has_custom_new and self.state.get_points_to(new_field).is_empty():
            self.solver.handle_new_points_to(
                ctx_new_result_var,
                scope,
                PointsToSet.singleton(instance_obj, arena=self.state.arena),
            )

        # Load and call C.__new__(C, *args, **kwargs)
        cls_var = self.variable_factory.make_variable(f"$class@{call.call_site.short_id()}")
        ctx_cls_var = self.state.get_variable(scope, context, cls_var)
        self.solver.handle_new_points_to(
            ctx_cls_var, scope, PointsToSet.singleton(class_obj, arena=self.state.arena)
        )

        new_callee_var = self.variable_factory.make_variable(f"$new@{call.call_site.short_id()}")
        self.add_constraint(
            scope,
            context,
            LoadConstraint(
                base=cls_var,
                field=attr("__new__"),
                target=new_callee_var,
            ),
        )
        new_args = (cls_var,) + call.args
        new_starred = (False,) + call.starred
        self.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=new_callee_var,
                args=new_args,
                kwargs=call.kwargs,
                target=new_result_var,
                call_site=call.call_site,
                starred=new_starred,
            ),
        )

        # Call __init__ only for instance-like results
        init_base_var = self.variable_factory.make_variable(
            f"$init_base@{call.call_site.short_id()}"
        )
        ctx_init_base_var = self.state.get_variable(scope, context, init_base_var)

        def is_constructed_class_instance(obj):
            if not isinstance(obj, InstanceObject):
                return False
            if obj.class_obj == class_obj:
                return True
            if self.class_hierarchy is None:
                return False
            try:
                return class_obj in self.class_hierarchy.get_mro(obj.class_obj)
            except Exception:
                return False

        invalid_init_recorded = False

        def _guard_constructed_instances(edge, pts):
            nonlocal invalid_init_recorded
            constructed = [obj for obj in pts if is_constructed_class_instance(obj)]
            if constructed and has_custom_new and init_invalid and not invalid_init_recorded:
                invalid_init_recorded = True
                # A foreign __new__ result does not need a valid __init__.
                self.solver.register_post_fixpoint_check(init_error)
            return PointsToSet.from_objects(
                constructed,
                arena=self.state.arena,
            )

        guard = GuardNode(_guard_constructed_instances)
        self.state._add_points_flow_edge(
            PointerFlowEdge(NormalNode(ctx_new_result_var), guard, PointerFlowKind.NORMAL)
        )
        self.state._add_points_flow_edge(
            PointerFlowEdge(guard, NormalNode(ctx_init_base_var), PointerFlowKind.NORMAL)
        )

        if call.target:
            target_var = self.state.get_variable(scope, context, call.target)
            foreign_guard = GuardNode(
                lambda edge, pts: PointsToSet.from_objects(
                    [obj for obj in pts if not is_constructed_class_instance(obj)],
                    arena=self.state.arena,
                )
            )
            self.state._add_points_flow_edge(
                PointerFlowEdge(
                    NormalNode(ctx_new_result_var),
                    foreign_guard,
                    PointerFlowKind.NORMAL,
                )
            )
            self.state._add_points_flow_edge(
                PointerFlowEdge(
                    foreign_guard,
                    NormalNode(target_var),
                    PointerFlowKind.NORMAL,
                )
            )
            if not init_invalid and init_return_valid:
                self.state._add_points_flow_edge(
                    PointerFlowEdge(
                        guard,
                        NormalNode(target_var),
                        PointerFlowKind.NORMAL,
                    )
                )

        init_callee_var = self.variable_factory.make_variable(
            f"$bound_init@{call.call_site.short_id()}"
        )
        self.add_constraint(
            scope,
            context,
            LoadConstraint(
                base=init_base_var,
                field=attr("__init__"),
                target=init_callee_var,
            ),
        )
        # ``__init__`` defined in the class body is a ``MethodObject`` whose
        # ``self`` is supplied by binding.  A plain function assigned to the
        # attribute (``cls.__init__ = make_init()``, e.g. the dataclasses
        # stub) is *unbound* and must receive the instance explicitly --
        # otherwise the first constructor argument was bound to ``self``.
        ctx_init_callee = self.state.get_variable(scope, context, init_callee_var)
        bound_init_var = self.variable_factory.make_variable(
            f"$init_method@{call.call_site.short_id()}"
        )
        ctx_bound_init = self.state.get_variable(scope, context, bound_init_var)
        bound_guard = GuardNode(
            lambda edge, pts: PointsToSet.from_objects(
                [obj for obj in pts if isinstance(obj, MethodObject)],
                arena=self.state.arena,
            )
        )
        self.state._add_points_flow_edge(
            PointerFlowEdge(NormalNode(ctx_init_callee), bound_guard, PointerFlowKind.NORMAL)
        )
        self.state._add_points_flow_edge(
            PointerFlowEdge(bound_guard, NormalNode(ctx_bound_init), PointerFlowKind.NORMAL)
        )
        self.add_constraint(
            scope,
            context,
            CallConstraint(
                bound_init_var,
                call.args,
                call.kwargs,
                None,
                call.call_site,
                call.starred,
            ),
        )

        def schedule_unbound_init() -> None:
            for obj in self.state.get_points_to(ctx_init_callee):
                if not isinstance(obj, FunctionObject) or isinstance(obj, MethodObject):
                    continue
                fact = (target, call.call_site, obj)
                if fact in self._scheduled_optional_calls:
                    continue
                self._scheduled_optional_calls.add(fact)
                fn_var = self.variable_factory.make_variable(
                    f"$init_fn@{call.call_site.short_id()}@{stable_token(obj)}",
                    VariableKind.TEMPORARY,
                )
                ctx_fn = self.state.get_variable(scope, context, fn_var)
                self.solver.handle_new_points_to(
                    ctx_fn, scope, PointsToSet.singleton(obj, arena=self.state.arena)
                )
                self.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        fn_var,
                        (init_base_var,) + call.args,
                        call.kwargs,
                        None,
                        call.call_site,
                        (False,) + call.starred,
                    ),
                )

        self.state.dependencies.subscribe(
            ("unbound-init", scope, context, call.call_site, class_obj),
            (ctx_init_callee,),
            schedule_unbound_init,
        )
        schedule_unbound_init()

        return True
