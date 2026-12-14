"""Class instantiation (__new__/__init__), dynamic type(), and eval/exec/compile handling."""

from __future__ import annotations

import ast
import logging
from itertools import product
from typing import List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.canonical import (
    AllocSequence,
    ConstOperand,
    ContainerKind,
    Exit,
    IRScopeGraph,
    Return,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRAssign, IRClass, IRFunc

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


class _SolverInstantiationAndDynamicMixin:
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
            if call.target is not None:
                target = self.state.get_variable(scope, context, call.target)
                self.handle_new_points_to(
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
            if not isinstance(owner, ClassObject):
                return False
            if isinstance(owner.ir, IRScopeGraph):
                return any(
                    sub.lexical.kind == "function" and sub.name == "__new__"
                    for sub in owner.ir.subscopes
                )
            return any(
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__new__"
                for stmt in owner.ir.get_ast().body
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
                else:
                    declared_ir = self.ir_translator.scope_manager.get_subscope(
                        owner.ir, special_name
                    )
                    if isinstance(declared_ir, IRFunc):
                        candidate_irs.add(declared_ir)
            return candidate_irs

        def bindings_for(candidate_irs):
            return [
                bind_arguments(
                    self.state,
                    scope,
                    context,
                    candidate_ir.args,
                    call,
                    leading_positional=1,
                )
                for candidate_ir in candidate_irs
            ]

        new_irs = special_irs("__new__")
        init_irs = special_irs("__init__")
        new_bindings = bindings_for(new_irs)
        init_bindings = bindings_for(init_irs)
        new_invalid = bool(new_bindings) and all(
            binding.definitely_invalid for binding in new_bindings
        )
        init_invalid = bool(init_bindings) and all(
            binding.definitely_invalid for binding in init_bindings
        )

        if new_invalid or (not has_custom_new and init_invalid):
            invalid_bindings = new_bindings if new_invalid else init_bindings
            special_name = "__new__" if new_invalid else "__init__"
            self._unknown_tracker.record(
                UnknownKind.INVALID_CALL,
                str(call.call_site),
                "; ".join(invalid_bindings[0].diagnostics)
                or f"invalid constructor {special_name} arguments",
                context=class_obj.ir.get_qualname(),
            )
            return True

        # Defer recording invalid __init__ under a custom __new__ until
        # _guard_constructed_instances observes a constructed instance of
        # ``class_obj`` (custom __new__ may return a foreign value instead).

        def init_may_return_none(func_ir):
            if isinstance(func_ir, IRScopeGraph):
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

            returns = []

            class ReturnCollector(ast.NodeVisitor):
                def visit_Return(self, node):
                    returns.append(node)

                def visit_FunctionDef(self, node):
                    if node is func_ir.get_ast():
                        self.generic_visit(node)

                visit_AsyncFunctionDef = visit_FunctionDef

                def visit_Lambda(self, node):
                    return None

                def visit_ClassDef(self, node):
                    return None

            ReturnCollector().visit(func_ir.get_ast())
            if not returns:
                return True
            last_stmt = func_ir.get_ast().body[-1] if func_ir.get_ast().body else None
            definitely_returns_value = (
                isinstance(last_stmt, ast.Return)
                and last_stmt.value is not None
                and all(
                    node.value is not None
                    and not (isinstance(node.value, ast.Constant) and node.value.value is None)
                    for node in returns
                )
            )
            return not definitely_returns_value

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
            self.handle_new_points_to(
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
                self.handle_new_points_to(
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
            self.handle_new_points_to(
                ctx_new_result_var,
                scope,
                PointsToSet.singleton(instance_obj, arena=self.state.arena),
            )

        # Load and call C.__new__(C, *args, **kwargs)
        cls_var = self.variable_factory.make_variable(f"$class@{call.call_site.short_id()}")
        ctx_cls_var = self.state.get_variable(scope, context, cls_var)
        self.handle_new_points_to(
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
                self._unknown_tracker.record(
                    UnknownKind.INVALID_CALL,
                    str(call.call_site),
                    "; ".join(init_bindings[0].diagnostics)
                    or "invalid constructor __init__ arguments",
                    context=class_obj.ir.get_qualname(),
                )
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
                self.handle_new_points_to(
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

    def _handle_dynamic_type_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        *,
        metaclass_obj: Optional[ClassObject] = None,
    ) -> bool:
        """Model 3-argument ``type(name, bases, namespace)`` / ``Meta(name, bases, ns)`` classes."""
        if call.target is None:
            return True
        name_ctx = self.state.get_variable(scope, context, call.args[0])
        target = self.state.get_variable(scope, context, call.target)
        bases_ctx = self.state.get_variable(scope, context, call.args[1])
        ns_ctx = self.state.get_variable(scope, context, call.args[2])

        def _base_ref(obj: AbstractObject) -> Optional[TypeRef]:
            if isinstance(obj, ClassObject):
                return TypeRef.user(obj)
            if isinstance(obj, BuiltinClassObject):
                return self.state.types.ref(obj)
            if isinstance(obj, BuiltinFunctionObject) and self.state.types.is_subclassable(
                self.state.types.ref(obj)
            ):
                return self.state.types.ref(obj)
            return None

        emitted_names: Set[str] = set()

        def emit_dynamic_class(dyn_name: str) -> bool:
            if dyn_name in emitted_names:
                return False
            emitted_names.add(dyn_name)

            ir_key = (call.call_site, dyn_name)
            ir_cls = self._dynamic_type_irs.get(ir_key)
            if ir_cls is None:
                class_ast = ast.ClassDef(
                    name=dyn_name,
                    bases=[],
                    keywords=[],
                    body=[ast.Pass()],
                    decorator_list=[],
                )
                src_stmt = call.call_site.statement
                if hasattr(src_stmt, "lineno"):
                    ast.copy_location(class_ast, src_stmt)
                scope_label = getattr(scope.stmt, "get_qualname", lambda: str(scope.stmt))()
                qualname = f"{scope_label}.{dyn_name}"
                ir_cls = IRClass(qualname, class_ast)
                self._dynamic_type_irs[ir_key] = ir_cls

            cls_key = (scope, context, call.call_site, dyn_name, metaclass_obj)
            dyn_cls = self._dynamic_type_classes.get(cls_key)
            if dyn_cls is None:
                dyn_bases_var = self.variable_factory.make_variable(
                    f"$dynamic_bases@{call.call_site.short_id()}@{stable_token(dyn_name)}"
                )
                meta_vars: Tuple[Variable, ...] = ()
                if metaclass_obj is not None:
                    meta_var = self.variable_factory.make_variable(
                        f"$dynamic_meta@{call.call_site.short_id()}@{stable_token(dyn_name, metaclass_obj)}"
                    )
                    meta_ctx = self.state.get_variable(scope, scope.context, meta_var)
                    self.handle_new_points_to(
                        meta_ctx,
                        scope,
                        PointsToSet.singleton(metaclass_obj, arena=self.state.arena),
                    )
                    meta_vars = (meta_var,)
                alloc_site = AllocSite(stmt=ir_cls, kind=AllocKind.CLASS)
                alloc_ctx = self.context_selector.select_alloc_context(context, alloc_site)
                dyn_cls = ClassObject(
                    context=alloc_ctx,
                    alloc_site=alloc_site,
                    container_scope=scope,
                    ir=ir_cls,
                    base_variables=(dyn_bases_var,),
                    metaclass_variables=meta_vars,
                )
                self._dynamic_type_classes[cls_key] = dyn_cls
                if self.class_hierarchy is not None:
                    self.class_hierarchy.add_class(dyn_cls)
                cls_scope = Scope.new(dyn_cls, scope.module, alloc_ctx, ir_cls, scope)
                self.state.set_internal_scope(dyn_cls, cls_scope)
                self.state.obj_scope[dyn_cls] = scope
                if metaclass_obj is not None:
                    self.state.refresh_class_variants(dyn_cls)

            self.handle_new_points_to(
                target, scope, PointsToSet.singleton(dyn_cls, arena=self.state.arena)
            )

            def sync_bases(target_cls: ClassObject = dyn_cls) -> None:
                bases_pts = self.state.get_points_to(bases_ctx)
                if bases_pts.is_empty():
                    return
                for bases_obj in bases_pts:
                    if isinstance(bases_obj, TupleObject):
                        site = bases_obj.alloc_site
                        stmt = getattr(site, "stmt", None)
                        length: Optional[int] = None
                        if getattr(site, "positions_complete", None) is not False:
                            length = getattr(site, "literal_length", None)
                        if length is None:
                            if (
                                isinstance(stmt, AllocSequence)
                                and stmt.kind is ContainerKind.TUPLE
                                and not any(starred for _, starred in stmt.elements)
                            ):
                                length = len(stmt.elements)
                            else:
                                rval = stmt.get_rval() if isinstance(stmt, IRAssign) else None
                                if isinstance(rval, ast.Tuple):
                                    length = len(rval.elts)
                        if length is not None:
                            if length == 0:
                                self.state.record_effective_base_sequence(target_cls, 0, ())
                                continue
                            elem_ctxs = tuple(
                                self.state.raw_field(
                                    scope,
                                    context,
                                    bases_obj,
                                    key(idx) if self.config.index_sensitive else elem(),
                                )
                                for idx in range(length)
                            )

                            def sync_tuple_elems(
                                ctxs=elem_ctxs, d_cls: ClassObject = target_cls
                            ) -> None:
                                pos_options = []
                                for e_ctx in ctxs:
                                    opts = tuple(
                                        ref
                                        for ref in (
                                            _base_ref(o) for o in self.state.get_points_to(e_ctx)
                                        )
                                        if ref is not None
                                    )
                                    if not opts:
                                        return
                                    pos_options.append(opts)
                                combo = 1
                                for opts in pos_options:
                                    combo *= len(opts)
                                if combo > self.state.MAX_BASE_COMBINATIONS:
                                    for opts in pos_options:
                                        for ref in opts:
                                            self.state.record_effective_base_sequence(
                                                d_cls, 0, (ref,)
                                            )
                                    return
                                for seq in product(*pos_options):
                                    self.state.record_effective_base_sequence(d_cls, 0, tuple(seq))

                            self.state.dependencies.subscribe(
                                ("dyn-type-tuple-bases", target_cls, bases_obj),
                                elem_ctxs,
                                sync_tuple_elems,
                                run_initial=True,
                            )
                            continue
                    elem_ctx = self.state.raw_field(scope, context, bases_obj, elem())

                    def sync_seq_elems(e_ctx=elem_ctx, d_cls: ClassObject = target_cls) -> None:
                        pts = self.state.get_points_to(e_ctx)
                        if pts.is_empty():
                            return
                        refs = [ref for ref in (_base_ref(o) for o in pts) if ref is not None]
                        if not refs:
                            self.state.record_effective_base_sequence(d_cls, 0, ())
                        else:
                            for ref in refs:
                                self.state.record_effective_base_sequence(d_cls, 0, (ref,))

                    self.state.dependencies.subscribe(
                        ("dyn-type-seq-bases", target_cls, bases_obj),
                        (elem_ctx,),
                        sync_seq_elems,
                        run_initial=True,
                    )

            self.state.dependencies.subscribe(
                ("dyn-type-bases", dyn_cls, bases_ctx),
                (bases_ctx,),
                sync_bases,
                run_initial=True,
            )

            def on_namespace(ns_obj: AbstractObject, target_cls: ClassObject = dyn_cls) -> None:
                dict_keys_ctx = self.state.raw_field(scope, context, ns_obj, dict_keys())

                def on_ns_key(
                    k_obj: ConstantObject,
                    n_obj: AbstractObject = ns_obj,
                    d_cls: ClassObject = target_cls,
                ) -> None:
                    if not isinstance(k_obj.value, str):
                        return
                    attr_name = k_obj.value
                    ns_key_field = self.state.raw_field(scope, context, n_obj, key(attr_name))
                    cls_attr_field = self.state.raw_field(
                        d_cls.container_scope,
                        d_cls.container_scope.context,
                        d_cls,
                        attr(attr_name),
                    )
                    self.state._add_var_points_flow(ns_key_field, cls_attr_field)
                    self.state.mark_field_presence(d_cls, attr(attr_name), must_exist=False)

                self.state.on_each_object(
                    ("dyn-type-ns", target_cls, ns_obj),
                    dict_keys_ctx,
                    on_ns_key,
                    obj_types=ConstantObject,
                )

            self.state.on_each_object(
                ("dyn-type-ns-ctx", dyn_cls, ns_ctx),
                ns_ctx,
                on_namespace,
            )
            return True

        def on_dyn_name(name_obj: AbstractObject) -> None:
            if isinstance(name_obj, ConstantObject) and isinstance(name_obj.value, str):
                emit_dynamic_class(name_obj.value)
            else:
                emit_dynamic_class("<dynamic_type>")

        dyn_key = (scope, context, call.call_site)
        self.state.on_each_object(("dyn-type-name", *dyn_key), name_ctx, on_dyn_name)

        def flush_if_empty() -> bool:
            if emitted_names or not self.state.get_points_to(name_ctx).is_empty():
                return False
            return emit_dynamic_class("<dynamic_type>")

        if not emitted_names:
            self.schedule_fallback(("dyn-type", dyn_key), flush_if_empty, stratum=1)
        return True

    def _extract_dynamic_code_strings(self, obj: AbstractObject) -> Tuple[Tuple[str, ...], bool]:
        """Return ``(source_strings, has_non_constant)`` for ``obj``."""
        if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
            return (obj.value,), False
        compiled_ctx = self._compiled_code_sources.get(obj)
        if compiled_ctx is not None:
            strings: List[str] = []
            non_const = False
            for src_obj in self.state.get_points_to(compiled_ctx):
                if isinstance(src_obj, ConstantObject) and isinstance(src_obj.value, str):
                    strings.append(src_obj.value)
                else:
                    non_const = True
            return tuple(strings), non_const or not strings
        return (), True

    def _handle_dynamic_code_builtin(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_name: str,
    ) -> bool:
        """Parse and lower constant-string ``exec``/``eval``/``compile`` in place."""
        if not call.args:
            return False
        source_ctx = self.state.get_variable(scope, context, call.args[0])
        if builtin_name == "compile":
            code_obj = BuiltinInstanceObject(
                context=context,
                alloc_site=AllocSite(stmt=call.call_site.statement, kind=AllocKind.OBJECT),
                builtin_type="code",
            )
            self._compiled_code_sources[code_obj] = source_ctx
            target_ctx = (
                self.state.get_variable(scope, context, call.target)
                if call.target is not None
                else None
            )
            if target_ctx is not None:
                self.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(code_obj, arena=self.state.arena),
                )

            def check_compile_sources() -> None:
                for src_obj in self.state.get_points_to(source_ctx):
                    if not (isinstance(src_obj, ConstantObject) and isinstance(src_obj.value, str)):
                        self.mark_semantic_incomplete(
                            variables=(target_ctx,) if target_ctx is not None else (),
                            scopes=(scope,),
                            kind=UnknownKind.UNKNOWN_BUILTIN.value,
                            message="non-constant compile source cannot be statically lowered",
                        )
                        if call.target is not None:
                            self.add_constraint(
                                scope,
                                context,
                                AllocConstraint(
                                    target=call.target,
                                    alloc_site=AllocSite(
                                        call.call_site.statement, AllocKind.UNKNOWN
                                    ),
                                ),
                            )
                        break

            self.state.dependencies.subscribe(
                ("compile-source", scope, context, call),
                (source_ctx,),
                check_compile_sources,
                run_initial=True,
            )
            return True

        if len(call.args) > 1:
            # ``exec(code, ns)`` / ``eval(expr, ns)`` write or read through an
            # explicit namespace.  Mark the semantic gap and also conservatively
            # model constant-source namespace reads/writes against ``ns``.
            target = (
                self.state.get_variable(scope, context, call.target)
                if call.target is not None
                else None
            )
            self.mark_semantic_incomplete(
                variables=(target,) if target is not None else (),
                scopes=(scope,),
                kind="dynamic_code_namespace",
                message=f"{builtin_name} namespace argument is not modeled",
            )
            ns_var = call.args[-1] if len(call.args) >= 3 else call.args[1]
            globals_ns_var = call.args[1]

            def propagate_ns_code() -> None:
                for code_obj in self.state.get_points_to(source_ctx):
                    compiled_ctx = self._compiled_code_sources.get(code_obj)
                    if compiled_ctx is not None:
                        self.state.dependencies.subscribe(
                            ("dynamic-code-compiled", scope, context, call, code_obj),
                            (compiled_ctx,),
                            propagate_ns_code,
                        )
                    code_strings, has_non_const = self._extract_dynamic_code_strings(code_obj)
                    if has_non_const or not code_strings:
                        if builtin_name == "eval" and call.target is not None:
                            self.add_constraint(
                                scope,
                                context,
                                AllocConstraint(
                                    target=call.target,
                                    alloc_site=AllocSite(
                                        call.call_site.statement, AllocKind.UNKNOWN
                                    ),
                                ),
                            )
                    for source_text in code_strings:
                        try:
                            if builtin_name == "eval" and call.target is not None:
                                expr = ast.parse(source_text, mode="eval").body
                                for node in ast.walk(expr):
                                    if isinstance(node, ast.Name):
                                        self.add_constraint(
                                            scope,
                                            context,
                                            LoadConstraint(
                                                base=ns_var,
                                                field=key(node.id),
                                                target=call.target,
                                            ),
                                        )
                                        if globals_ns_var is not ns_var:
                                            self.add_constraint(
                                                scope,
                                                context,
                                                LoadConstraint(
                                                    base=globals_ns_var,
                                                    field=key(node.id),
                                                    target=call.target,
                                                ),
                                            )
                            elif builtin_name == "exec":
                                parsed = ast.parse(source_text, mode="exec").body
                                for st in parsed:
                                    if isinstance(st, ast.Assign) and len(st.targets) == 1:
                                        tgt = st.targets[0]
                                        if isinstance(tgt, ast.Name) and isinstance(
                                            st.value, ast.Name
                                        ):
                                            tmp_v = self.variable_factory.make_variable(
                                                f"$exec_ns_{tgt.id}@{call.call_site.short_id()}",
                                                VariableKind.TEMPORARY,
                                            )
                                            self.add_constraint(
                                                scope,
                                                context,
                                                LoadConstraint(
                                                    base=ns_var,
                                                    field=key(st.value.id),
                                                    target=tmp_v,
                                                ),
                                            )
                                            if globals_ns_var is not ns_var:
                                                self.add_constraint(
                                                    scope,
                                                    context,
                                                    LoadConstraint(
                                                        base=globals_ns_var,
                                                        field=key(st.value.id),
                                                        target=tmp_v,
                                                    ),
                                                )
                                            self.add_constraint(
                                                scope,
                                                context,
                                                StoreConstraint(
                                                    base=ns_var, field=key(tgt.id), source=tmp_v
                                                ),
                                            )
                                            self.add_constraint(
                                                scope,
                                                context,
                                                StoreConstraint(
                                                    base=ns_var, field=elem(), source=tmp_v
                                                ),
                                            )
                        except (SyntaxError, ValueError, TypeError):
                            pass

            self.state.dependencies.subscribe(
                ("dynamic-code-ns", scope, context, call, builtin_name),
                (source_ctx,),
                propagate_ns_code,
            )
            propagate_ns_code()
            return True

        def expand() -> None:
            points = self.state.get_points_to(source_ctx)
            for code_obj in points:
                compiled_ctx = self._compiled_code_sources.get(code_obj)
                if compiled_ctx is not None:
                    self.state.dependencies.subscribe(
                        ("dynamic-code-compiled-inline", scope, context, call, code_obj),
                        (compiled_ctx,),
                        expand,
                    )
                code_strings, has_non_const = self._extract_dynamic_code_strings(code_obj)
                if has_non_const or not code_strings:
                    self.mark_semantic_incomplete(
                        variables=(
                            (self.state.get_variable(scope, context, call.target),)
                            if call.target is not None
                            else ()
                        ),
                        scopes=(scope,),
                        kind=UnknownKind.UNKNOWN_BUILTIN.value,
                        message=(
                            f"non-constant {builtin_name} source may modify "
                            "the current namespace"
                        ),
                    )
                    if builtin_name == "eval" and call.target is not None:
                        self.add_constraint(
                            scope,
                            context,
                            AllocConstraint(
                                target=call.target,
                                alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
                            ),
                        )
                for source_text in code_strings:
                    fact = (scope, context, call, source_text)
                    if fact in self._expanded_dynamic_code:
                        continue
                    self._expanded_dynamic_code.add(fact)
                    try:
                        if builtin_name == "eval":
                            expression = ast.parse(source_text, mode="eval").body
                            if call.target is None:
                                continue
                            parsed_statements = [
                                ast.Assign(
                                    targets=[ast.Name(id=call.target.name, ctx=ast.Store())],
                                    value=expression,
                                )
                            ]
                        else:
                            parsed_statements = ast.parse(source_text, mode="exec").body

                        from pyflow.analysis.alias.kcfa.analysis.transform.lower import (
                            lower_statements_to_graph,
                        )

                        token = stable_token((call.call_site, source_text))
                        parent_graph = self.ir_translator._get_canonical_graph(scope.stmt)
                        parent_lex = parent_graph.lexical if parent_graph is not None else None
                        scope_kind = (
                            parent_lex.kind
                            if parent_lex is not None
                            else (
                                "function"
                                if scope.kind != "module" and scope.kind != "class"
                                else scope.kind
                            )
                        )
                        qual = (
                            f"{parent_graph.qualname}.<dynamic>@{token}"
                            if parent_graph is not None
                            else f"{scope.stmt.get_qualname()}.<dynamic>@{token}"
                        )
                        dyn_graph = lower_statements_to_graph(
                            parsed_statements,
                            qualname=qual,
                            filename=getattr(scope.stmt, "filename", "<dynamic>"),
                            kind=scope_kind,
                            parent_lexical=parent_lex,
                            token=token,
                            flow_sensitive_ssa=False,
                        )
                        for constraint in self.ir_translator.translate_graph(
                            dyn_graph, target_scope=scope.stmt
                        ):
                            self.add_constraint(scope, context, constraint)
                    except (SyntaxError, ValueError, TypeError) as error:
                        self.mark_semantic_incomplete(
                            scopes=(scope,),
                            kind=UnknownKind.UNKNOWN_BUILTIN.value,
                            message=(f"cannot lower constant {builtin_name} source: " f"{error}"),
                        )

        self.state.dependencies.subscribe(
            ("dynamic-code", scope, context, call, builtin_name),
            (source_ctx,),
            expand,
        )
        expand()
        return True
