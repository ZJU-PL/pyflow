"""Class instantiation (__new__/__init__), dynamic type(), and eval/exec/compile handling."""

from __future__ import annotations

import logging
from itertools import product
from typing import List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.ir.canonical import (
    AllocSequence,
    BasicBlock,
    ClassMetadata,
    ConstOperand,
    ContainerKind,
    Copy,
    Exit,
    IRScopeGraph,
    Reg,
    Return,
    ScopeLexicalInfo,
    SourceSpan,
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
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _DynamicEvalMixin:
    """Dynamic type(), compile(), eval(), and exec() semantics."""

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
                src_stmt = call.call_site.statement
                span = (
                    src_stmt.span if hasattr(src_stmt, "span") else SourceSpan.from_node(src_stmt)
                )
                scope_label = getattr(scope.stmt, "get_qualname", lambda: str(scope.stmt))()
                qualname = f"{scope_label}.{dyn_name}"
                ir_cls = IRScopeGraph(
                    lexical=ScopeLexicalInfo(
                        qualname=qualname, name=dyn_name, kind="class", span=span
                    ),
                    blocks=(BasicBlock(block_id=0, instrs=(), terminator=Exit(span=span)),),
                    class_meta=ClassMetadata(),
                )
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
                    self.solver.handle_new_points_to(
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

            self.solver.handle_new_points_to(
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
                self.solver.handle_new_points_to(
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
                    if source_text_list := code_strings:
                        from pyflow.frontend.canonical.lower import lower_code_string_to_graph

                        for source_text in source_text_list:
                            try:
                                if builtin_name == "eval" and call.target is not None:
                                    expr_graph = lower_code_string_to_graph(
                                        source_text,
                                        mode="eval",
                                        qualname="<dynamic-ns>",
                                        kind="module",
                                        flow_sensitive_ssa=False,
                                    )
                                    if expr_graph is None:
                                        continue
                                    expr_names = (
                                        expr_graph.lexical.loaded_names
                                        | expr_graph.lexical.globals
                                        | expr_graph.lexical.locals
                                    )
                                    for name in expr_names:
                                        if not name.isidentifier() or name.startswith("$"):
                                            continue
                                        self.add_constraint(
                                            scope,
                                            context,
                                            LoadConstraint(
                                                base=ns_var,
                                                field=key(name),
                                                target=call.target,
                                            ),
                                        )
                                        if globals_ns_var is not ns_var:
                                            self.add_constraint(
                                                scope,
                                                context,
                                                LoadConstraint(
                                                    base=globals_ns_var,
                                                    field=key(name),
                                                    target=call.target,
                                                ),
                                            )
                                elif builtin_name == "exec":
                                    exec_graph = lower_code_string_to_graph(
                                        source_text,
                                        mode="exec",
                                        qualname="<dynamic-ns>",
                                        kind="module",
                                        flow_sensitive_ssa=False,
                                    )
                                    if exec_graph is None:
                                        continue
                                    for blk in exec_graph.blocks:
                                        for ins in blk.instrs:
                                            if (
                                                isinstance(ins, Copy)
                                                and isinstance(ins.target, Reg)
                                                and isinstance(ins.src, Reg)
                                                and ins.target.name.isidentifier()
                                                and not ins.target.name.startswith("$")
                                                and ins.src.name.isidentifier()
                                                and not ins.src.name.startswith("$")
                                            ):
                                                tmp_v = self.variable_factory.make_variable(
                                                    f"$exec_ns_{ins.target.name}@{call.call_site.short_id()}",
                                                    VariableKind.TEMPORARY,
                                                )
                                                self.add_constraint(
                                                    scope,
                                                    context,
                                                    LoadConstraint(
                                                        base=ns_var,
                                                        field=key(ins.src.name),
                                                        target=tmp_v,
                                                    ),
                                                )
                                                if globals_ns_var is not ns_var:
                                                    self.add_constraint(
                                                        scope,
                                                        context,
                                                        LoadConstraint(
                                                            base=globals_ns_var,
                                                            field=key(ins.src.name),
                                                            target=tmp_v,
                                                        ),
                                                    )
                                                self.add_constraint(
                                                    scope,
                                                    context,
                                                    StoreConstraint(
                                                        base=ns_var,
                                                        field=key(ins.target.name),
                                                        source=tmp_v,
                                                    ),
                                                )
                                                self.add_constraint(
                                                    scope,
                                                    context,
                                                    StoreConstraint(
                                                        base=ns_var,
                                                        field=elem(),
                                                        source=tmp_v,
                                                    ),
                                                )
                            except (ValueError, TypeError):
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
                from pyflow.frontend.canonical.lower import lower_code_string_to_graph

                for source_text in code_strings:
                    fact = (scope, context, call, source_text)
                    if fact in self._expanded_dynamic_code:
                        continue
                    self._expanded_dynamic_code.add(fact)
                    try:
                        if builtin_name == "eval" and call.target is None:
                            continue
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
                        dyn_graph = lower_code_string_to_graph(
                            source_text,
                            mode="eval" if builtin_name == "eval" else "exec",
                            eval_target=call.target.name if builtin_name == "eval" else None,
                            qualname=qual,
                            filename=getattr(scope.stmt, "filename", "<dynamic>"),
                            kind=scope_kind,
                            parent_lexical=parent_lex,
                            token=token,
                            flow_sensitive_ssa=False,
                        )
                        if dyn_graph is None:
                            self.mark_semantic_incomplete(
                                scopes=(scope,),
                                kind=UnknownKind.UNKNOWN_BUILTIN.value,
                                message=(
                                    f"cannot lower constant {builtin_name} source: invalid syntax"
                                ),
                            )
                            continue
                        for constraint in self.ir_translator.translate_graph(
                            dyn_graph, target_scope=scope.stmt
                        ):
                            self.add_constraint(scope, context, constraint)
                    except (ValueError, TypeError) as error:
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
