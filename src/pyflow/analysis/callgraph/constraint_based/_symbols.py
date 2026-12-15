"""Symbol discovery and scope initialization backed by canonical IR."""

from __future__ import annotations

import builtins
from collections import defaultdict, deque
import re
from typing import DefaultDict, Dict, Iterable, List, Optional, Set, Tuple

from pyflow.ir.canonical import (
    Annotate,
    AssignConst,
    ConstOperand,
    Copy,
    IRScopeGraph,
    ImportModule,
    MakeClass,
    MakeFunc,
    Reg,
    ScopeLexicalInfo,
    StorageKind,
)

from .model import (
    AbstractValue,
    CLASS_KIND,
    ClassInfo,
    FunctionInfo,
    ScopeInfo,
    copy_env,
    make_class,
    make_func,
    make_instance,
    make_string,
)

_BUILTIN_NAMES = frozenset(dir(builtins))
_COLLISION_SUFFIX_RE = re.compile(r"#\d+$")


def public_qualname(qualname: str) -> str:
    """Normalize internal collision-disambiguated `#N` segments for public reporting."""
    if "#" not in qualname:
        return qualname
    return ".".join(_COLLISION_SUFFIX_RE.sub("", part) for part in qualname.split("."))


class _SymbolAnalysisMixin:
    """Collects functions, classes, and scopes from lowered canonical IR sessions."""

    def _public_symbol_name(self, ir_qualname: str) -> str:
        return public_qualname(ir_qualname)

    def _materialize_ir_scope(self, scope: ScopeInfo) -> IRScopeGraph:
        """Return materialized ``IRScopeGraph`` for *scope*, lowering deferred bodies on demand."""
        if scope.graph is not None and not scope.graph.deferred:
            return scope.graph
        module_info = self.modules.get(scope.module)
        if module_info is not None:
            graph = module_info.session.get_graph(scope.ir_qualname)
            if graph is None or graph.deferred:
                graph = module_info.session.materialize(scope.ir_qualname)
            if graph is not None and not graph.deferred:
                scope.graph = graph
                for sub in graph.iter_all_scopes():
                    self._register_materialized_subscope(scope.module, sub)
                return graph
        raise KeyError(f"Canonical IR graph unavailable for scope {scope.ir_qualname!r}")

    def _register_materialized_subscope(self, module_name: str, sub: IRScopeGraph) -> None:
        if sub.deferred:
            return
        scope_info = self.scopes.get(sub.qualname)
        if scope_info is not None and scope_info.graph is None:
            scope_info.graph = sub
            return
        if scope_info is None and sub.lexical.kind == "class":
            # Ensure late-materialized classes inside deferred functions also get bound.
            pass

    @staticmethod
    def _closure_vars_from_lexical(lex: ScopeLexicalInfo) -> Set[str]:
        return (set(lex.free_vars) | set(lex.nonlocals)) - _BUILTIN_NAMES

    def _build_function_info_from_meta(
        self,
        module_name: str,
        qualname: str,
        lexical: ScopeLexicalInfo,
        func_meta,
        *,
        owner_class: Optional[str],
        parent_scope: Optional[str],
    ) -> FunctionInfo:
        posonly_params: List[str] = []
        pos_or_kw_params: List[str] = []
        kwonly_params: List[str] = []
        vararg: Optional[str] = None
        kwarg: Optional[str] = None
        param_annotations: Dict[str, str] = {}
        for spec in func_meta.params:
            if spec.annotation_text:
                param_annotations[spec.name] = spec.annotation_text
            if spec.kind == "posonly":
                posonly_params.append(spec.name)
            elif spec.kind == "pos_or_kw":
                pos_or_kw_params.append(spec.name)
            elif spec.kind == "vararg":
                vararg = spec.name
            elif spec.kind == "kwonly":
                kwonly_params.append(spec.name)
            elif spec.kind == "varkw":
                kwarg = spec.name
        params = [*posonly_params, *pos_or_kw_params, *kwonly_params]
        return FunctionInfo(
            qualname=qualname,
            module=module_name,
            ir_qualname=qualname,
            lexical=lexical,
            func_meta=func_meta,
            posonly_params=posonly_params,
            pos_or_kw_params=pos_or_kw_params,
            kwonly_params=kwonly_params,
            params=params,
            vararg=vararg,
            kwarg=kwarg,
            is_method=func_meta.is_method,
            is_staticmethod=func_meta.is_staticmethod,
            is_classmethod=func_meta.is_classmethod,
            owner_class=owner_class,
            global_names=set(lexical.globals),
            nonlocal_names=set(lexical.nonlocals),
            parent_scope=parent_scope,
            closure_vars=self._closure_vars_from_lexical(lexical),
            param_annotations=param_annotations,
            return_annotation=func_meta.return_annotation_text,
            is_async=func_meta.is_async,
            is_generator=func_meta.is_generator,
            is_lambda=func_meta.is_lambda,
            is_stub_body=func_meta.is_stub_body,
        )

    def _collect_symbols(self) -> None:
        """Collect functions, classes, and lambdas directly from lowered IR sessions."""
        for module_name, module_info in self.modules.items():
            session = module_info.session
            headers = {hdr.lexical.qualname: hdr for hdr in session.declared_headers()}
            exports: DefaultDict[str, Set[AbstractValue]] = defaultdict(set)

            for hdr in session.declared_headers():
                lex = hdr.lexical
                qualname = lex.qualname
                if qualname == module_name:
                    continue
                parent_q = hdr.parent_qualname
                parent_hdr = headers.get(parent_q) if parent_q is not None else None
                parent_is_class = parent_hdr is not None and parent_hdr.lexical.kind == "class"
                parent_scope = None if parent_q == module_name else parent_q

                if lex.kind == "class" and hdr.class_meta is not None:
                    cls_meta = hdr.class_meta
                    class_info = ClassInfo(
                        qualname=qualname,
                        module=module_name,
                        ir_qualname=qualname,
                        lexical=lex,
                        class_meta=cls_meta,
                        parent_scope=None if parent_q == module_name else parent_q,
                        global_names=set(lex.globals),
                        nonlocal_names=set(lex.nonlocals),
                        closure_vars=self._closure_vars_from_lexical(lex),
                        bases_raw=list(cls_meta.raw_base_texts),
                        metaclass_raw=cls_meta.metaclass_text,
                        bases=[],
                        metaclass=None,
                        methods={},
                        static_methods=set(),
                        class_methods=set(),
                    )
                    self.classes[qualname] = class_info
                    if parent_is_class and parent_q is not None:
                        self.class_fields[parent_q][lex.name].add(make_class(qualname))
                        if lex.name in ("__getattribute__", "__getattr__"):
                            self._written_hook_owners[lex.name].add(parent_q)
                    if parent_q == module_name:
                        exports[lex.name].add(make_class(qualname))
                    continue

                if lex.kind == "function" and hdr.func_meta is not None:
                    func_meta = hdr.func_meta
                    if func_meta.is_lambda:
                        loc_key = (
                            parent_q or module_name,
                            lex.span.lineno,
                            lex.span.col_offset,
                        )
                        self.lambda_functions[loc_key] = qualname
                    owner_class = parent_q if parent_is_class else None
                    eff_parent = None if (parent_q == module_name or parent_is_class) else parent_q
                    fn_info = self._build_function_info_from_meta(
                        module_name,
                        qualname,
                        lex,
                        func_meta,
                        owner_class=owner_class,
                        parent_scope=eff_parent,
                    )
                    self.functions[qualname] = fn_info
                    if parent_is_class and parent_q is not None:
                        owner_info = self.classes.get(parent_q)
                        if owner_info is not None:
                            if (
                                not func_meta.is_property_setter
                                and not func_meta.is_property_deleter
                            ):
                                owner_info.methods[lex.name] = qualname
                            else:
                                owner_info.methods.setdefault(lex.name, qualname)
                            if func_meta.is_staticmethod:
                                owner_info.static_methods.add(lex.name)
                            if func_meta.is_classmethod:
                                owner_info.class_methods.add(lex.name)
                    elif parent_q == module_name and not func_meta.is_lambda:
                        exports[lex.name].add(make_func(qualname))

            self._propagate_top_level_aliases(module_info, exports)
            self.module_bindings[module_name] = {
                name: set(values) for name, values in exports.items()
            }

    def _propagate_top_level_aliases(
        self,
        module_info,
        bindings: Dict[str, Set[AbstractValue]],
    ) -> bool:
        """Propagate simple top-level ``x = y`` and ``x = <literal>`` aliases across module IR."""
        changed = False
        local_vals: DefaultDict[Reg, Set[AbstractValue]] = defaultdict(set)
        for blk in module_info.graph.blocks:
            for ins in blk.instrs:
                if isinstance(ins, AssignConst):
                    val = ins.value.value
                    vals: Set[AbstractValue] = set()
                    if isinstance(val, str):
                        vals.add(make_string(val))
                    elif isinstance(val, int) and not isinstance(val, bool):
                        vals.add(make_string(f"#{val}"))
                    if vals:
                        local_vals[ins.target].update(vals)
                        if ins.target.storage is StorageKind.GLOBAL_SLOT:
                            bucket = bindings.setdefault(ins.target.name, set())
                            if not vals.issubset(bucket):
                                bucket.update(vals)
                                changed = True
                elif isinstance(ins, Copy):
                    src_vals: Set[AbstractValue] = set()
                    if ins.src in local_vals:
                        src_vals.update(local_vals[ins.src])
                    if ins.src.storage is StorageKind.GLOBAL_SLOT or ins.src.version == 0:
                        src_vals.update(bindings.get(ins.src.name, ()))
                    if src_vals:
                        local_vals[ins.target].update(src_vals)
                        if ins.target.storage is StorageKind.GLOBAL_SLOT:
                            bucket = bindings.setdefault(ins.target.name, set())
                            if not src_vals.issubset(bucket):
                                bucket.update(src_vals)
                                changed = True
                elif isinstance(ins, MakeFunc):
                    local_vals[ins.target].add(make_func(ins.scope_qualname))
                elif isinstance(ins, MakeClass):
                    local_vals[ins.target].add(make_class(ins.scope_qualname))
        return changed

    def _resolve_module_annotated_bindings(self) -> None:
        """Resolve module-level ``AnnAssign`` targets after imports and classes are collected."""
        if not self.options.use_type_hints:
            return
        changed_modules: List[str] = []
        for module_name, module_info in self.modules.items():
            bindings = self.module_bindings.setdefault(module_name, {})
            module_changed = False
            for blk in module_info.graph.blocks:
                for ins in blk.instrs:
                    if (
                        not isinstance(ins, Annotate)
                        or not ins.annotation_text
                        or ins.target.name.startswith("_")
                    ):
                        continue
                    if bindings.get(ins.target.name):
                        continue
                    annotated_values = self._resolve_type_expression_text(
                        ins.annotation_text,
                        module_name,
                        env=bindings,
                    )
                    if not annotated_values:
                        continue
                    target_values = bindings.setdefault(ins.target.name, set())
                    if self._annotation_text_is_type_object(ins.annotation_text, module_name):
                        new_vals = annotated_values
                    else:
                        new_vals = {
                            make_instance(value.name) if value.kind == CLASS_KIND else value
                            for value in annotated_values
                        }
                    if not new_vals.issubset(target_values):
                        target_values.update(new_vals)
                        module_changed = True
            if module_changed:
                self._propagate_top_level_aliases(module_info, bindings)
                changed_modules.append(module_name)

        if not changed_modules:
            return
        imports = getattr(self, "_import_instrs_by_module", None)
        dependents = getattr(self, "_import_dependents", None)
        if not imports or not dependents:
            return
        queue = deque()
        pending: Set[str] = set()
        for changed_mod in changed_modules:
            for dependent in sorted(dependents.get(changed_mod, ())):
                if dependent not in pending:
                    queue.append(dependent)
                    pending.add(dependent)
        while queue:
            module_name = queue.popleft()
            pending.remove(module_name)
            env = copy_env(self.module_bindings[module_name])
            for instr in imports[module_name]:
                self._bind_import_instr(instr, module_name, env)
            if self._merge_bindings(self.module_bindings[module_name], env):
                self._propagate_top_level_aliases(
                    self.modules[module_name], self.module_bindings[module_name]
                )
                for dependent in sorted(dependents[module_name] - pending):
                    queue.append(dependent)
                    pending.add(dependent)

    def _resolve_import_bindings(self) -> None:
        """Propagate re-exports to a fixed point independent of load order."""
        imports: Dict[str, List[ImportModule]] = {}
        dependents: DefaultDict[str, Set[str]] = defaultdict(set)
        for module_name, module_info in self.modules.items():
            self._register_imported_module_chain(module_name)
            bindings = self.module_bindings.setdefault(module_name, {})
            imports[module_name] = []
            for blk in module_info.graph.blocks:
                for ins in blk.instrs:
                    if not isinstance(ins, ImportModule):
                        continue
                    if ins.module is None and ins.level == 0:
                        self._bind_import_instr(ins, module_name, bindings)
                    else:
                        imports[module_name].append(ins)
                        source = self._resolve_import_module_name(
                            module_name, ins.module, ins.level
                        )
                        if source in self.modules:
                            dependents[source].add(module_name)

        self._import_instrs_by_module = imports
        self._import_dependents = dependents
        queue = deque(self.modules)
        pending = set(queue)
        while queue:
            module_name = queue.popleft()
            pending.remove(module_name)
            env = copy_env(self.module_bindings[module_name])
            for instr in imports[module_name]:
                self._bind_import_instr(instr, module_name, env)
            if self._merge_bindings(self.module_bindings[module_name], env):
                for dependent in sorted(dependents[module_name] - pending):
                    queue.append(dependent)
                    pending.add(dependent)

    def _shadowed_class_names_in_module(self, module_name: str) -> Set[str]:
        """Return class short names in *module_name* with an import or prior class binding."""
        module_info = self.modules.get(module_name)
        if module_info is None:
            return set()
        imported_or_redefined: Set[str] = set()
        seen_classes: Set[str] = set()

        for imported in module_info.imported_modules:
            pass
        for scope_graph in module_info.graph.iter_all_scopes():
            for blk in scope_graph.blocks:
                for ins in blk.instrs:
                    if not isinstance(ins, ImportModule):
                        continue
                    for alias_name, asname in ins.names:
                        if alias_name == "*":
                            continue
                        if ins.module is None and ins.level == 0:
                            imported_or_redefined.add(asname or alias_name.split(".", 1)[0])
                        else:
                            imported_or_redefined.add(asname or alias_name)

        for hdr in module_info.session.declared_headers():
            if hdr.lexical.kind != "class":
                continue
            cls_name = hdr.lexical.name
            if cls_name in seen_classes:
                imported_or_redefined.add(cls_name)
            else:
                seen_classes.add(cls_name)
        return imported_or_redefined

    def _resolve_class_bases(self) -> None:
        """Resolve class base expressions to qualnames used by MRO lookup."""
        self._mro_cache.clear()
        shadowed_by_module = {
            module_name: self._shadowed_class_names_in_module(module_name)
            for module_name in self.modules
        }
        for class_info in self.classes.values():
            bindings = self.module_bindings.get(class_info.module, {})
            shadowed_names = shadowed_by_module.get(class_info.module, ())
            class_short_name = class_info.lexical.name
            resolved: list[str] = []
            candidates = []
            for base_text in class_info.bases_raw:
                values = self._eval_expr_text_static(base_text, bindings)
                names = set()
                for value in values:
                    if value.kind == CLASS_KIND:
                        names.add(value.name)
                    elif value.kind == "func" and "." in value.name:
                        names.add(value.name)
                if class_info.qualname in names and (
                    len(names) > 1 or class_short_name in shadowed_names
                ):
                    names.discard(class_info.qualname)
                candidates.append(names)
                resolved.extend(sorted(names))
            self._class_base_candidates[class_info.qualname] = candidates
            class_info.bases = resolved
            metaclass_values = (
                self._eval_expr_text_static(class_info.metaclass_raw, bindings)
                if class_info.metaclass_raw is not None
                else set()
            )
            resolved_metaclass = next(
                (value.name for value in metaclass_values if value.kind == CLASS_KIND),
                None,
            )
            if resolved_metaclass is None:
                for base_name in resolved:
                    base_info = self.classes.get(base_name)
                    if base_info and base_info.metaclass:
                        resolved_metaclass = base_info.metaclass
                        break
            class_info.metaclass = resolved_metaclass or "type"
        self._prune_redundant_generic_bases()

    _PEP560_GENERIC_BASES = frozenset({"typing.Generic", "typing_extensions.Generic"})
    _PEP560_PROTOCOL_OR_GENERIC_BASES = frozenset(
        {
            "typing.Generic",
            "typing_extensions.Generic",
            "typing.Protocol",
            "typing_extensions.Protocol",
        }
    )

    def _base_inherits_generic(self, class_name: str, visited: Optional[Set[str]] = None) -> bool:
        if class_name in self._PEP560_PROTOCOL_OR_GENERIC_BASES:
            return True
        class_info = self.classes.get(class_name)
        if class_info is None:
            return False
        seen = set() if visited is None else visited
        if class_name in seen:
            return False
        seen.add(class_name)
        return any(self._base_inherits_generic(base, seen) for base in class_info.bases)

    def _prune_redundant_generic_bases(self, class_names: Optional[Iterable[str]] = None) -> None:
        """Drop ``Generic`` when another base inherits ``Generic``/``Protocol`` (PEP 560)."""
        targets = (
            [self.classes[name] for name in class_names if name in self.classes]
            if class_names is not None
            else list(self.classes.values())
        )
        for class_info in targets:
            if len(class_info.bases) <= 1 or not any(
                base in self._PEP560_GENERIC_BASES for base in class_info.bases
            ):
                continue
            if any(
                base not in self._PEP560_GENERIC_BASES and self._base_inherits_generic(base)
                for base in class_info.bases
            ):
                class_info.bases = [
                    base for base in class_info.bases if base not in self._PEP560_GENERIC_BASES
                ]
                candidates = self._class_base_candidates.get(class_info.qualname)
                if candidates is not None:
                    self._class_base_candidates[class_info.qualname] = [
                        names - self._PEP560_GENERIC_BASES
                        for names in candidates
                        if names - self._PEP560_GENERIC_BASES
                    ]

    def _initialize_scopes(self) -> None:
        """Convert collected canonical IR headers into executable `ScopeInfo` records."""
        for module_name, module_info in self.modules.items():
            self.scopes[module_name] = ScopeInfo(
                name=module_name,
                module=module_name,
                ir_qualname=module_name,
                graph=module_info.graph,
                posonly_params=[],
                pos_or_kw_params=[],
                kwonly_params=[],
                params=[],
                vararg=None,
                kwarg=None,
                method_self_param=None,
                method_cls_param=None,
                global_names=set(),
                nonlocal_names=set(),
                parent_scope=None,
                closure_vars=set(),
                param_annotations={},
                class_owner=None,
                is_async=False,
                is_generator=False,
            )

        for class_info in self.classes.values():
            session = self.modules[class_info.module].session
            cls_graph = session.get_graph(class_info.ir_qualname)
            if cls_graph is not None and cls_graph.deferred:
                cls_graph = None
            self.scopes[class_info.qualname] = ScopeInfo(
                name=class_info.qualname,
                module=class_info.module,
                ir_qualname=class_info.ir_qualname,
                graph=cls_graph,
                posonly_params=[],
                pos_or_kw_params=[],
                kwonly_params=[],
                params=[],
                vararg=None,
                kwarg=None,
                method_self_param=None,
                method_cls_param=None,
                global_names=set(class_info.global_names),
                nonlocal_names=set(class_info.nonlocal_names),
                parent_scope=class_info.parent_scope,
                closure_vars=set(class_info.closure_vars),
                param_annotations={},
                class_owner=class_info.qualname,
                is_async=False,
                is_generator=False,
            )

        for function_info in self.functions.values():
            method_self = None
            method_cls = None
            positional_method_params = [
                *function_info.posonly_params,
                *function_info.pos_or_kw_params,
            ]
            if function_info.is_method and not function_info.is_lambda and positional_method_params:
                if function_info.is_classmethod:
                    method_cls = positional_method_params[0]
                elif not function_info.is_staticmethod:
                    method_self = positional_method_params[0]

            session = self.modules[function_info.module].session
            fn_graph = session.get_graph(function_info.ir_qualname)
            if fn_graph is not None and fn_graph.deferred:
                fn_graph = None

            self.scopes[function_info.qualname] = ScopeInfo(
                name=function_info.qualname,
                module=function_info.module,
                ir_qualname=function_info.ir_qualname,
                graph=fn_graph,
                posonly_params=list(function_info.posonly_params),
                pos_or_kw_params=list(function_info.pos_or_kw_params),
                kwonly_params=list(function_info.kwonly_params),
                params=list(function_info.params),
                vararg=function_info.vararg,
                kwarg=function_info.kwarg,
                method_self_param=method_self,
                method_cls_param=method_cls,
                global_names=set(function_info.global_names),
                nonlocal_names=set(function_info.nonlocal_names),
                parent_scope=function_info.parent_scope,
                closure_vars=set(function_info.closure_vars),
                param_annotations=dict(function_info.param_annotations),
                class_owner=None,
                is_async=function_info.is_async,
                is_generator=function_info.is_generator,
                is_stub_body=function_info.is_stub_body,
                referenced_names=None,
                referenced_names_computed=False,
            )

    def _collect_scope_referenced_names(
        self, function_info: FunctionInfo
    ) -> Optional[frozenset[str]]:
        """Collect identifiers referenced anywhere inside a function/lambda scope."""
        lex = function_info.lexical
        if lex.has_dynamic_exec:
            return None
        names: set[str] = set(function_info.params)
        names.update(function_info.closure_vars)
        names.update(function_info.global_names)
        names.update(function_info.nonlocal_names)
        names.update(lex.arg_names)
        names.update(lex.locals)
        names.update(lex.free_vars)
        names.update(lex.implicit_globals)
        return frozenset(names)
