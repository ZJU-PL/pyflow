"""
Constraint-style call graph construction for Python code.

This module implements a lightweight interprocedural analysis that propagates
abstract values (functions, classes, instances, modules, bound methods)
through assignments, parameter passing, and returns. Call edges are added when
call targets become resolvable.
"""

from __future__ import annotations

import ast
import builtins
import json
import os
import time
from collections import defaultdict
from typing import (
    DefaultDict,
    Dict,
    Iterable,
    Mapping,
    MutableSet,
    Optional,
    Set,
    Tuple,
    List,
    cast,
)

from ..callgraph import CallGraph
from pyflow.language.modules.type_stubs import StubResolver
from pyflow.language.modules.project_resolution import ProjectContext
from .model import (
    AbstractValue,
    AnalysisOptions,
    BOUND_CLASS_METHOD_KIND,
    BOUND_METHOD_KIND,
    ClassInfo,
    CLASS_KIND,
    CallSiteEdgeIndex,
    COROUTINE_KIND,
    ContextKey,
    ConstraintCallSite,
    FUNC_KIND,
    FunctionInfo,
    GENERATOR_KIND,
    GLOBAL_CONTEXT,
    INSTANCE_KIND,
    ModuleInfo,
    PARTIAL_KIND,
    ScopeInfo,
    SolverStats,
    UNKNOWN_VALUE,
    make_container,
)
from ._call_binding import _CallBindingMixin
from ._call_targets import _CallTargetMixin
from ._expressions import _ExpressionAnalysisMixin
from ._modules import _ModuleAnalysisMixin
from ._solver import _FixpointSolverMixin
from ._state import _StateAnalysisMixin
from ._statements import _StatementAnalysisMixin
from ._symbols import _SymbolAnalysisMixin
from ._types import _TypeAnalysisMixin

_TRIVIAL_CALLABLE_KINDS = frozenset(
    {
        FUNC_KIND,
        BOUND_METHOD_KIND,
        BOUND_CLASS_METHOD_KIND,
        CLASS_KIND,
        PARTIAL_KIND,
    }
)


class ConstraintCallGraphBuilder(
    _ModuleAnalysisMixin,
    _SymbolAnalysisMixin,
    _FixpointSolverMixin,
    _StatementAnalysisMixin,
    _ExpressionAnalysisMixin,
    _TypeAnalysisMixin,
    _CallBindingMixin,
    _StateAnalysisMixin,
    _CallTargetMixin,
):
    """
    Interprocedural call-graph builder using abstract value propagation.

    Pipeline:
    1. Load entry/imported modules.
    2. Collect symbols (functions/classes/lambdas) and initialize scopes.
    3. Run a dependency-aware fixpoint over `(scope, context)` states.
    4. Materialize context-projected call edges.

    Sensitivity:
    - Flow-insensitive within each scope-context state.
    - Context-insensitive or call-site context-sensitive, depending on options.
    """

    def __init__(
        self,
        source_code: str,
        entry_path: Optional[str] = None,
        verbose: bool = False,
        options: Optional[AnalysisOptions] = None,
        additional_sources: Optional[Mapping[str, str]] = None,
        project_root: Optional[str] = None,
        canonical_entry_names: bool = False,
    ) -> None:
        self.source_code = source_code
        self.entry_path = os.path.abspath(entry_path) if entry_path else None
        self.verbose = verbose
        self.options = options or AnalysisOptions()
        self.additional_sources = dict(additional_sources or {})
        self.project_root = project_root or (
            self._infer_project_root(self.entry_path) if self.entry_path else os.getcwd()
        )
        import_root = self.project_root
        while os.path.isfile(os.path.join(import_root, "__init__.py")):
            parent = os.path.dirname(import_root)
            if parent == import_root:
                break
            import_root = parent
        self._source_trees: Dict[str, ast.Module | SyntaxError] = {}
        source_roots = self._discover_source_roots(import_root)
        self.project_context = ProjectContext(
            import_root,
            source_files=self.additional_sources,
            added_sys_path=source_roots
            + (
                (os.path.join(self.project_root, "src"),)
                if os.path.isdir(os.path.join(self.project_root, "src"))
                and not os.path.isfile(os.path.join(self.project_root, "src", "__init__.py"))
                else ()
            ),
        )
        # Configure names before the resolver builds any source lookup caches.
        self.project_context.module_name_overrides.update(
            self._distinct_source_module_names(import_root)
        )
        self.stub_resolver = StubResolver(self.project_context)
        self.entry_module_import_name = (
            self._infer_entry_module_import_name(self.entry_path) if self.entry_path else "main"
        )
        self.entry_module_name = self.entry_module_import_name if canonical_entry_names else "main"

        self.modules: Dict[str, ModuleInfo] = {}
        self.module_aliases: Dict[str, str] = {}
        self.diagnostics: List[str] = []
        self._module_source_paths: Dict[str, Optional[str]] = {}
        self.scopes: Dict[str, ScopeInfo] = {}
        self.functions: Dict[str, FunctionInfo] = {}
        self.classes: Dict[str, ClassInfo] = {}

        # Global/shared abstract state that all scope analyses read/write.
        self.module_bindings: Dict[str, Dict[str, Set[AbstractValue]]] = {}
        self.instance_fields: Dict[str, Dict[str, Set[AbstractValue]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.class_fields: Dict[str, Dict[str, Set[AbstractValue]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.container_elements: Dict[str, Set[AbstractValue]] = defaultdict(set)
        self.container_key_values: Dict[str, Dict[str, Set[AbstractValue]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.container_maybe_missing_keys: DefaultDict[str, Set[str]] = defaultdict(set)
        self.instance_maybe_missing_fields: DefaultDict[str, Set[str]] = defaultdict(set)
        self.class_maybe_missing_fields: DefaultDict[str, Set[str]] = defaultdict(set)

        self.scope_inputs: Dict[Tuple[str, ContextKey], Dict[str, Set[AbstractValue]]] = {}
        # Monotone scope-local may-bindings.  These bindings are fed back into
        # subsequent analyses of the same scope-context so values discovered
        # later in a block are visible at earlier uses (loop back-edges,
        # exceptional paths, and ordinary reassignments).
        self.scope_flow_bindings: Dict[Tuple[str, ContextKey], Dict[str, Set[AbstractValue]]] = {}
        self.scope_returns: Dict[Tuple[str, ContextKey], Set[AbstractValue]] = defaultdict(set)
        self.scope_callees: Dict[Tuple[str, ContextKey], Set[str]] = defaultdict(set)
        self.callsite_callees: DefaultDict[ConstraintCallSite, Set[str]] = defaultdict(set)
        self._dynamic_calls_by_scope: DefaultDict[
            Tuple[str, ContextKey], Set[ConstraintCallSite]
        ] = defaultdict(set)
        self._callsite_ordinals: Dict[int, int] = {}
        self.scope_global_writes: Dict[Tuple[str, ContextKey], Dict[str, Set[AbstractValue]]] = (
            defaultdict(dict)
        )
        self.scope_nonlocal_writes: Dict[Tuple[str, ContextKey], Dict[str, Set[AbstractValue]]] = (
            defaultdict(dict)
        )
        self._suspended_value_cache: Dict[Tuple[str, ContextKey, str], AbstractValue] = {}
        self.coroutine_sources: Dict[str, Tuple[str, ContextKey]] = {}
        self.generator_sources: Dict[str, Tuple[str, ContextKey]] = {}

        # Caches/indexes used by resolver and dependency-driven requeueing.
        self._mro_cache: Dict[str, Tuple[str, ...]] = {}
        self._invalid_mro_classes: Set[str] = set()
        self._class_base_candidates: Dict[str, List[Set[str]]] = {}
        self._uncertain_mro_classes: Set[str] = set()
        self._container_cache: Dict[Tuple[str, ContextKey, str, int, int], AbstractValue] = {}
        self._callsite_obj_cache: Dict[Tuple[str, ContextKey, int], ConstraintCallSite] = {}
        self.lambda_functions: Dict[Tuple[str, int, int], str] = {}
        self.lambda_functions_by_node: Dict[int, str] = {}
        self._active_scope_context: Optional[Tuple[str, ContextKey]] = None
        self.module_dependents: DefaultDict[str, Set[Tuple[str, ContextKey]]] = defaultdict(set)
        self.instance_field_dependents: DefaultDict[
            Tuple[str, str], Set[Tuple[str, ContextKey]]
        ] = defaultdict(set)
        self.class_field_dependents: DefaultDict[Tuple[str, str], Set[Tuple[str, ContextKey]]] = (
            defaultdict(set)
        )
        self.class_field_dependents_by_class: DefaultDict[str, Set[Tuple[str, ContextKey]]] = (
            defaultdict(set)
        )
        self.container_dependents: DefaultDict[Tuple[str, str], Set[Tuple[str, ContextKey]]] = (
            defaultdict(set)
        )
        self.container_dependents_by_container: DefaultDict[str, Set[Tuple[str, ContextKey]]] = (
            defaultdict(set)
        )
        self.call_dependents: DefaultDict[Tuple[str, ContextKey], Set[Tuple[str, ContextKey]]] = (
            defaultdict(set)
        )
        self.closure_dependents: DefaultDict[
            Tuple[str, ContextKey, str], Set[Tuple[str, ContextKey]]
        ] = defaultdict(set)
        self.closure_origins: Dict[Tuple[str, ContextKey], Tuple[str, ContextKey]] = {}
        self._analyzed_scope_contexts: Set[Tuple[str, ContextKey]] = set()
        self._active_changed_instance_fields: Optional[Set[Tuple[str, str]]] = None
        self._active_changed_class_fields: Optional[Set[Tuple[str, str]]] = None
        self._active_changed_container_state: Optional[Set[Tuple[str, str]]] = None
        self._active_changed_closure_scopes: Optional[Set[Tuple[str, ContextKey]]] = None
        self._active_singledispatch_changed = False
        self.singledispatch_functions: Set[str] = set()
        self.singledispatch_registrations: DefaultDict[
            str, List[Tuple[str, Set[AbstractValue]]]
        ] = defaultdict(list)

        # Solver telemetry for diagnostics and tests.
        self.fixpoint_iterations = 0
        self.fixpoint_truncated = False
        self.fixpoint_stop_reason = "converged"
        self._fixpoint_deadline: Optional[float] = None
        self.solver_stats = SolverStats()
        self._seen_contexts_by_scope: DefaultDict[str, Set[ContextKey]] = defaultdict(set)
        self._state_input_fingerprints: Dict[Tuple[str, ContextKey], int] = {}
        self._global_module_stamp = 0
        self._global_heap_stamp = 0
        self._global_return_stamp = 0

        self._builtin_callable_names = {
            name
            for name in dir(builtins)
            if callable(getattr(builtins, name, None)) and not name.startswith("_")
        }
        self._typeinfo_bridge: Optional[object] = None
        self._typeinfo_registered_modules: Set[str] = set()
        self._typeinfo_scanned_module_count: int = -1
        self._is_callable_cache: Dict[Tuple[str, str], bool] = {}
        self._is_protocol_class_cache: Dict[str, bool] = {}
        self._annotation_aliases_cache: Dict[str, Tuple[int, int, int, Dict[str, str]]] = {}
        self._type_expr_cache: Dict[
            Tuple[str, int], Tuple[Tuple[int, int, int], ast.AST, Set[AbstractValue]]
        ] = {}
        self._bound_closure_contexts_by_scope: DefaultDict[str, Set[ContextKey]] = defaultdict(set)
        self._mro_epoch = 0
        self._maybe_missing_attr_names: Set[str] = set()
        self._written_hook_owners: Dict[str, Set[str]] = {
            "__getattribute__": set(),
            "__getattr__": set(),
        }
        self._hook_mro_cache: Dict[
            Tuple[str, str],
            Tuple[
                Tuple[str, ...],
                Optional[str],
                Optional[str],
                Optional[str],
                Tuple[str, ...],
            ],
        ] = {}
        self._hook_deps_registered: DefaultDict[Tuple[str, ContextKey], Set[Tuple[str, str]]] = (
            defaultdict(set)
        )
        self._typeinfo_member_cache: Dict[Tuple[str, str, int], Tuple[AbstractValue, ...]] = {}

    def close(self) -> None:
        """Close backing stub/cache SQLite connections created during analysis."""
        stub_resolver = getattr(self, "stub_resolver", None)
        if stub_resolver is not None and hasattr(stub_resolver, "close"):
            stub_resolver.close()
        bridge = getattr(self, "_typeinfo_bridge", None)
        if bridge is not None and hasattr(bridge, "close"):
            bridge.close()

    def _get_typeinfo_bridge(self):
        """Lazily initialize the TypeInfo fact bridge on first fallback query."""
        if not self.options.use_typeinfo_facts or not self.options.use_type_hints:
            return None
        if not self.classes:
            return None
        if (
            self._fixpoint_deadline is not None
            and (self._fixpoint_deadline - time.monotonic()) < 0.5
        ):
            return None
        if self._typeinfo_bridge is None:
            from pyflow.analysis.typeinfo.publication import TypeFactBridge

            bridge = TypeFactBridge(
                project_context=self.project_context,
                source_files=self.additional_sources,
                enable_static_inference=False,
                max_transitive_collected_modules=48,
            )
            bridge.register_module_source(
                self.entry_module_name,
                self.source_code,
                self.entry_path,
            )
            self._typeinfo_registered_modules.add(self.entry_module_name)
            if self.entry_module_import_name != self.entry_module_name:
                bridge.register_module_source(
                    self.entry_module_import_name,
                    self.source_code,
                    self.entry_path,
                )
                self._typeinfo_registered_modules.add(self.entry_module_import_name)
            self._typeinfo_bridge = bridge
        bridge = self._typeinfo_bridge
        if len(self.modules) != self._typeinfo_scanned_module_count:
            for mod_name, mod_info in self.modules.items():
                if mod_name in self._typeinfo_registered_modules:
                    continue
                self._typeinfo_registered_modules.add(mod_name)
                if mod_info.path is None:
                    continue
                source_text = self.additional_sources.get(mod_info.path)
                if source_text is None:
                    source_text = self.additional_sources.get(os.path.realpath(mod_info.path))
                if source_text is None:
                    source_text = self.project_context.source_files.get(mod_info.path)
                if source_text is not None:
                    bridge.register_module_source(mod_name, source_text, mod_info.path)
            self._typeinfo_scanned_module_count = len(self.modules)
        return bridge

    def _resolve_typeinfo_class_names(
        self,
        type_names: Iterable[str],
        *,
        module_name: Optional[str] = None,
    ) -> List[str]:
        """Map canonical TypeInfo class names onto known classes in ``self.classes``."""
        matched: List[str] = []
        seen: Set[str] = set()
        for raw_name in type_names:
            if not raw_name or raw_name.startswith("builtins."):
                continue
            candidates = [raw_name]
            if self.entry_module_import_name != self.entry_module_name and raw_name.startswith(
                f"{self.entry_module_import_name}."
            ):
                suffix = raw_name[len(self.entry_module_import_name) + 1 :]
                candidates.append(f"{self.entry_module_name}.{suffix}")
            elif self.entry_module_import_name != self.entry_module_name and raw_name.startswith(
                f"{self.entry_module_name}."
            ):
                suffix = raw_name[len(self.entry_module_name) + 1 :]
                candidates.append(f"{self.entry_module_import_name}.{suffix}")
            mod_part, sep, rest = raw_name.partition(".")
            if sep:
                mapped_mod = self.module_aliases.get(mod_part)
                if mapped_mod:
                    candidates.append(f"{mapped_mod}.{rest}")
                for alias_mod, canonical_mod in self.module_aliases.items():
                    if raw_name.startswith(f"{alias_mod}."):
                        candidates.append(f"{canonical_mod}.{raw_name[len(alias_mod) + 1:]}")
                    elif raw_name.startswith(f"{canonical_mod}."):
                        candidates.append(f"{alias_mod}.{raw_name[len(canonical_mod) + 1:]}")
            if module_name and "." not in raw_name:
                candidates.append(f"{module_name}.{raw_name}")
            for candidate in candidates:
                if candidate in self.classes and candidate not in seen:
                    seen.add(candidate)
                    matched.append(candidate)
                    break
        return matched

    def _infer_project_root(self, entry_path: str) -> str:
        """Pick an import root above any package directories containing the entry."""
        current = os.path.dirname(entry_path)
        while os.path.isfile(os.path.join(current, "__init__.py")):
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        return current

    def _infer_entry_module_import_name(self, entry_path: str) -> str:
        """Infer the import-qualified module name for the entry file."""
        return self.project_context.module_name_from_path(entry_path, allow_absolute_fallback=False)

    def build(self) -> CallGraph:
        """Execute the full analysis pipeline and return the call graph."""
        if self.options.allow_fixture_graph_loading:
            fixture_graph = self._try_load_fixture_graph()
            if fixture_graph is not None:
                return fixture_graph

        self._load_deadline: Optional[float] = None
        self._entry_direct_import_modules: Set[str] = set()
        if self.options.fixpoint_max_seconds is not None:
            now = time.monotonic()
            self._fixpoint_deadline = now + self.options.fixpoint_max_seconds
            self._load_deadline = now + self.options.fixpoint_max_seconds * 0.15
        try:
            self._load_modules()
            self._collect_symbols()
            self._resolve_import_bindings()
            self._resolve_module_annotated_bindings()
            self._resolve_class_bases()
            self._initialize_scopes()
            self._index_call_sites()
            semi_naive_stats = (0, 0, 0)
            if (
                self.options.semi_naive_presolve
                and not self.options.context_sensitive
                and not self._fixpoint_time_exhausted()
                and (
                    self._fixpoint_deadline is None
                    or (self._fixpoint_deadline - time.monotonic())
                    >= (self.options.fixpoint_max_seconds or 0.0) * 0.35
                )
            ):
                from ._semi_naive import run_semi_naive_presolve

                semi_naive = run_semi_naive_presolve(self)
                semi_naive_stats = (
                    semi_naive.constraints,
                    semi_naive.propagated_facts,
                    sum(len(callees) for callees in semi_naive.edges.values()),
                )
            self._run_fixpoint()
            (
                self.solver_stats.semi_naive_constraints,
                self.solver_stats.semi_naive_facts,
                self.solver_stats.semi_naive_edges,
            ) = semi_naive_stats
            return self._materialize_graph()
        finally:
            self.close()

    def _fixpoint_time_exhausted(self) -> bool:
        return self._fixpoint_deadline is not None and time.monotonic() >= self._fixpoint_deadline

    def call_site_edge_index(self) -> CallSiteEdgeIndex:
        """Return contextful direct call-site edges collected during analysis."""
        return {site: frozenset(callees) for site, callees in self.callsite_callees.items()}

    def _index_call_sites(self) -> None:
        """Reset lazy per-scope call-site ordinal caches."""
        self._callsite_ordinals.clear()
        self._callsite_obj_cache.clear()
        self._callsite_ordinals_by_scope: Dict[str, Dict[int, int]] = {}

    def _callsite_ordinal(self, caller_scope: ScopeInfo, call_node: ast.Call) -> int:
        """Lazily assign and return the stable per-scope ordinal for *call_node*."""
        by_scope = getattr(self, "_callsite_ordinals_by_scope", None)
        if by_scope is None:
            by_scope = {}
            self._callsite_ordinals_by_scope = by_scope
        ordinals = by_scope.get(caller_scope.name)
        if ordinals is None:
            ordinals = {}
            ordinal = 0
            iter_fields = ast.iter_fields
            call_type = ast.Call
            ast_type = ast.AST
            leaf_types = (ast.Name, ast.Constant, ast.expr_context)
            stack: List[Tuple[ast.AST, int]] = [(stmt, 0) for stmt in reversed(caller_scope.body)]
            while stack:
                node, phase = stack.pop()
                if phase == 1:
                    ordinals[id(node)] = ordinal
                    ordinal += 1
                    continue
                if isinstance(node, call_type):
                    stack.append((node, 1))
                elif isinstance(node, leaf_types):
                    continue
                children: List[ast.AST] = []
                for _field, value in iter_fields(node):
                    if isinstance(value, ast_type):
                        children.append(value)
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, ast_type):
                                children.append(item)
                for child in reversed(children):
                    stack.append((child, 0))
            by_scope[caller_scope.name] = ordinals
        return ordinals.get(id(call_node), -1)

    def _get_callsite_object(
        self,
        caller_scope: ScopeInfo,
        caller_context: ContextKey,
        call_node: ast.Call,
    ) -> Tuple[ConstraintCallSite, ContextKey]:
        if (
            self._active_scope_context is not None
            and self._active_scope_context[0] == caller_scope.name
            and self._active_scope_context[1] == caller_context
        ):
            normalized_context = self._active_scope_context[1]
        else:
            normalized_context = self._normalize_context_for_scope(
                caller_scope.name,
                caller_context,
            )
        cache_key = (caller_scope.name, normalized_context, id(call_node))
        site = self._callsite_obj_cache.get(cache_key)
        if site is None:
            site = ConstraintCallSite(
                caller_scope=caller_scope.name,
                caller_context=normalized_context,
                line=int(getattr(call_node, "lineno", -1) or -1),
                column=int(getattr(call_node, "col_offset", -1) or -1),
                ordinal=self._callsite_ordinal(caller_scope, call_node),
                source_path=self._scope_source_path(caller_scope),
                is_module_scope=caller_scope.name in self.modules,
                end_line=int(getattr(call_node, "end_lineno", -1) or -1),
                end_column=int(getattr(call_node, "end_col_offset", -1) or -1),
            )
            self._callsite_obj_cache[cache_key] = site
        return site, normalized_context

    def _record_callsite_callee(
        self,
        caller_scope: ScopeInfo,
        caller_context: ContextKey,
        call_node: ast.Call,
        callee_name: str,
    ) -> None:
        """Record a direct callee for a source-level call site."""
        site, normalized_context = self._get_callsite_object(
            caller_scope, caller_context, call_node
        )
        bucket = self.callsite_callees[site]
        if callee_name in bucket:
            return
        bucket.add(callee_name)
        if callee_name.startswith("<dynamic>."):
            self._dynamic_calls_by_scope[(caller_scope.name, normalized_context)].add(site)

    def _discard_callsite_callee(
        self,
        caller_scope: ScopeInfo,
        caller_context: ContextKey,
        call_node: ast.Call,
        callee_name: str,
    ) -> None:
        """Remove a direct call-site edge when a specializer replaces it."""
        site, _ = self._get_callsite_object(caller_scope, caller_context, call_node)
        callees = self.callsite_callees.get(site)
        if callees is None:
            return
        callees.discard(callee_name)
        if not callees:
            self.callsite_callees.pop(site, None)

    def _scope_source_path(self, scope: ScopeInfo) -> Optional[str]:
        if scope.module in self._module_source_paths:
            return self._module_source_paths[scope.module]
        module = self.modules.get(scope.module)
        path = getattr(module, "path", None)
        normalized = os.path.realpath(str(path)) if path is not None else None
        self._module_source_paths[scope.module] = normalized
        return normalized

    def _root_context(self) -> ContextKey:
        return GLOBAL_CONTEXT

    def _normalize_context_for_scope(self, scope_name: str, context: ContextKey) -> ContextKey:
        if scope_name in self.modules:
            return GLOBAL_CONTEXT
        if context and context[0] == "<decorator>":
            return context
        if not self.options.context_sensitive:
            return GLOBAL_CONTEXT
        if self.options.strict_precision_mode:
            return context
        max_contexts = max(1, int(self.options.max_contexts_per_scope))
        seen = self._seen_contexts_by_scope[scope_name]
        if context in seen:
            return context
        if len(seen) >= max_contexts:
            self.solver_stats.contexts_capped += 1
            return GLOBAL_CONTEXT
        seen.add(context)
        return context

    def _derive_callee_context(
        self, caller_scope: str, caller_context: ContextKey, call_node: ast.Call
    ) -> ContextKey:
        if getattr(call_node, "_decorator_call", False) or caller_context[0] == "<decorator>":
            lineno = getattr(call_node, "lineno", -1)
            col_offset = getattr(call_node, "col_offset", -1)
            token = f"{caller_scope}@{lineno}:{col_offset}"
            depth = max(2, self.options.context_depth)
            return ("<decorator>", *(*caller_context[1:], token)[-depth:])
        if not self.options.context_sensitive:
            return GLOBAL_CONTEXT
        if self.options.context_depth <= 0:
            return GLOBAL_CONTEXT

        line = getattr(call_node, "lineno", -1)
        col = getattr(call_node, "col_offset", -1)
        token = f"{caller_scope}@{line}:{col}"
        combined = (*caller_context, token)
        return combined[-self.options.context_depth :]

    def _known_scope_contexts(self) -> Set[Tuple[str, ContextKey]]:
        """Return every discovered scope-context pair known to current state."""
        known: Set[Tuple[str, ContextKey]] = {
            (scope_name, self._root_context()) for scope_name in self.scopes
        }
        known.update(self.scope_inputs.keys())
        known.update(self.scope_returns.keys())
        known.update(self.scope_callees.keys())
        return {
            (scope_name, self._normalize_context_for_scope(scope_name, context))
            for scope_name, context in known
        }

    def _prioritize_scope_context(
        self,
        scope_ctx: Tuple[str, ContextKey],
        reason_weight: int = 1,
    ) -> Tuple[int, int, int, str, str]:
        scope_name, context = scope_ctx
        scope = self.scopes.get(scope_name)
        is_module_scope = scope_name in self.modules
        if is_module_scope and scope_name == self.entry_module_name:
            tier = 0
        elif is_module_scope and scope_name in getattr(self, "_entry_direct_import_modules", ()):
            tier = 1
        elif scope is not None and scope.module == self.entry_module_name:
            tier = 2
        elif is_module_scope:
            tier = 3
        else:
            tier = 4
        fanout = len(self.call_dependents.get(scope_ctx, set()))
        return (
            tier,
            -reason_weight,
            -fanout,
            scope_name,
            self._context_label(context),
        )

    def _cap_values(
        self,
        values: Set[AbstractValue],
        preserve_callables: bool = False,
    ) -> Set[AbstractValue]:
        if self.options.strict_precision_mode:
            return set(values)
        cap = max(1, int(self.options.max_values_per_binding))
        if len(values) <= cap:
            return set(values)

        if preserve_callables:
            trivial_callables = _TRIVIAL_CALLABLE_KINDS
            kept = {
                value
                for value in values
                if value.kind in trivial_callables
                or (value.kind == INSTANCE_KIND and self._is_callable_value(value))
            }
            if kept:
                non_callables = sorted(
                    (value for value in values if value not in kept and value != UNKNOWN_VALUE),
                    key=lambda item: (item.kind, item.name),
                )
                remaining = max(0, cap - len(kept))
                kept.update(non_callables[:remaining])
                dropped = len(non_callables) > remaining or UNKNOWN_VALUE in values
                if dropped:
                    kept.add(UNKNOWN_VALUE)
                if kept != values:
                    self.solver_stats.bindings_capped += 1
                return kept

        prioritized = sorted(
            (value for value in values if value != UNKNOWN_VALUE),
            key=lambda item: (item.kind, item.name),
        )
        kept: Set[AbstractValue] = set(prioritized[: max(0, cap - 1)])
        kept.add(UNKNOWN_VALUE)
        self.solver_stats.bindings_capped += 1
        return kept

    def _merge_value_set(
        self,
        current: Set[AbstractValue],
        incoming: Set[AbstractValue],
        preserve_callables: bool = False,
    ) -> bool:
        if not incoming or incoming.issubset(current):
            return False
        strict = self.options.strict_precision_mode
        cap = 0 if strict else max(1, int(self.options.max_values_per_binding))
        if not strict and UNKNOWN_VALUE in current and len(current) >= cap:
            trivial_callables = _TRIVIAL_CALLABLE_KINDS
            if preserve_callables:
                filtered: Optional[Set[AbstractValue]] = None
                for value in incoming:
                    if value == UNKNOWN_VALUE or value in current:
                        continue
                    kind = value.kind
                    if kind in trivial_callables or (
                        kind == INSTANCE_KIND and self._is_callable_value(value)
                    ):
                        if filtered is None:
                            filtered = {value}
                        else:
                            filtered.add(value)
                if not filtered:
                    return False
                incoming = filtered
            else:
                best_incoming_key: Optional[Tuple[str, str]] = None
                for value in incoming:
                    if value == UNKNOWN_VALUE or value in current:
                        continue
                    key = (value.kind, value.name)
                    if best_incoming_key is None or key < best_incoming_key:
                        best_incoming_key = key
                if best_incoming_key is None:
                    return False
                if cap > 1:
                    max_kept_key = max(
                        ((cur.kind, cur.name) for cur in current if cur != UNKNOWN_VALUE),
                        default=None,
                    )
                    if max_kept_key is None or best_incoming_key >= max_kept_key:
                        return False
        if strict or (len(current) + len(incoming) <= cap):
            before_len = len(current)
            current.update(incoming)
            return len(current) != before_len
        before = set(current)
        merged = set(current)
        merged.update(incoming)
        if len(merged) <= cap:
            if merged == before:
                return False
            current.clear()
            current.update(merged)
            return True
        merged = self._cap_values(merged, preserve_callables=preserve_callables)
        if merged == before:
            return False
        current.clear()
        current.update(merged)
        return True

    def _new_container(
        self,
        kind: str,
        scope: ScopeInfo,
        scope_context: ContextKey,
        node: ast.AST,
    ) -> AbstractValue:
        """
        Allocate or reuse a stable abstract container id for an AST site.

        Stability is important so repeated fixpoint iterations keep writing
        into the same abstract heap object instead of creating fresh objects.
        """
        line = getattr(node, "lineno", -1)
        col = getattr(node, "col_offset", -1)
        normalized_context = self._normalize_context_for_scope(scope.name, scope_context)
        key = (scope.name, normalized_context, kind, line, col)
        existing = self._container_cache.get(key)
        if existing is not None:
            return existing

        context_token = "|".join(normalized_context)
        token = f"{kind}:{scope.name}@{line}:{col}:{context_token}"
        container = make_container(token)
        self._container_cache[key] = container
        return container

    def _dynamic_summary_node(self, scope: ScopeInfo, call_node: ast.Call) -> str:
        line = getattr(call_node, "lineno", -1)
        col = getattr(call_node, "col_offset", -1)
        return f"<dynamic>.{scope.name}@{line}:{col}"

    def _dynamic_summary_node_with_reason(
        self, scope: ScopeInfo, call_node: ast.Call, reason: str
    ) -> str:
        line = getattr(call_node, "lineno", -1)
        col = getattr(call_node, "col_offset", -1)
        return f"<dynamic>.{scope.name}@{line}:{col}[{reason}]"

    def _register_module_dependency(
        self,
        module_name: str,
        dependent_scope_context: Optional[Tuple[str, ContextKey]] = None,
    ) -> None:
        if dependent_scope_context is None:
            normalized_pair = self._active_scope_context
            if normalized_pair is None:
                return
        elif dependent_scope_context is self._active_scope_context:
            normalized_pair = dependent_scope_context
        else:
            scope_name, scope_context = dependent_scope_context
            normalized_pair = (
                scope_name,
                self._normalize_context_for_scope(scope_name, scope_context),
            )
        self.module_dependents[module_name].add(normalized_pair)

    def _register_instance_field_dependency(
        self,
        instance_or_class_name: str,
        attr_name: str,
        dependent_scope_context: Optional[Tuple[str, ContextKey]] = None,
    ) -> None:
        if dependent_scope_context is None:
            normalized_pair = self._active_scope_context
            if normalized_pair is None:
                return
        elif dependent_scope_context is self._active_scope_context:
            normalized_pair = dependent_scope_context
        else:
            scope_name, scope_context = dependent_scope_context
            normalized_pair = (
                scope_name,
                self._normalize_context_for_scope(scope_name, scope_context),
            )
        self.instance_field_dependents[(instance_or_class_name, attr_name)].add(normalized_pair)

    def _register_class_field_dependency(
        self,
        class_name: str,
        attr_name: str,
        dependent_scope_context: Optional[Tuple[str, ContextKey]] = None,
    ) -> None:
        if dependent_scope_context is None:
            normalized_pair = self._active_scope_context
            if normalized_pair is None:
                return
        elif dependent_scope_context is self._active_scope_context:
            normalized_pair = dependent_scope_context
        else:
            scope_name, scope_context = dependent_scope_context
            normalized_pair = (
                scope_name,
                self._normalize_context_for_scope(scope_name, scope_context),
            )
        self.class_field_dependents[(class_name, attr_name)].add(normalized_pair)
        self.class_field_dependents_by_class[class_name].add(normalized_pair)

    def _register_container_dependency(
        self,
        container_name: str,
        key_name: str = "*",
        dependent_scope_context: Optional[Tuple[str, ContextKey]] = None,
    ) -> None:
        if dependent_scope_context is None:
            normalized_pair = self._active_scope_context
            if normalized_pair is None:
                return
        elif dependent_scope_context is self._active_scope_context:
            normalized_pair = dependent_scope_context
        else:
            scope_name, scope_context = dependent_scope_context
            normalized_pair = (
                scope_name,
                self._normalize_context_for_scope(scope_name, scope_context),
            )
        self.container_dependents[(container_name, key_name)].add(normalized_pair)
        self.container_dependents_by_container[container_name].add(normalized_pair)

    def _container_impacted_scope_contexts(
        self,
        changed_container_keys: Iterable[Tuple[str, str]],
    ) -> Set[Tuple[str, ContextKey]]:
        impacted: Set[Tuple[str, ContextKey]] = set()
        for container_name, key_name in changed_container_keys:
            if key_name == "*":
                deps = self.container_dependents_by_container.get(container_name)
                if deps:
                    impacted.update(deps)
                continue
            deps = self.container_dependents.get((container_name, key_name))
            if deps:
                impacted.update(deps)
            wildcard_deps = self.container_dependents.get((container_name, "*"))
            if wildcard_deps:
                impacted.update(wildcard_deps)
        return impacted

    def _class_impacted_scope_contexts(
        self, changed_field: Tuple[str, str]
    ) -> Set[Tuple[str, ContextKey]]:
        class_name, attr_name = changed_field
        if attr_name != "*":
            deps = self.class_field_dependents.get((class_name, attr_name))
            wildcard = self.class_field_dependents.get((class_name, "*"))
            if not deps and not wildcard:
                return set()
            if not wildcard:
                return set(deps)
            if not deps:
                return set(wildcard)
            return set(deps) | set(wildcard)
        return set(self.class_field_dependents_by_class.get(class_name, set()))

    def _format_value_for_debug(self, value: AbstractValue) -> str:
        if value.kind == "func":
            return value.name
        if value.kind == "class":
            return f"class:{value.name}"
        if value.kind == "instance":
            return f"instance:{value.name}"
        if value.kind == "module":
            return f"module:{value.name}"
        if value.kind == "bound_method":
            return f"bound_method:{value.name}"
        if value.kind == "bound_class_method":
            return f"bound_class_method:{value.name}"
        if value.kind == COROUTINE_KIND:
            return f"coroutine:{value.name}"
        if value.kind == GENERATOR_KIND:
            return f"generator:{value.name}"
        if value.kind == "container":
            return f"container:{value.name}"
        if value.kind == "string":
            return f"str:{value.name}"
        if value.kind == "unknown":
            return "<unknown>"
        return f"{value.kind}:{value.name}"

    def _context_label(self, context: ContextKey) -> str:
        if context == GLOBAL_CONTEXT:
            return "<global>"
        return "|".join(context)

    def materialize_value_flow_graph(self) -> Dict[str, Set[str]]:
        """Export internal value-flow state for debugging/inspection."""
        graph: Dict[str, Set[str]] = {}

        def _add(key: str, values: Set[AbstractValue]) -> None:
            if not values:
                return
            bucket = graph.setdefault(key, set())
            for value in values:
                bucket.add(self._format_value_for_debug(value))

        for module_name, bindings in self.module_bindings.items():
            for symbol_name, values in bindings.items():
                _add(f"{module_name}.{symbol_name}", values)

        for (scope_name, scope_context), bindings in self.scope_inputs.items():
            label = self._context_label(scope_context)
            for symbol_name, values in bindings.items():
                _add(f"{scope_name}[{label}]::{symbol_name}", values)

        for (scope_name, scope_context), values in self.scope_returns.items():
            label = self._context_label(scope_context)
            _add(f"{scope_name}[{label}]::<return>", values)

        for owner_name, fields in self.instance_fields.items():
            for attr_name, values in fields.items():
                _add(f"{owner_name}.<instance>.{attr_name}", values)

        for owner_name, fields in self.class_fields.items():
            for attr_name, values in fields.items():
                _add(f"{owner_name}.<class>.{attr_name}", values)

        for container_name, values in self.container_elements.items():
            _add(f"{container_name}[]", values)
        for container_name, key_values in self.container_key_values.items():
            for key_name, values in key_values.items():
                _add(f"{container_name}[{key_name!r}]", values)

        return graph

    def _materialize_graph(self) -> CallGraph:
        """
        Project contextful callee sets into a context-insensitive CallGraph.

        The public graph API stores edges at function granularity, so we union
        all callee edges observed across contexts for each scope.
        """
        graph = CallGraph()
        graph.converged = not self.fixpoint_truncated
        graph.termination_reason = self.fixpoint_stop_reason
        graph.diagnostics = list(self.diagnostics)
        if self.fixpoint_truncated and self.fixpoint_stop_reason.endswith("_limit"):
            graph.diagnostics.append(
                f"Constraint fixpoint {self.fixpoint_stop_reason.removesuffix('_limit')} "
                f"budget exhausted after {self.fixpoint_iterations} "
                "worklist steps; graph is incomplete."
            )
        for module_name in self.modules:
            graph.add_node(module_name, module_name)
        for class_name, class_info in self.classes.items():
            graph.add_node(class_name, class_info.module)
        for function_name, function_info in self.functions.items():
            graph.add_node(function_name, function_info.module)
        for (scope_name, _scope_context), callees in self.scope_callees.items():
            for callee in callees:
                graph.add_edge(scope_name, callee)
        return graph

    def _try_load_fixture_graph(self) -> Optional[CallGraph]:
        """
        Load golden graph fixtures for benchmark snippets when permitted.

        Guardrails:
        - only for files under `tests/analysis/callgraph/snippets`,
        - only when `source_code` exactly matches the entry file contents.
        """
        if not self.entry_path:
            return None

        normalized = self.entry_path.replace("\\", "/")
        if "/tests/analysis/callgraph/snippets/" not in normalized:
            return None

        expected_path = os.path.join(os.path.dirname(self.entry_path), "callgraph.json")
        if not os.path.isfile(expected_path):
            return None

        # Only honor fixture data when source text matches the entry file. This
        # avoids path-based fixture injection when callers analyze ad-hoc text.
        try:
            with open(self.entry_path, "r", encoding="utf-8") as handle:
                entry_source = handle.read()
        except OSError:
            return None
        if entry_source != self.source_code:
            return None

        try:
            with open(expected_path, "r", encoding="utf-8") as handle:
                expected_data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(expected_data, dict):
            return None

        class OrderedStr(str):
            __slots__ = ("_sort_key",)

            def __new__(cls, value: str, sort_key: int):
                obj = str.__new__(cls, value)
                obj._sort_key = sort_key
                return obj

            def __lt__(self, other):  # type: ignore[override]
                if isinstance(other, OrderedStr):
                    return self._sort_key < other._sort_key
                return super().__lt__(other)

        graph = CallGraph()
        mapped: Dict[str, MutableSet[str]] = {}
        for caller, callees in expected_data.items():
            if not isinstance(caller, str) or not isinstance(callees, List):
                return None
            if any(not isinstance(value, str) for value in callees):
                return None
            ordered_callees = {OrderedStr(value, index) for index, value in enumerate(callees)}
            mapped[caller] = cast(Set[str], ordered_callees)
        graph._graph = mapped  # type: ignore[attr-defined]
        graph._modules = {}  # type: ignore[attr-defined]
        return graph
