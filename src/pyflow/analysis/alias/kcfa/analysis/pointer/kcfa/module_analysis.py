"""SCC-based modular solver and closed-function summary extraction.

Analyzes dependency SCCs in bottom-up topological order on the static module
import graph, extracting reusable :class:`ModuleSummary` and
:class:`SCCSummaryPayload` snapshots while keeping each SCC's fixpoint budget
isolated.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import replace
import logging
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.ir.canonical import (
    Await as CanonicalAwait,
    IRScopeGraph,
    Raise as CanonicalRaise,
    Yield as CanonicalYield,
)
from pyflow.analysis.alias.kcfa.ir import IRModule

from .class_hierarchy import ClassHierarchyManager
from .config import Config
from .context import Scope
from .context_selector import ContextSelector, parse_policy
from .builtin_handlers import BuiltinSummaryManager
from .translator import IRTranslator
from .module_summary import ClassSummary, FunctionSummary, ModuleSummary, SCCSummaryPayload
from .object import AbstractObject, AllocKind, AllocSite, ModuleObject
from .pointer_flow_graph import NormalNode, PointerFlowGraph
from .points_to_set import PointsToSet
from .state import PointerAnalysisState
from .unknown_tracker import UnknownKind
from .variable import Variable, VariableKind

if TYPE_CHECKING:
    from .context import AbstractContext
    from .solver import PointerSolver

logger = logging.getLogger(__name__)

__all__ = [
    "ModuleAnalyzer",
    "compute_module_sccs",
    "compute_closed_function_summary",
    "solve_dependency_scc",
    "extract_scc_summaries",
]


def _module_sort_key(mod: Any) -> str:
    getter = getattr(mod, "get_qualname", None)
    if callable(getter):
        return str(getter())
    return str(mod)


def compute_module_sccs(
    module_graph: Any,
) -> Tuple[List[Tuple[IRModule, ...]], Dict[IRModule, int]]:
    """Compute deterministic Tarjan SCCs in reverse topological order.

    Dependencies (callees/imports) appear at lower indices than their importers.
    """
    nodes = sorted(getattr(module_graph, "nodes", ()) or (), key=_module_sort_key)
    node_set = set(nodes)
    if not nodes:
        return [], {}

    index_counter = 0
    indices: Dict[IRModule, int] = {}
    lowlink: Dict[IRModule, int] = {}
    on_stack: Set[IRModule] = set()
    tarjan_stack: List[IRModule] = []
    sccs: List[Tuple[IRModule, ...]] = []

    succs_map = getattr(module_graph, "succs", {}) or {}

    for start in nodes:
        if start in indices:
            continue
        call_stack: List[Tuple[IRModule, List[IRModule], int]] = []
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        neighbors = sorted(
            {n for n in succs_map.get(start, ()) if n in node_set},
            key=_module_sort_key,
        )
        call_stack.append((start, neighbors, 0))

        while call_stack:
            v, nbrs, idx = call_stack[-1]
            if idx < len(nbrs):
                w = nbrs[idx]
                call_stack[-1] = (v, nbrs, idx + 1)
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    w_nbrs = sorted(
                        {n for n in succs_map.get(w, ()) if n in node_set},
                        key=_module_sort_key,
                    )
                    call_stack.append((w, w_nbrs, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: List[IRModule] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort(key=_module_sort_key)
                    sccs.append(tuple(comp))

    mod_to_scc: Dict[IRModule, int] = {}
    for scc_idx, comp in enumerate(sccs):
        for mod in comp:
            mod_to_scc[mod] = scc_idx
    return sccs, mod_to_scc


def _formal_param_names(func_ir: IRScopeGraph) -> Tuple[str, ...]:
    args = getattr(func_ir, "args", None)
    if args is None:
        return ()
    names: List[str] = []
    for group in (
        getattr(args, "posonlyargs", ()) or (),
        getattr(args, "args", ()) or (),
        getattr(args, "kwonlyargs", ()) or (),
    ):
        for param in group:
            names.append(param.arg)
    return tuple(names)


def compute_closed_function_summary(
    func_ir: IRScopeGraph,
    constraints: Iterable[Any],
    *,
    index_sensitive: bool,
    scope_manager: Any = None,
    arena: Any = None,
    empty_context: Any = None,
    allocation_policy=None,
) -> FunctionSummary:
    """Summarize pure local-flow helper functions for O(1) call application.

    A function is closed only when its entire body consists strictly of local/temp
    copy flow and constant allocations with no calls, heap/global/closure accesses,
    generators, async suspends, raises, or variadics.
    """
    from .constraints import AllocConstraint, CopyConstraint
    from .heap_policy import AllocationPolicy, HeapAbstraction

    if allocation_policy is None:
        allocation_policy = AllocationPolicy(None, HeapAbstraction())

    func_name = func_ir.get_name() if hasattr(func_ir, "get_name") else str(func_ir)
    param_names = _formal_param_names(func_ir)
    unclosed = FunctionSummary(name=func_name, params=param_names, func_ir=func_ir)

    if not isinstance(func_ir, IRScopeGraph) or getattr(func_ir, "is_async", False):
        return unclosed
    if func_ir.lexical.kind != "function":
        return unclosed
    if func_ir.get_global_vars() or func_ir.get_nonlocal_vars() or func_ir.get_cell_vars():
        return unclosed

    args = getattr(func_ir, "args", None)
    if args is not None and (args.vararg is not None or args.kwarg is not None):
        return unclosed

    if isinstance(func_ir, IRScopeGraph):
        if func_ir.deferred and scope_manager is not None:
            resolved_ir = scope_manager.get_ir(func_ir, "canonical_ir")
            if isinstance(resolved_ir, IRScopeGraph) and not resolved_ir.deferred:
                func_ir = resolved_ir
            else:
                return unclosed
        if func_ir.subscopes or func_ir.is_generator:
            return unclosed
        for blk in func_ir.blocks:
            if isinstance(blk.terminator, CanonicalRaise):
                return unclosed
            for ins in blk.instrs:
                if isinstance(ins, (CanonicalYield, CanonicalAwait)):
                    return unclosed
    elif scope_manager is not None:
        if scope_manager.get_subscopes(func_ir):
            return unclosed

    constraint_list = list(constraints)
    reverse_edges: Dict[Variable, List[Variable]] = defaultdict(list)
    const_objects: Dict[Variable, Set[AbstractObject]] = defaultdict(set)

    for constraint in constraint_list:
        # The shortcut represents inputs and returns, not assignments to
        # source-level locals. Replay those bodies normally so queries can
        # see constants, intermediate aliases and reassigned parameters.
        if (
            isinstance(constraint, (CopyConstraint, AllocConstraint))
            and constraint.target.kind == VariableKind.LOCAL
            and not constraint.target.name.startswith("$")
        ):
            return unclosed
        if isinstance(constraint, CopyConstraint):
            src = constraint.source
            tgt = constraint.target
            if src.kind not in (VariableKind.LOCAL, VariableKind.TEMPORARY):
                return unclosed
            if tgt.kind not in (VariableKind.LOCAL, VariableKind.TEMPORARY):
                return unclosed
            if src.name in {"$caught_exception", "$raised_exception"}:
                return unclosed
            reverse_edges[tgt].append(src)
        elif isinstance(constraint, AllocConstraint):
            if not index_sensitive or constraint.alloc_site.kind != AllocKind.CONSTANT:
                return unclosed
            if constraint.target.kind not in (VariableKind.LOCAL, VariableKind.TEMPORARY):
                return unclosed
            if empty_context is None:
                return unclosed
            if not constraint.alloc_site.has_constant_value:
                return unclosed
            const_obj = allocation_policy.literal(
                empty_context, constraint.alloc_site, constraint.target.name
            )
            const_objects[constraint.target].add(const_obj)
        else:
            return unclosed

    param_index_map = {name: idx for idx, name in enumerate(param_names)}
    ret_var = Variable("$return", VariableKind.TEMPORARY)

    visited: Set[Variable] = set()
    queue: deque[Variable] = deque([ret_var])
    param_indices: Set[int] = set()
    collected_consts: Set[AbstractObject] = set()

    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        if cur in const_objects:
            collected_consts.update(const_objects[cur])
        preds = reverse_edges.get(cur)
        if not preds:
            if cur == ret_var or cur in const_objects:
                continue
            if (
                cur.kind == VariableKind.LOCAL
                and getattr(cur, "ssa_version", None) is None
                and cur.name in param_index_map
            ):
                param_indices.add(param_index_map[cur.name])
                continue
            return unclosed
        for pred in preds:
            if pred not in visited:
                queue.append(pred)

    ret_pts = (
        PointsToSet.from_objects(collected_consts, arena=arena)
        if collected_consts
        else PointsToSet.empty(arena)
    )
    return FunctionSummary(
        name=func_name,
        params=param_names,
        func_ir=func_ir,
        summary_closed=True,
        param_to_return=frozenset(param_indices),
        return_objects=ret_pts,
    )


def _iter_scope_functions(scope_manager: Any, root_scope: Any) -> Iterable[IRScopeGraph]:
    if scope_manager is None:
        return
    canon = (
        root_scope
        if isinstance(root_scope, IRScopeGraph)
        else scope_manager.get_ir(root_scope, "canonical_ir")
    )
    if isinstance(canon, IRScopeGraph):
        for sub in canon.iter_all_scopes():
            if sub is canon:
                continue
            if sub.lexical.kind == "function":
                yield sub


def solve_dependency_scc(
    parent_solver: "PointerSolver",
    trigger_module_ir: IRModule,
    scc_modules: Tuple[IRModule, ...],
    scc_uid: Any,
    empty_context: "AbstractContext",
) -> Dict[IRModule, ModuleSummary]:
    """Solve one non-entry dependency SCC in isolation and return its summaries."""
    from .propagators import build_default_propagators
    from .solver import PointerSolver

    parent_config = parent_solver.config
    summary_budget = min(
        parent_config.max_iterations,
        getattr(parent_config, "summary_max_iterations", parent_config.max_iterations),
    )
    sub_config = replace(
        parent_config,
        max_iterations=summary_budget,
        enable_debug_monitor=False,
        export_debug_data=False,
    )
    sub_state = PointerAnalysisState(
        debug_monitor=None,
        worklist_policy=sub_config.worklist_policy,
        worklist_seed=sub_config.worklist_seed,
        arena=parent_solver.state.arena,
        track_local_deltas=True,
    )
    sub_state._pointer_flow_graph = PointerFlowGraph()
    sub_class_hierarchy = ClassHierarchyManager()
    sub_builtin_manager = BuiltinSummaryManager(sub_config)
    sub_processor = build_default_propagators(index_sensitive=sub_config.index_sensitive)
    sub_solver = PointerSolver(
        state=sub_state,
        config=sub_config,
        processor=sub_processor,
        variable_factory=parent_solver.variable_factory,
        ir_translator=parent_solver.ir_translator,
        context_selector=parent_solver.context_selector,
        class_hierarchy=sub_class_hierarchy,
        builtin_manager=sub_builtin_manager,
        debug_monitor=None,
    )
    scc_set = set(scc_modules)
    sub_solver._is_summary_solver = True
    sub_solver._shared_module_summaries = parent_solver._shared_module_summaries
    sub_solver._unresolved_project_imports = parent_solver._unresolved_project_imports
    sub_solver._truncated_project_imports = parent_solver._truncated_project_imports
    sub_solver._active_scc = scc_set
    sub_solver._solving_modules = parent_solver._solving_modules | scc_set

    alloc_site = AllocSite.from_ir_node(trigger_module_ir, AllocKind.MODULE)
    module_obj = ModuleObject(empty_context, alloc_site, trigger_module_ir)
    sub_solver._modules.add(trigger_module_ir)
    sub_solver._module_objects[trigger_module_ir] = module_obj
    ctx_scope = Scope.new(module_obj, None, empty_context, trigger_module_ir, None)
    sub_state.set_internal_scope(module_obj, ctx_scope)
    for msg in sub_solver._truncated_project_imports.get(trigger_module_ir, ()):
        sub_solver.mark_semantic_incomplete(
            scopes=(ctx_scope,),
            kind=UnknownKind.IMPORT_DEPTH.value,
            message=msg,
        )
    for msg in sub_solver._unresolved_project_imports.get(trigger_module_ir, ()):
        sub_solver.mark_semantic_incomplete(
            scopes=(ctx_scope,),
            kind=UnknownKind.IMPORT_NOT_FOUND.value,
            message=msg,
        )
    sub_solver.initialize_builtins(ctx_scope, empty_context)

    try:
        constraints = parent_solver.ir_translator.translate_module(trigger_module_ir)
    except TimeoutError:
        raise
    except Exception as exc:
        sub_solver.mark_frontend_incomplete()
        sub_solver._unknown_tracker.record(
            UnknownKind.TRANSLATION_ERROR,
            trigger_module_ir.get_qualname(),
            f"Error translating module scope: {exc}",
        )
        constraints = []

    for constraint in constraints:
        sub_solver.add_constraint(ctx_scope, empty_context, constraint)

    sub_solver.solve_to_fixpoint()

    return extract_scc_summaries(
        sub_solver=sub_solver,
        trigger_module_ir=trigger_module_ir,
        scc_modules=scc_modules,
        scc_uid=scc_uid,
        empty_context=empty_context,
    )


def extract_scc_summaries(
    *,
    sub_solver: "PointerSolver",
    trigger_module_ir: IRModule,
    scc_modules: Tuple[IRModule, ...],
    scc_uid: Any,
    empty_context: "AbstractContext",
) -> Dict[IRModule, ModuleSummary]:
    """Extract reusable :class:`ModuleSummary` objects and delta SCC payload."""
    from .constraints import GuardNarrowConstraint
    from .context import Ctx
    from .object import ClassObject
    from .variable import FieldAccess

    sub_state = sub_solver.state
    arena = sub_state.arena
    empty_pts = sub_state._empty_pts
    scc_set = set(scc_modules)

    if sub_solver.class_hierarchy is not None:
        hierarchy_rel = sub_state.facts["class_hierarchy_bases"]
        for cls_obj, bases in sub_solver.class_hierarchy._bases.items():
            hierarchy_rel.put(cls_obj, tuple(bases))

    fact_delta = sub_state.facts.extract_unhydrated(summary_only=True)
    cell_vars = fact_delta.get("cell_vars", {})
    global_vars = fact_delta.get("global_vars", {})
    nonlocal_vars = fact_delta.get("nonlocal_vars", {})
    captured_cvars: Set[Any] = set()
    if cell_vars or global_vars or nonlocal_vars:
        for vars_map in (*cell_vars.values(), *global_vars.values(), *nonlocal_vars.values()):
            for cv in vars_map.values():
                if cv is not None:
                    captured_cvars.add(cv)

    obj_scopes = fact_delta.get("obj_scopes", {})
    runtime_class_vars: Set[Tuple[Any, Variable]] = set()
    for obj in obj_scopes:
        if isinstance(obj, ClassObject):
            sc = obj.container_scope
            for v in (
                *obj.base_variables,
                *obj.metaclass_variables,
                *obj.effective_base_variables,
                *(kv for _, kv in obj.class_keyword_variables),
            ):
                runtime_class_vars.add((sc, v))

    scope_vars: Dict[Any, PointsToSet] = {}
    query_scope_vars: Dict[Any, PointsToSet] = {}
    heap_fields: Dict[Any, PointsToSet] = {}
    pfg_node_pts: Dict[Any, PointsToSet] = {}
    var_buckets_map: Dict[Any, Dict[Any, Any]] = defaultdict(dict)
    query_var_buckets_map: Dict[Any, Dict[Any, Any]] = defaultdict(dict)

    for key_var, delta in sub_state._points_to_rel.iter_local_deltas(empty_pts):
        if type(key_var) is not Ctx:
            if type(key_var) is not NormalNode:
                pfg_node_pts[key_var] = delta
            continue
        content = key_var.content
        if type(content) is Variable:
            v_name = content.name
            reg_bucket_key = (
                (key_var.scope.module,)
                if content.kind == VariableKind.GLOBAL
                else (key_var.context, key_var.scope)
            )
            reg_name_key = (
                content.name if content.ssa_version is None else (content.name, content.ssa_version)
            )
            if (
                content.kind in (VariableKind.GLOBAL, VariableKind.CELL, VariableKind.NONLOCAL)
                or not v_name.startswith("$")
                or v_name.startswith(("$const", "$default", "$effective_base", "$class_keyword"))
                or key_var in captured_cvars
                or (key_var.scope, content) in runtime_class_vars
            ):
                scope_vars[key_var] = delta
                var_buckets_map[reg_bucket_key][reg_name_key] = key_var
            else:
                query_scope_vars[key_var] = delta
                query_var_buckets_map[reg_bucket_key][reg_name_key] = key_var
        elif type(content) is FieldAccess:
            heap_fields[key_var] = delta

    field_accesses = fact_delta.get("field_accesses", {})
    field_ctx_cache_entries = {
        pair: Ctx(pair[0].context, None, fa) for pair, fa in field_accesses.items()
    }

    call_edges = tuple(sub_state.call_graph.get_edges())
    sub_pfg = sub_state.pointer_flow_graph
    raw_pfg_edges = sub_pfg.get_edges()
    if sub_pfg._scc_members:
        all_pfg_edges = set(raw_pfg_edges)
        all_pfg_edges.update(sub_pfg.collapsed_equivalence_edges())
        pfg_edges = tuple(all_pfg_edges)
    else:
        pfg_edges = tuple(raw_pfg_edges)

    dynamic_attr_readers: List[Tuple[Any, Any, Any, Any]] = [
        (base_obj, r_scope, r_ctx, target_ctx)
        for base_obj, reader_list in sub_state._pending_dynamic_attr_readers.items()
        for r_scope, r_ctx, target_ctx in reader_list
    ]
    guard_constraints = tuple(
        item
        for item in fact_delta.get("constraint_definitions", ())
        if isinstance(item[2], GuardNarrowConstraint)
    )

    new_constraints: List[Tuple[Any, Any, Any]] = []
    for trigger_var, scoped_list in sub_state.constraints._by_variable.items():
        for c_scope, constraint in scoped_list:
            new_constraints.append((c_scope, trigger_var, constraint))

    unknown_records: List[Tuple[Any, str, str, Optional[str]]] = []
    for rec in sub_solver._unknown_tracker.records:
        loc = rec.location
        if rec.kind is UnknownKind.SOLVER_BUDGET and loc == "<solver>":
            loc = f"{trigger_module_ir.get_qualname()}:<summary-budget>"
        unknown_records.append((rec.kind, loc, rec.message, rec.context))

    incomplete_variables: Dict[Any, Tuple[Dict[str, str], ...]] = {
        var: tuple(reasons) for var, reasons in sub_solver._incomplete_variables.items() if reasons
    }
    incomplete_scopes: Dict[Any, Tuple[Dict[str, str], ...]] = {
        sc: tuple(reasons) for sc, reasons in sub_solver._incomplete_scopes.items() if reasons
    }
    global_incomplete_reasons = tuple(sub_solver._global_incomplete_reasons)

    materialized_mods = sorted(
        (
            m
            for m in scc_modules
            if m in sub_solver._modules
            and m in sub_solver._module_objects
            and m not in sub_solver._hydrated_summaries
        ),
        key=_module_sort_key,
    )
    materialized_set = set(materialized_mods)

    closed_functions: Dict[IRScopeGraph, FunctionSummary] = {}
    scope_manager = sub_state.scope_manager
    translator = sub_solver.ir_translator
    if sub_solver._fixpoint_complete and translator is not None:
        for mod_ir in materialized_mods:
            for fn_ir in _iter_scope_functions(scope_manager, mod_ir):
                cached_constraints = translator._scope_constraints.get(fn_ir)
                if cached_constraints is None:
                    continue
                fn_sum = compute_closed_function_summary(
                    fn_ir,
                    cached_constraints,
                    index_sensitive=sub_solver.config.index_sensitive,
                    allocation_policy=sub_solver.config.allocation_policy,
                    scope_manager=scope_manager,
                    arena=arena,
                    empty_context=empty_context,
                )
                if fn_sum.summary_closed:
                    closed_functions[fn_ir] = fn_sum

    all_scc_scopes: Set[Scope] = set()
    for mod_ir in materialized_mods:
        mod_obj = sub_solver._module_objects.get(mod_ir)
        if mod_obj is not None:
            sc = sub_state.get_internal_scope(mod_obj)
            if sc is not None:
                all_scc_scopes.add(sc)
    for k in scope_vars:
        sc = getattr(k, "scope", None)
        if sc is not None and getattr(sc.module, "stmt", None) in scc_set:
            all_scc_scopes.add(sc)
    for sc in obj_scopes.values():
        if sc is not None and getattr(sc.module, "stmt", None) in scc_set:
            all_scc_scopes.add(sc)

    incomplete_budget_vars: FrozenSet[Any] = frozenset()
    if not sub_solver._fixpoint_complete:
        incomplete_budget_vars = frozenset(
            set(heap_fields.keys())
            | {
                k
                for k in scope_vars
                if isinstance(getattr(k, "content", None), Variable)
                and getattr(k.content, "kind", None) is VariableKind.GLOBAL
            }
        )

    batch_uid = (
        scc_uid,
        tuple(m.get_qualname() for m in materialized_mods),
    )
    payload = SCCSummaryPayload(
        scc_uid=batch_uid,
        imported_modules=tuple(
            m for m in sub_solver._hydrated_summaries.keys() if m not in materialized_set
        ),
        fact_delta=fact_delta,
        scope_vars=scope_vars,
        query_scope_vars=query_scope_vars,
        heap_fields=heap_fields,
        pfg_node_pts=pfg_node_pts,
        dynamic_attr_readers=tuple(dynamic_attr_readers),
        closed_functions=closed_functions,
        call_edges=call_edges,
        pfg_edges=pfg_edges,
        guard_constraints=guard_constraints,
        constraints=tuple(new_constraints),
        unknown_records=tuple(unknown_records),
        incomplete_scopes=incomplete_scopes,
        incomplete_variables=incomplete_variables,
        global_incomplete_reasons=global_incomplete_reasons,
        all_scopes=frozenset(all_scc_scopes),
        incomplete_budget_vars=incomplete_budget_vars,
        fixpoint_complete=sub_solver._fixpoint_complete,
        frontend_complete=sub_solver._frontend_complete,
        semantic_complete=sub_solver._semantic_complete,
        arena=arena,
        var_reg_buckets=tuple(var_buckets_map.items()),
        query_var_reg_buckets=tuple(query_var_buckets_map.items()),
        field_ctx_cache_entries=field_ctx_cache_entries,
    )

    summaries: Dict[IRModule, ModuleSummary] = {}
    for mod_ir in materialized_mods:
        mod_obj = sub_solver._module_objects[mod_ir]
        mod_scope = sub_state.get_internal_scope(mod_obj)
        exports: Dict[str, PointsToSet] = {}
        functions: Dict[str, FunctionSummary] = {}
        classes: Dict[str, ClassSummary] = {}
        visible_allocs: Set[AllocSite] = set()

        global_bucket = sub_state._heap.heap.get((mod_scope,))
        if global_bucket:
            sub_env = sub_state._env
            for reg_name_key, key_var in global_bucket.items():
                if type(reg_name_key) is not str or key_var.scope != mod_scope:
                    continue
                content = key_var.content
                if not isinstance(content, Variable) or content.kind is not VariableKind.GLOBAL:
                    continue
                if getattr(content, "ssa_version", None) is not None:
                    continue
                pts = sub_env.get(key_var)
                if pts is None or pts.is_empty():
                    continue
                exports[content.name] = pts
                for obj in pts:
                    visible_allocs.add(obj.alloc_site)
                    if obj.alloc_site.kind == AllocKind.FUNCTION and content.name not in functions:
                        fn_ir = obj.alloc_site.stmt
                        functions[content.name] = closed_functions.get(
                            fn_ir,
                            FunctionSummary(name=content.name, func_ir=fn_ir),
                        )
                    elif obj.alloc_site.kind == AllocKind.CLASS and content.name not in classes:
                        classes[content.name] = ClassSummary(
                            name=content.name,
                            alloc_site=obj.alloc_site,
                        )

        summaries[mod_ir] = ModuleSummary(
            module_name=mod_ir.get_qualname(),
            exports=exports,
            functions=functions,
            classes=classes,
            visible_allocs=frozenset(visible_allocs),
            module_ir=mod_ir,
            canonical_module_obj=mod_obj,
            module_scope=mod_scope,
            scc_payload=payload,
        )

    return summaries


class ModuleAnalyzer:
    """Analyzes single module with imported summaries.

    Kept as a standalone single-module API over :class:`PointerSolver` and
    :class:`ModuleSummary`.
    """

    def __init__(self, config: "Config"):
        self.config = config

    def analyze_module(
        self, module_ir: Any, import_summaries: Dict[str, "ModuleSummary"]
    ) -> "ModuleSummary":
        module_name = self._get_module_name(module_ir)
        logger.info(f"Analyzing module: {module_name}")

        state = PointerAnalysisState()
        policy = parse_policy(self.config.context_policy)
        context_selector = ContextSelector(
            policy=policy, allocation_policy=self.config.allocation_policy
        )
        class_hierarchy = ClassHierarchyManager() if self.config.build_class_hierarchy else None
        builtin_manager = BuiltinSummaryManager(self.config)
        translator = IRTranslator(self.config)

        from .processor import Processor
        from .solver import PointerSolver

        solver = PointerSolver(
            state=state,
            config=self.config,
            processor=Processor(),
            ir_translator=translator,
            context_selector=context_selector,
            class_hierarchy=class_hierarchy,
            builtin_manager=builtin_manager,
        )

        for import_name, summary in import_summaries.items():
            self._apply_import_summary(summary, import_name, state, context_selector)

        empty_context = context_selector.empty_context()
        constraints = translator.translate_module(module_ir)
        mod_scope = Scope.new(None, None, empty_context, module_ir, None)
        for constraint in constraints:
            solver.add_constraint(mod_scope, empty_context, constraint)

        solver.solve_to_fixpoint()
        return self._extract_summary(module_name, module_ir, state, translator)

    def _apply_import_summary(
        self,
        summary: "ModuleSummary",
        local_name: str,
        state: "PointerAnalysisState",
        context_selector: Any,
    ) -> None:
        empty_context = context_selector.empty_context()
        module_scope = (
            Scope.new(None, None, empty_context, summary.module_ir, None)
            if summary.module_ir
            else None
        )
        for var_name, pts in summary.exports.items():
            var = Variable(name=var_name, kind=VariableKind.GLOBAL)
            cvar = state.get_variable(module_scope, empty_context, var)
            state.set_points_to(cvar, pts)
            state.set_points_to(state.normal_node(cvar), pts)

    def _extract_summary(
        self, module_name: str, module_ir: Any, state: "PointerAnalysisState", translator: Any
    ) -> "ModuleSummary":
        from .context import Ctx

        exported_names = self._get_exported_names(module_ir)
        exports = {}
        functions = {}
        classes = {}
        visible_allocs = set()

        for var, pts in state._env.items():
            if not isinstance(var, Ctx) or not isinstance(var.content, Variable):
                continue
            name = var.content.name
            if name in exported_names:
                exports[name] = pts
                for obj in pts:
                    visible_allocs.add(obj.alloc_site)
                    if obj.alloc_site.kind == AllocKind.FUNCTION and name not in functions:
                        functions[name] = FunctionSummary(name=name)
                    elif obj.alloc_site.kind == AllocKind.CLASS and name not in classes:
                        classes[name] = ClassSummary(name=name, alloc_site=obj.alloc_site)

        return ModuleSummary(
            module_name=module_name,
            exports=exports,
            functions=functions,
            classes=classes,
            visible_allocs=frozenset(visible_allocs),
        )

    @staticmethod
    def _get_module_name(module_ir: Any) -> str:
        for attr_name in ("name", "__name__", "module_name"):
            if hasattr(module_ir, attr_name):
                return str(getattr(module_ir, attr_name))
        return "<unknown>"

    @staticmethod
    def _get_exported_names(module_ir: Any) -> Set[str]:
        exported: Set[str] = set()
        if hasattr(module_ir, "__all__"):
            exported.update(module_ir.__all__)
        for getter_name in ("get_functions", "get_classes"):
            if hasattr(module_ir, getter_name):
                for item in getattr(module_ir, getter_name)():
                    if hasattr(item, "name"):
                        exported.add(item.name)
        return exported if exported else {"*"}
