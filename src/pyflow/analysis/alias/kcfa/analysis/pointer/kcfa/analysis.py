"""Main k-CFA pointer analysis driver.

This module provides the main entry point for running pointer analysis.
"""

import logging
import sys
from typing import Optional, List, Any, TYPE_CHECKING, Dict
from pyflow.analysis.alias.kcfa.analysis import AnalysisDriver, AnalysisConfig
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    ClassObject,
    InstanceObject,
)
from pyflow.analysis.alias.kcfa.ir import IRScope
from .processor import *
from .unknown_tracker import UnknownKind

if TYPE_CHECKING:
    from .config import Config
    from .solver_interface import ISolverQuery
    from .context import Scope, AbstractContext

__all__ = ["PointerAnalysis", "AnalysisResult"]

logger = logging.getLogger(__name__)


class PointerAnalysis(AnalysisDriver):
    """Main entry point for k-CFA pointer analysis."""

    def __init__(self, analysis_config: AnalysisConfig):
        """Initialize pointer analysis.

        Args:
            config: Analysis configuration. If None, uses default.
        """
        from .config import Config
        from .state import PointerAnalysisState
        from .solver import PointerSolver
        from .translator import IRTranslator
        from .context_selector import ContextSelector, parse_policy
        from .class_hierarchy import ClassHierarchyManager
        from .builtin_handlers import BuiltinSummaryManager
        from pyflow.analysis.alias.kcfa.world import World
        from .debug_monitor import DebugMonitor

        self.config = analysis_config
        if not hasattr(self.config, "options"):
            print(f"Analysis config {self.config} has no options")
        self.kcfa_config = Config.from_dict(self.config.options)
        self._setup_logging()
        self._result: Optional["AnalysisResult"] = None
        self.world = World()

        # Initialize debug monitor if enabled
        self.debug_monitor = None
        if self.kcfa_config.enable_debug_monitor:
            self.debug_monitor = DebugMonitor(
                output_dir=self.kcfa_config.debug_output_dir,
                log_interval=self.kcfa_config.debug_log_interval,
                track_events=True,
                track_object_flow=self.kcfa_config.track_object_flow,
                track_pfg=self.kcfa_config.track_pfg_activation,
                enabled=True,
            )
            logger.info(f"Debug monitoring enabled, output to: {self.kcfa_config.debug_output_dir}")

        self.state = PointerAnalysisState(
            debug_monitor=self.debug_monitor,
            worklist_policy=self.kcfa_config.worklist_policy,
            worklist_seed=self.kcfa_config.worklist_seed,
        )

        # Initialize PFG with debug monitor
        from .pointer_flow_graph import PointerFlowGraph

        self.state._pointer_flow_graph = PointerFlowGraph(debug_monitor=self.debug_monitor)

        policy = parse_policy(self.kcfa_config.context_policy)
        self.context_selector = ContextSelector(policy=policy)
        self.translator = IRTranslator(self.kcfa_config)
        self.class_hierarchy = ClassHierarchyManager()
        self.builtin_manager = BuiltinSummaryManager(self.kcfa_config)

        from .propagators import build_default_propagators

        self.solver = PointerSolver(
            state=self.state,
            config=self.kcfa_config,
            ir_translator=self.translator,
            context_selector=self.context_selector,
            class_hierarchy=self.class_hierarchy,
            builtin_manager=self.builtin_manager,
            debug_monitor=self.debug_monitor,
            processor=build_default_propagators(index_sensitive=self.kcfa_config.index_sensitive),
        )

    def analyze(self, entry_scope: IRScope, prev_results: Dict[str, Any]) -> "AnalysisResult":
        """Run pointer analysis on module.

        Args:
            entry_scope: Scope to analyze
            prev_results: Results of previous analyses

        Returns:
            AnalysisResult containing points-to information and call graph
        """
        logger.info("Starting pointer analysis")

        # Get empty context for module-level analysis
        empty_context = self.context_selector.empty_context()

        from .object import ModuleObject
        from .context import Scope

        # Translate ALL scopes to constraints (not just entry module)
        logger.info("Translating all scopes to constraints...")

        constraints = []

        scope = self.world.get_entry_module()

        # Make scope with context
        alloc_site = AllocSite.from_ir_node(scope, AllocKind.MODULE)
        module_obj = ModuleObject(empty_context, alloc_site, entry_scope)
        ctx_scope = Scope(scope, None, empty_context, None, None)
        self.state.set_internal_scope(module_obj, ctx_scope)
        self.solver._modules.add(scope)
        self.solver._module_objects[scope] = module_obj
        if getattr(self.kcfa_config, "modular_summaries", True):
            sccs, mod_to_scc = self.solver._get_module_sccs()
            scc_idx = mod_to_scc.get(scope)
            entry_scc = set(sccs[scc_idx]) if scc_idx is not None else {scope}
            self.solver._active_scc = entry_scc
            self.solver._solving_modules = set(entry_scc)
        else:
            self.solver._active_scc = {scope}
            self.solver._solving_modules = {scope}

        self._recorded_truncated_gaps = set()
        self._recorded_unresolved_gaps = set()

        # Generate constraints
        try:
            scope_name = scope.get_qualname()
            logger.debug(f"Translating module: {scope_name}")
            c = self.translator.translate_module(scope)
            constraints.extend(c)
        except TimeoutError:
            raise
        except Exception as e:
            self.solver.mark_frontend_incomplete()
            self.solver._unknown_tracker.record(
                UnknownKind.TRANSLATION_ERROR,
                scope.get_qualname(),
                f"Error translating top-level scope: {e}",
            )
            logger.warning(f"Error translating scope {scope.get_qualname()}: {e}")
        logger.info(f"Total constraints generated: {len(constraints)}")

        if getattr(getattr(self.world, "config", None), "lazy_ir_construction", False) and getattr(
            self.kcfa_config, "modular_summaries", True
        ):
            sccs, mod_to_scc = self.solver._get_module_sccs()
            scc_idx = mod_to_scc.get(scope)
            entry_scc = set(sccs[scc_idx]) if scc_idx is not None else {scope}
            self.solver._active_scc = entry_scc
            self.solver._solving_modules = set(entry_scc)

        self._sync_import_gaps(scope, ctx_scope)

        # Add all constraints to solver
        for constraint in constraints:
            self.solver.add_constraint(ctx_scope, empty_context, constraint)

        # Initialize builtin functions (iter, next, len, etc.)
        logger.info("Initializing builtin functions...")
        self._initialize_builtins(ctx_scope, empty_context)

        if self.kcfa_config.analyze_all_scopes:
            self._audit_project_scopes(scope, ctx_scope, empty_context)

        # Solve to fixpoint
        self.solver.solve_to_fixpoint()
        self._sync_import_gaps(scope, ctx_scope)

        # Export debug data if enabled
        if self.debug_monitor and self.kcfa_config.export_debug_data:
            logger.info("Exporting debug data...")
            import datetime

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            project_name = (
                self.kcfa_config.project_path.split("/")[-1]
                if self.kcfa_config.project_path
                else "unknown"
            )
            policy_name = self.kcfa_config.context_policy.replace("-", "_")

            # Compute final statistics
            self.debug_monitor.compute_points_to_statistics(self.state)
            self.debug_monitor.compute_pfg_statistics(self.state.pointer_flow_graph)

            # Export to files
            self.debug_monitor.export_to_json(
                f"{project_name}_{policy_name}_{timestamp}_debug.json"
            )
            self.debug_monitor.generate_summary_report(
                f"{project_name}_{policy_name}_{timestamp}_summary.md"
            )

            logger.info("Debug data exported")

        # Create and return result
        solver_query = self.solver.query()
        result = AnalysisResult(solver_query)
        self.results = result

        logger.info("Analysis complete")
        return result

    def _sync_import_gaps(self, scope, ctx_scope) -> None:
        """Record any newly discovered truncated or unresolved project imports."""
        from pyflow.analysis.alias.kcfa.world.namespace import Namespace
        from pyflow.frontend.resolution import is_stdlib_module_name

        truncated_imports = []
        for module, stmt, depth in self.world.truncated_imports:
            key = (module, stmt)
            if key in self._recorded_truncated_gaps:
                continue
            self._recorded_truncated_gaps.add(key)
            if getattr(stmt, "level", 0):
                truncated_imports.append((module, stmt, depth))
                continue
            import_name = getattr(stmt, "module", None) or getattr(stmt, "name", "") or ""
            if is_stdlib_module_name(import_name):
                # Entry-only audits still model stdlib imports through the
                # bundled stubs; counting them as skipped made every
                # ``--import-depth 0`` report partial even for ``import os``.
                continue
            if self.world.namespace_manager._find_mock_path(Namespace.from_str(import_name)):
                continue
            truncated_imports.append((module, stmt, depth))
        if truncated_imports:
            count = len(truncated_imports)
            max_depth = max(depth for _, _, depth in truncated_imports)
            message = (
                f"skipped {count} imports beyond max_import_depth="
                f"{self.world.config.import_level}"
            )
            entry_truncated = any(mod is scope for mod, _, _ in truncated_imports)
            if entry_truncated:
                self.solver.mark_semantic_incomplete(
                    scopes=(ctx_scope,),
                    kind=UnknownKind.IMPORT_DEPTH.value,
                    message=message,
                )
            for mod, _, _ in truncated_imports:
                if mod is not scope:
                    self.solver._truncated_project_imports[mod].append(message)
                    self.solver._semantic_complete = False
            self.solver._unknown_tracker.record(
                UnknownKind.IMPORT_DEPTH,
                scope.get_qualname(),
                message,
                context=f"deepest skipped import level: {max_depth}",
            )

        for mod, stmt in tuple(self.world.unresolved_imports):
            key = (mod, stmt)
            if key in self._recorded_unresolved_gaps:
                continue
            self._recorded_unresolved_gaps.add(key)
            statement = getattr(stmt, "stmt", None)
            span = getattr(stmt, "span", None)
            line = getattr(statement, "lineno", None) or getattr(span, "lineno", 0) or 0
            column = getattr(statement, "col_offset", None) or getattr(span, "col_offset", 0) or 0
            location = f"{mod.get_qualname()}:{line}:{column}"
            if statement is not None:
                stmt_desc = str(stmt)
            elif (
                getattr(stmt, "module", None) is not None or int(getattr(stmt, "level", 0) or 0) > 0
            ):
                dots = "." * int(getattr(stmt, "level", 0) or 0)
                mod_name = getattr(stmt, "module", None) or ""
                alias = getattr(stmt, "asname", None)
                sym = f"{stmt.name} as {alias}" if alias else stmt.name
                stmt_desc = f"from {dots}{mod_name} import {sym}"
            else:
                alias = getattr(stmt, "asname", None)
                sym = f"{stmt.name} as {alias}" if alias else stmt.name
                stmt_desc = f"import {sym}"
            message = f"unresolved project import: {stmt_desc}"
            if mod is scope:
                self.solver.mark_semantic_incomplete(
                    scopes=(ctx_scope,),
                    kind=UnknownKind.IMPORT_NOT_FOUND.value,
                    message=message,
                )
            else:
                self.solver._unresolved_project_imports[mod].append(message)
                self.solver._semantic_complete = False
            self.solver._unknown_tracker.record(
                UnknownKind.IMPORT_NOT_FOUND,
                location,
                message,
                context=f"imported by {mod.get_qualname()}",
            )

    def _audit_project_scopes(self, entry_scope, entry_scope_ctx, empty_context) -> None:
        """Translate the entry module's function scopes as audit roots.

        ``capabilities`` is an audit tool: a function that is never called is
        still part of the reviewed program.  The normal solver translates a
        function body lazily when a call reaches it, which silently hides
        capabilities in library functions and framework handlers.  Analyze
        every function/method scope in the entry module at the empty context
        so direct capability calls inside those bodies produce findings.
        ``capabilities -r`` makes every project file its own entry, so this
        also covers uncalled functions in a library scan.
        """
        self._seed_scope_functions(entry_scope, entry_scope_ctx, entry_scope_ctx, empty_context)

    def _seed_scope_functions(self, scope_ir, parent_scope, module_scope, empty_context) -> None:
        from .context import Scope
        from pyflow.analysis.alias.kcfa.ir import IRClass, IRFunc, IRScopeGraph

        canon = self.translator._get_canonical_graph(scope_ir)
        if isinstance(canon, IRScopeGraph):
            for child in canon.subscopes:
                if child.lexical.kind == "function":
                    if child in self.translator._scope_constraints:
                        continue
                    resolved_child = self.translator._get_canonical_graph(child) or child
                    func_scope = Scope.new(None, module_scope, empty_context, child, parent_scope)
                    if not self._scope_has_audit_marker(resolved_child):
                        self._seed_scope_functions(child, func_scope, module_scope, empty_context)
                        continue
                    self._seed_annotated_parameters(func_scope, resolved_child, empty_context)
                    if (
                        isinstance(scope_ir, IRClass)
                        or (isinstance(canon, IRScopeGraph) and canon.lexical.kind == "class")
                    ) and parent_scope.parent is not None:
                        self._seed_audit_class_receiver(
                            scope_ir if isinstance(scope_ir, IRClass) else canon,
                            parent_scope,
                            func_scope,
                            resolved_child,
                            empty_context,
                        )
                    for constraint in self.translator.translate_function(child):
                        self.solver.add_constraint(func_scope, empty_context, constraint)
                    self._seed_scope_functions(child, func_scope, module_scope, empty_context)
                elif child.lexical.kind == "class":
                    class_scope = Scope.new(None, module_scope, empty_context, child, parent_scope)
                    self._seed_scope_functions(child, class_scope, module_scope, empty_context)
            return

        for child in self.world.scope_manager.get_subscopes(scope_ir):
            if isinstance(child, IRFunc):
                if child in self.translator._scope_constraints:
                    continue
                func_scope = Scope.new(None, module_scope, empty_context, child, parent_scope)
                if not self._scope_has_audit_marker(child):
                    self._seed_scope_functions(child, func_scope, module_scope, empty_context)
                    continue
                self._seed_annotated_parameters(func_scope, child, empty_context)
                if isinstance(scope_ir, IRClass) and parent_scope.parent is not None:
                    self._seed_audit_class_receiver(
                        scope_ir, parent_scope, func_scope, child, empty_context
                    )
                for constraint in self.translator.translate_function(child):
                    self.solver.add_constraint(func_scope, empty_context, constraint)
                self._seed_scope_functions(child, func_scope, module_scope, empty_context)
            elif isinstance(child, IRClass):
                # The module-level translation already allocates the class and
                # binds its methods; only method bodies need seeding here.
                class_scope = Scope.new(None, module_scope, empty_context, child, parent_scope)
                self._seed_scope_functions(child, class_scope, module_scope, empty_context)

    def _seed_audit_class_receiver(
        self, class_ir, class_scope, func_scope, func_ir, empty_context
    ) -> None:
        """Bind ``cls``/``self`` in uncalled audited class methods when the class is allocated."""
        if getattr(func_ir, "is_static_method", False):
            return
        from pyflow.analysis.alias.kcfa.ir import IRFunc, IRScopeGraph
        from .points_to_set import PointsToSet
        from .variable import Variable, VariableKind

        params = [
            *(getattr(func_ir.args, "posonlyargs", ()) or ()),
            *func_ir.args.args,
        ]
        if not params:
            return
        owner_scope = class_scope.parent
        owner_is_func = isinstance(owner_scope.stmt, IRFunc) or (
            isinstance(owner_scope.stmt, IRScopeGraph)
            and owner_scope.stmt.lexical.kind == "function"
        )
        owner_kind = VariableKind.LOCAL if owner_is_func else VariableKind.GLOBAL
        cls_var = self.solver.state.get_variable(
            owner_scope, empty_context, Variable(class_ir.name, owner_kind)
        )
        param_ctx = self.solver.state.get_variable(
            func_scope, empty_context, Variable(params[0].arg, VariableKind.LOCAL)
        )
        class_cell_ctx = self.solver.state.get_variable(
            func_scope, empty_context, Variable("__class__", VariableKind.CELL)
        )
        is_class_receiver = getattr(func_ir, "is_class_method", False) or func_ir.name in {
            "__new__",
            "__init_subclass__",
        }
        cache = getattr(self, "_audit_class_instances", None)
        if cache is None:
            cache = {}
            self._audit_class_instances = cache

        def seed_from_class() -> None:
            for cls_obj in self.solver.state.get_points_to(cls_var):
                if not isinstance(cls_obj, ClassObject):
                    continue
                cls_pts = PointsToSet.singleton(cls_obj, arena=self.solver.state.arena)
                self.solver.handle_new_points_to(
                    class_cell_ctx,
                    func_scope,
                    cls_pts,
                )
                if is_class_receiver:
                    self.solver.handle_new_points_to(
                        param_ctx,
                        func_scope,
                        cls_pts,
                    )
                else:
                    inst_key = (cls_obj, class_scope)
                    inst = cache.get(inst_key)
                    if inst is None:
                        inst = InstanceObject(
                            context=empty_context,
                            alloc_site=AllocSite(stmt=class_ir, kind=AllocKind.INSTANCE),
                            class_obj=cls_obj,
                        )
                        self.solver.state.obj_scope[inst] = class_scope
                        cache[inst_key] = inst
                    self.solver.handle_new_points_to(
                        param_ctx,
                        func_scope,
                        PointsToSet.singleton(inst, arena=self.solver.state.arena),
                    )

        self.solver.state.dependencies.subscribe(
            ("audit-class-receiver", class_scope, func_scope, func_ir),
            (cls_var,),
            seed_from_class,
            run_initial=True,
        )
        if not is_class_receiver:
            if isinstance(class_ir, IRScopeGraph):
                new_ir = next(
                    (
                        sub
                        for sub in class_ir.subscopes
                        if sub.lexical.kind == "function" and sub.name == "__new__"
                    ),
                    None,
                )
            else:
                new_ir = next(
                    (
                        sub
                        for sub in self.world.scope_manager.get_subscopes(class_ir)
                        if isinstance(sub, IRFunc) and sub.name == "__new__"
                    ),
                    None,
                )
            if new_ir is not None:
                from .context import Scope

                new_scope = Scope.new(None, func_scope.module, empty_context, new_ir, class_scope)
                new_ret = self.solver.state.get_variable(
                    new_scope, empty_context, Variable("$return", VariableKind.TEMPORARY)
                )

                def seed_from_new_return() -> None:
                    for ret_obj in self.solver.state.get_points_to(new_ret):
                        if isinstance(ret_obj, InstanceObject):
                            self.solver.handle_new_points_to(
                                param_ctx,
                                func_scope,
                                PointsToSet.singleton(ret_obj, arena=self.solver.state.arena),
                            )

                self.solver.state.dependencies.subscribe(
                    ("audit-new-return-receiver", class_scope, func_scope, func_ir),
                    (new_ret,),
                    seed_from_new_return,
                    run_initial=True,
                )

    def _scope_has_audit_marker(self, func_ir) -> bool:
        """Cheaply decide whether an uncalled function is worth translating.

        Translating every body in a large file can exhaust the solver before
        any finding is produced.  The capability layer supplies the registry
        paths and terminal names it cares about; a function with none of them
        is unlikely to contain a direct capability call and is skipped.
        """
        paths = tuple(self.kcfa_config.audit_scope_paths or ())
        names = tuple(self.kcfa_config.audit_scope_names or ())
        if not paths and not names:
            return True
        import ast
        import fnmatch
        from pyflow.ir.canonical import (
            Call as CanonCall,
            IRScopeGraph,
            ImportModule,
            LoadAttr,
            Reg,
        )

        def matches_name(value: str) -> bool:
            return any(
                value.startswith(name[:-1]) if name.endswith("*") else value == name
                for name in names
            )

        if isinstance(func_ir, IRScopeGraph):
            dotted: Dict[Reg, str] = {}
            for _, ins in func_ir.iter_instrs():
                if isinstance(ins, LoadAttr):
                    base_path = dotted.get(ins.base) if isinstance(ins.base, Reg) else None
                    if not base_path and isinstance(ins.base, Reg):
                        base_path = ins.base.name
                    rendered = f"{base_path}.{ins.attr}" if base_path else ins.attr
                    dotted[ins.target] = rendered
                    if matches_name(ins.attr) or any(
                        fnmatch.fnmatchcase(rendered, pattern) for pattern in paths
                    ):
                        return True
                elif isinstance(ins, ImportModule):
                    mod = ins.module or ""
                    for imp_name, asname in ins.names:
                        candidate = f"{mod}.{imp_name}".lstrip(".")
                        if matches_name(imp_name) or (asname and matches_name(asname)):
                            return True
                        if any(fnmatch.fnmatchcase(candidate, p) for p in paths):
                            return True
                elif isinstance(ins, CanonCall) and isinstance(ins.callee, Reg):
                    rendered = dotted.get(ins.callee, ins.callee.name)
                    terminal = rendered.rsplit(".", 1)[-1]
                    if matches_name(terminal) or any(
                        fnmatch.fnmatchcase(rendered, p) for p in paths
                    ):
                        return True
                for field_val in getattr(ins, "__dict__", {}).values():
                    if isinstance(field_val, Reg) and matches_name(field_val.name):
                        return True
                    if isinstance(field_val, tuple):
                        for item in field_val:
                            op = item[0] if isinstance(item, tuple) and item else item
                            if isinstance(op, Reg) and matches_name(op.name):
                                return True
            return False

        for node in ast.walk(func_ir.stmt):
            if isinstance(node, ast.Call):
                try:
                    rendered = ast.unparse(node.func)
                except Exception:
                    rendered = ""
                terminal = rendered.rsplit(".", 1)[-1]
                if any(fnmatch.fnmatchcase(rendered, pattern) for pattern in paths):
                    return True
                if matches_name(terminal):
                    return True
            elif isinstance(node, ast.Attribute):
                if matches_name(node.attr):
                    return True
            elif isinstance(node, ast.Name):
                if matches_name(node.id):
                    return True
        return False

    def _seed_annotated_parameters(self, func_scope, func_ir, context) -> None:
        """Give uncalled-function parameters an annotated value where known.

        Scope auditing translates an uncalled body with no call site, so a
        parameter such as ``def save(path: Path): path.write_text(...)`` had
        an empty points-to set.  Seed path-like parameters with a canonical
        ``pathlib.Path`` native object so their methods are still recognized.
        """
        import ast
        from pyflow.ir.canonical import (
            ConstOperand,
            IRScopeGraph,
            LoadAttr,
            Reg,
        )

        from .object import AllocSite, AllocKind, NativeObject
        from .points_to_set import PointsToSet
        from .variable import Variable, VariableKind

        path_types = {
            "Path",
            "PurePath",
            "PosixPath",
            "WindowsPath",
            "PurePosixPath",
            "PureWindowsPath",
            "PathLike",
        }
        if isinstance(func_ir, IRScopeGraph) and func_ir.func_meta is not None:
            dotted: Dict[Reg, str] = {}
            parent = self.world.scope_manager.father.get(
                func_ir
            ) or self.translator._subscope_parents.get(func_ir)
            parent_g = self.translator._get_canonical_graph(parent) if parent is not None else None
            if parent_g is not None:
                for _, ins in parent_g.iter_instrs():
                    if isinstance(ins, LoadAttr):
                        base = (
                            dotted.get(ins.base, ins.base.name)
                            if isinstance(ins.base, Reg)
                            else None
                        )
                        dotted[ins.target] = f"{base}.{ins.attr}" if base else ins.attr
            for param in func_ir.func_meta.params:
                ann = param.annotation
                if ann is None:
                    continue
                if isinstance(ann, ConstOperand) and isinstance(ann.value, str):
                    rendered = ann.value
                elif isinstance(ann, Reg):
                    rendered = dotted.get(ann, ann.name)
                else:
                    continue
                if rendered.rsplit(".", 1)[-1].split("[", 1)[0] not in path_types:
                    continue
                obj = NativeObject(
                    context=context,
                    alloc_site=AllocSite(
                        f"<audit-param:{func_ir.get_qualname()}:{param.name}>",
                        AllocKind.NATIVE,
                    ),
                    access_path="pathlib.Path",
                )
                variable = self.state.get_variable(
                    func_scope,
                    context,
                    Variable(param.name, VariableKind.LOCAL),
                )
                points_to = PointsToSet.singleton(obj, self.state.arena)
                self.state.set_points_to(variable, points_to)
                self.solver.handle_new_points_to(variable, func_scope, points_to)
            return
        args = list(getattr(func_ir.args, "posonlyargs", ()))
        args += list(getattr(func_ir.args, "args", ()))
        args += list(getattr(func_ir.args, "kwonlyargs", ()))
        for extra in (getattr(func_ir.args, "vararg", None), getattr(func_ir.args, "kwarg", None)):
            if extra is not None:
                args.append(extra)
        for arg in args:
            annotation = getattr(arg, "annotation", None)
            if annotation is None:
                continue
            try:
                rendered = ast.unparse(annotation)
            except Exception:
                continue
            if rendered.rsplit(".", 1)[-1].split("[", 1)[0] not in path_types:
                continue
            obj = NativeObject(
                context=context,
                alloc_site=AllocSite(
                    f"<audit-param:{func_ir.get_qualname()}:{arg.arg}>",
                    AllocKind.NATIVE,
                ),
                access_path="pathlib.Path",
            )
            variable = self.state.get_variable(
                func_scope,
                context,
                Variable(arg.arg, VariableKind.LOCAL),
            )
            points_to = PointsToSet.singleton(obj, self.state.arena)
            self.state.set_points_to(variable, points_to)
            self.solver.handle_new_points_to(variable, func_scope, points_to)

    def _initialize_builtins(self, module_scope: "Scope", context: "AbstractContext") -> None:
        """Initialize common builtin functions in the global scope.

        Creates builtin function objects for commonly used Python builtins like
        iter, next, len, etc., so they're available when referenced in code.

        Args:
            module_scope: The module scope
            context: The context to use for builtin allocations
        """
        self.solver.initialize_builtins(module_scope, context)
        logger.debug(f"Initialized {len(self.solver.BUILTIN_FUNCTIONS)} builtin functions")

    def query(self) -> "ISolverQuery":
        """Get query interface for last analysis.

        Returns:
            Query interface for retrieving analysis results

        Raises:
            RuntimeError: If analyze() hasn't been called yet
        """
        if self.results is None:
            raise RuntimeError("Must call analyze() before query()")

        return self.results.query()

    def _setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=getattr(logging, self.kcfa_config.log_level), format="%(levelname)s: %(message)s"
        )


class AnalysisResult:
    """Container for analysis results.

    Provides access to points-to information, call graph, and statistics.
    """

    def __init__(self, solver_query: "ISolverQuery"):
        """Initialize analysis result.

        Args:
            solver_query: Query interface from solver
        """
        self._query = solver_query

    def query(self) -> "ISolverQuery":
        """Get query interface.

        Returns:
            Query interface for this result
        """
        return self._query

    def get_statistics(self):
        """Get analysis statistics.

        Returns:
            Dictionary with analysis statistics
        """
        return self._query.get_statistics()
