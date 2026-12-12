"""Constraint-based pointer analysis solver.

This module implements the core solver for pointer analysis using
constraint-based propagation.
"""

import ast
import logging
import random
from collections import defaultdict, deque
from itertools import product
from pathlib import Path
from typing import Set, Dict, Any, TYPE_CHECKING, Optional, List, Tuple

from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRFunc,
    IRModule,
    IRClass,
    IRImport,
    IRAssign,
    IRCopy,
    IRCall,
    IRStoreSubscr,
)

from .state import PointerAnalysisState, PointsToSet
from .constraints import *
from .constraints import LoadSubscrConstraint
from .variable import Variable, VariableKind, VariableFactory, FieldAccess
from .config import Config
from .heap_model import (
    Field,
    FieldKind,
    attr,
    dict_keys,
    dynamic_attr,
    elem,
    elem_only,
    is_dunder_name,
    key,
)
from pyflow.analysis.alias.kcfa.graph.call_graph import (
    AbstractCallGraph,
    CallEdge,
    CallKind,
)
from .ir_translator import IRTranslator
from .context_selector import ContextSelector, AbstractContext
from .context import Ctx, Scope, CallSite
from .class_hierarchy import ClassHierarchyManager
from .builtin_api_handler import BuiltinSummaryManager
from .builtin_types import BUILTIN_EXCEPTION_NAMES
from .unknown_tracker import UnknownTracker, UnknownKind
from .object import *
from .object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ConstantObject,
    ModuleObject,
)
from .solver_interface import ISolverQuery
from .pointer_flow_graph import (
    PointerFlowGraph,
    PointerFlowEdge,
    PointerFlowNode,
    NormalNode,
    GuardNode,
    SelectorNode,
    ClassBindingNode,
    PointerFlowKind,
)
from .debug_monitor import DebugMonitor
from .processor import Processor
from .events import PointerEvent, PointerEventKind
from .call_binding import bind_arguments
from .stable_key import stable_token
from fnmatch import fnmatchcase
from .type_ref import TypeRef, TypeRefKind

__all__ = ["PointerSolver", "SolverQuery"]

logger = logging.getLogger(__name__)


#: Solver-synthesised call targets.  An empty points-to set means an optional
#: protocol hook is absent, or that the instance-construction plumbing found no
#: Python-level ``__new__``/``__init__`` -- not that user code is unmodelled.
_INTERNAL_CALL_PREFIXES = (
    "$getattribute@",
    "$getattr@",
    "$setattr@",
    "$delattr@",
    "$descriptor_get@",
    "$descriptor_set@",
    "$descriptor_delete@",
    "$optional_method@",
    "$optional_callee@",
    "$set_name@",
    "$init_subclass@",
    "$new@",
    "$new_result@",
    "$bound_init@",
    "$init_method@",
    "$init_fn@",
    "$init_base@",
    "$class@",
    "$class_result@",
    "$class_decorator@",
    "$class_decorated@",
    "$class_factory@",
    "$class_name@",
    "$class_namespace@",
    "$prepared_namespace@",
    "$original_bases@",
    "$effective_base@",
    "$mro_entries_receiver@",
    "$mro_entries_method@",
    "$mro_entries_result@",
)


class PointerSolver:
    """Compute a fixed point over constraints and pointer-flow edges.

    The solver consumes newly discovered constraints and points-to deltas from
    deterministic worklists.  Semantic processors handle Python-specific cases
    while this class coordinates allocation, propagation, calls, contexts, and
    statistics.
    """

    def __init__(
        self,
        state: "PointerAnalysisState",
        config: "Config",
        processor: "Processor",
        variable_factory: Optional["VariableFactory"] = None,
        ir_translator: Optional["IRTranslator"] = None,
        context_selector: Optional["ContextSelector"] = None,
        class_hierarchy: Optional["ClassHierarchyManager"] = None,
        builtin_manager: Optional["BuiltinSummaryManager"] = None,
        debug_monitor: "DebugMonitor" = None,
    ):
        """Initialize solver.

        Args:
            state: Analysis state
            config: Configuration
            ir_translator: IR translator for analyzing called functions
            context_selector: Context selector for call/alloc contexts
            function_registry: Map of function names to IR functions
            class_hierarchy: Class hierarchy manager for MRO
            builtin_manager: Builtin summary manager
            debug_monitor: Optional debug monitor for tracking
        """
        self.state = state
        self.config = config
        self.processor = processor
        self.ir_translator = ir_translator
        self.context_selector = context_selector
        self.class_hierarchy = class_hierarchy
        self.builtin_manager = builtin_manager
        self.variable_factory = variable_factory or VariableFactory()
        self._unknown_tracker = UnknownTracker()
        self._agenda_random = random.Random(config.worklist_seed + 2)
        self._debug_monitor = debug_monitor
        self.state.class_hierarchy = class_hierarchy
        self._frontend_complete = True
        self._semantic_complete = True
        self._incomplete_variables = defaultdict(list)
        self._incomplete_scopes = defaultdict(list)
        self._incomplete_variable_keys = defaultdict(set)
        self._incomplete_scope_keys = defaultdict(set)
        self._global_incomplete_reasons = []
        self._unresolved_project_imports: Dict[Any, List[str]] = defaultdict(list)
        self._truncated_project_imports: Dict[Any, List[str]] = defaultdict(list)
        self._lazy_expanded_modules: Set[Any] = set()
        self._module_path_lists: Dict[Any, ListObject] = {}
        self._module_for_path_list: Dict[Any, ModuleObject] = {}

        # Initialize builtin handler with state
        if self.builtin_manager:
            self.builtin_manager.set_state(state, self)
        self._reset()

    BUILTIN_FUNCTIONS = [
        "iter",
        "next",
        "aiter",
        "anext",
        "len",
        "enumerate",
        "zip",
        "map",
        "filter",
        "range",
        "slice",
        "reversed",
        "sorted",
        "sum",
        "min",
        "max",
        "all",
        "any",
        "list",
        "dict",
        "tuple",
        "set",
        "frozenset",
        "object",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "isinstance",
        "issubclass",
        "type",
        "hasattr",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "vars",
        "globals",
        "locals",
        "_namedtuple_init",
        "_namedtuple_fields",
        "callable",
        "_namedtuple_init",
        "_namedtuple_fields",
        "_match_class_attr",
        "super",
        "print",
        "input",
        "exit",
        "quit",
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "round",
        "abs",
        "repr",
        "hash",
        "id",
        "chr",
        "ord",
        "hex",
        "oct",
        "bin",
        "format",
        "divmod",
        "pow",
        "ascii",
        "complex",
        "bytearray",
        "memoryview",
        # Exception classes are callable builtins: ``assert`` lowering and
        # ``raise ValueError(...)`` construct them by name.
        "BaseException",
        "Exception",
        "AssertionError",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "AttributeError",
        "RuntimeError",
        "OSError",
        "NotImplementedError",
        "StopIteration",
        "FileNotFoundError",
        "ImportError",
        "ZeroDivisionError",
    ]
    for _exception_name in sorted(BUILTIN_EXCEPTION_NAMES):
        if _exception_name not in BUILTIN_FUNCTIONS:
            BUILTIN_FUNCTIONS.append(_exception_name)

    _IMPLICIT_BUILTINS = frozenset(
        {
            "AssertionError",
            "AttributeError",
            "IndexError",
            "KeyError",
            "OSError",
            "RuntimeError",
            "StopIteration",
            "TypeError",
            "ValueError",
            "ZeroDivisionError",
            "_match_class_attr",
            "bool",
            "dict",
            "iter",
            "list",
            "next",
            "object",
            "set",
            "_namedtuple_init",
            "_namedtuple_fields",
            "_match_class_attr",
            "super",
            "tuple",
            "type",
        }
    )

    @staticmethod
    def _module_referenced_names(scope: "Scope") -> Optional[Set[str]]:
        """Collect all ast.Name identifiers in a module if its AST is available."""
        module = getattr(getattr(scope, "stmt", None), "stmt", None)
        if not isinstance(module, ast.Module):
            return None
        names: Set[str] = set()
        for node in ast.walk(module):
            if isinstance(node, ast.Name):
                names.add(node.id)
        return names

    def initialize_builtins(self, scope: "Scope", context: "AbstractContext") -> None:
        """Initialize builtin function objects in a module-like scope.

        Builtins live in their own namespace at runtime.  Injecting them into
        the module's *own* global bindings merged them with a user binding of
        the same name (points-to sets are joined, never killed), so
        ``def open(...)`` or ``os.open`` also resolved to ``builtins.open``.
        Skip names the module binds itself so that shadowing behaves like
        Python.
        """
        shadowed = self._module_bound_names(scope)
        referenced: Optional[Set[str]] = None
        if (
            getattr(self.config, "lazy_builtins", True)
            and getattr(scope.stmt, "get_qualname", lambda: "")() != "builtins"
        ):
            ast_names = self._module_referenced_names(scope)
            if ast_names is not None and not (ast_names & {"exec", "eval"}):
                referenced = ast_names | self._IMPLICIT_BUILTINS
        for builtin_name in self.BUILTIN_FUNCTIONS:
            if builtin_name in shadowed:
                continue
            if referenced is not None and builtin_name not in referenced:
                continue
            builtin_obj = ObjectFactory.create_builtin_function(builtin_name, context)
            builtin_var = Variable(name=builtin_name, kind=VariableKind.GLOBAL)
            ctx_var = self.state.get_variable(scope, context, builtin_var)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(ctx_var),
                    PointsToSet.singleton(builtin_obj, arena=self.state.arena),
                )
            )
        if getattr(scope.stmt, "get_qualname", lambda: "")() != "_kcfa_descriptors":
            descriptor_builtins = ("classmethod", "staticmethod", "property")
            needed = [
                name
                for name in descriptor_builtins
                if name not in shadowed and (referenced is None or name in referenced)
            ]
            if needed:
                desc_mod = self.resolve_module_by_name("_kcfa_descriptors")
                if desc_mod is not None:
                    mod_obj = self.materialize_module(
                        scope, context, desc_mod, AllocSite(desc_mod, AllocKind.MODULE)
                    )
                    mod_scope = self.state.get_internal_scope(mod_obj)
                    if mod_scope is not None:
                        for name in needed:
                            src_var = self.state.get_variable(
                                mod_scope,
                                mod_scope.context,
                                Variable(name=name, kind=VariableKind.GLOBAL),
                            )
                            dst_var = self.state.get_variable(
                                scope,
                                context,
                                Variable(name=name, kind=VariableKind.GLOBAL),
                            )
                            self.state._add_var_points_flow(src_var, dst_var)

    @staticmethod
    def _module_bound_names(scope: "Scope") -> Set[str]:
        """Return the names bound by a module's top-level statements."""
        module = getattr(getattr(scope, "stmt", None), "stmt", None)
        if not isinstance(module, ast.Module):
            return set()

        names: Set[str] = set()

        def add_target(target) -> None:
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    add_target(element)
            elif isinstance(target, ast.Starred):
                add_target(target.value)

        for stmt in module.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    add_target(target)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                add_target(stmt.target)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                add_target(stmt.target)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        add_target(item.optional_vars)
            elif isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for handler in stmt.handlers:
                    if handler.name:
                        names.add(handler.name)
        return names

    def _reset(self) -> None:
        self._iteration = 0
        self._fixpoint_complete = False
        self._complete = False
        self._analyzed_functions = set()
        self._stats: Dict[str, int] = {"iterations": 0, "constraints_applied": 0}
        self._modules = set()
        self._module_objects = {}
        self._dispatched_class_factories = set()
        self._class_original_bases = {}
        self._class_namespaces = {}
        self._class_name_variables = {}
        self._class_object_variables = {}
        self._installed_class_variant_hooks = set()
        self._installed_class_owner_hooks = set()
        self._published_type_new = set()
        self._scheduled_optional_calls = set()
        self._dead_guarded_vars = set()
        self._installed_slot_descriptors = set()
        self._dynamic_type_irs: Dict[Any, IRClass] = {}
        self._dynamic_type_classes: Dict[Tuple[Any, ...], ClassObject] = {}
        self._expanded_dynamic_code = set()
        self._compiled_code_sources: Dict[AbstractObject, Ctx[Any]] = {}
        self._sys_modules_watched: Set[Tuple[Any, ...]] = set()
        self._widened_points_to_nodes = set()
        self._enum_members_installed = set()
        self._enum_bound_classes = set()
        self._opaque_isinstance_classes = set()
        self._enum_member_names = defaultdict(set)
        self._dataclass_field_names = defaultdict(set)
        self._native_effects_ref = None
        self._native_effect_match_cache = {}
        self._native_exhaustive_cache = {}
        self._synced_ssa_scopes = set()
        self._is_summary_solver: bool = False
        self._shared_module_summaries: Dict[Any, Any] = {}
        self._active_scc: Set[Any] = set()
        self._solving_modules: Set[Any] = set()
        self._cached_module_sccs: Optional[Tuple[List[Tuple[Any, ...]], Dict[Any, int]]] = None
        self._cached_module_graph_sig: Optional[Tuple[int, int]] = None
        self._hydrated_summaries: Dict[Any, Any] = {}
        self._hydrated_scc_ids: Set[Any] = set()
        self._summarized_constraints: Set[Tuple[Any, Any]] = set()
        self._closed_function_summaries: Dict[Any, Any] = {}
        self._non_closable_modules: Set[Any] = set()
        self._hydrated_var_pts: Dict[Any, PointsToSet] = {}
        self._hydrated_field_pts: Dict[Any, PointsToSet] = {}
        self._hydrated_heap_keys: Set[Any] = set()
        self._hydrated_field_access_keys: Set[Any] = set()
        self._hydrated_field_presence_keys: Set[Any] = set()
        self._hydrated_dynamic_attr_written: Set[Any] = set()
        self._hydrated_populated_protocol_fields: Set[Any] = set()
        self._hydrated_precise_containers: Set[Any] = set()
        self._hydrated_length_mutated_lists: Set[Any] = set()
        self._hydrated_sequence_copy_sources: Set[Any] = set()
        self._hydrated_sequence_copy_indices: Dict[Any, Set[int]] = defaultdict(set)
        self._hydrated_internal_scope_keys: Set[Any] = set()
        self._hydrated_obj_scope_keys: Set[Any] = set()
        self._hydrated_cell_var_keys: Set[Any] = set()
        self._hydrated_global_var_keys: Set[Any] = set()
        self._hydrated_nonlocal_var_keys: Set[Any] = set()
        self._hydrated_class_variants: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_invalid_class_variants: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_effective_bases: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_class_slots_keys: Set[Any] = set()
        self._hydrated_class_hierarchy_edges: Set[Any] = set()
        self._hydrated_enum_names: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_enum_installed: Set[Any] = set()
        self._hydrated_enum_bound: Set[Any] = set()
        self._hydrated_slot_descriptors: Set[Any] = set()
        self._hydrated_dataclass_names: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_ssa_live_keys: Set[Any] = set()
        self._hydrated_escaped: Set[Any] = set()
        self._hydrated_call_edges: Set[Any] = set()
        self._hydrated_pfg_edges: Set[Any] = set()
        self._hydrated_pfg_node_pts: Dict[Any, PointsToSet] = {}
        self._hydrated_class_inheritance_lookups: Dict[Any, Set[Any]] = defaultdict(set)
        self._hydrated_dynamic_attr_readers: Set[Tuple[Any, Any, Any, Any]] = set()
        self._hydrated_event_indices: Set[int] = set()
        self._hydrated_def_indices: Set[int] = set()
        self._hydrated_constraint_pairs: Set[Tuple[Any, Any]] = set()
        self._hydrated_unknown_indices: Set[int] = set()
        self._hydrated_incomplete_var_keys: Set[Tuple[Any, str, str]] = set()
        self._hydrated_incomplete_scope_keys: Set[Tuple[Any, str, str]] = set()
        self._hydrated_global_incomplete_keys: Set[Tuple[str, str]] = set()
        self._post_fixpoint_checks: list = []
        self._pending_empty_subscripts: list = []
        self._flushed_empty_subscripts: Set[Any] = set()
        self._pending_empty_attr_builtins: list = []
        self._flushed_empty_attr_builtins: Set[Any] = set()
        self._pending_empty_type_guards: list = []
        self._flushed_empty_type_guards: Set[Any] = set()

    def register_post_fixpoint_check(self, check) -> None:
        self._post_fixpoint_checks.append(check)

    def record_empty_subscript(self, scope: "Scope", constraint: "Constraint") -> None:
        self._pending_empty_subscripts.append((scope, constraint))

    def _flush_pending_empty_subscripts(self) -> bool:
        if not self._pending_empty_subscripts:
            return False
        added = False
        pending = self._pending_empty_subscripts
        self._pending_empty_subscripts = []
        for scope, constraint in pending:
            key = (scope, constraint)
            if key in self._flushed_empty_subscripts or key in self._summarized_constraints:
                continue
            self._flushed_empty_subscripts.add(key)
            index = self.state.get_variable(scope, scope.context, constraint.index)
            if not self.state.get_points_to(index).is_empty():
                continue
            if isinstance(constraint, LoadSubscrConstraint):
                # Emulate unresolved subscript load through ContainerProcessor
                # once normal work drains so resolved indices stay precise.
                base_ctx = self.state.get_variable(scope, scope.context, constraint.base)
                empty_pts = self.state._empty_pts
                self.add_constraint(
                    scope,
                    scope.context,
                    LoadConstraint(constraint.base, elem(), constraint.target),
                )
                added = True
            elif isinstance(constraint, StoreSubscrConstraint):
                self.add_constraint(
                    scope,
                    scope.context,
                    StoreConstraint(constraint.base, elem(), constraint.source),
                )
                self.add_constraint(
                    scope,
                    scope.context,
                    StoreConstraint(constraint.base, elem_only(), constraint.source),
                )
                self.add_constraint(
                    scope,
                    scope.context,
                    StoreConstraint(constraint.base, dict_keys(), constraint.index),
                )
                added = True
        return added

    def _flush_pending_empty_attr_builtins(self) -> bool:
        if not self._pending_empty_attr_builtins:
            return False
        added = False
        pending = self._pending_empty_attr_builtins
        self._pending_empty_attr_builtins = []
        for scope, context, call, builtin_obj in pending:
            key = (scope, context, call, builtin_obj)
            if key in self._flushed_empty_attr_builtins:
                continue
            self._flushed_empty_attr_builtins.add(key)
            name_ctx = self.state.get_variable(scope, context, call.args[1])
            if not self.state.get_points_to(name_ctx).is_empty():
                continue
            self._handle_builtin_call(scope, context, call, builtin_obj, allow_empty_attr_name=True)
            added = True
        return added

    def _flush_pending_empty_type_guards(self) -> bool:
        if not self._pending_empty_type_guards:
            return False
        added = False
        pending = self._pending_empty_type_guards
        self._pending_empty_type_guards = []
        for guard_key, flush_cb in pending:
            if guard_key in self._flushed_empty_type_guards:
                continue
            self._flushed_empty_type_guards.add(guard_key)
            if flush_cb():
                added = True
        return added

    def _reset_iteration_state(self) -> None:
        self._iteration = 0
        self._fixpoint_complete = False
        self._complete = False
        self._stats = {"iterations": 0, "constraints_applied": 0}

    def mark_frontend_incomplete(self) -> None:
        self._frontend_complete = False

    def mark_semantic_incomplete(
        self,
        *,
        variables=(),
        scopes=(),
        kind: str = "semantic_incomplete",
        message: str = "semantic operation was not modeled exhaustively",
    ) -> None:
        self._semantic_complete = False
        reason = {"kind": kind, "message": message}
        variables = tuple(variables)
        scopes = tuple(scopes)
        if not variables and not scopes:
            if reason not in self._global_incomplete_reasons:
                self._global_incomplete_reasons.append(reason)
            return
        key = (kind, message)
        for variable in variables:
            if key not in self._incomplete_variable_keys[variable]:
                self._incomplete_variable_keys[variable].add(key)
                self._incomplete_variables[variable].append(reason)
        for scope in scopes:
            if key not in self._incomplete_scope_keys[scope]:
                self._incomplete_scope_keys[scope].add(key)
                self._incomplete_scopes[scope].append(reason)

    def add_constraint(
        self, scope: "Scope", context: "AbstractContext", constraint: "Constraint"
    ) -> None:
        if not self.state.record_constraint_definition(scope, context, constraint):
            return
        ir_stmt = getattr(scope, "stmt", None)
        if (
            self.ir_translator is not None
            and ir_stmt is not None
            and ir_stmt not in self._synced_ssa_scopes
        ):
            self._synced_ssa_scopes.add(ir_stmt)
            for name, live_vars in self.ir_translator.get_ssa_live_variables(ir_stmt).items():
                self.state.record_ssa_live_variables(ir_stmt, name, live_vars)
        self.processor.handle_new_constraint(self, scope, constraint)

        if isinstance(constraint, CopyConstraint):
            self.state._static_constraints.append((scope, context, constraint))
        elif isinstance(constraint, GuardNarrowConstraint):
            self.state._static_constraints.append((scope, context, constraint))
        elif isinstance(constraint, AllocConstraint):
            self.state._static_constraints.append((scope, context, constraint))
        elif isinstance(constraint, AwaitConstraint):
            awaitable = self.state.get_variable(scope, context, constraint.awaitable)
            target = constraint.target
            if target is not None:
                self.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=constraint.awaitable,
                        field=attr("$await_result"),
                        target=target,
                        site=constraint.site,
                    ),
                )
                self.add_constraint(
                    scope,
                    context,
                    LoadConstraint(
                        base=constraint.awaitable,
                        field=elem(),
                        target=target,
                        site=constraint.site,
                    ),
                )

            site_statement = constraint.site or scope.stmt
            call_site = CallSite(
                statement=site_statement,
                scope_name=(
                    scope.stmt.get_qualname()
                    if hasattr(scope.stmt, "get_qualname")
                    else str(scope.stmt)
                ),
            )

            def install_user_await_protocol() -> None:
                for awaitable_obj in self.state.get_points_to(awaitable):
                    if isinstance(awaitable_obj, (CoroutineObject, GeneratorObject)) or (
                        getattr(getattr(awaitable_obj, "alloc_site", None), "kind", None)
                        is AllocKind.COROUTINE
                    ):
                        continue
                    if not isinstance(awaitable_obj, InstanceObject):
                        affected = (
                            (self.state.get_variable(scope, context, target),)
                            if target is not None
                            else ()
                        )
                        self.mark_semantic_incomplete(
                            variables=affected,
                            scopes=() if affected else (scope,),
                            kind="await_protocol_unmodeled",
                            message="await result came from an unmodeled awaitable object",
                        )
                        if target is not None:
                            self.add_constraint(
                                scope,
                                context,
                                AllocConstraint(
                                    target=target,
                                    alloc_site=AllocSite(site_statement, AllocKind.UNKNOWN),
                                ),
                            )
                        continue

                    protocol_key = ("await-protocol", scope, context, constraint, awaitable_obj)
                    if protocol_key in self._scheduled_optional_calls:
                        continue
                    self._scheduled_optional_calls.add(protocol_key)
                    target_var = (
                        self.state.get_variable(scope, context, target)
                        if target is not None
                        else None
                    )
                    if target_var is not None:
                        self.mark_semantic_incomplete(
                            variables=(target_var,),
                            kind="await_protocol_incomplete",
                            message="user-defined __await__ execution may raise or suspend dynamically",
                        )

                    method = self.variable_factory.make_variable(
                        f"$await_method@{stable_token(protocol_key)}", VariableKind.TEMPORARY
                    )
                    iterator = self.variable_factory.make_variable(
                        f"$await_iterator@{stable_token(protocol_key)}", VariableKind.TEMPORARY
                    )
                    self.add_constraint(
                        scope,
                        context,
                        AttrReadConstraint(
                            base=constraint.awaitable,
                            attr="__await__",
                            target=method,
                            call_site=call_site,
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=method,
                            args=(),
                            kwargs=(),
                            target=iterator,
                            call_site=call_site,
                        ),
                    )
                    next_function = self.variable_factory.make_variable(
                        f"$await_next@{stable_token(protocol_key)}", VariableKind.TEMPORARY
                    )
                    next_function_ctx = self.state.get_variable(scope, context, next_function)
                    self.handle_new_points_to(
                        next_function_ctx,
                        scope,
                        PointsToSet.singleton(
                            ObjectFactory.create_builtin_function("next", context),
                            arena=self.state.arena,
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=next_function,
                            args=(iterator,),
                            kwargs=(),
                            target=target,
                            call_site=call_site,
                        ),
                    )
                    if target is not None:
                        for await_field in (attr("$yield_from_return"), attr("$await_result")):
                            self.add_constraint(
                                scope,
                                context,
                                LoadConstraint(
                                    base=iterator,
                                    field=await_field,
                                    target=target,
                                ),
                            )

            self.state.dependencies.subscribe(
                ("await-protocol", scope, context, constraint),
                (awaitable,),
                install_user_await_protocol,
                run_initial=True,
            )
        else:
            if isinstance(constraint, LoadConstraint):
                base = self.state.get_variable(scope, context, constraint.base)
                self.state.constraints.add(scope, base, constraint)
                # CRITICAL: If base already has objects, apply the constraint immediately
                base_pts = self.state.get_points_to(base)
                if len(base_pts) > 0:
                    self._apply_load(scope, base, constraint, base_pts)
            elif isinstance(constraint, StoreConstraint):
                base = self.state.get_variable(scope, context, constraint.base)
                self.state.constraints.add(scope, base, constraint)
                # CRITICAL: If base already has objects, apply the constraint immediately
                base_pts = self.state.get_points_to(base)
                if len(base_pts) > 0:
                    self._apply_store(scope, base, constraint, base_pts)
            elif isinstance(constraint, CallConstraint):
                callee = self.state.get_variable(scope, context, constraint.callee)
                callee_pts = self.state.get_points_to(callee)
                if callee_pts.is_empty():
                    self.state.constraints.add(scope, callee, constraint)
                else:
                    # Lazy call activation: copy callee pts into a fresh temp var
                    # so the call constraint is triggered via normal propagation.
                    lazy_callee = self.variable_factory.make_variable(
                        f"$call_lazy@{constraint.call_site.short_id()}@{constraint.callee.name}",
                        VariableKind.TEMPORARY,
                    )
                    lazy_ctx = self.state.get_variable(scope, context, lazy_callee)
                    lazy_constraint = CallConstraint(
                        callee=lazy_callee,
                        args=constraint.args,
                        kwargs=constraint.kwargs,
                        target=constraint.target,
                        call_site=constraint.call_site,
                        starred=constraint.starred,
                    )
                    self.state.constraints.add(scope, lazy_ctx, lazy_constraint)
                    self.state._static_constraints.append(
                        (
                            scope,
                            context,
                            CopyConstraint(source=constraint.callee, target=lazy_callee),
                        )
                    )
            elif isinstance(constraint, InheritanceConstraint):
                base = self.state.get_variable(scope, context, constraint.base)
                self.state.constraints.add(scope, base, constraint)
            elif isinstance(constraint, SemanticGapConstraint):
                if constraint.target is not None:
                    target = self.state.get_variable(scope, context, constraint.target)
                    self.mark_semantic_incomplete(
                        variables=(target,),
                        kind=constraint.kind,
                        message=constraint.message,
                    )
                else:
                    self.mark_semantic_incomplete(
                        scopes=(scope,),
                        kind=constraint.kind,
                        message=constraint.message,
                    )
            elif isinstance(constraint, ContainerPreciseConstraint):
                target = self.state.get_variable(scope, context, constraint.target)
                self.state._precise_container_targets.add(target)

                def mark_precise(target=target) -> None:
                    for obj in self.state.get_points_to(target):
                        if isinstance(obj, (ListObject, TupleObject, DictObject)):
                            self.state._precise_container_objects.add(obj)

                mark_precise()
                self.state.dependencies.subscribe(
                    ("precise-container", scope, context, constraint),
                    (target,),
                    mark_precise,
                    run_initial=True,
                )

    def solve_to_fixpoint(self) -> None:
        logger.info("Starting constraint solving")
        max_iter = self.config.max_iterations

        for _ in self:
            # Update debug monitor iteration
            if self._debug_monitor:
                self._debug_monitor.set_iteration(self._iteration)
            # Log progress periodically
            log_interval = (
                self.config.debug_log_interval if self.config.enable_debug_monitor else 1000
            )
            if self._iteration % log_interval == 0:
                logger.info(
                    f"Iteration {self._iteration}, worklist size {len(self.state._worklist)}, objs: {len(self.state._heap.objects)}, "
                    f"call_edges: {len(self.state.call_graph.edges)}, plain_call_edges: {self.state.call_graph.num_plain_edges()}"
                )
                # Record iteration snapshot
                self._log_solver_state()
            if self._iteration >= max_iter:
                logger.warning(f"Reached max iterations {max_iter}")

        self._stats["iterations"] = self._iteration
        self._fixpoint_complete = (
            self.state._worklist.empty()
            and not self.state._static_constraints
            and not self.state.dependencies.has_pending()
        )
        self.state._construction_inputs_sealed = self._fixpoint_complete
        if not self._fixpoint_complete:
            self._unknown_tracker.record(
                UnknownKind.SOLVER_BUDGET,
                "<solver>",
                f"fixpoint not reached after {self.config.max_iterations} iterations",
            )
        self._record_empty_callees()
        self._record_unresolved_subscripts()
        for check in self._post_fixpoint_checks:
            check()
        self._complete = (
            self._fixpoint_complete and self._frontend_complete and self._semantic_complete
        )
        logger.info(f"Processed {len(self._modules)} modules: {self._modules}")
        logger.info(f"Call Constraints: {len(self.state.constraints.get_by_type(CallConstraint))}")
        abs_nodes = set([node.stmt.get_qualname() for node in self.state._call_graph.get_nodes()])
        logger.info(
            f"Call graph: {self.state._call_graph} node: {len(self.state._call_graph.get_nodes())} edge: {self.state._call_graph.get_number_of_edges()}"
        )
        logger.info(
            f"    absolute nodes: { len(abs_nodes) } absolute edges: { self.state._call_graph.num_plain_edges() }"
        )
        logger.info(
            f"Pointer flow graph: {self.state._pointer_flow_graph} node: {len(self.state._pointer_flow_graph.get_nodes())} edge: {len(self.state._pointer_flow_graph.get_edges())}"
        )
        if self._fixpoint_complete:
            logger.info(f"Converged after {self._iteration} iterations")
        else:
            logger.warning(f"Stopped after solver budget at {self._iteration} iterations")

    def _sites_with_callable_targets(self, constraints) -> Set[str]:
        """Index call sites with a resolved callable in one constraint pass.

        ``obj(...)`` on a non-callable value is re-dispatched through
        ``$call@<site>``.  When the same call also has a real target (a
        may-call of ``None`` and a decorator), the empty re-dispatch is not an
        analysis gap.
        """
        sites = set()
        arena = self.state.arena
        target_mask = arena.callable_target_mask
        if not target_mask:
            return sites
        for scope, constraint in constraints:
            if (scope, constraint) in self._summarized_constraints:
                continue
            if not isinstance(constraint, CallConstraint):
                continue
            if constraint.callee.name.startswith(("$call@", "$metaclass_call@")):
                continue
            callee = self.state.get_variable(scope, scope.context, constraint.callee)
            pts = self.state.get_points_to(callee)
            if pts.is_empty():
                continue
            pts_arena = pts.arena
            mask = target_mask if pts_arena is arena else pts_arena.callable_target_mask
            if (pts.objs_mask | pts.classmethods_mask | pts.instancemethods_mask) & mask:
                sites.add(str(constraint.call_site))
        return sites

    def _super_bound_variable_names(self) -> Set[str]:
        """Names of variables that hold objects produced by ``super()``."""
        names: Set[str] = set()
        if not self.state._super_vars:
            return names
        for cvar in self.state._super_vars:
            name = getattr(getattr(cvar, "content", cvar), "name", None)
            if name:
                names.add(name)
        return names

    def _attribute_base_names(self) -> Dict[str, Set[str]]:
        """Map each attribute-load target name to the names it is loaded from."""
        bases: Dict[str, Set[str]] = {}
        for _scope, constraint in self.state.constraints.all():
            if not isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                continue
            target = getattr(constraint, "target", None)
            base = getattr(constraint, "base", None)
            if target is None or base is None:
                continue
            bases.setdefault(target.name, set()).add(base.name)
        return bases

    @staticmethod
    def _is_super_attribute_probe(
        constraint: "CallConstraint",
        super_names: Set[str],
        attribute_bases: Dict[str, Set[str]],
    ) -> bool:
        """Whether the callee was loaded from an object produced by ``super()``."""
        bases = attribute_bases.get(constraint.callee.name)
        return bool(bases) and bool(bases & super_names)

    def _dead_guarded_derived_targets(
        self, constraints: List[Tuple["Scope", "Constraint"]]
    ) -> Set[Tuple["Scope", "Variable"]]:
        """Index variables populated by one-step attribute/copy from dead vars."""
        dead_vars = self._dead_guarded_vars
        if not dead_vars:
            return set()
        derived: Set[Tuple[Scope, Variable]] = set()
        get_var = self.state.get_variable
        for sc, c in constraints:
            if isinstance(c, AttrReadConstraint):
                if get_var(sc, sc.context, c.base) in dead_vars:
                    derived.add((sc, c.target))
            elif isinstance(c, CopyConstraint):
                if get_var(sc, sc.context, c.source) in dead_vars:
                    derived.add((sc, c.target))
        return derived

    def _is_guard_pruned_callee(
        self, scope: "Scope", constraint: "CallConstraint", callee: Ctx[Any]
    ) -> bool:
        """Return True when ``callee`` stems from a branch guard proven false in ``scope``."""
        if not self._dead_guarded_vars:
            return False
        if callee in self._dead_guarded_vars:
            return True
        return (scope, constraint.callee) in self._dead_guarded_derived_targets(
            self.state.constraints.all()
        )

    def _record_empty_callees(self) -> None:
        """Make unresolved calls fail-visible after the points-to fixpoint."""
        seen = set()
        super_names = self._super_bound_variable_names()
        attribute_bases = self._attribute_base_names()
        constraints = self.state.constraints.all()
        dead_derived_targets = self._dead_guarded_derived_targets(constraints)
        dead_guarded_vars = self._dead_guarded_vars
        callable_sites = self._sites_with_callable_targets(constraints)
        for scope, constraint in constraints:
            if (scope, constraint) in self._summarized_constraints:
                continue
            if not isinstance(constraint, CallConstraint):
                continue
            if constraint.callee.name.startswith(_INTERNAL_CALL_PREFIXES):
                # These constraints probe optional protocol hooks.  An empty
                # callee means the hook is absent, not that analysis failed.
                continue
            if constraint.callee.name.startswith(("$call@", "$metaclass_call@")) and (
                str(constraint.call_site) in callable_sites
            ):
                continue
            if self._is_super_attribute_probe(constraint, super_names, attribute_bases):
                # ``super().attr`` walks the MRO; a builtin base (``dict``,
                # ``type``, ``Exception``) has no Python-level attribute to
                # find, which is not an analysis gap.
                continue
            callee = self.state.get_variable(scope, scope.context, constraint.callee)
            if not self.state.get_points_to(callee).is_empty():
                continue
            if dead_guarded_vars and (
                callee in dead_guarded_vars or (scope, constraint.callee) in dead_derived_targets
            ):
                continue
            key = (scope, constraint)
            if key in seen:
                continue
            seen.add(key)
            self._unknown_tracker.record(
                UnknownKind.CALLEE_EMPTY,
                str(constraint.call_site),
                f"call target has an empty points-to set: {constraint.callee}",
                context=str(scope.context),
            )
            affected = ()
            if constraint.target is not None:
                affected = (self.state.get_variable(scope, scope.context, constraint.target),)
            self.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
                kind=UnknownKind.CALLEE_EMPTY.value,
                message=f"call target is unresolved: {constraint.callee}",
            )

    def _record_unresolved_subscripts(self) -> None:
        """Make subscripts with no resolvable index fail-visible.

        ``LoadSubscrConstraint`` is only applied once the index has a
        points-to set.  When the index stays empty (typically because an
        unmodelled operation produced it) the read silently returned nothing;
        report the affected target as incomplete instead.
        """
        for scope, constraint in self.state.constraints.all():
            if (scope, constraint) in self._summarized_constraints:
                continue
            if not isinstance(constraint, LoadSubscrConstraint):
                continue
            index = self.state.get_variable(scope, scope.context, constraint.index)
            if not self.state.get_points_to(index).is_empty():
                continue
            affected = ()
            if constraint.target is not None:
                affected = (self.state.get_variable(scope, scope.context, constraint.target),)
            self.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
                kind=UnknownKind.CALLEE_EMPTY.value,
                message=f"subscript index is unresolved: {constraint.index}",
            )

    def __iter__(self):
        self._reset_iteration_state()
        return self

    def __next__(self) -> "PointerAnalysisState":
        has_work = (
            not self.state._worklist.empty()
            or self.state._static_constraints
            or self.state.dependencies.has_pending()
        )
        if not has_work and self._iteration < self.config.max_iterations:
            flushed_sub = self._flush_pending_empty_subscripts()
            flushed_attr = self._flush_pending_empty_attr_builtins()
            flushed_guards = self._flush_pending_empty_type_guards()
            if flushed_sub or flushed_attr or flushed_guards:
                has_work = (
                    not self.state._worklist.empty()
                    or bool(self.state._static_constraints)
                    or self.state.dependencies.has_pending()
                )
        if has_work and self._iteration < self.config.max_iterations:
            self._iteration += 1
            available = []
            if self.state._static_constraints:
                available.append("static")
            if self.state.dependencies.has_pending():
                available.append("dependency")
            if not self.state._worklist.empty():
                available.append("dynamic")
            selected = (
                self._agenda_random.choice(available)
                if self.config.worklist_policy == "random"
                else available[0]
            )
            if selected == "static":
                scope, ctx, constraint = self.state.pop_static_constraint()
                return self._apply_static(scope, ctx, constraint)
            if selected == "dependency":
                self.state.dependencies.run_next()
                return self.state
            scope, node, pts = self.state._worklist.pop()
            return self._apply_dynamic(scope, node, pts)

        raise StopIteration

    def _apply_dynamic(
        self, scope: "Scope", node: "PointerFlowNode", pts: "PointsToSet"
    ) -> "PointerAnalysisState":
        if isinstance(node, NormalNode):
            assert isinstance(node.var, Ctx), f"node.var must be a Ctx, but got {type(node.var)}"
        pts, diff = self._widen_points_to_if_needed(node, pts)
        if not diff.is_empty():
            if node in self._widened_points_to_nodes:
                self.state.replace_points_to(node, pts)
            else:
                self.state.set_points_to(node, diff)

            # apply the constraints associated with the variable
            if isinstance(node, NormalNode):
                self.processor.handle_pts(self, node.var, scope, diff)

                if node in self._widened_points_to_nodes:
                    self.state.replace_points_to(node.var, pts)
                else:
                    self.state.set_points_to(node.var, diff)
                for constraint_scope, constraint in self.state.constraints.iter_scoped_by_variable(
                    node.var
                ):
                    self._apply_constraint(constraint_scope, node.var, constraint, diff)

            for succ, succ_pts in self.state.pointer_flow_graph.propagate(node, diff):
                succ_pts = succ_pts - self.state.get_points_to(succ)
                if succ_pts.is_empty():
                    continue
                succ_scope = succ.var.scope if isinstance(succ, NormalNode) else None
                self.state._worklist.add((succ_scope, succ, succ_pts))
        return self.state

    from .object import summarize_object

    _DUNDER_GET = attr("__get__")
    _DUNDER_SET = attr("__set__")
    _DUNDER_DELETE = attr("__delete__")
    _DUNDER_GETATTRIBUTE = attr("__getattribute__")
    _DUNDER_GETATTR = attr("__getattr__")
    _DUNDER_SETATTR = attr("__setattr__")
    _DUNDER_DELATTR = attr("__delattr__")
    _DYNAMIC_ATTR_FIELD = dynamic_attr()

    def _widen_points_to_if_needed(
        self,
        node: "PointerFlowNode",
        incoming: "PointsToSet",
    ) -> Tuple["PointsToSet", "PointsToSet"]:
        """Apply the configured finite-height abstraction to one PFG node."""
        limit = self.config.max_points_to_size
        current = self.state.get_points_to(node)
        if limit is None:
            return current.union(incoming), incoming - current

        already_widened = node in self._widened_points_to_nodes
        if already_widened and len(current) >= limit:
            return current, self.state._empty_pts

        combined = current.union(incoming)
        if not already_widened and len(combined) <= limit:
            return combined, incoming - current

        summarized = self.state.arena.summarize(incoming if already_widened else combined)
        if already_widened:
            new_summaries = summarized - current
            remaining = max(0, limit - len(current))
            if len(new_summaries) > remaining:
                new_summaries = PointsToSet.from_objects(
                    sorted(new_summaries, key=stable_token)[:remaining],
                    arena=self.state.arena,
                )
            widened = current.union(new_summaries)
            return widened, new_summaries

        # Context truncation normally collapses recursive alternatives below
        # the threshold.  If distinct allocation sites still exceed it, keep
        # a deterministic bounded subset and expose the loss via completeness
        # metadata instead of allowing unbounded growth.
        if len(summarized) > limit:
            summarized = PointsToSet.from_objects(
                sorted(summarized, key=stable_token)[:limit],
                arena=self.state.arena,
            )

        if not already_widened:
            self._widened_points_to_nodes.add(node)
            reason = (
                f"points-to set exceeded max_points_to_size={limit}; "
                "context alternatives were widened"
            )
            self._unknown_tracker.record(
                UnknownKind.POINTS_TO_WIDENING,
                str(node),
                reason,
            )
            if isinstance(node, NormalNode):
                self.mark_semantic_incomplete(
                    variables=(node.var,),
                    kind=UnknownKind.POINTS_TO_WIDENING.value,
                    message=reason,
                )
            else:
                downstream_vars = []
                visited_nodes = {node}
                queue_nodes = deque([node])
                graph = self.state.pointer_flow_graph
                while queue_nodes and len(downstream_vars) < 32:
                    cur = queue_nodes.popleft()
                    for edge in graph.get_succs(cur):
                        tgt = edge.target
                        if tgt in visited_nodes:
                            continue
                        visited_nodes.add(tgt)
                        if isinstance(tgt, NormalNode):
                            downstream_vars.append(tgt.var)
                        else:
                            queue_nodes.append(tgt)
                self.mark_semantic_incomplete(
                    variables=tuple(downstream_vars),
                    kind=UnknownKind.POINTS_TO_WIDENING.value,
                    message=reason,
                )

        return summarized, summarized - current

    def _log_solver_state(self):
        """Log periodic snapshot of solver state for debugging."""
        if not self._debug_monitor or not self._debug_monitor.enabled:
            return

        self._debug_monitor.record_iteration_snapshot(
            worklist_size=len(self.state._worklist),
            call_edges=self.state._call_graph.num_plain_edges(),
            pfg_edges=len(self.state.pointer_flow_graph.get_edges()),
            num_variables=len(self.state._env),
            num_objects=len(self.state._heap.objects),
        )

    def _apply_static(self, scope: "Scope", context: "AbstractContext", constraint: "Constraint"):
        self._stats["constraints_applied"] += 1
        if isinstance(constraint, AllocConstraint):
            self._apply_alloc(scope, context, constraint)
        elif isinstance(constraint, CopyConstraint):
            self._apply_copy(scope, context, constraint)
        elif isinstance(constraint, GuardNarrowConstraint):
            self._apply_guard_narrow(scope, context, constraint)

    def _apply_constraint(
        self, scope: "Scope", variable: Ctx[Any], constraint: "Constraint", diff: "PointsToSet"
    ) -> bool:
        self._stats["constraints_applied"] += 1
        self.processor.handle_constraint(self, variable, scope, constraint, diff)

        # Here shoud add supports for Imports
        if isinstance(constraint, LoadConstraint):
            return self._apply_load(scope, variable, constraint, diff)
        elif isinstance(constraint, StoreConstraint):
            return self._apply_store(scope, variable, constraint, diff)
        elif isinstance(constraint, CallConstraint):
            return self._apply_call(scope, variable, constraint, diff)
        elif isinstance(constraint, InheritanceConstraint):
            return self._apply_inheritance(scope, variable, constraint, diff)

    def _apply_copy(self, scope: "Scope", context: "AbstractContext", c: "CopyConstraint"):
        """Apply copy constraint: target = source."""
        src = self.state.get_variable(scope, context, c.source)
        tgt = self.state.get_variable(scope, context, c.target)
        self.state._add_var_points_flow(src, tgt)

    def _class_has_dynamic_instancecheck(self, cls_obj: ClassObject) -> bool:
        """Return True when ``isinstance(x, cls_obj)`` cannot be decided from MRO alone."""
        if cls_obj in self._opaque_isinstance_classes:
            return True
        if getattr(getattr(cls_obj.ir, "stmt", None), "_pyflow_protocol", False):
            return True
        variants = self.state.class_variants(cls_obj)
        if not variants:
            return True
        for variant in variants:
            if variant.widened or variant.metaclass.is_opaque:
                return True
            if variant.metaclass.kind is TypeRefKind.USER and isinstance(
                variant.metaclass.target, ClassObject
            ):
                m_variants = self.state.class_variants(variant.metaclass.target)
                if not m_variants:
                    return True
                for m_var in m_variants:
                    if m_var.widened:
                        return True
                    for m_ref in m_var.mro:
                        if m_ref.kind is TypeRefKind.USER and isinstance(m_ref.target, ClassObject):
                            declared = m_ref.target.ir.get_definitely_declared_names()
                            if "__instancecheck__" in declared or "__subclasscheck__" in declared:
                                return True
            for ref in variant.mro:
                if ref.target is not None and isinstance(ref.target, ClassObject):
                    if getattr(getattr(ref.target.ir, "stmt", None), "_pyflow_protocol", False):
                        return True
                    if "__subclasshook__" in ref.target.ir.get_definitely_declared_names():
                        return True
                ref_name = (
                    ref.target.ir.get_qualname()
                    if ref.target is not None and hasattr(ref.target, "ir")
                    else ref.name
                )
                if ref_name and ref_name.rsplit(".", 1)[-1] == "Protocol":
                    return True
        return False

    def _object_matches_guard_types(
        self, obj: AbstractObject, allowed_types: Tuple[AbstractObject, ...]
    ) -> bool:
        """Conservatively test whether ``obj`` can satisfy ``isinstance(obj, allowed_types)``."""
        if not allowed_types:
            return True
        if not all(isinstance(t, (ClassObject, BuiltinClassObject)) for t in allowed_types):
            return True
        if not isinstance(
            obj,
            (
                InstanceObject,
                BuiltinInstanceObject,
                ConstantObject,
                ListObject,
                TupleObject,
                DictObject,
                SetObject,
            ),
        ):
            # Preserve NativeObject, AllocKind.UNKNOWN, AbstractObject, functions, etc.
            return True
        builtin_names = {t.builtin_name for t in allowed_types if isinstance(t, BuiltinClassObject)}
        class_objs = {t for t in allowed_types if isinstance(t, ClassObject)}
        if "object" in builtin_names:
            return True
        for cls_obj in class_objs:
            if self._class_has_dynamic_instancecheck(cls_obj):
                return True

        if isinstance(obj, InstanceObject):
            variants = self.state.class_variants(obj.class_obj)
            if not variants:
                return True
            for variant in variants:
                if variant.widened:
                    return True
                for ref in variant.mro:
                    if ref.target in class_objs:
                        return True
                    if ref.kind.name == "BUILTIN" and ref.name in builtin_names:
                        return True
            return False

        obj_builtin: Optional[str] = None
        if isinstance(obj, BuiltinInstanceObject):
            obj_builtin = obj.builtin_type
        elif isinstance(obj, ConstantObject):
            obj_builtin = type(obj.value).__name__
        elif isinstance(obj, ListObject):
            obj_builtin = "list"
        elif isinstance(obj, TupleObject):
            obj_builtin = "tuple"
        elif isinstance(obj, DictObject):
            obj_builtin = "dict"
        elif isinstance(obj, SetObject):
            obj_builtin = "set"

        if obj_builtin is None:
            return True
        if obj_builtin in builtin_names:
            return True
        if obj_builtin == "bool" and "int" in builtin_names:
            return True
        return False

    def _is_callable_object(self, obj: AbstractObject) -> bool:
        """Conservatively test whether ``obj`` can satisfy ``callable(obj)``."""
        if isinstance(
            obj,
            (
                ConstantObject,
                ListObject,
                TupleObject,
                DictObject,
                SetObject,
            ),
        ):
            return False
        if isinstance(obj, BuiltinInstanceObject):
            return obj.builtin_type not in {
                "str",
                "int",
                "float",
                "bool",
                "bytes",
                "slice",
                "range",
                "frozenset",
            }
        if isinstance(obj, InstanceObject):
            if self.state._field_accesses.get((obj.class_obj, attr("__call__"))) is not None:
                return True
            variants = self.state.class_variants(obj.class_obj)
            if not variants:
                return True
            for variant in variants:
                if variant.widened or variant.metaclass.is_opaque:
                    return True
                if variant.metaclass.kind is TypeRefKind.USER and isinstance(
                    variant.metaclass.target, ClassObject
                ):
                    for m_var in self.state.class_variants(variant.metaclass.target):
                        if m_var.widened:
                            return True
                        for m_ref in m_var.mro:
                            if (
                                m_ref.kind is TypeRefKind.USER
                                and isinstance(m_ref.target, ClassObject)
                                and (
                                    "__call__" in m_ref.target.ir.get_definitely_declared_names()
                                    or self.state._field_accesses.get(
                                        (m_ref.target, attr("__call__"))
                                    )
                                    is not None
                                )
                            ):
                                return True
                for ref in variant.mro:
                    if ref.target is not None and isinstance(ref.target, ClassObject):
                        if (
                            "__call__" in ref.target.ir.get_definitely_declared_names()
                            or self.state._field_accesses.get((ref.target, attr("__call__")))
                            is not None
                        ):
                            return True
                    elif ref.kind.name == "BUILTIN":
                        if ref.name in {"type", "function"}:
                            return True
                    else:
                        return True
            return False
        return True

    def _apply_guard_narrow(
        self, scope: "Scope", context: "AbstractContext", c: "GuardNarrowConstraint"
    ) -> None:
        """Propagate source objects through a dominated branch guard filter."""
        src = self.state.get_variable(scope, context, c.source)
        tgt = self.state.get_variable(scope, context, c.target)
        if not c.exclude_none and not c.type_vars and not c.require_callable:
            self.state._add_var_points_flow(src, tgt)
            return

        type_ctxs = tuple(self.state.get_variable(scope, context, tv) for tv in c.type_vars)
        seen_forwarded: Set[AbstractObject] = set()
        guard_key = ("guard-narrow", scope, context, c)
        watched_variants: Set[Any] = set()
        watched_call_fields: Set[Any] = set()
        pending_registered = False

        def watch_variant(cls_obj: ClassObject) -> None:
            if cls_obj in watched_variants:
                return
            watched_variants.add(cls_obj)
            self.state.dependencies.subscribe(
                ("guard-narrow-variant", guard_key, cls_obj),
                (("class-variants", cls_obj),),
                forward,
                run_initial=False,
            )

        def watch_call_field(cls_obj: ClassObject) -> None:
            if cls_obj in watched_call_fields:
                return
            watched_call_fields.add(cls_obj)
            cls_scope = self.state.get_internal_scope(cls_obj)
            if cls_scope is None:
                return
            call_field = self.state.raw_field(cls_scope, cls_obj.context, cls_obj, attr("__call__"))
            self.state.dependencies.subscribe(
                ("guard-narrow-call", guard_key, cls_obj),
                (call_field,),
                forward,
                run_initial=False,
            )

        def forward(allow_unready: bool = False) -> bool:
            nonlocal pending_registered
            src_pts = self.state.get_points_to(src)
            if not src_pts:
                return False
            allowed: List[AbstractObject] = []
            types_ready = True
            for t_ctx in type_ctxs:
                t_pts = self.state.get_points_to(t_ctx)
                if not t_pts:
                    types_ready = False
                    break
                allowed.extend(t_pts)
            if type_ctxs and not types_ready and not allow_unready:
                if not pending_registered:
                    pending_registered = True
                    self._pending_empty_type_guards.append((guard_key, lambda: forward(True)))
                return False
            allowed_tuple = tuple(allowed) if types_ready else ()
            if allowed_tuple:
                for t_obj in allowed_tuple:
                    if isinstance(t_obj, ClassObject):
                        watch_variant(t_obj)
                        t_variants = self.state.class_variants(t_obj)
                        if not t_variants and not allow_unready:
                            if not pending_registered:
                                pending_registered = True
                                self._pending_empty_type_guards.append(
                                    (guard_key, lambda: forward(True))
                                )
                            return False
                        for tv in t_variants:
                            if tv.metaclass.kind is TypeRefKind.USER and isinstance(
                                tv.metaclass.target, ClassObject
                            ):
                                watch_variant(tv.metaclass.target)

            batch: List[AbstractObject] = []
            for obj in src_pts:
                if obj in seen_forwarded:
                    continue
                if c.exclude_none and isinstance(obj, ConstantObject) and obj.value is None:
                    continue
                if isinstance(obj, InstanceObject):
                    if c.require_callable or allowed_tuple:
                        watch_variant(obj.class_obj)
                        obj_variants = self.state.class_variants(obj.class_obj)
                        if not obj_variants and not allow_unready:
                            if not pending_registered:
                                pending_registered = True
                                self._pending_empty_type_guards.append(
                                    (guard_key, lambda: forward(True))
                                )
                            continue
                        if c.require_callable:
                            watch_call_field(obj.class_obj)
                            for ov in obj_variants:
                                for ref in ov.mro:
                                    if ref.target is not None and isinstance(
                                        ref.target, ClassObject
                                    ):
                                        watch_call_field(ref.target)
                if c.require_callable and not self._is_callable_object(obj):
                    continue
                if allowed_tuple and not self._object_matches_guard_types(obj, allowed_tuple):
                    continue
                seen_forwarded.add(obj)
                batch.append(obj)
            if batch:
                self._dead_guarded_vars.discard(tgt)
                self.handle_new_points_to(
                    tgt, scope, PointsToSet.from_objects(batch, arena=self.state.arena)
                )
                return True
            if not seen_forwarded:
                self._dead_guarded_vars.add(tgt)
            return False

        deps = (src, *type_ctxs) if type_ctxs else (src,)
        self.state.dependencies.subscribe(
            guard_key,
            deps,
            forward,
            run_initial=True,
        )

    def _apply_alloc(self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"):
        """Apply allocation constraint: target = new Object."""

        target = self.state.get_variable(scope, context, c.target)

        orig_obj = self.state._heap.get_obj(scope, context, c.alloc_site)
        if orig_obj is not None:
            self._bind_allocated_object(orig_obj, scope, target)
            return

        if self.processor.handle_allocation(self, target, scope, context, c):
            return

        if c.alloc_site.kind == AllocKind.FUNCTION:
            obj = self._alloc_function(scope, context, c)

        elif c.alloc_site.kind == AllocKind.METHOD:
            obj = self._alloc_method(scope, context, c)

        elif c.alloc_site.kind == AllocKind.CLASS:
            # complex class translation logic, for processing base classes
            if self.config.debug_inheritance:
                logger.info(f"[ALLOC] Allocating class: {c.target.name}")
            obj = self._alloc_class(scope, context, c)

        elif c.alloc_site.kind == AllocKind.MODULE:
            obj = self._alloc_module(scope, context, c)

        elif c.alloc_site.kind == AllocKind.NATIVE:
            obj = self._alloc_native_module(context, c)

        elif c.alloc_site.kind == AllocKind.CONSTANT and self.config.index_sensitive:
            obj = self._alloc_constant(scope, context, c)

        elif c.alloc_site.kind == AllocKind.SLICE:
            obj = BuiltinInstanceObject(
                context=context,
                alloc_site=c.alloc_site,
                builtin_type="slice",
            )

        elif c.alloc_site.kind == AllocKind.OBJECT and False:
            # logic for instance allocation is located in _apply_call
            obj = None
        elif not self.config.index_sensitive:
            obj = AbstractObject(alloc_site=c.alloc_site, context=context)

        else:
            obj = AbstractObject(alloc_site=c.alloc_site, context=context)

        if obj is not None:
            self.state._heap.set_obj(scope, context, c.alloc_site, obj)
            pts = PointsToSet.singleton(obj, arena=self.state.arena)
            target = self.state.get_variable(scope, context, c.target)

            if self.config.debug_inheritance and c.alloc_site.kind == AllocKind.CLASS:
                logger.info(
                    f"[ALLOC] Adding class object to variable: {c.target.name} = {obj.alloc_site.stmt.name if hasattr(obj.alloc_site.stmt, 'name') else obj}"
                )
                logger.info(f"  Target variable: {target}")

            # Debug monitoring: record object allocation
            if (
                self._debug_monitor
                and self._debug_monitor.enabled
                and self._debug_monitor.track_object_flow
            ):
                obj_id = f"{c.alloc_site.kind.value}:{stable_token(obj)}"
                location = str(c.alloc_site)
                self._debug_monitor.record_object_allocated(
                    obj_id=obj_id,
                    obj_kind=c.alloc_site.kind.value,
                    location=location,
                    target_var=str(c.target),
                )
            self.state.obj_scope[obj] = scope
            self._bind_allocated_object(obj, scope, target)
            if c.alloc_site.kind in {AllocKind.MODULE, AllocKind.NATIVE} and isinstance(
                c.alloc_site.stmt, IRImport
            ):
                stmt = c.alloc_site.stmt
                sys_mod_name = stmt.module or stmt.name
                if (
                    isinstance(stmt.stmt, ast.ImportFrom)
                    and stmt.module
                    and stmt.name
                    and stmt.name != "*"
                    and c.target.name in {stmt.name, stmt.asname}
                ):
                    self._subscribe_sys_modules(
                        scope, context, target, f"{stmt.module}.{stmt.name}"
                    )
                if sys_mod_name:
                    self._subscribe_sys_modules(scope, context, target, sys_mod_name)

    def _bind_allocated_object(
        self,
        obj: "AbstractObject",
        scope: "Scope",
        target: "Ctx[Any]",
    ) -> None:
        pts = PointsToSet.singleton(obj, arena=self.state.arena)
        if isinstance(obj, ClassObject) and self._is_enum_class(obj):
            # ``Enum``/``Flag`` members are installed from the class body
            # below.  The stub metaclass is not modeled well enough to make
            # the class binding feasible, so bind the raw class object.
            self._bind_enum_class(obj, scope, target, pts)
        elif isinstance(obj, ClassObject) and (obj.base_variables or obj.metaclass_variables):
            self._watch_enum_bases(obj, scope, target, pts)
            self.state.defer_class_binding(obj, scope, target)
            self.state.release_class_binding_if_feasible(obj)
        else:
            self.handle_new_points_to(target, scope, pts)

    def _subscribe_sys_modules(
        self,
        scope: "Scope",
        context: "AbstractContext",
        target: "Ctx[Any]",
        module_name: str,
    ) -> None:
        """Forward dynamic ``sys.modules[module_name]`` overrides into import targets."""
        if not module_name:
            return
        sys_ir = self.state.scope_manager.get_module("sys")
        if sys_ir is None:
            return
        mod_scope = self.state.get_internal_scope(self._module_objects.get(sys_ir))
        if mod_scope is None:
            for candidate_obj in self._module_objects.values():
                if getattr(candidate_obj, "ir", None) == sys_ir:
                    mod_scope = self.state.get_internal_scope(candidate_obj)
                    break
        if mod_scope is None:
            return
        modules_var = self.state.get_variable(
            mod_scope, mod_scope.context, Variable("modules", VariableKind.GLOBAL)
        )
        watch_key = (target, module_name)
        if watch_key in self._sys_modules_watched:
            return
        self._sys_modules_watched.add(watch_key)
        seen_dicts: Set["AbstractObject"] = set()

        def wire_sys_modules() -> None:
            for dict_obj in self.state.get_points_to(modules_var):
                if dict_obj in seen_dicts:
                    continue
                seen_dicts.add(dict_obj)
                cell = self.state.get_field(
                    mod_scope, mod_scope.context, dict_obj, key(module_name)
                )
                self.state._add_var_points_flow(cell, target)

        self.state.dependencies.subscribe(
            ("sys-modules-import", target, module_name),
            (modules_var,),
            wire_sys_modules,
            run_initial=True,
        )

    @staticmethod
    def _native_import_path(stmt) -> str:
        module = getattr(stmt, "module", None)
        name = getattr(stmt, "name", "")
        if module is None:
            return name
        return module or name

    def _alloc_native_module(
        self,
        context: "AbstractContext",
        c: "AllocConstraint",
    ) -> "NativeModuleObject":
        return NativeModuleObject(
            context=context,
            alloc_site=c.alloc_site,
            access_path=self._native_import_path(c.alloc_site.stmt),
        )

    def handle_new_points_to(self, target: "Ctx[Any]", scope: "Scope", pts: "PointsToSet") -> None:
        if not self.processor.handle_new_points_to(self, target, scope, pts):
            node = self.state.normal_node(target)
            delta = pts - self.state.get_points_to(node)
            if not delta.is_empty():
                self.state._worklist.add((scope, node, delta))

    def _alloc_constant(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ConstantObject":
        stmt: "IRAssign" = c.alloc_site.stmt
        assert isinstance(
            stmt, IRAssign
        ), f"alloc_site.stmt must be an IRAssign, but got {type(stmt)}"
        obj = ConstantObject(
            self.context_selector.empty_context(), c.alloc_site, stmt.get_rval().value
        )
        return obj

    def _infer_free_vars(self, ir_func: "IRFunc") -> Set[str]:
        ir = self.state.scope_manager.get_ir(ir_func, "ir")
        if ir is None:
            return set()
        loads = set()
        stores = set()
        for stmt in ir:
            loads.update(stmt.get_loads())
            stores.update(stmt.get_stores())
            if isinstance(stmt, IRStoreSubscr):
                subslice = stmt.get_slice()
                if isinstance(subslice, ast.Name):
                    loads.add(subslice.id)
        free_vars = loads - stores - ir_func.get_arg_names()
        free_vars.difference_update(ir_func.get_global_vars())
        free_vars.difference_update(ir_func.get_nonlocal_vars())
        return {name for name in free_vars if name and name.isidentifier()}

    def _function_binders(self, ir_func: "IRFunc") -> Set[str]:
        binders = set(ir_func.get_arg_names())
        ir = self.state.scope_manager.get_ir(ir_func, "ir") or ()
        for stmt in ir:
            if isinstance(stmt, (IRFunc, IRClass)):
                binders.add(stmt.name)
            elif isinstance(stmt, IRImport):
                bound = stmt.asname if stmt.asname is not None else stmt.name.split(".", 1)[0]
                if bound and bound != "*":
                    binders.add(bound)
            else:
                binders.update(stmt.get_stores())
        binders.difference_update(ir_func.get_global_vars())
        binders.difference_update(ir_func.get_nonlocal_vars())
        return {name for name in binders if name and name.isidentifier()}

    def _resolve_outer_var_kind(self, scope: "Scope", var_name: str) -> VariableKind:
        stmt = getattr(scope, "stmt", None)
        if isinstance(stmt, IRModule):
            return VariableKind.GLOBAL
        if isinstance(stmt, IRFunc):
            if var_name in stmt.get_global_vars():
                return VariableKind.GLOBAL
            if var_name in stmt.get_nonlocal_vars():
                return VariableKind.NONLOCAL
            if var_name in self._function_binders(stmt):
                return VariableKind.LOCAL
            if var_name in stmt.get_cell_vars():
                return VariableKind.CELL
            return VariableKind.GLOBAL
        return VariableKind.LOCAL

    def _resolve_nonlocal_binding(
        self,
        scope: "Scope",
        var_name: str,
    ) -> Optional["Ctx[Variable]"]:
        """Resolve ``nonlocal`` to the nearest enclosing function binding."""
        current = scope
        visited = set()
        first_func: Optional["Scope"] = None
        while current is not None and current not in visited:
            visited.add(current)
            if isinstance(current.stmt, IRFunc):
                if first_func is None:
                    first_func = current
                func_obj = getattr(current, "obj", None)
                if isinstance(func_obj, FunctionObject):
                    captured = self.state.get_nonlocal_var(func_obj, var_name)
                    if captured is not None:
                        return captured
                for kind in (VariableKind.CELL, VariableKind.LOCAL, VariableKind.PARAMETER):
                    binding = self.state._get_variable_direct(
                        current, current.context, var_name, kind
                    )
                    if binding is not None:
                        return binding
                if var_name in current.stmt.get_cell_vars() or var_name in current.stmt.arg_names:
                    kind = (
                        VariableKind.CELL
                        if var_name in current.stmt.get_cell_vars()
                        else VariableKind.LOCAL
                    )
                    return self.state.get_variable(
                        current,
                        current.context,
                        self.variable_factory.make_variable(var_name, kind),
                    )
            parent = current.parent
            if parent is current:
                break
            current = parent
        if first_func is not None:
            return self.state.get_variable(
                first_func,
                first_func.context,
                self.variable_factory.make_variable(var_name, VariableKind.LOCAL),
            )
        return None

    def _alloc_method(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "MethodObject":
        ir_func = c.alloc_site.stmt
        assert isinstance(
            ir_func, IRFunc
        ), f"AllocSite to be allocated as function {c.alloc_site} should be IRFunc, {type(ir_func)} got!"

        lexical_scope = scope.parent if isinstance(scope.stmt, IRClass) else scope
        obj = MethodObject(
            context,
            c.alloc_site,
            lexical_scope,
            c.alloc_site.stmt,
            scope.obj,
            None,
            scope.obj if isinstance(scope.obj, ClassObject) else None,
        )

        # process cell vars into the closure
        cell_vars = {}
        cell_var_names = set(ir_func.get_cell_vars())
        if not cell_var_names:
            cell_var_names = self._infer_free_vars(ir_func)
        cell_var_names.difference_update(self._function_binders(ir_func))
        closure_scope = scope.parent or scope
        for var_name in cell_var_names:
            var_kind = self._resolve_outer_var_kind(closure_scope, var_name)
            var = self.variable_factory.make_variable(var_name, var_kind)
            cell_vars[var_name] = self.state.get_variable(closure_scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_func.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope.parent, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_func.get_nonlocal_vars():
            binding = self._resolve_nonlocal_binding(scope, var_name)
            if binding is not None:
                nonlocal_vars[var_name] = binding
        self.state.set_nonlocal_vars(obj, nonlocal_vars)
        return obj

    def _alloc_function(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "FunctionObject":
        ir_func = c.alloc_site.stmt
        # logger.info(f"alloc function {c}")
        assert isinstance(
            ir_func, IRFunc
        ), f"AllocSite to be allocated as function {c.alloc_site} should be IRFunc, {type(ir_func)} got!"

        lexical_scope = scope.parent if isinstance(scope.stmt, IRClass) else scope
        obj = FunctionObject(
            context,
            c.alloc_site,
            lexical_scope,
            c.alloc_site.stmt,
        )

        # process cell vars into the closure
        cell_vars = {}
        cell_var_names = set(ir_func.get_cell_vars())
        if not cell_var_names:
            cell_var_names = self._infer_free_vars(ir_func)
        cell_var_names.difference_update(self._function_binders(ir_func))
        for var_name in cell_var_names:
            var_kind = self._resolve_outer_var_kind(scope, var_name)
            var = self.variable_factory.make_variable(var_name, var_kind)
            cell_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_func.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_func.get_nonlocal_vars():
            binding = self._resolve_nonlocal_binding(scope, var_name)
            if binding is not None:
                nonlocal_vars[var_name] = binding
        self.state.set_nonlocal_vars(obj, nonlocal_vars)
        return obj

    def _alloc_class(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ClassObject":
        ir_cls = c.alloc_site.stmt
        # logger.info(f"alloc class {c}")
        assert isinstance(
            ir_cls, IRClass
        ), f"AllocSite to be allocated as class {c.alloc_site} should be IRClass, {type(ir_cls)} got!"

        base_variables = self.ir_translator.get_class_base_variables(ir_cls)
        effective_base_variables = tuple(
            Variable(
                name=f"$effective_base@{stable_token(ir_cls)}@{index}",
                kind=VariableKind.TEMPORARY,
            )
            for index in range(len(base_variables))
        )
        obj = ClassObject(
            context=context,
            alloc_site=c.alloc_site,
            container_scope=scope,
            ir=c.alloc_site.stmt,
            base_variables=base_variables,
            metaclass_variables=(self.ir_translator.get_class_metaclass_variables(ir_cls)),
            class_keyword_variables=(self.ir_translator.get_class_keyword_variables(ir_cls)),
            effective_base_variables=effective_base_variables,
        )
        if self.class_hierarchy is not None:
            self.class_hierarchy.add_class(obj)

        cls_context = self.context_selector.select_alloc_context(context, obj)

        # process cell vars into the closure
        cell_vars = {}
        for var_name in ir_cls.get_cell_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.CELL)
            cell_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_cls.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_cls.get_nonlocal_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.NONLOCAL)
            nonlocal_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_nonlocal_vars(obj, nonlocal_vars)

        # resolve the content of module
        ctx_scope = Scope.new(obj, scope.module, cls_context, ir_cls, scope)
        self.state.set_internal_scope(obj, ctx_scope)

        # inner_var = self.state.get_variable(ctx_scope, context, self.variable_factory.make_variable("$class", VariableKind.LOCAL))
        # self.state._worklist.add((scope, NormalNode(inner_var), PointsToSet.singleton(obj)))

        # translate the IRs in the imported module
        for constraint in self.ir_translator.translate_class(ir_cls):
            self.add_constraint(ctx_scope, cls_context, constraint)

        for inner_var in self.ir_translator.get_class_used_variables(ir_cls):
            field = attr(inner_var.name)
            ctx_field = self.state.get_field(scope, context, obj, field)
            self.state.mark_field_presence(
                obj,
                field,
                must_exist=inner_var.name in ir_cls.get_definitely_declared_names(),
            )
            ctx_inner_var = self.state.get_variable(ctx_scope, cls_context, inner_var)
            self.state._add_var_points_flow(ctx_inner_var, ctx_field)
            if self.config.debug_inheritance:
                logger.info(
                    f"[CLASS] Storing field {obj.alloc_site.stmt.name}.{inner_var.name}: {ctx_inner_var} -> {ctx_field}"
                )

        self._install_class_base_resolution(scope, context, obj)
        self._install_class_namespace(scope, context, obj, ctx_scope, cls_context)
        self._install_class_slots(scope, context, obj)
        self._install_enum_members(obj, ctx_scope, cls_context)
        self.state.refresh_class_variants(obj)

        meta_sources = tuple(
            self.state.get_variable(scope, context, meta_var)
            for meta_var in obj.metaclass_variables
        )
        if meta_sources:
            self.state.dependencies.subscribe(
                ("class-variant-metaclass", obj),
                meta_sources,
                lambda: self._refresh_class_construction(scope, context, obj, c.target),
            )

        effective_sources = tuple(
            self.state.get_variable(scope, context, base_var)
            for base_var in obj.effective_base_variables
        )
        if effective_sources:
            self.state.dependencies.subscribe(
                ("class-construction-bases", obj),
                effective_sources,
                lambda: self._refresh_class_construction(scope, context, obj, c.target),
            )

        self.state.dependencies.subscribe(
            ("class-construction-variants", obj),
            (("class-variants", obj),),
            lambda: self._refresh_class_construction(scope, context, obj, c.target),
        )

        self._refresh_class_construction(scope, context, obj, c.target)

        return obj

    def _is_enum_class(self, class_obj: ClassObject) -> bool:
        """Whether ``class_obj`` directly inherits from an enum base."""
        stmt = class_obj.alloc_site.stmt
        if not isinstance(stmt, IRClass):
            return False
        enum_bases = {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
        for base in stmt.get_bases():
            name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
            if name in enum_bases:
                return True
        for base_var in class_obj.base_variables:
            scope = class_obj.container_scope
            base_ctx = self.state.get_variable(scope, scope.context, base_var)
            for base_obj in self.state.get_points_to(base_ctx):
                if isinstance(base_obj, ClassObject):
                    name = base_obj.ir.get_qualname().rsplit(".", 1)[-1]
                    if name in enum_bases:
                        return True
        return False

    def _bind_enum_class(
        self,
        class_obj: ClassObject,
        scope: Scope,
        target: "Ctx[Any]",
        pts: PointsToSet,
    ) -> None:
        """Bind an enum class and install its member objects once."""
        if class_obj not in self._enum_bound_classes:
            self._enum_bound_classes.add(class_obj)
            class_scope = self.state.get_internal_scope(class_obj)
            if class_scope is not None:
                self._install_enum_members(class_obj, class_scope, class_scope.context)
        self.handle_new_points_to(target, scope, pts)

    def _watch_enum_bases(
        self,
        class_obj: ClassObject,
        scope: Scope,
        target: "Ctx[Any]",
        pts: PointsToSet,
    ) -> None:
        """Re-check enum status when a class base is resolved later."""
        if not class_obj.base_variables:
            return
        container = class_obj.container_scope
        sources = tuple(
            self.state.get_variable(container, container.context, base_var)
            for base_var in class_obj.base_variables
        )
        self.state.dependencies.subscribe(
            ("enum-class-bases", class_obj),
            sources,
            lambda: (
                self._bind_enum_class(class_obj, scope, target, pts)
                if self._is_enum_class(class_obj)
                else None
            ),
            run_initial=True,
        )

    def _enum_class_defines_new(self, class_obj: "ClassObject") -> bool:
        for type_ref in self.state.types.mro(self.state.types.ref(class_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if isinstance(target, ClassObject) and "__new__" in (
                target.ir.get_definitely_declared_names()
            ):
                return True
        return False

    def _install_enum_members(
        self,
        class_obj: ClassObject,
        class_scope: Scope,
        class_context: AbstractContext,
    ) -> None:
        """Create abstract enum member objects for simple class-body names."""
        if class_obj in self._enum_members_installed:
            return
        if not self._is_enum_class(class_obj):
            return
        self._enum_members_installed.add(class_obj)
        state = self.state
        body = getattr(class_obj.ir.get_ast(), "body", ()) or ()
        class_ir = self.state.scope_manager.get_ir(class_obj.ir, "ir") or ()
        copies = {
            statement.get_lval().id: statement.get_rval().id
            for statement in class_ir
            if isinstance(statement, IRCopy)
        }
        for node in body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if not isinstance(target, ast.Name) or target.id.startswith("_"):
                    continue
                name = target.id
                class_field = state.raw_field(class_scope, class_context, class_obj, attr(name))
                values = list(state.get_points_to(class_field))
                source_ctx = None
                if not values:
                    source = copies.get(name)
                    if source is not None:
                        source_var = self.variable_factory.make_variable(
                            source, VariableKind.TEMPORARY
                        )
                        source_ctx = state.get_variable(class_scope, class_context, source_var)
                        values = list(state.get_points_to(source_ctx))
                if not values:
                    enum_value_name = self.ir_translator.get_enum_value_variable(class_obj.ir, name)
                    if enum_value_name is not None:
                        enum_var = self.variable_factory.make_variable(
                            enum_value_name, VariableKind.TEMPORARY
                        )
                        source_ctx = state.get_variable(class_scope, class_context, enum_var)
                        values = list(state.get_points_to(source_ctx))
                if not values:
                    value_node = getattr(node, "value", None)
                    if isinstance(value_node, ast.Constant):
                        values = [
                            ConstantObject(
                                class_context,
                                AllocSite(
                                    f"<enum-value:{class_obj.ir.get_qualname()}:{name}>",
                                    AllocKind.CONSTANT,
                                ),
                                value_node.value,
                            )
                        ]
                member = InstanceObject(
                    class_context,
                    AllocSite(
                        f"<enum-member:{class_obj.ir.get_qualname()}:{name}>",
                        AllocKind.INSTANCE,
                    ),
                    class_obj,
                )
                value_field = state.get_field(class_scope, class_context, member, attr("_value_"))
                if self._enum_class_defines_new(class_obj):
                    # The synthesized member bypasses a user-defined
                    # ``__new__``; make the resulting attributes incomplete
                    # instead of silently empty.
                    self.mark_semantic_incomplete(
                        variables=(class_field,),
                        kind="enum_member_new_unmodeled",
                        message="enum member __new__ is not modeled",
                    )
                if values:
                    self.handle_new_points_to(
                        value_field,
                        class_scope,
                        PointsToSet.from_objects(values, arena=state.arena),
                    )
                else:
                    # The class body may not have allocated the member value
                    # yet.  Pinning an UNKNOWN object here made enum __init__
                    # payloads permanently empty; wait for the real value.
                    value_source = source_ctx if source_ctx is not None else class_field
                    state.dependencies.subscribe(
                        ("enum-member-value", class_obj, name),
                        (value_source,),
                        lambda value_field=value_field, value_source=value_source: (
                            self.handle_new_points_to(
                                value_field,
                                class_scope,
                                PointsToSet.from_objects(
                                    (
                                        obj
                                        for obj in state.get_points_to(value_source)
                                        if obj != member
                                    ),
                                    arena=state.arena,
                                ),
                            )
                        ),
                    )
                self._install_enum_member_init(
                    class_obj,
                    member,
                    class_scope,
                    class_context,
                    getattr(node, "value", None),
                    value_field,
                )
                name_field = state.get_field(class_scope, class_context, member, attr("_name_"))
                name_obj = ConstantObject(
                    class_context,
                    AllocSite(
                        f"<enum-name:{class_obj.ir.get_qualname()}:{name}>",
                        AllocKind.CONSTANT,
                    ),
                    name,
                )
                self.handle_new_points_to(
                    name_field,
                    class_scope,
                    PointsToSet.singleton(name_obj, state.arena),
                )
                self._enum_member_names[class_obj].add(name)
                member_pts = PointsToSet.singleton(member, state.arena)
                self.handle_new_points_to(
                    class_field,
                    class_scope,
                    member_pts,
                )
                self.handle_new_points_to(
                    state.raw_field(class_scope, class_context, class_obj, key(name)),
                    class_scope,
                    member_pts,
                )
                self.handle_new_points_to(
                    state.raw_field(class_scope, class_context, class_obj, elem()),
                    class_scope,
                    member_pts,
                )

    def _install_enum_member_init(
        self,
        class_obj: "ClassObject",
        member: "InstanceObject",
        class_scope: "Scope",
        class_context: "AbstractContext",
        value_node,
        value_field,
    ) -> None:
        """Run a user-defined enum ``__init__`` on a synthesized member.

        ``class Color(Enum): RED = (1, [1]); def __init__(self, code, payload)``
        stores per-member payloads.  Without this call, attributes set by an
        enum ``__init__`` were empty while the query still claimed to be
        complete.
        """
        init_ir = None
        for type_ref in self.state.types.mro(self.state.types.ref(class_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if not isinstance(target, ClassObject):
                continue
            ir = self.ir_translator.scope_manager.get_subscope(target.ir, "__init__")
            if isinstance(ir, IRFunc):
                init_ir = ir
                break
        if init_ir is None:
            return
        token = stable_token(member)
        method_obj = MethodObject(
            context=class_context,
            alloc_site=AllocSite(init_ir, AllocKind.METHOD),
            container_scope=class_scope,
            ir=init_ir,
            class_obj=class_obj,
            instance_obj=member,
        )
        callee_var = Variable(name=f"$enum_init@{token}", kind=VariableKind.TEMPORARY)
        callee_ctx = self.state.get_variable(class_scope, class_context, callee_var)
        self.handle_new_points_to(
            callee_ctx, class_scope, PointsToSet.singleton(method_obj, arena=self.state.arena)
        )
        value_var = Variable(name=f"$enum_value@{token}", kind=VariableKind.TEMPORARY)
        value_ctx = self.state.get_variable(class_scope, class_context, value_var)
        self.state._add_var_points_flow(value_field, value_ctx)
        arg_vars = []
        if isinstance(value_node, ast.Tuple):
            for index in range(len(value_node.elts)):
                arg_var = Variable(name=f"$enum_arg@{token}:{index}", kind=VariableKind.TEMPORARY)
                self.add_constraint(
                    class_scope,
                    class_context,
                    LoadConstraint(base=value_var, field=key(index), target=arg_var),
                )
                arg_vars.append(arg_var)
        else:
            arg_vars.append(value_var)
        self.add_constraint(
            class_scope,
            class_context,
            CallConstraint(
                callee=callee_var,
                args=tuple(arg_vars),
                kwargs=(),
                target=None,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=70,
                ),
            ),
        )

    def _install_class_slots(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        class_scope = self.state.get_internal_scope(class_obj)
        slot_var = next(
            (
                variable
                for variable in self.ir_translator.get_class_used_variables(class_obj.ir)
                if variable.name == "__slots__"
            ),
            None,
        )
        if class_scope is None or slot_var is None:
            return
        slot_ctx = self.state.get_variable(class_scope, class_obj.context, slot_var)

        def resolve_slots() -> None:
            for slot_obj in self.state.get_points_to(slot_ctx):
                if isinstance(slot_obj, ConstantObject) and isinstance(slot_obj.value, str):
                    self._publish_class_slots(scope, context, class_obj, (slot_obj.value,))
                    continue
                if not isinstance(slot_obj, (TupleObject, ListObject)):
                    continue
                statement = slot_obj.alloc_site.stmt
                value_ast = statement.get_rval() if isinstance(statement, IRAssign) else None
                if not isinstance(value_ast, (ast.Tuple, ast.List)):
                    continue
                if not value_ast.elts:
                    self._publish_class_slots(scope, context, class_obj, ())
                    continue
                element_fields = tuple(
                    self.state.raw_field(
                        class_scope,
                        class_obj.context,
                        slot_obj,
                        key(index) if self.config.index_sensitive else elem(),
                    )
                    for index in range(len(value_ast.elts))
                )

                def resolve_elements(
                    element_fields=element_fields,
                    slot_obj=slot_obj,
                ) -> None:
                    names = []
                    for element_field in element_fields:
                        element_pts = self.state.get_points_to(element_field)
                        if element_pts.is_empty():
                            return
                        constants = {
                            obj.value
                            for obj in element_pts
                            if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                        }
                        if len(constants) != len(element_pts):
                            return
                        names.extend(constants)
                    self._publish_class_slots(scope, context, class_obj, names)

                self.state.dependencies.subscribe(
                    ("class-slot-elements", class_obj, slot_obj),
                    element_fields,
                    resolve_elements,
                )
                resolve_elements()

        self.state.dependencies.subscribe(("class-slots", class_obj), (slot_ctx,), resolve_slots)
        resolve_slots()

    def _publish_class_slots(self, scope, context, class_obj, slot_names) -> None:
        self.state.record_class_slots(class_obj, slot_names)
        for slot_name in slot_names:
            if slot_name in {"__dict__", "__weakref__"}:
                continue
            descriptor_key = (class_obj, slot_name)
            if descriptor_key in self._installed_slot_descriptors:
                continue
            self._installed_slot_descriptors.add(descriptor_key)
            descriptor = SlotDescriptorObject(
                context=class_obj.context,
                alloc_site=AllocSite(
                    f"<slot:{class_obj.ir.get_qualname()}.{slot_name}>",
                    AllocKind.OBJECT,
                ),
                owner=class_obj,
                slot_name=slot_name,
            )
            field = attr(slot_name)
            field_ctx = self.state.raw_field(scope, context, class_obj, field)
            self.state.mark_field_presence(class_obj, field, must_exist=True)
            self.state.obj_scope[descriptor] = scope
            self.handle_new_points_to(
                field_ctx, scope, PointsToSet.singleton(descriptor, arena=self.state.arena)
            )

    def _refresh_class_construction(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
    ) -> None:
        """Publish type variants or invoke arbitrary callable metaclasses."""
        before = self.state.class_variants(class_obj)
        self.state.refresh_class_variants(class_obj)
        if self.state.class_variants(class_obj) != before:
            self.state.notify_class_variants_growth(class_obj)
        self.state.release_class_binding_if_feasible(class_obj)
        for variant in self.state.class_variants(class_obj):
            self._install_class_variant_hooks(scope, context, class_obj, result_var, variant)
            if not self.state.classes.variant_has_custom_metaclass_new(variant):
                self._install_class_owner_hooks(scope, context, class_obj)
        for meta_var in class_obj.metaclass_variables:
            meta_ctx = self.state.get_variable(scope, context, meta_var)
            for meta_obj in self.state.get_points_to(meta_ctx):
                type_ref = self.state._type_ref(meta_obj)
                if type_ref.kind is not TypeRefKind.OPAQUE:
                    continue
                key_ = (class_obj, meta_obj, result_var)
                if key_ in self._dispatched_class_factories:
                    continue
                self._dispatched_class_factories.add(key_)
                self._dispatch_class_factory(scope, context, class_obj, result_var, meta_obj)

    def _metaclass_keyword_arguments(
        self,
        meta_obj: "ClassObject",
        method_name: str,
        class_obj: "ClassObject",
    ):
        """Class keywords safe to forward to a metaclass method.

        ``type.__new__`` receives class keywords through ``**kwds`` and does
        not bind them to its ``name``/``bases``/``namespace`` parameters.  The
        generic argument binder cannot express that, so omit keywords that
        collide with the resolved method's parameter names.
        """
        params = self._metaclass_parameter_names(meta_obj, method_name)
        return tuple(
            (name, var)
            for name, var in class_obj.class_keyword_variables
            if name is None or name not in params
        )

    def _metaclass_parameter_names(self, meta_obj: "ClassObject", method_name: str) -> set:
        state = self.state
        for type_ref in state.types.mro(state.types.ref(meta_obj)):
            if type_ref.kind is not TypeRefKind.USER:
                continue
            target = type_ref.target
            if not isinstance(target, ClassObject):
                continue
            ir = self.ir_translator.scope_manager.get_subscope(target.ir, method_name)
            if isinstance(ir, IRFunc):
                return {
                    arg.arg
                    for arg in (
                        *ir.args.posonlyargs,
                        *ir.args.args,
                        *ir.args.kwonlyargs,
                    )
                }
        return set()

    def _install_class_variant_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
        variant,
    ) -> None:
        hook_key = (class_obj, variant)
        if hook_key in self._installed_class_variant_hooks:
            return
        self._installed_class_variant_hooks.add(hook_key)
        metaclass = variant.metaclass
        if metaclass.kind is not TypeRefKind.USER or not isinstance(metaclass.target, ClassObject):
            return

        meta_obj = metaclass.target
        token = stable_token(class_obj.ir)
        name_var = self._class_name_variable(scope, context, class_obj)
        bases_var = self._original_bases_variable(scope, context, class_obj)
        synthetic_namespace = self._class_namespaces[class_obj]
        prepare_result = Variable(
            name=f"$prepared_namespace@{token}@{stable_token(meta_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        prepared_ctx = self.state.get_variable(scope, context, prepare_result)
        if self._variant_has_custom_metaclass_method(variant, "__prepare__"):
            self._install_optional_object_method_call(
                scope,
                context,
                owner=meta_obj,
                field=attr("__prepare__"),
                key_=("class-prepare", class_obj, variant),
                args_factory=lambda _callee: (name_var, bases_var),
                kwargs=class_obj.class_keyword_variables,
                target=prepare_result,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=10,
                ),
            )
        else:
            synthetic_ctx = self.state.get_variable(scope, context, synthetic_namespace)
            self.state._add_var_points_flow(synthetic_ctx, prepared_ctx)
        self.state.dependencies.subscribe(
            ("prepared-namespace-result", class_obj, variant),
            (prepared_ctx,),
            lambda: self._populate_class_namespace_objects(
                scope,
                context,
                class_obj,
                self.state.get_points_to(prepared_ctx),
            ),
        )

        if self.state.classes.variant_has_custom_metaclass_new(variant):
            meta_var = self._class_object_variable(scope, context, meta_obj, "metaclass")
            self._install_optional_object_method_call(
                scope,
                context,
                owner=meta_obj,
                field=attr("__new__"),
                key_=("class-metaclass-new", class_obj, variant),
                args_factory=lambda _callee: (meta_var, name_var, bases_var, prepare_result),
                # Class keywords are also passed to ``__init_subclass__``.
                # Forward them to ``__new__`` only when they do not collide
                # with its positional parameter names: a class keyword such as
                # ``name=...`` otherwise looked like a duplicate argument and
                # dropped the class entirely.
                kwargs=self._metaclass_keyword_arguments(meta_obj, "__new__", class_obj),
                target=result_var,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=11,
                ),
            )
            result_ctx = self.state.get_variable(scope, context, result_var)

            def install_type_new_hooks() -> None:
                points = self.state.get_points_to(result_ctx)
                if class_obj in points:
                    self._install_class_owner_hooks(scope, context, class_obj)
                    return
                # ``type.__new__(...)`` is the standard way for a metaclass
                # ``__new__`` to delegate.  Substitute the class object the
                # construction machinery is publishing for its marker; a
                # metaclass that returns an unrelated sentinel is unaffected.
                if any(isinstance(obj, TypeNewObject) for obj in points):
                    if class_obj not in self._published_type_new:
                        self._published_type_new.add(class_obj)
                        self.handle_new_points_to(
                            result_ctx,
                            scope,
                            PointsToSet.singleton(class_obj, arena=self.state.arena),
                        )
                    self._install_class_owner_hooks(scope, context, class_obj)

            self.state.dependencies.subscribe(
                ("type-new-owner-hooks", class_obj, variant),
                (result_ctx,),
                install_type_new_hooks,
            )

        created_class_var = self._class_object_variable(scope, context, class_obj, "created_class")
        self._install_optional_object_method_call(
            scope,
            context,
            owner=meta_obj,
            field=attr("__init__"),
            key_=("class-metaclass-init", class_obj, variant),
            args_factory=lambda _callee: (created_class_var, name_var, bases_var, prepare_result),
            kwargs=self._metaclass_keyword_arguments(meta_obj, "__init__", class_obj),
            target=None,
            call_site=CallSite(
                statement=class_obj.ir,
                scope_name=class_obj.ir.get_qualname(),
                index=12,
            ),
        )

    def _variant_has_custom_metaclass_method(self, variant, method_name: str) -> bool:
        metaclass = variant.metaclass
        if metaclass.kind is not TypeRefKind.USER or not isinstance(metaclass.target, ClassObject):
            return False
        for type_ref in self.state.types.mro(metaclass):
            if (
                type_ref.kind is TypeRefKind.USER
                and isinstance(type_ref.target, ClassObject)
                and method_name in type_ref.target.ir.get_definitely_declared_names()
            ):
                return True
        return False

    def _install_class_owner_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        if class_obj in self._installed_class_owner_hooks:
            return
        self._installed_class_owner_hooks.add(class_obj)
        owner_var = self._class_object_variable(scope, context, class_obj, "class_hook_owner")
        for index, inner_var in enumerate(
            self.ir_translator.get_class_used_variables(class_obj.ir)
        ):
            method_var = Variable(
                name=(f"$set_name@{stable_token(class_obj.ir)}@" f"{stable_token(inner_var)}"),
                kind=VariableKind.TEMPORARY,
            )
            self.add_constraint(
                self.state.get_internal_scope(class_obj),
                class_obj.context,
                LoadConstraint(
                    base=inner_var,
                    field=attr("__set_name__"),
                    target=method_var,
                ),
            )
            name_var = self._constant_string_variable(
                scope,
                context,
                f"$set_name_field@{stable_token(class_obj.ir)}@{index}",
                inner_var.name,
            )
            method_ctx = self.state.get_variable(
                self.state.get_internal_scope(class_obj),
                class_obj.context,
                method_var,
            )
            self._schedule_optional_call(
                scope,
                context,
                method_ctx,
                ("set-name", class_obj, inner_var),
                lambda _callee, owner_var=owner_var, name_var=name_var: (owner_var, name_var),
                (),
                None,
                CallSite(
                    statement=class_obj.ir,
                    scope_name=class_obj.ir.get_qualname(),
                    index=20 + index,
                ),
            )

        if not class_obj.base_variables:
            return
        init_subclass_var = Variable(
            name=f"$init_subclass@{stable_token(class_obj.ir)}",
            kind=VariableKind.TEMPORARY,
        )
        init_subclass_ctx = self.state.get_variable(scope, context, init_subclass_var)
        selector = SelectorNode()
        binding = ClassBindingNode(class_obj, ("init-subclass", class_obj))
        self.state._add_points_flow_edge(PointerFlowEdge(selector, binding, PointerFlowKind.NORMAL))
        self.state._add_points_flow_edge(
            PointerFlowEdge(binding, NormalNode(init_subclass_ctx), PointerFlowKind.NORMAL)
        )
        self.state.register_class_inheritance_lookup(class_obj, attr("__init_subclass__"), selector)
        self.state.refresh_class_inheritance(class_obj, attr("__init_subclass__"), selector)
        effective_sources = tuple(
            self.state.get_variable(scope, context, base_var)
            for base_var in class_obj.effective_base_variables
        )
        if effective_sources:
            self.state.dependencies.subscribe(
                ("init-subclass-bases", class_obj),
                effective_sources,
                lambda: self.state.refresh_class_inheritance(
                    class_obj, attr("__init_subclass__"), selector
                ),
            )
        self._schedule_optional_call(
            scope,
            context,
            init_subclass_ctx,
            ("init-subclass", class_obj),
            lambda callee: (
                ()
                if (isinstance(callee, MethodObject) and callee.ir.is_class_method)
                else (owner_var,)
            ),
            class_obj.class_keyword_variables,
            None,
            CallSite(
                statement=class_obj.ir,
                scope_name=class_obj.ir.get_qualname(),
                index=30,
            ),
        )

    def _install_optional_object_method_call(
        self,
        scope,
        context,
        *,
        owner,
        field,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
    ) -> None:
        method_var = Variable(
            name=f"$optional_method@{stable_token(key_)}",
            kind=VariableKind.TEMPORARY,
        )
        method_ctx = self.state.get_variable(scope, context, method_var)
        if not self.processor.handle_field_read(self, scope, context, owner, field, method_var):
            owner_scope = self.state.get_internal_scope(owner) or scope
            raw = self.state.raw_field(owner_scope, owner.context, owner, field)
            self.state._add_var_points_flow(raw, method_ctx)
        self._schedule_optional_call(
            scope,
            context,
            method_ctx,
            key_,
            args_factory,
            kwargs,
            target,
            call_site,
        )

    def _schedule_optional_call(
        self,
        scope,
        context,
        callee_ctx,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
    ) -> None:
        def schedule() -> None:
            for callee in self.state.get_points_to(callee_ctx):
                fact = (key_, callee)
                if fact in self._scheduled_optional_calls:
                    continue
                self._scheduled_optional_calls.add(fact)
                isolated = Variable(
                    name=(f"$optional_callee@{stable_token(key_)}@" f"{stable_token(callee)}"),
                    kind=VariableKind.TEMPORARY,
                )
                isolated_ctx = self.state.get_variable(scope, context, isolated)
                self.handle_new_points_to(
                    isolated_ctx, scope, PointsToSet.singleton(callee, arena=self.state.arena)
                )
                self.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=isolated,
                        args=tuple(args_factory(callee)),
                        kwargs=tuple(kwargs),
                        target=target,
                        call_site=call_site,
                    ),
                )

        self.state.dependencies.subscribe(("optional-call", key_), (callee_ctx,), schedule)

    def _class_object_variable(self, scope, context, class_obj, prefix) -> "Variable":
        key_ = (scope, context, class_obj, prefix)
        existing = self._class_object_variables.get(key_)
        if existing is not None:
            return existing
        variable = Variable(
            name=f"${prefix}@{stable_token(class_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        ctx_var = self.state.get_variable(scope, context, variable)
        self.handle_new_points_to(
            ctx_var, scope, PointsToSet.singleton(class_obj, arena=self.state.arena)
        )
        self._class_object_variables[key_] = variable
        return variable

    def _constant_string_variable(self, scope, context, variable_name, value) -> "Variable":
        variable = Variable(name=variable_name, kind=VariableKind.TEMPORARY)
        assign = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=variable_name, ctx=ast.Store())],
                value=ast.Constant(value),
            )
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=variable,
                alloc_site=AllocSite.from_ir_node(assign, AllocKind.CONSTANT),
            ),
        )
        return variable

    def _populate_class_namespace_objects(
        self, scope, context, class_obj, namespace_points
    ) -> None:
        class_scope = self.state.get_internal_scope(class_obj)
        if class_scope is None:
            return
        for namespace_obj in namespace_points:
            if not isinstance(namespace_obj, DictObject):
                self.mark_semantic_incomplete(
                    scopes=(class_scope,),
                    message=(
                        "custom prepared namespace writes are modeled as "
                        "raw mapping entries; __setitem__ effects are unknown"
                    ),
                )
            for inner_var in self.ir_translator.get_class_used_variables(class_obj.ir):
                inner_ctx = self.state.get_variable(class_scope, class_obj.context, inner_var)
                field_ctx = self.state.raw_field(
                    scope,
                    context,
                    namespace_obj,
                    key(inner_var.name),
                )
                self.state._add_var_points_flow(inner_ctx, field_ctx)
            dict_keys_ctx = self.state.raw_field(scope, context, namespace_obj, dict_keys())

            def sync_namespace_keys(ns_obj=namespace_obj, keys_ctx=dict_keys_ctx) -> None:
                for key_obj in self.state.get_points_to(keys_ctx):
                    if not isinstance(key_obj, ConstantObject) or not isinstance(
                        key_obj.value, str
                    ):
                        continue
                    attr_name = key_obj.value
                    ns_key_field = self.state.raw_field(scope, context, ns_obj, key(attr_name))
                    cls_attr_field = self.state.raw_field(
                        class_obj.container_scope,
                        class_obj.container_scope.context,
                        class_obj,
                        attr(attr_name),
                    )
                    self.state._add_var_points_flow(ns_key_field, cls_attr_field)

            self.state.dependencies.subscribe(
                ("class-namespace-sync", class_obj, namespace_obj),
                (dict_keys_ctx,),
                sync_namespace_keys,
            )
            sync_namespace_keys()

    def _dispatch_class_factory(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        result_var: "Variable",
        metaclass_obj: "AbstractObject",
    ) -> None:
        token = stable_token(class_obj.ir)
        callee_var = Variable(
            name=f"$class_factory@{token}@{stable_token(metaclass_obj)}",
            kind=VariableKind.TEMPORARY,
        )
        callee_ctx = self.state.get_variable(scope, context, callee_var)
        self.handle_new_points_to(
            callee_ctx, scope, PointsToSet.singleton(metaclass_obj, arena=self.state.arena)
        )
        self.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=callee_var,
                args=(
                    self._class_name_variable(scope, context, class_obj),
                    self._original_bases_variable(scope, context, class_obj),
                    self._class_namespaces[class_obj],
                ),
                kwargs=class_obj.class_keyword_variables,
                target=result_var,
                call_site=CallSite(
                    statement=class_obj.ir,
                    scope_name=(
                        class_obj.container_scope.stmt.get_qualname()
                        if hasattr(class_obj.container_scope.stmt, "get_qualname")
                        else str(class_obj.container_scope.stmt)
                    ),
                ),
            ),
        )

    def _class_name_variable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> "Variable":
        existing = self._class_name_variables.get(class_obj)
        if existing is not None:
            return existing
        name = f"$class_name@{stable_token(class_obj.ir)}"
        variable = Variable(name=name, kind=VariableKind.TEMPORARY)
        assign = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=name, ctx=ast.Store())],
                value=ast.Constant(class_obj.ir.name),
            )
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=variable,
                alloc_site=AllocSite.from_ir_node(assign, AllocKind.CONSTANT),
            ),
        )
        self._class_name_variables[class_obj] = variable
        return variable

    def _original_bases_variable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> "Variable":
        existing = self._class_original_bases.get(class_obj)
        if existing is not None:
            return existing
        tuple_name = f"$original_bases@{stable_token(class_obj.ir)}"
        original_bases = Variable(
            name=tuple_name,
            kind=VariableKind.TEMPORARY,
        )
        tuple_assign = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=tuple_name, ctx=ast.Store())],
                value=ast.Tuple(
                    elts=[
                        ast.Name(id=base_var.name, ctx=ast.Load())
                        for base_var in class_obj.base_variables
                    ],
                    ctx=ast.Load(),
                ),
            )
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=original_bases,
                alloc_site=AllocSite.from_ir_node(tuple_assign, AllocKind.TUPLE),
            ),
        )
        for index, base_var in enumerate(class_obj.base_variables):
            self.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=original_bases,
                    field=key(index),
                    source=base_var,
                ),
            )
            self.add_constraint(
                scope,
                context,
                StoreConstraint(
                    base=original_bases,
                    field=elem(),
                    source=base_var,
                ),
            )
        self._class_original_bases[class_obj] = original_bases
        return original_bases

    def _install_class_namespace(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
        class_scope: "Scope",
        class_context: "AbstractContext",
    ) -> None:
        token = stable_token(class_obj.ir)
        name = f"$class_namespace@{token}"
        namespace = Variable(name=name, kind=VariableKind.TEMPORARY)
        assign = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=name, ctx=ast.Store())],
                value=ast.Dict(keys=[], values=[]),
            )
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=namespace,
                alloc_site=AllocSite.from_ir_node(assign, AllocKind.DICT),
            ),
        )
        namespace_ctx = self.state.get_variable(scope, context, namespace)

        def populate_namespace() -> None:
            for namespace_obj in self.state.get_points_to(namespace_ctx):
                for inner_var in self.ir_translator.get_class_used_variables(class_obj.ir):
                    inner_ctx = self.state.get_variable(class_scope, class_context, inner_var)
                    namespace_field = self.state.raw_field(
                        scope,
                        context,
                        namespace_obj,
                        key(inner_var.name),
                    )
                    self.state._add_var_points_flow(inner_ctx, namespace_field)

        self.state.dependencies.subscribe(
            ("class-namespace", class_obj),
            (namespace_ctx,),
            populate_namespace,
        )
        self._class_namespaces[class_obj] = namespace

    def _install_class_base_resolution(
        self,
        scope: "Scope",
        context: "AbstractContext",
        class_obj: "ClassObject",
    ) -> None:
        """Install PEP 560 effective-base expansion for a new class."""
        original_bases = self._original_bases_variable(scope, context, class_obj)
        for index, base_var in enumerate(class_obj.base_variables):
            self.add_constraint(
                scope,
                context,
                BaseResolutionConstraint(
                    base=base_var,
                    owner=class_obj,
                    position=index,
                    original_bases=original_bases,
                ),
            )

    def _alloc_module(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ModuleObject":
        assert (
            c.alloc_site.kind == AllocKind.MODULE
        ), "AllocSite kind in module allocation should be Module"
        assert c.alloc_site.stmt is not None, "AllocSite should have IRImport as stmt"

        module_ir = self.state.scope_manager.module_graph.get_succ_module(
            scope.module.stmt, c.alloc_site.stmt
        )

        if module_ir is None:
            self._unknown_tracker.record(
                UnknownKind.CALLEE_NON_CALLABLE,
                str(c.alloc_site),
                f"Attempting to import unknown module: {c.alloc_site.stmt}",
                context=str(context),
            )

            if self.config.verbose:
                logger.warning(f"[UNKNOWN] Module not found at {c.alloc_site}")

            unknown_obj = AbstractObject(c.alloc_site, scope.context)
            return unknown_obj

        return self.materialize_module(scope, context, module_ir, c.alloc_site)

    def resolve_module_by_name(self, name: str):
        """Return the module IR for dotted ``name``, loading it if necessary."""
        graph = self.state.scope_manager.module_graph
        existing = None
        for node in graph.nodes:
            if node.get_qualname() == name:
                existing = node
                break
        if existing is None:
            candidate = self.state.scope_manager.get_module(name)
            if isinstance(candidate, IRModule):
                existing = candidate
        if existing is not None:
            if existing in self._lazy_expanded_modules or bool(
                getattr(graph, "succs", {}).get(existing)
            ):
                return existing
            had_succs = bool(getattr(graph, "succs", {}).get(existing))
            expanded = self._lazy_load_module(name)
            target_mod = expanded if expanded is not None else existing
            if not had_succs and bool(getattr(graph, "succs", {}).get(target_mod)):
                self._refresh_reexpanded_module(target_mod)
            return target_mod
        return self._lazy_load_module(name)

    def _refresh_reexpanded_module(self, module_ir) -> None:
        self._shared_module_summaries.pop(module_ir, None)
        self._hydrated_summaries.pop(module_ir, None)
        if self.ir_translator is not None:
            self.ir_translator._scope_constraints.pop(module_ir, None)
        self._synced_ssa_scopes.discard(module_ir)
        mod_obj = self._module_objects.get(module_ir)
        if mod_obj is None:
            return
        ctx_scope = self.state.get_internal_scope(mod_obj)
        if ctx_scope is None or self.ir_translator is None:
            return
        for constraint in self.ir_translator.translate_module(module_ir):
            self.add_constraint(ctx_scope, ctx_scope.context, constraint)

    #: Upper bound on modules loaded on demand for dynamic imports.
    MAX_LAZY_MODULES = 150

    def _lower_lazy_module(self, module: IRModule) -> None:
        """Run the prerequisite lowering passes for an on-demand module."""
        if self.state.scope_manager.get_ir(module, "ir") is not None:
            return
        try:
            from pyflow.analysis.alias.kcfa.world.world import World

            analysis_manager = getattr(World(), "analysis_manager", None)
        except Exception:
            analysis_manager = None
        if analysis_manager is None:
            return
        for name in ("three address", "ir", "block cfg", "cfg", "closure"):
            analysis_manager.analysis(name, module)

    def _lazy_load_module(self, name: str):
        """Best-effort load of a module reached only through a dynamic import.

        Resolves the requested module, performs a bounded transitive BFS over its
        dependencies (and lightweight ancestor package ``__init__.py`` modules)
        so dynamic imports such as plugin packages or fallback extractors carry
        complete module graphs and IR.
        """
        if getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES:
            return None
        try:
            from pyflow.analysis.alias.kcfa.world.world import World
            from pyflow.analysis.alias.kcfa.world.namespace import Namespace

            world = World()
            resolved = world.namespace_manager.resolve_import(name)
        except Exception:
            return None
        if resolved is None:
            return None
        namespace, path = resolved
        scope_manager = self.state.scope_manager
        try:
            target_module = scope_manager.add_module(namespace, path)
        except Exception:
            return None
        if not isinstance(target_module, IRModule):
            return None

        graph = scope_manager.module_graph
        already_graphed = target_module in graph.nodes
        if not already_graphed:
            self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
            graph.add_node(target_module)
        self._lazy_expanded_modules.add(target_module)
        try:
            self._lower_lazy_module(target_module)
        except Exception:
            return None

        max_depth = getattr(getattr(world, "config", None), "import_level", -1)
        bfs_queue = deque([(namespace, target_module, 0)])
        visited = {target_module}

        # Register ancestor packages (e.g. ``pkg``, ``pkg.sub``) in the module
        # graph; enqueue only compact packages so star-reexport barrels don't
        # exhaust MAX_LAZY_MODULES for unrelated submodules.
        parts = name.split(".")
        for end_idx in range(1, len(parts)):
            if getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES:
                break
            pkg_name = ".".join(parts[:end_idx])
            try:
                pkg_res = world.namespace_manager.resolve_import(pkg_name)
            except Exception:
                pkg_res = None
            if pkg_res is None:
                continue
            pkg_ns, pkg_path = pkg_res
            try:
                pkg_mod = scope_manager.add_module(pkg_ns, pkg_path)
            except Exception:
                continue
            if not isinstance(pkg_mod, IRModule):
                continue
            if pkg_mod not in graph.nodes:
                self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
                graph.add_node(pkg_mod)
            try:
                self._lower_lazy_module(pkg_mod)
            except Exception:
                continue
            if pkg_mod not in visited:
                pkg_imports = scope_manager.get_ir(pkg_mod, "imports") or ()
                if len(pkg_imports) <= 24:
                    visited.add(pkg_mod)
                    bfs_queue.append((pkg_ns, pkg_mod, 0))

        while bfs_queue:
            cur_ns, cur_mod, depth = bfs_queue.popleft()
            if max_depth >= 0 and depth >= max_depth:
                continue
            try:
                imports = scope_manager.get_ir(cur_mod, "imports") or ()
            except Exception:
                imports = ()
            for stmt in imports:
                try:
                    dependency = world.namespace_manager.get_import(cur_ns, stmt)
                except Exception:
                    continue
                if dependency is None:
                    continue
                dep_ns, dep_path = dependency
                dep_known = scope_manager.get_module(dep_ns.to_str())
                if (
                    dep_known is None
                    and getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES
                ):
                    continue
                try:
                    dep_module = scope_manager.add_module(dep_ns, dep_path)
                except Exception:
                    continue
                if not isinstance(dep_module, IRModule):
                    continue
                if dep_module not in graph.nodes:
                    self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
                    graph.add_node(dep_module)
                if scope_manager.get_ir(dep_module, "ir") is None:
                    try:
                        self._lower_lazy_module(dep_module)
                    except Exception:
                        continue
                try:
                    graph.add_edge(cur_mod, stmt, dep_module)
                except Exception:
                    continue
                if dep_module not in visited:
                    visited.add(dep_module)
                    bfs_queue.append((dep_ns, dep_module, depth + 1))

        self._cached_module_sccs = None
        return target_module

    def _get_module_sccs(self):
        graph = self.state.scope_manager.module_graph
        nodes = getattr(graph, "nodes", ()) or ()
        succs = getattr(graph, "succs", {}) or {}
        sig = (len(nodes), sum(len(v) for v in succs.values()))
        if self._cached_module_sccs is None or self._cached_module_graph_sig != sig:
            from .module_analysis import compute_module_sccs

            self._cached_module_sccs = compute_module_sccs(graph)
            self._cached_module_graph_sig = sig
        return self._cached_module_sccs

    def _reregister_hydrated_dependencies(
        self,
        c_scope: "Scope",
        trigger_var: "Ctx[Any]",
        constraint: "Constraint",
    ) -> None:
        """Re-attach cross-variable dependencies for hydrated SCC constraints.

        A summarized SCC's ``DependencyManager`` closures belong to the
        transient sub-solver and are discarded once extracted.  If a secondary
        input (such as ``getattr``'s attribute-name argument or a subscript base)
        later grows in the parent solver, re-attaching those subscriptions
        with ``run_initial=False`` triggers incremental updates without any
        upfront cost on closed scopes.
        """
        state = self.state
        context = c_scope.context
        if isinstance(constraint, LoadSubscrConstraint):
            base_ctx = state.get_variable(c_scope, context, constraint.base)
            state.dependencies.subscribe(
                ("hydrated-load-subscr-base", c_scope, context, constraint),
                (base_ctx,),
                lambda c=constraint, s=c_scope, tv=trigger_var: self.processor.handle_constraint(
                    self, tv, s, c, state.get_points_to(tv)
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, BaseResolutionConstraint):
            base_ctx = state.get_variable(c_scope, context, constraint.base)
            state.dependencies.subscribe(
                ("hydrated-base-res", constraint.owner, constraint.position, base_ctx),
                (base_ctx,),
                lambda c=constraint, s=c_scope, b=base_ctx: self.processor.handle_new_constraint(
                    self, s, c
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, SuperResolveConstraint):
            sources = [trigger_var]
            if constraint.class_var is not None:
                sources.append(state.get_variable(c_scope, context, constraint.class_var))
            if constraint.instance_var is not None:
                sources.append(state.get_variable(c_scope, context, constraint.instance_var))
            state.dependencies.subscribe(
                ("hydrated-super", c_scope, constraint),
                sources,
                lambda c=constraint, s=c_scope, tv=trigger_var: self.processor.handle_constraint(
                    self, tv, s, c, state.get_points_to(tv)
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, CallConstraint):
            watch = [state.get_variable(c_scope, context, arg) for arg in constraint.args]
            watch.extend(state.get_variable(c_scope, context, arg) for _, arg in constraint.kwargs)
            if not watch:
                return
            state.dependencies.subscribe(
                ("hydrated-call-args", c_scope, constraint),
                tuple(dict.fromkeys(watch)),
                lambda c=constraint, s=c_scope, tv=trigger_var: (
                    None
                    if state.get_points_to(tv).is_empty()
                    else self._apply_call(s, tv, c, state.get_points_to(tv))
                ),
                run_initial=False,
            )

    def _apply_module_summary(self, summary, context: "AbstractContext") -> "ModuleObject":
        """Hydrate a pre-solved module summary and its SCC state into this solver."""
        module_ir = summary.module_ir
        if module_ir is not None and module_ir in self._hydrated_summaries:
            existing = self._module_objects.get(module_ir)
            if existing is not None:
                return existing

        is_summary_solver = getattr(self, "_is_summary_solver", False)

        mod_obj = summary.canonical_module_obj
        if mod_obj is None:
            empty_ctx = self.context_selector.empty_context() if self.context_selector else context
            mod_obj = ModuleObject(
                empty_ctx,
                AllocSite.from_ir_node(module_ir, AllocKind.MODULE),
                module_ir,
            )
        mod_scope = summary.module_scope
        if mod_scope is None and module_ir is not None:
            empty_ctx = self.context_selector.empty_context() if self.context_selector else context
            mod_scope = Scope.new(mod_obj, None, empty_ctx, module_ir, None)

        if module_ir is not None:
            self._hydrated_summaries[module_ir] = summary
            self._modules.add(module_ir)
            self._module_objects[module_ir] = mod_obj
        if mod_scope is not None:
            self.state.set_internal_scope(mod_obj, mod_scope)

        payload = summary.scc_payload
        if payload is not None:
            for dep_ir in payload.imported_modules:
                if dep_ir is not module_ir and dep_ir not in self._hydrated_summaries:
                    dep_summary = self._shared_module_summaries.get(dep_ir)
                    if dep_summary is not None:
                        self._apply_module_summary(dep_summary, context)

        if payload is None:
            if mod_scope is not None:
                for var_name, pts in summary.exports.items():
                    cvar = self.state.get_variable(
                        mod_scope,
                        mod_scope.context,
                        Variable(var_name, VariableKind.GLOBAL),
                    )
                    self.state.set_points_to(cvar, pts)
                    self.state.set_points_to(self.state.normal_node(cvar), pts)
            return mod_obj

        if payload.scc_uid in self._hydrated_scc_ids:
            return mod_obj
        self._hydrated_scc_ids.add(payload.scc_uid)

        self._hydrate_scc_payload(
            payload,
            summary=summary,
            module_ir=module_ir,
            is_summary_solver=is_summary_solver,
            handle_closability=True,
        )
        return mod_obj

    def _hydrate_scc_payload(
        self,
        payload,
        *,
        summary,
        module_ir,
        is_summary_solver: bool,
        handle_closability: bool,
    ) -> None:
        track_hydrated = is_summary_solver
        state = self.state
        arena = state.arena
        empty_pts = state._empty_pts
        env = state._env
        normal_nodes = state._normal_nodes
        pfg_succs = state.pointer_flow_graph.succs
        constraints_by_var = state.constraints._by_variable
        deps_by_source = state.dependencies._by_source
        heap_objs = state._heap.objects
        heap_regs = state._heap.heap
        field_accesses_map = state._field_accesses
        field_ctx_cache = state._field_ctx_cache
        internal_scopes_map = state._internal_scope
        obj_scope_map = state.obj_scope
        ssa_live_map = state._ssa_live_bindings

        if payload.heap_objects:
            if heap_objs.keys().isdisjoint(payload.heap_objects):
                heap_objs.update(payload.heap_objects)
            else:
                for k, obj in payload.heap_objects.items():
                    if k not in heap_objs:
                        heap_objs[k] = obj
            if track_hydrated and state._heap._dirty_obj_keys is None:
                self._hydrated_heap_keys.update(payload.heap_objects)

        if payload.internal_scopes:
            if internal_scopes_map.keys().isdisjoint(payload.internal_scopes):
                internal_scopes_map.update(payload.internal_scopes)
            else:
                for k, sc in payload.internal_scopes.items():
                    if k not in internal_scopes_map:
                        internal_scopes_map[k] = sc
            if track_hydrated:
                self._hydrated_internal_scope_keys.update(payload.internal_scopes)

        if payload.obj_scopes:
            if obj_scope_map.keys().isdisjoint(payload.obj_scopes):
                obj_scope_map.update(payload.obj_scopes)
            else:
                for obj, sc in payload.obj_scopes.items():
                    if obj not in obj_scope_map:
                        obj_scope_map[obj] = sc
            if track_hydrated:
                self._hydrated_obj_scope_keys.update(payload.obj_scopes)

        if payload.ssa_live_bindings:
            ssa_live_map.update(payload.ssa_live_bindings)
            if track_hydrated and state._dirty_ssa_live_keys is None:
                self._hydrated_ssa_live_keys.update(payload.ssa_live_bindings)

        for fn_obj, vars_map in payload.cell_vars.items():
            if fn_obj not in state._heap.cell_vars:
                state._heap.cell_vars[fn_obj] = dict(vars_map)
            if track_hydrated:
                self._hydrated_cell_var_keys.add(fn_obj)

        for fn_obj, vars_map in payload.global_vars.items():
            if fn_obj not in state._heap.global_vars:
                state._heap.global_vars[fn_obj] = dict(vars_map)
            if track_hydrated:
                self._hydrated_global_var_keys.add(fn_obj)

        for fn_obj, vars_map in payload.nonlocal_vars.items():
            if fn_obj not in state._heap.nonlocal_vars:
                state._heap.nonlocal_vars[fn_obj] = dict(vars_map)
            if track_hydrated:
                self._hydrated_nonlocal_var_keys.add(fn_obj)

        if payload.field_accesses:
            if field_accesses_map.keys().isdisjoint(payload.field_accesses):
                field_accesses_map.update(payload.field_accesses)
                if payload.field_ctx_cache_entries:
                    field_ctx_cache.update(payload.field_ctx_cache_entries)
                else:
                    for pair, fa in payload.field_accesses.items():
                        field_ctx_cache[pair] = Ctx(pair[0].context, None, fa)
            else:
                for pair, fa in payload.field_accesses.items():
                    if pair not in field_accesses_map:
                        field_accesses_map[pair] = fa
                        field_ctx_cache[pair] = payload.field_ctx_cache_entries.get(pair) or Ctx(
                            pair[0].context, None, fa
                        )
            if track_hydrated and state._dirty_field_access_keys is None:
                self._hydrated_field_access_keys.update(payload.field_accesses)

        if payload.field_presence:
            if state._field_presence.keys().isdisjoint(payload.field_presence):
                state._field_presence.update(payload.field_presence)
            else:
                for (obj, fld), (may_exist, must_exist) in payload.field_presence.items():
                    if may_exist:
                        state.mark_field_presence(obj, fld, must_exist=must_exist)
            if track_hydrated:
                self._hydrated_field_presence_keys.update(payload.field_presence)

        if payload.precise_container_objects:
            state._precise_container_objects.update(payload.precise_container_objects)
            if track_hydrated:
                self._hydrated_precise_containers.update(payload.precise_container_objects)

        if payload.length_mutated_lists:
            for list_obj in payload.length_mutated_lists:
                state.mark_list_length_mutated(list_obj)
            if track_hydrated:
                self._hydrated_length_mutated_lists.update(payload.length_mutated_lists)

        for seq_obj, src_entry in payload.sequence_copy_sources.items():
            state._sequence_copy_sources[seq_obj] = src_entry
            if track_hydrated:
                self._hydrated_sequence_copy_sources.add(seq_obj)
            src_scope, src_context, src_var, _elem_var = src_entry
            src_ctx = state.get_variable(src_scope, src_context, src_var)
            state.dependencies.subscribe(
                ("hydrated-seq-copy", seq_obj),
                (src_ctx,),
                lambda s=seq_obj: state.sync_sequence_copy_sources(s),
                run_initial=False,
            )

        for seq_obj, indices in payload.sequence_copy_indices.items():
            state._sequence_copy_indices[seq_obj].update(indices)
            if track_hydrated:
                self._hydrated_sequence_copy_indices[seq_obj].update(indices)

        for seq_obj in payload.sequence_copy_sources.keys() | payload.sequence_copy_indices.keys():
            state.sync_sequence_copy_sources(seq_obj)

        for obj in payload.dynamic_attr_written:
            state._activate_dynamic_attr_obj(obj)
            if track_hydrated:
                self._hydrated_dynamic_attr_written.add(obj)

        for obj, fld in payload.populated_protocol_fields:
            key_pf = (obj, fld)
            state._populated_protocol_fields.add(key_pf)
            if track_hydrated:
                self._hydrated_populated_protocol_fields.add(key_pf)
            listeners = state._protocol_field_listeners.pop(key_pf, ())
            for callback in listeners:
                callback()

        for cls_obj, variants in payload.class_variants.items():
            before = set(state._class_variants.get(cls_obj, ()))
            state._class_variants[cls_obj].update(variants)
            if track_hydrated:
                self._hydrated_class_variants[cls_obj].update(variants)
            if state._class_variants[cls_obj] != before:
                state.notify_class_variants_growth(cls_obj)

        for cls_obj, variants in payload.invalid_class_variants.items():
            state._invalid_class_variants[cls_obj].update(variants)
            if track_hydrated:
                self._hydrated_invalid_class_variants[cls_obj].update(variants)

        for key_pair, seqs in payload.effective_base_sequences.items():
            state._effective_base_sequences[key_pair].update(seqs)
            if track_hydrated:
                self._hydrated_effective_bases[key_pair].update(seqs)
        if payload.effective_base_sequences:
            state._builtin_base_name_cache.clear()

        for cls_obj, slots in payload.class_slots.items():
            state._class_slots[cls_obj] = slots
            if track_hydrated:
                self._hydrated_class_slots_keys.add(cls_obj)

        if self.class_hierarchy is not None:
            for cls_obj, bases in payload.class_hierarchy_bases:
                if self.class_hierarchy.has_class(cls_obj):
                    self.class_hierarchy.update_bases(cls_obj, list(bases))
                else:
                    self.class_hierarchy.add_class(cls_obj, list(bases))
                if track_hydrated:
                    self._hydrated_class_hierarchy_edges.add((cls_obj, bases))

        for cls_obj, names in payload.enum_member_names.items():
            self._enum_member_names[cls_obj].update(names)
            if track_hydrated:
                self._hydrated_enum_names[cls_obj].update(names)

        if payload.enum_members_installed:
            self._enum_members_installed.update(payload.enum_members_installed)
            if track_hydrated:
                self._hydrated_enum_installed.update(payload.enum_members_installed)
        if payload.enum_bound_classes:
            self._enum_bound_classes.update(payload.enum_bound_classes)
            if track_hydrated:
                self._hydrated_enum_bound.update(payload.enum_bound_classes)
        if payload.installed_slot_descriptors:
            self._installed_slot_descriptors.update(payload.installed_slot_descriptors)
            if track_hydrated:
                self._hydrated_slot_descriptors.update(payload.installed_slot_descriptors)
        for cls_obj, names in payload.dataclass_field_names.items():
            self._dataclass_field_names[cls_obj].update(names)
            if track_hydrated:
                self._hydrated_dataclass_names[cls_obj].update(names)

        if payload.escaped_objects:
            state._escaped_objects.update(payload.escaped_objects)
            if track_hydrated:
                self._hydrated_escaped.update(payload.escaped_objects)

        if payload.super_vars:
            state._super_vars.update(payload.super_vars)

        bucket_groups = (payload.var_reg_buckets,)
        if not is_summary_solver and payload.query_var_reg_buckets:
            bucket_groups = (payload.var_reg_buckets, payload.query_var_reg_buckets)
        has_prebuilt_buckets = bool(payload.var_reg_buckets) or not payload.scope_vars
        for bucket_list in bucket_groups:
            for reg_bucket_key, reg_entries in bucket_list:
                existing_bucket = heap_regs.get(reg_bucket_key)
                if existing_bucket is None:
                    heap_regs[reg_bucket_key] = dict(reg_entries)
                else:
                    for reg_name_key, cvar in reg_entries.items():
                        if reg_name_key not in existing_bucket:
                            existing_bucket[reg_name_key] = cvar

        arena_matches = payload.arena is arena
        item_groups = (
            (payload.scope_vars, self._hydrated_var_pts, False),
            (payload.heap_fields, self._hydrated_field_pts, True),
        )
        if not is_summary_solver and payload.query_scope_vars:
            item_groups = (
                *item_groups,
                (payload.query_scope_vars, self._hydrated_var_pts, False),
            )

        super_mask = arena.super_mask
        has_proto_listeners = bool(state._protocol_field_listeners)
        for items, baseline_pts_map, is_heap_fields in item_groups:
            if not items:
                continue
            if not has_prebuilt_buckets and not is_heap_fields:
                for cvar in items:
                    content = cvar.content
                    if type(content) is Variable:
                        reg_bucket_key = (
                            (cvar.scope.module,)
                            if content.kind == VariableKind.GLOBAL
                            else (cvar.context, cvar.scope)
                        )
                        reg_name_key = (
                            content.name
                            if content.ssa_version is None
                            else (content.name, content.ssa_version)
                        )
                        reg_bucket = heap_regs.get(reg_bucket_key)
                        if reg_bucket is None:
                            heap_regs[reg_bucket_key] = {reg_name_key: cvar}
                        elif reg_name_key not in reg_bucket:
                            reg_bucket[reg_name_key] = cvar

            can_bulk = (
                arena_matches
                and not (is_heap_fields and has_proto_listeners)
                and env.keys().isdisjoint(items)
                and normal_nodes.keys().isdisjoint(items)
                and (not deps_by_source or deps_by_source.keys().isdisjoint(items))
                and (not constraints_by_var or constraints_by_var.keys().isdisjoint(items))
            )
            if can_bulk:
                env.update(items)
                if track_hydrated:
                    baseline_pts_map.update(items)
                continue

            for cvar, pts in items.items():
                if not arena_matches and pts.arena is not arena:
                    pts = pts.rebase(arena)
                if super_mask and not payload.super_vars and (pts.objs_mask & super_mask):
                    state._super_vars.add(cvar)

                old_pts = env.get(cvar, empty_pts)
                if old_pts is pts:
                    if track_hydrated:
                        prev_h = baseline_pts_map.get(cvar)
                        baseline_pts_map[cvar] = pts if prev_h is None else prev_h.union(pts)
                    continue
                if old_pts is empty_pts:
                    diff = pts
                else:
                    diff = pts - old_pts
                if track_hydrated:
                    prev_hydrated = baseline_pts_map.get(cvar)
                    baseline_pts_map[cvar] = (
                        pts if prev_hydrated is None else prev_hydrated.union(pts)
                    )
                if diff.is_empty():
                    continue

                node = normal_nodes.get(cvar)
                if node is None:
                    has_listeners = bool(constraints_by_var.get(cvar)) or bool(
                        deps_by_source.get(cvar)
                    )
                else:
                    has_listeners = (
                        bool(pfg_succs.get(node))
                        or bool(constraints_by_var.get(cvar))
                        or bool(deps_by_source.get(cvar))
                        or bool(deps_by_source.get(node))
                    )
                if not has_listeners and old_pts is empty_pts and node is None:
                    env[cvar] = pts
                    if is_heap_fields and has_proto_listeners:
                        state._notify_field_population(cvar.content)
                elif not has_listeners:
                    state.set_points_to(cvar, diff)
                    if node is not None:
                        state.set_points_to(node, diff)
                else:
                    if node is None:
                        node = state.normal_node(cvar)
                    state._worklist.add((getattr(cvar, "scope", None), node, diff))

        if not is_summary_solver:
            if payload.pfg_node_pts:
                for node, pts in payload.pfg_node_pts.items():
                    if not arena_matches and pts.arena is not arena:
                        pts = pts.rebase(arena)
                    old_pts = env.get(node, empty_pts)
                    if old_pts is pts:
                        continue
                    diff = pts if old_pts is empty_pts else (pts - old_pts)
                    if diff.is_empty():
                        continue
                    raw_node = node.var if isinstance(node, NormalNode) else node
                    has_listeners = (
                        bool(pfg_succs.get(node))
                        or bool(constraints_by_var.get(raw_node))
                        or bool(deps_by_source.get(raw_node))
                        or bool(deps_by_source.get(node))
                    )
                    if not has_listeners and old_pts is empty_pts:
                        env[node] = pts
                    elif not has_listeners:
                        state.set_points_to(node, diff)
                    else:
                        state._worklist.add((None, node, diff))

            for cls_obj, entries in payload.class_inheritance_lookups.items():
                state._class_inheritance_lookups[cls_obj].update(entries)

            for base_obj, r_scope, r_ctx, target_ctx in payload.dynamic_attr_readers:
                state.register_dynamic_attr_reader(r_scope, r_ctx, base_obj, target_ctx)

            for edge in payload.call_edges:
                state.call_graph.add_edge(edge)
                self._hydrated_call_edges.add(edge)

            if payload.semantic_events:
                state._semantic_events.extend(payload.semantic_events)

            def_set = state._constraint_definition_set
            def_list = state._constraint_definitions
            index_def = state._index_constraint_definition
            for item in payload.constraint_definitions:
                if item not in def_set:
                    def_set.add(item)
                    def_list.append(item)
                    index_def(item[0], item[1], item[2])

            for c_scope, trigger_var, constraint in payload.constraints:
                state.constraints.add(c_scope, trigger_var, constraint)
                self._summarized_constraints.add((c_scope, constraint))
                self._reregister_hydrated_dependencies(c_scope, trigger_var, constraint)

            for edge in payload.pfg_edges:
                self._hydrated_pfg_edges.add(edge)
                if payload.fixpoint_complete or (
                    isinstance(edge.source, NormalNode) and isinstance(edge.target, NormalNode)
                ):
                    state._add_points_flow_edge(edge)

            for kind, loc, msg, ctx_str in payload.unknown_records:
                self._unknown_tracker.record(kind, loc, msg, context=ctx_str)

            for var, reasons in payload.incomplete_variables.items():
                for reason in reasons:
                    self.mark_semantic_incomplete(
                        variables=(var,),
                        kind=reason["kind"],
                        message=reason["message"],
                    )

            for sc, reasons in payload.incomplete_scopes.items():
                for reason in reasons:
                    self.mark_semantic_incomplete(
                        scopes=(sc,),
                        kind=reason["kind"],
                        message=reason["message"],
                    )

            for reason in payload.global_incomplete_reasons:
                self.mark_semantic_incomplete(
                    kind=reason["kind"],
                    message=reason["message"],
                )

        for g_scope, g_context, g_constraint in payload.guard_constraints:
            self._apply_guard_narrow(g_scope, g_context, g_constraint)

        if not payload.semantic_complete:
            self._semantic_complete = False
        if not payload.frontend_complete:
            self.mark_frontend_incomplete()

        if handle_closability:
            if not payload.fixpoint_complete:
                if not is_summary_solver:
                    budget_msg = (
                        f"module summary for {summary.module_name} did not converge "
                        "within summary budget"
                    )
                    self.mark_semantic_incomplete(
                        variables=tuple(payload.incomplete_budget_vars),
                        scopes=tuple(payload.all_scopes),
                        kind=UnknownKind.SOLVER_BUDGET.value,
                        message=budget_msg,
                    )
                if module_ir is not None:
                    self._non_closable_modules.add(module_ir)
                for scc_mod_obj in payload.internal_scopes:
                    if isinstance(scc_mod_obj, ModuleObject):
                        self._non_closable_modules.add(scc_mod_obj.ir)
            else:
                self._closed_function_summaries.update(payload.closed_functions)

    def materialize_module(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_ir,
        alloc_site: AllocSite,
    ) -> "ModuleObject":
        """Create (once) the ``ModuleObject`` for an already-loaded module IR.

        Shared by static imports and by ``importlib.import_module``, which
        reaches the same module without an ``IRImport`` statement.
        """
        if module_ir in self._module_objects:
            return self._module_objects[module_ir]

        if getattr(self.config, "modular_summaries", True):
            summary = self._shared_module_summaries.get(module_ir)
            if summary is not None:
                return self._apply_module_summary(summary, context)

            if module_ir not in self._active_scc and module_ir not in self._solving_modules:
                sccs, mod_to_scc = self._get_module_sccs()
                scc_idx = mod_to_scc.get(module_ir)
                scc_modules = sccs[scc_idx] if scc_idx is not None else (module_ir,)
                if module_ir not in self._active_scc:
                    from .module_analysis import solve_dependency_scc

                    empty_ctx = (
                        self.context_selector.empty_context()
                        if self.context_selector is not None
                        else context
                    )
                    scc_uid = tuple(m.get_qualname() for m in scc_modules)
                    solved_summaries = solve_dependency_scc(
                        parent_solver=self,
                        trigger_module_ir=module_ir,
                        scc_modules=scc_modules,
                        scc_uid=scc_uid,
                        empty_context=empty_ctx,
                    )
                    self._shared_module_summaries.update(solved_summaries)
                    summary = self._shared_module_summaries.get(module_ir)
                    if summary is not None:
                        return self._apply_module_summary(summary, context)

        self._modules.add(module_ir)
        module_ctx = (
            self.context_selector.empty_context() if self.context_selector is not None else context
        )
        mod_alloc_site = AllocSite.from_ir_node(module_ir, AllocKind.MODULE)
        module_obj = ModuleObject(module_ctx, mod_alloc_site, module_ir)
        self._module_objects[module_ir] = module_obj

        ctx_scope = Scope.new(module_obj, None, module_ctx, module_ir, None)

        self.state.set_internal_scope(module_obj, ctx_scope)
        for msg in self._truncated_project_imports.get(module_ir, ()):
            self.mark_semantic_incomplete(
                scopes=(ctx_scope,),
                kind=UnknownKind.IMPORT_DEPTH.value,
                message=msg,
            )
        for msg in self._unresolved_project_imports.get(module_ir, ()):
            self.mark_semantic_incomplete(
                scopes=(ctx_scope,),
                kind=UnknownKind.IMPORT_NOT_FOUND.value,
                message=msg,
            )
        self.initialize_builtins(ctx_scope, module_ctx)

        # translate the IRs in the imported module
        for constraint in self.ir_translator.translate_module(module_ir, alloc_site.stmt):
            self.add_constraint(ctx_scope, module_ctx, constraint)

        return module_obj

    def _apply_inheritance(
        self, scope: "Scope", variable: "Ctx", c: "InheritanceConstraint", pts: "PointsToSet"
    ):
        """Apply inheritance constraint: resolve field from base class.

        For each base class object in pts, get the field and create PFG edge
        to the selector node. This allows parent class fields to flow to
        the inheritance target (used by ClassObject and SuperObject).
        """
        from .object import ClassObject

        if isinstance(c.owner, ClassObject) and c.field is not None:
            self.state.refresh_class_inheritance(c.owner, c.field, c.target)
            return True
        for base_obj in pts:
            # For class inheritance, use the base class's internal scope
            if isinstance(base_obj, ClassObject):
                base_internal_scope = self.state.get_internal_scope(base_obj)
                field_access = self.state.get_field(
                    base_internal_scope, base_obj.context, base_obj, c.field
                )
                if self.config.debug_inheritance:
                    logger.info(
                        f"[INHERIT] Applying inheritance: {base_obj.alloc_site.stmt.name if hasattr(base_obj.alloc_site.stmt, 'name') else base_obj}.{c.field} -> selector"
                    )
                    logger.info(
                        f"  Base internal scope: {base_internal_scope.stmt.get_qualname() if hasattr(base_internal_scope.stmt, 'get_qualname') else base_internal_scope.stmt}"
                    )
                    logger.info(f"  Field access: {field_access}")
                    logger.info(f"  Field pts: {self.state.get_points_to(field_access)}")
            else:
                field_access = self.state.get_field(scope, scope.context, base_obj, c.field)
            edge = PointerFlowEdge(NormalNode(field_access), c.target, PointerFlowKind.NORMAL)
            # Register the edge with the selector node with its inheritance index
            c.target.add_edge(edge, c.index)
            self.state._add_points_flow_edge(edge)

    @staticmethod
    def _dict_view_field(field: Optional["Field"]) -> "Field":
        """Map a ``__dict__`` view field to the owning instance's field."""
        if field is None:
            return dynamic_attr()
        if field.kind in (FieldKind.KEY, FieldKind.ATTRIBUTE) and field.name:
            return attr(field.name)
        # elem()/elem_only()/dict_keys()/value() describe unknown or
        # enumerated positions; route them through the dynamic attribute cell.
        return dynamic_attr()

    def _install_module_getattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_obj: "ModuleObject",
        module_scope: "Scope",
        attr_name: str,
        target: "Variable",
    ) -> None:
        """Model PEP 562 module-level ``__getattr__(name)`` fallbacks."""
        getattr_var = Variable(name="__getattr__", kind=VariableKind.GLOBAL)
        getattr_ctx = self.state.get_variable(module_scope, module_scope.context, getattr_var)
        token = stable_token((scope, context, module_obj, target))
        installed: set = set()

        def emit() -> None:
            if self.state.get_points_to(getattr_ctx).is_empty():
                return
            if attr_name in installed:
                return
            installed.add(attr_name)
            name_var = Variable(
                name=f"$module_getattr_name@{token}:{attr_name}",
                kind=VariableKind.TEMPORARY,
            )
            name_ctx = self.state.get_variable(scope, context, name_var)
            const = ConstantObject(
                context,
                AllocSite(f"<module-getattr-name:{token}:{attr_name}>", AllocKind.CONSTANT),
                attr_name,
            )
            self.handle_new_points_to(
                name_ctx, scope, PointsToSet.singleton(const, arena=self.state.arena)
            )
            callee_var = Variable(
                name=f"$module_getattr_callee@{token}:{attr_name}",
                kind=VariableKind.TEMPORARY,
            )
            callee_ctx = self.state.get_variable(scope, context, callee_var)
            self.state._add_var_points_flow(getattr_ctx, callee_ctx)
            self.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=callee_var,
                    args=(name_var,),
                    kwargs=(),
                    target=target,
                    call_site=CallSite(
                        statement=module_scope.stmt,
                        scope_name=module_scope.stmt.get_qualname(),
                        index=60,
                    ),
                ),
            )

        self.state.dependencies.subscribe(
            ("module-getattr", scope, context, module_obj, attr_name, target),
            (getattr_ctx,),
            emit,
        )
        emit()

    def _apply_load(self, scope: "Scope", variable: "Ctx", c: "LoadConstraint", pts: "PointsToSet"):
        """Apply load constraint: target = base.field or target = base[index]."""
        context = scope.context
        target_var = self.state.get_variable(scope, context, c.target)

        for base_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.LOAD, scope, context, c, base_obj)
            )

            if (
                c.field is not None
                and c.field.kind == FieldKind.ATTRIBUTE
                and not is_dunder_name(c.field.name)
            ):
                # ``setattr(obj, <non-constant name>, value)`` stores into the
                # unknown-attribute cell.  Any attribute read on such an object
                # may observe that value; without this join a dynamically
                # populated object (``__init__(**kwargs)``, dataclasses,
                # config/ORM models) lost every field it was given.
                self.state.register_dynamic_attr_reader(scope, context, base_obj, target_var)

            if isinstance(base_obj, DictViewObject):
                if (
                    c.field is not None
                    and c.field.kind is FieldKind.ATTRIBUTE
                    and c.field.name
                    and c.field.name in self.state._get_builtin_methods_for_type("dict")
                ):
                    method_obj = BuiltinMethodObject(
                        context=context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{c.field.name}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=c.field.name,
                        receiver=base_obj,
                        receiver_var=c.base,
                    )
                    self.state._worklist.add(
                        (
                            scope,
                            NormalNode(target_var),
                            PointsToSet.singleton(method_obj, self.state.arena),
                        )
                    )
                    continue
                view_field = self._dict_view_field(c.field)
                field_access = self.state.raw_field(scope, context, base_obj.instance, view_field)
                self.state._add_var_points_flow(field_access, target_var)
                continue

            if isinstance(base_obj, NativeObject):
                if c.field is None:
                    child_name = "*"
                elif c.field.kind in (FieldKind.ATTRIBUTE, FieldKind.KEY):
                    child_name = c.field.name or "*"
                else:
                    child_name = "*"
                child = base_obj.child(child_name)
                self.state._worklist.add(
                    (
                        scope,
                        NormalNode(target_var),
                        PointsToSet.singleton(child, self.state.arena),
                    )
                )
                continue

            # Special handling for module imports: from module import name
            # Instead of using field access, directly copy from module's variable
            if (
                isinstance(base_obj, ModuleObject)
                and c.field
                and c.field.kind == FieldKind.ATTRIBUTE
            ):
                # Get the module's internal scope
                module_scope = self.state.get_internal_scope(base_obj)
                if module_scope:
                    imported_var_name = c.field.name  # e.g., "foo" from module.foo
                    if imported_var_name == "__path__":
                        mod_file = getattr(getattr(base_obj, "ir", None), "filename", None)
                        if isinstance(mod_file, str) and mod_file.endswith("__init__.py"):
                            path_list = self._module_path_lists.get(base_obj)
                            if path_list is None:
                                pkg_dir = str(Path(mod_file).parent)
                                path_list = ListObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path:{base_obj.ir.get_qualname()}>",
                                        AllocKind.LIST,
                                    ),
                                )
                                path_const = ConstantObject(
                                    module_scope.context,
                                    AllocSite(
                                        f"<module-path-str:{base_obj.ir.get_qualname()}>",
                                        AllocKind.CONSTANT,
                                    ),
                                    pkg_dir,
                                )
                                pkg_pts = PointsToSet.singleton(path_const, arena=self.state.arena)
                                path_k0 = self.state.get_field(
                                    module_scope, module_scope.context, path_list, key(0)
                                )
                                path_elem = self.state.get_field(
                                    module_scope, module_scope.context, path_list, elem()
                                )
                                self.handle_new_points_to(path_k0, module_scope, pkg_pts)
                                self.handle_new_points_to(path_elem, module_scope, pkg_pts)
                                self._module_path_lists[base_obj] = path_list
                                self._module_for_path_list[path_list] = base_obj
                            self.handle_new_points_to(
                                target_var,
                                scope,
                                PointsToSet.singleton(path_list, arena=self.state.arena),
                            )
                            continue
                    if imported_var_name == "*":
                        # Reflective ``getattr(module, dynamic_name)`` reads
                        # from the module's exported globals/subscopes instead
                        # of failing on the literal synthetic name ``"*"``.
                        mod_ir = getattr(module_scope, "stmt", None)
                        bound_names = set(self._module_bound_names(module_scope))
                        if mod_ir is not None and self.state.scope_manager is not None:
                            for sub in self.state.scope_manager.get_subscopes(mod_ir):
                                sub_name = getattr(sub, "name", None)
                                if sub_name:
                                    bound_names.add(sub_name)
                        for export_name in sorted(bound_names):
                            if export_name.startswith("__") and export_name.endswith("__"):
                                continue
                            mod_global = self.state.get_variable(
                                module_scope,
                                module_scope.context,
                                Variable(name=export_name, kind=VariableKind.GLOBAL),
                            )
                            self.state._add_var_points_flow(mod_global, target_var)
                        continue
                    # Create variable in module scope for the imported name
                    imported_var = Variable(name=imported_var_name, kind=VariableKind.GLOBAL)
                    # Get the contextualized variable from module scope
                    module_var = self.state.get_variable(
                        module_scope, module_scope.context, imported_var
                    )
                    # Direct copy: module.var -> local.var (bypass field mechanism)
                    self.state._add_var_points_flow(module_var, target_var)
                    if c.field.name != "__getattr__":
                        # PEP 562: a module-level ``__getattr__`` supplies
                        # attributes that are not defined as globals.  A may
                        # analysis cannot prove absence, so always route the
                        # read through it when the module defines one.
                        self._install_module_getattr(
                            scope,
                            context,
                            base_obj,
                            module_scope,
                            c.field.name,
                            c.target,
                        )
                    continue

            # Special handling for builtin methods on container objects
            if c.field and c.field.kind == FieldKind.ATTRIBUTE and c.field.name:
                builtin_type = None
                if isinstance(base_obj, ListObject):
                    builtin_type = "list"
                elif isinstance(base_obj, DictObject):
                    builtin_type = "dict"
                elif isinstance(base_obj, TupleObject):
                    builtin_type = "tuple"
                elif isinstance(base_obj, SetObject):
                    builtin_type = "set"
                elif isinstance(base_obj, BuiltinInstanceObject):
                    builtin_type = base_obj.builtin_type
                elif isinstance(base_obj, InstanceObject):
                    builtin_type = self.state.builtin_base_name(base_obj.class_obj)
                    if builtin_type is None:
                        self.state.dependencies.subscribe(
                            ("load-builtin-base", scope, context, c, base_obj),
                            (("class-variants", base_obj.class_obj),),
                            lambda scope=scope, context=context, c=c, base_obj=base_obj: (
                                self._apply_load(
                                    scope,
                                    self.state.get_variable(scope, context, c.base),
                                    c,
                                    PointsToSet.singleton(base_obj, arena=self.state.arena),
                                )
                                if self.state.builtin_base_name(base_obj.class_obj) is not None
                                else None
                            ),
                        )
                elif isinstance(base_obj, GeneratorObject):
                    builtin_type = (
                        "async_generator" if base_obj.func_obj.ir.is_async else "generator"
                    )
                elif isinstance(base_obj, CoroutineObject):
                    builtin_type = "generator"
                elif (
                    isinstance(base_obj, BuiltinFunctionObject)
                    and (
                        (
                            base_obj.function_name
                            in (
                                {"object", "type"}
                                | self.state.BUILTIN_METHOD_BASES
                                | {"int", "float", "bool"}
                                | BUILTIN_EXCEPTION_NAMES
                            )
                            and c.field.name in {"__new__", "__init__", "__class_getitem__"}
                        )
                        or (
                            base_obj.function_name
                            in {"list", "dict", "tuple", "set", "frozenset", "type"}
                            and c.field.name == "__getitem__"
                        )
                        or (
                            base_obj.function_name == "object"
                            and c.field.name
                            in {
                                "__getattribute__",
                                "__setattr__",
                                "__delattr__",
                                "__init_subclass__",
                            }
                        )
                        or (
                            base_obj.function_name == "dict"
                            and c.field.name in {"fromkeys", "__init__"}
                        )
                    )
                ) or (
                    isinstance(base_obj, BuiltinClassObject)
                    and base_obj.builtin_name == "object"
                    and c.field.name
                    in {
                        "__new__",
                        "__init__",
                        "__getattribute__",
                        "__setattr__",
                        "__delattr__",
                        "__init_subclass__",
                    }
                ):
                    # ``object.__new__(cls)`` / ``type.__new__(...)`` / PEP 585
                    # generic aliases are the hooks custom classes call.
                    resolved_method_name = (
                        "__class_getitem__"
                        if isinstance(base_obj, BuiltinFunctionObject)
                        and c.field.name == "__getitem__"
                        else c.field.name
                    )
                    method_obj = BuiltinMethodObject(
                        context=context,
                        alloc_site=AllocSite(
                            stmt=f"<builtin_method:{resolved_method_name}>",
                            kind=AllocKind.BUILTIN,
                        ),
                        method_name=resolved_method_name,
                        receiver=base_obj,
                        receiver_var=c.base,
                    )
                    self.state._worklist.add(
                        (
                            scope,
                            NormalNode(target_var),
                            PointsToSet.singleton(method_obj, self.state.arena),
                        )
                    )
                    continue
                elif isinstance(base_obj, AbstractObject) and (
                    getattr(getattr(base_obj, "alloc_site", None), "kind", None)
                    in (AllocKind.INTEGER, AllocKind.FLOAT, AllocKind.BOOLEAN)
                ):
                    # Numeric results (``len(x)``, ``3``, ``2.5``, ``True``)
                    # must expose their arithmetic dunders; otherwise
                    # ``n - 1`` produced an empty points-to set.
                    builtin_type = {
                        AllocKind.INTEGER: "int",
                        AllocKind.FLOAT: "float",
                        AllocKind.BOOLEAN: "bool",
                    }[base_obj.alloc_site.kind]
                elif isinstance(base_obj, ConstantObject) and isinstance(
                    base_obj.value, (int, float)
                ):
                    if isinstance(base_obj.value, bool):
                        builtin_type = "bool"
                    elif isinstance(base_obj.value, int):
                        builtin_type = "int"
                    else:
                        builtin_type = "float"
                elif isinstance(base_obj, ConstantObject) and isinstance(
                    base_obj.value, (str, bytes)
                ):
                    # String/bytes literals must expose their method tables;
                    # otherwise ``s.split(",")`` or ``b"\x00" * 32`` was unresolved.
                    builtin_type = "bytes" if isinstance(base_obj.value, bytes) else "str"
                elif (
                    isinstance(base_obj, BuiltinInstanceObject)
                    and base_obj.builtin_type in self.state._BUILTIN_METHODS_BY_TYPE
                ):
                    builtin_type = base_obj.builtin_type
                elif (
                    isinstance(base_obj, AbstractObject)
                    and base_obj.alloc_site.kind is AllocKind.STRING
                ):
                    builtin_type = "str"

                if builtin_type:
                    builtin_methods = self.state._get_builtin_methods_for_type(builtin_type)
                    if c.field.name in builtin_methods:
                        method_alloc = AllocSite(
                            stmt=f"<builtin_method:{c.field.name}>",
                            kind=AllocKind.BUILTIN,
                        )
                        method_obj = BuiltinMethodObject(
                            context=context,
                            alloc_site=method_alloc,
                            method_name=c.field.name,
                            receiver=base_obj,
                            receiver_var=c.base,
                        )
                        self.state._worklist.add(
                            (
                                scope,
                                NormalNode(target_var),
                                PointsToSet.singleton(method_obj, self.state.arena),
                            )
                        )
                        if not isinstance(base_obj, InstanceObject):
                            continue

                if self.processor.handle_field_read(
                    self,
                    scope,
                    context,
                    base_obj,
                    c.field,
                    target_var,
                ):
                    continue

            field_access = self.state.raw_field(scope, context, base_obj, c.field)
            self.state._add_var_points_flow(field_access, target_var)

    def _apply_store(
        self, scope: "Scope", variable: "Ctx", c: "StoreConstraint", pts: "PointsToSet"
    ):
        """Apply store constraint: base.field = source or base[index] = source."""
        context = scope.context
        source_var = self.state.get_variable(scope, context, c.source)

        for base_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.STORE, scope, context, c, base_obj)
            )
            if (
                isinstance(base_obj, ModuleObject)
                and c.field
                and c.field.kind == FieldKind.ATTRIBUTE
            ):
                module_scope = self.state.get_internal_scope(base_obj)
                if module_scope is not None:
                    module_var = self.state.get_variable(
                        module_scope,
                        module_scope.context,
                        Variable(name=c.field.name, kind=VariableKind.GLOBAL),
                    )
                    self.state._add_var_points_flow(source_var, module_var)
                    continue
            if isinstance(base_obj, DictViewObject):
                view_field = self._dict_view_field(c.field)
                if view_field == self._DYNAMIC_ATTR_FIELD:
                    field_access = self.state.activate_dynamic_attr_writer(
                        scope, context, base_obj.instance
                    )
                else:
                    field_access = self.state.raw_field(
                        scope, context, base_obj.instance, view_field
                    )
                self.state._add_var_points_flow(source_var, field_access)
                continue
            if c.field == self._DYNAMIC_ATTR_FIELD:
                field_access = self.state.activate_dynamic_attr_writer(scope, context, base_obj)
            else:
                field_access = self.state.raw_field(scope, context, base_obj, c.field)
            self.state._add_var_points_flow(source_var, field_access)

    def _handle_dataclass_conversion(
        self,
        scope: Scope,
        context: AbstractContext,
        call: CallConstraint,
        callee: FunctionObject,
    ) -> bool:
        """Model ``dataclasses.asdict`` / ``astuple`` field values."""
        if not call.target or not call.args:
            return False
        as_dict = callee.ir.get_qualname() == "dataclasses.asdict"
        target = self.state.get_variable(scope, context, call.target)
        alloc_kind = AllocKind.DICT if as_dict else AllocKind.TUPLE
        obj = (DictObject if as_dict else TupleObject)(
            context, AllocSite(call.call_site.statement, alloc_kind)
        )
        self.handle_new_points_to(target, scope, PointsToSet.singleton(obj, arena=self.state.arena))
        self.state._precise_container_objects.add(obj)

        source_ctx = self.state.get_variable(scope, context, call.args[0])

        def populate() -> None:
            for instance in self.state.get_points_to(source_ctx):
                if not isinstance(instance, InstanceObject):
                    continue
                specs = [
                    spec
                    for spec in self._dataclass_field_specs(instance.class_obj)
                    if not spec.get("initvar")
                ]
                instance_scope = self.state.get_internal_scope(instance) or scope
                for index, spec in enumerate(specs):
                    name = spec["name"]
                    source_field = self.state.get_field(
                        instance_scope, instance.context, instance, attr(name)
                    )
                    field = key(name) if as_dict else key(index)
                    target_field = self.state.get_field(scope, context, obj, field)
                    self.state._add_var_points_flow(source_field, target_field)
                    elem_field = self.state.get_field(scope, context, obj, elem())
                    self.state._add_var_points_flow(source_field, elem_field)
                    if as_dict:
                        key_name = f"$dataclass_asdict_key@{call.call_site.short_id()}@{name}"
                        key_var = self.variable_factory.make_variable(
                            key_name, VariableKind.TEMPORARY
                        )
                        key_assign = IRAssign(
                            ast.Assign(
                                targets=[ast.Name(id=key_name, ctx=ast.Store())],
                                value=ast.Constant(value=name),
                            )
                        )
                        self.add_constraint(
                            scope,
                            context,
                            AllocConstraint(
                                target=key_var,
                                alloc_site=AllocSite.from_ir_node(key_assign, AllocKind.CONSTANT),
                            ),
                        )
                        keys_field = self.state.get_field(scope, context, obj, dict_keys())
                        key_ctx = self.state.get_variable(scope, context, key_var)
                        self.state._add_var_points_flow(key_ctx, keys_field)

        self.state.dependencies.subscribe(
            ("dataclass-conversion", scope, context, call, callee),
            (source_ctx,),
            populate,
            run_initial=True,
        )
        return True

    def _apply_call(
        self, scope: "Scope", variable: "Ctx", c: "CallConstraint", pts: "PointsToSet"
    ) -> bool:
        """Apply call constraint: target = callee(args...)."""
        context = scope.context
        # logger.info(f"Applying call constraint: {c.call_site} -> {pts}")

        # Debug monitoring: record call constraint processing
        if self._debug_monitor and self._debug_monitor.enabled:
            self._debug_monitor.record_call_constraint_processed(
                call_site=str(c.call_site), callee_var=str(variable), callee_pts_size=len(pts)
            )

        # Check for empty callee
        if len(pts) == 0:
            if self._debug_monitor and self._debug_monitor.enabled:
                self._debug_monitor.record_call_failed(
                    call_site=str(c.call_site),
                    reason="empty_callee",
                    details="Callee points-to set is empty",
                )
            return False

        changed = False
        for callee_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.CALL, scope, context, c, callee_obj)
            )
            self._apply_configured_return_effects(scope, context, c, callee_obj)
            if (
                isinstance(callee_obj, FunctionObject)
                and callee_obj.ir.get_qualname() in {"dataclasses.asdict", "dataclasses.astuple"}
                and self._handle_dataclass_conversion(scope, context, c, callee_obj)
            ):
                changed = True
                continue
            # logger.info(f"Handling function call: {c.call_site} -> {callee_obj.alloc_site.stmt}\n    {type(callee_obj)} {type(callee_obj.alloc_site.stmt)}")
            if isinstance(callee_obj, NativeObject):
                changed = self._handle_native_call(scope, context, c, callee_obj)
            elif self.processor.handle_call(self, variable, scope, c, callee_obj):
                changed = True
            else:
                self._unknown_tracker.record(
                    UnknownKind.CALLEE_NON_CALLABLE,
                    str(c.call_site),
                    f"Attempting to call non-callable: {callee_obj.kind.value}",
                    context=str(callee_obj),
                )

                # Debug monitoring: record non-callable
                if self._debug_monitor and self._debug_monitor.enabled:
                    self._debug_monitor.record_call_failed(
                        call_site=str(c.call_site),
                        reason="non_callable",
                        details=f"Object kind: {callee_obj.kind.value}",
                    )

                if self.config.verbose:
                    logger.warning(f"[UNKNOWN] Non-callable at {c.call_site}: {callee_obj}")

                """
                if c.target:
                    unknown_alloc = AllocSite(
                        file=c.call_site,
                        line=0,
                        col=0,
                        kind=AllocKind.UNKNOWN,
                        scope=scope,
                        name=f"unknown_noncallable_{c.call_site}",
                        stmt=None
                    )
                    target_var = self.state.get_variable(scope, context, c.target)
                    unknown_obj = AbstractObject(unknown_alloc, scope.context)
                    self.state._worklist.add((scope, target_var, PointsToSet.singleton(unknown_obj)))
                    changed = True
                """

        return changed

    def _handle_native_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "NativeObject",
    ) -> bool:
        """Model an unanalyzed native call while preserving its result flow."""
        exhaustive = self._has_exhaustive_native_summary(callee_obj)
        if not exhaustive:
            affected = [self.state.get_variable(scope, context, argument) for argument in call.args]
            affected.extend(
                self.state.get_variable(scope, context, argument) for _, argument in call.kwargs
            )
            if call.target is not None:
                affected.append(self.state.get_variable(scope, context, call.target))
            self.mark_semantic_incomplete(
                variables=affected,
                scopes=(scope,) if call.target is None else (),
                kind="native_effect",
                message="native call has no exhaustive effect summary",
            )
        if call.target is None or exhaustive:
            return True
        target = self.state.get_variable(scope, context, call.target)
        result_path = f"{callee_obj.access_path}.<return>"
        # Native helper chains such as ``im = im.convert(mode)`` would
        # otherwise grow ``...convert.<return>.convert.<return>...`` on every
        # worklist visit.  Collapse repeated identical method/return cycles;
        # the abstract object identity is stable for the same method chain.
        method = callee_obj.access_path.rsplit(".", 1)[-1]
        cycle = f".{method}.<return>"
        while result_path.endswith(cycle + cycle):
            result_path = result_path[: -len(cycle)]
        result_path = canonicalize_native_access_path(result_path)
        result = NativeObject(
            context=context,
            alloc_site=AllocSite(f"<native:{result_path}>", AllocKind.NATIVE),
            access_path=result_path,
        )
        self.state._worklist.add(
            (
                scope,
                self.state.normal_node(target),
                PointsToSet.singleton(result, arena=self.state.arena),
            )
        )
        return True

    def _matching_native_effects(self, access_path: str):
        effects = self.config.native_effects or ()
        if not effects:
            return ()
        if effects is not self._native_effects_ref:
            self._native_effects_ref = effects
            self._native_effect_match_cache.clear()
            self._native_exhaustive_cache.clear()
        cached = self._native_effect_match_cache.get(access_path)
        if cached is not None:
            return cached
        matched = tuple(
            effect for effect in effects if fnmatchcase(access_path, effect.get("access_path", ""))
        )
        self._native_effect_match_cache[access_path] = matched
        return matched

    def _has_exhaustive_native_summary(self, callee_obj: "NativeObject") -> bool:
        effects = self.config.native_effects or ()
        if not effects:
            return False
        access_path = callee_obj.access_path
        if effects is not self._native_effects_ref:
            self._native_effects_ref = effects
            self._native_effect_match_cache.clear()
            self._native_exhaustive_cache.clear()
        cached = self._native_exhaustive_cache.get(access_path)
        if cached is not None:
            return cached
        result = any(
            effect.get("exhaustive", False) for effect in self._matching_native_effects(access_path)
        )
        self._native_exhaustive_cache[access_path] = result
        return result

    def _apply_configured_return_effects(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
    ) -> None:
        effects = self.config.native_effects or ()
        if not effects:
            return
        access_path = self._configured_access_path(callee_obj)
        if access_path is None:
            return
        if access_path in {"copy.copy", "copy.deepcopy"} and call.args:
            arg_ctx = self.state.get_variable(scope, context, call.args[0])
            hook_name = "__copy__" if access_path == "copy.copy" else "__deepcopy__"
            memo_var = None
            if hook_name == "__deepcopy__":
                memo_var = self.variable_factory.make_variable(
                    f"$deepcopy_memo@{call.call_site.short_id()}", VariableKind.TEMPORARY
                )
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=memo_var,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.DICT),
                    ),
                )

            def install_copy_hooks() -> None:
                for obj in self.state.get_points_to(arg_ctx):
                    if not isinstance(obj, InstanceObject):
                        continue
                    self._install_optional_object_method_call(
                        scope,
                        context,
                        owner=obj,
                        field=attr(hook_name),
                        key_=("copy-protocol", hook_name, obj, call),
                        args_factory=(lambda _callee, mv=memo_var: (mv,) if mv is not None else ()),
                        kwargs=(),
                        target=call.target,
                        call_site=call.call_site,
                    )

            self.state.dependencies.subscribe(
                ("copy-protocol-arg", scope, context, call, access_path),
                (arg_ctx,),
                install_copy_hooks,
                run_initial=True,
            )

        if access_path in {"pickle.dumps", "pickle.dump"} and call.args:
            arg_ctx = self.state.get_variable(scope, context, call.args[0])
            proto_var = self.variable_factory.make_variable(
                f"$pickle_proto@{call.call_site.short_id()}", VariableKind.TEMPORARY
            )
            proto_ctx = self.state.get_variable(scope, context, proto_var)
            self.handle_new_points_to(
                proto_ctx,
                scope,
                PointsToSet.singleton(
                    ConstantObject(
                        context,
                        AllocSite(call.call_site.statement, AllocKind.CONSTANT),
                        4,
                    ),
                    arena=self.state.arena,
                ),
            )

            def install_pickle_hooks() -> None:
                for obj in self.state.get_points_to(arg_ctx):
                    if not isinstance(obj, InstanceObject):
                        continue
                    for dunder, args_f in (
                        ("__getstate__", lambda _c: ()),
                        ("__reduce__", lambda _c: ()),
                        ("__reduce_ex__", lambda _c, pv=proto_var: (pv,)),
                    ):
                        self._install_optional_object_method_call(
                            scope,
                            context,
                            owner=obj,
                            field=attr(dunder),
                            key_=("pickle-protocol", dunder, obj, call),
                            args_factory=args_f,
                            kwargs=(),
                            target=None,
                            call_site=call.call_site,
                        )

            self.state.dependencies.subscribe(
                ("pickle-protocol-arg", scope, context, call, access_path),
                (arg_ctx,),
                install_pickle_hooks,
                run_initial=True,
            )

        matched_effects = self._matching_native_effects(access_path)
        if not matched_effects:
            return
        target = (
            self.state.get_variable(scope, context, call.target)
            if call.target is not None
            else None
        )
        for effect in matched_effects:
            if effect.get("native_only") and not isinstance(callee_obj, NativeObject):
                continue
            kind = effect.get("kind")
            if kind == "return_argument" and target is not None:
                for argument in self._native_effect_variables(call, effect):
                    source = self.state.get_variable(scope, context, argument)
                    self.state._add_var_points_flow(source, target)
            elif kind == "await_sequence" and call.target is not None:
                # ``asyncio.gather(*coros)`` awaits every coroutine and
                # produces a sequence of their results.  Model the target as
                # an awaitable whose ``$await_result`` is a list of results.
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                    ),
                )
                results_var = self.variable_factory.make_variable(
                    f"$await_seq_results@{call.call_site.short_id()}",
                    VariableKind.TEMPORARY,
                )
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=results_var,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.LIST),
                    ),
                )
                seq_args = []
                selectors = effect.get("arguments", ())
                if "*" in selectors:
                    seq_args.extend(call.iter_args())
                    seq_args.extend(
                        (variable, kw_name is None) for kw_name, variable in call.kwargs
                    )
                else:
                    seq_args.extend(
                        (arg, False) for arg in self._native_effect_variables(call, effect)
                    )
                for index, (argument, is_starred) in enumerate(seq_args):
                    elem_var = self.variable_factory.make_variable(
                        f"$await_seq@{call.call_site.short_id()}@{index}",
                        VariableKind.TEMPORARY,
                    )
                    if is_starred:
                        star_item_var = self.variable_factory.make_variable(
                            f"$await_star@{call.call_site.short_id()}@{index}",
                            VariableKind.TEMPORARY,
                        )
                        self.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=argument, field=elem(), target=star_item_var),
                        )
                        self.add_constraint(
                            scope,
                            context,
                            LoadConstraint(
                                base=star_item_var,
                                field=attr("$await_result"),
                                target=elem_var,
                            ),
                        )
                    else:
                        self.add_constraint(
                            scope,
                            context,
                            LoadConstraint(
                                base=argument,
                                field=attr("$await_result"),
                                target=elem_var,
                            ),
                        )
                        self.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=argument, field=elem(), target=elem_var),
                        )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(base=results_var, field=elem(), source=elem_var),
                    )
                self.add_constraint(
                    scope,
                    context,
                    StoreConstraint(
                        base=call.target,
                        field=attr("$await_result"),
                        source=results_var,
                    ),
                )
            elif kind == "wrap_await_argument" and call.target is not None:
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                    ),
                )
                for index, argument in enumerate(self._native_effect_variables(call, effect)):
                    wrapped_var = self.variable_factory.make_variable(
                        f"$wrap_await@{call.call_site.short_id()}@{index}",
                        VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(
                            base=argument,
                            field=attr("$await_result"),
                            target=wrapped_var,
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=attr("$await_result"),
                            source=wrapped_var,
                        ),
                    )
            elif kind == "call_in_awaitable" and call.args:
                func_var = call.args[0]
                is_first_starred = bool(call.starred and call.starred[0])
                forwarded_args = call.args[1:] if not is_first_starred else ()
                forwarded_starred = call.starred[1:] if not is_first_starred else ()
                result_var = (
                    self.variable_factory.make_variable(
                        f"$to_thread_res@{call.call_site.short_id()}",
                        VariableKind.TEMPORARY,
                    )
                    if call.target is not None
                    else None
                )
                if is_first_starred:
                    callee_elem = self.variable_factory.make_variable(
                        f"$to_thread_callee@{call.call_site.short_id()}",
                        VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=func_var, field=elem(), target=callee_elem),
                    )
                    func_var = callee_elem
                    forwarded_args = call.args
                    forwarded_starred = call.starred
                self.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=func_var,
                        args=forwarded_args,
                        kwargs=call.kwargs,
                        target=result_var,
                        call_site=call.call_site,
                        starred=forwarded_starred,
                    ),
                )
                if call.target is not None and result_var is not None:
                    self.add_constraint(
                        scope,
                        context,
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=attr("$await_result"),
                            source=result_var,
                        ),
                    )
            elif kind == "await_argument" and target is not None:
                # ``asyncio.run(coro)`` returns the awaited coroutine value.
                for argument in self._native_effect_variables(call, effect):
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(
                            base=argument,
                            field=attr("$await_result"),
                            target=call.target,
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=argument, field=elem(), target=call.target),
                    )
            elif kind == "return_receiver" and target is not None:
                receiver = self._configured_receiver(callee_obj, context)
                if receiver is not None:
                    self.state._worklist.add(
                        (
                            scope,
                            self.state.normal_node(target),
                            PointsToSet.singleton(receiver, arena=self.state.arena),
                        )
                    )
            elif kind == "return_fresh" and target is not None:
                fresh_kind_name = str(effect.get("alloc_kind", "unknown")).upper()
                fresh_kind = getattr(AllocKind, fresh_kind_name, AllocKind.UNKNOWN)
                fresh = AbstractObject(
                    context=context,
                    alloc_site=AllocSite(call.call_site.statement, fresh_kind),
                )
                self.state._worklist.add(
                    (
                        scope,
                        self.state.normal_node(target),
                        PointsToSet.singleton(fresh, arena=self.state.arena),
                    )
                )
            elif kind == "return_native" and call.target is not None:
                result_path = canonicalize_native_access_path(f"{access_path}.<return>")
                result = NativeObject(
                    context=context,
                    alloc_site=AllocSite(stmt=f"<native:{result_path}>", kind=AllocKind.NATIVE),
                    access_path=result_path,
                )
                self.state._worklist.add(
                    (
                        scope,
                        self.state.normal_node(target),
                        PointsToSet.singleton(result, arena=self.state.arena),
                    )
                )
            elif kind == "return_sequence" and call.target is not None:
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.LIST),
                    ),
                )
                for index, argument in enumerate(self._native_effect_variables(call, effect)):
                    elem_var = self.variable_factory.make_variable(
                        f"$effect_elem@{call.call_site.short_id()}@{index}",
                        VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=argument, field=elem(), target=elem_var),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=elem(),
                            source=elem_var,
                        ),
                    )

        for effect in matched_effects:
            if effect.get("native_only") and not isinstance(callee_obj, NativeObject):
                continue
            kind = effect.get("kind")
            if kind == "write_argument_field":
                receivers = self._effect_variables(call, effect.get("arguments", ()))
                values = self._effect_variables(call, effect.get("values", ("*",)))
                field_name = effect.get("field")
                field = (
                    attr(field_name)
                    if isinstance(field_name, str) and field_name != "*"
                    else unknown()
                )
                for receiver in receivers:
                    for value_var in values:
                        self.add_constraint(
                            scope,
                            context,
                            StoreConstraint(
                                base=receiver,
                                field=field,
                                source=value_var,
                            ),
                        )
            elif kind == "escape_argument":
                for argument in self._effect_variables(call, effect.get("arguments", ("*",))):
                    argument_ctx = self.state.get_variable(scope, context, argument)
                    self.state.dependencies.subscribe(
                        ("native-escape", call, effect.get("access_path"), argument_ctx),
                        (argument_ctx,),
                        lambda argument_ctx=argument_ctx: self.state.mark_escaped(
                            self.state.get_points_to(argument_ctx)
                        ),
                    )

    @staticmethod
    def _configured_access_path(callee_obj: "AbstractObject") -> str | None:
        if isinstance(callee_obj, NativeObject):
            return callee_obj.access_path
        if isinstance(callee_obj, (FunctionObject, ClassObject)):
            module = getattr(callee_obj.container_scope, "module", None)
            filename = str(getattr(getattr(module, "stmt", None), "filename", ""))
            if "/stubs/" in filename or "\\stubs\\" in filename:
                return callee_obj.ir.get_qualname()
        return None

    @staticmethod
    def _configured_receiver(callee_obj, context):
        if isinstance(callee_obj, MethodObject) and callee_obj.instance_obj is not None:
            return callee_obj.instance_obj
        if isinstance(callee_obj, NativeObject) and "." in callee_obj.access_path:
            receiver_path = callee_obj.access_path.rsplit(".", 1)[0]
            return NativeObject(
                context=context,
                alloc_site=AllocSite(f"<native:{receiver_path}>", AllocKind.NATIVE),
                access_path=receiver_path,
            )
        return None

    @staticmethod
    def _native_effect_variables(call: "CallConstraint", effect: dict):
        """Resolve positional, keyword, and wildcard effect selectors."""
        return PointerSolver._effect_variables(call, effect.get("arguments", ()))

    @staticmethod
    def _effect_variables(call: "CallConstraint", selectors):
        selected = []
        keyword_map = {name: variable for name, variable in call.kwargs if name is not None}
        for selector in selectors:
            if selector == "*":
                selected.extend(call.args)
                selected.extend(variable for _, variable in call.kwargs)
            elif isinstance(selector, int) and 0 <= selector < len(call.args):
                selected.append(call.args[selector])
            elif isinstance(selector, str) and selector in keyword_map:
                selected.append(keyword_map[selector])
        return tuple(selected)

    @staticmethod
    def _is_dataclass_class(class_obj: AbstractObject) -> bool:
        """Return whether ``class_obj`` was declared with ``@dataclass``."""
        if not isinstance(class_obj, ClassObject):
            return False
        stmt = class_obj.alloc_site.stmt
        if not isinstance(stmt, IRClass):
            return False
        for decorator in getattr(stmt, "decorator_list", ()) or ():
            expr = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(expr, ast.Name) and expr.id == "dataclass":
                return True
            if isinstance(expr, ast.Attribute) and expr.attr == "dataclass":
                return True
        return False

    @staticmethod
    def _is_namedtuple_class(class_obj: AbstractObject) -> bool:
        """Whether the class uses the ``typing.NamedTuple`` class syntax."""
        if not isinstance(class_obj, ClassObject):
            return False
        stmt = class_obj.alloc_site.stmt
        if not isinstance(stmt, IRClass):
            return False
        ast_node = stmt.get_ast()
        if getattr(ast_node, "_pyflow_namedtuple", False):
            return True
        for base in getattr(ast_node, "bases", ()) or ():
            if isinstance(base, ast.Name) and base.id == "NamedTuple":
                return True
            if isinstance(base, ast.Attribute) and base.attr == "NamedTuple":
                return True
        return False

    def _class_defines_init(self, class_obj: ClassObject) -> bool:
        """Whether the class or a base declares a Python-level ``__init__``."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        for owner in owners:
            body = getattr(owner.ir.get_ast(), "body", ()) or ()
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "__init__"
                for node in body
            ):
                return True
        return False

    @staticmethod
    def _dataclass_field_defaults(value: Optional[ast.expr]):
        """Return ``(default, default_factory, init, kw_only)`` for a field."""
        default = None
        default_factory = None
        init = True
        kw_only = False
        if isinstance(value, ast.Call):
            func = value.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name == "field":
                for keyword in value.keywords:
                    if keyword.arg == "default":
                        default = keyword.value
                    elif keyword.arg == "default_factory":
                        default_factory = keyword.value
                    elif keyword.arg == "init" and isinstance(keyword.value, ast.Constant):
                        init = bool(keyword.value.value)
                    elif keyword.arg == "kw_only" and isinstance(keyword.value, ast.Constant):
                        kw_only = bool(keyword.value.value)
                return default, default_factory, init, kw_only
        return value, None, init, kw_only

    @staticmethod
    def _dataclass_annotation_terminal(annotation: Optional[ast.expr]) -> str:
        """Return the outermost terminal name (e.g. ``ClassVar`` or ``InitVar``)."""
        if annotation is None:
            return ""
        expr: ast.expr = annotation
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                expr = ast.parse(expr.value, mode="eval").body
            except SyntaxError:
                return ""
        while isinstance(expr, ast.Subscript):
            expr = expr.value
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            return expr.attr
        return ""

    def _dataclass_field_specs(self, class_obj: ClassObject):
        """Collect dataclass fields in MRO order, including inherited fields."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        specs = []
        seen = set()
        for owner in reversed(owners):
            body = getattr(owner.ir.get_ast(), "body", ()) or ()
            assigned_values = {}
            for statement in body:
                if isinstance(statement, ast.Assign):
                    for target in statement.targets:
                        if isinstance(target, ast.Name):
                            assigned_values[target.id] = statement.value
            field_calls = {}
            class_ir = self.state.scope_manager.get_ir(owner.ir, "ir") or ()
            calls = {
                statement.get_target(): statement
                for statement in class_ir
                if isinstance(statement, IRCall) and statement.get_target()
            }
            copies = {
                statement.get_lval().id: statement.get_rval().id
                for statement in class_ir
                if isinstance(statement, IRCopy)
            }
            class_scope_for_consts = self.state.get_internal_scope(owner)
            if class_scope_for_consts is None:
                class_scope_for_consts = owner.container_scope

            def const_value(name):
                ctx = self.state.get_variable(
                    class_scope_for_consts,
                    class_scope_for_consts.context,
                    Variable(name, VariableKind.TEMPORARY),
                )
                values = list(self.state.get_points_to(ctx))
                if len(values) == 1 and isinstance(values[0], ConstantObject):
                    return values[0].value
                return None

            for field_name, temp_name in copies.items():
                call = calls.get(temp_name)
                if call is None or call.get_func_name().rsplit(".", 1)[-1] != "field":
                    continue
                ir_spec = {
                    "factory_name": None,
                    "default_name": None,
                    "init": True,
                    "kw_only": False,
                    "has_dynamic_args": bool(call.get_args())
                    or any(keyword is None for keyword, _ in call.get_keywords()),
                }
                for keyword, argument in call.get_keywords():
                    if keyword == "default_factory":
                        ir_spec["factory_name"] = argument
                    elif keyword == "default":
                        ir_spec["default_name"] = argument
                    elif keyword == "init":
                        value = const_value(argument)
                        if isinstance(value, bool):
                            ir_spec["init"] = value
                    elif keyword == "kw_only":
                        value = const_value(argument)
                        if isinstance(value, bool):
                            ir_spec["kw_only"] = value
                field_calls[field_name] = ir_spec
            for node in body:
                if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                    continue
                name = node.target.id
                if name in seen:
                    continue
                terminal = self._dataclass_annotation_terminal(node.annotation)
                if terminal == "ClassVar":
                    continue
                is_initvar = terminal == "InitVar"
                seen.add(name)
                value = node.value if node.value is not None else assigned_values.get(name)
                default, factory, init, kw_only = self._dataclass_field_defaults(value)
                ir_spec = field_calls.get(name, {})
                if ir_spec.get("factory_name"):
                    factory = ast.Name(id=ir_spec["factory_name"], ctx=ast.Load())
                specs.append(
                    {
                        "name": name,
                        "default": default,
                        "factory": factory,
                        "factory_name": ir_spec.get("factory_name"),
                        "init": ir_spec.get("init", init),
                        "kw_only": ir_spec.get("kw_only", kw_only),
                        "default_name": ir_spec.get("default_name"),
                        "is_field_call": (name in field_calls)
                        and not ir_spec.get("has_dynamic_args"),
                        "initvar": is_initvar,
                        "owner": owner,
                        "node": node,
                    }
                )
        return specs

    def _dataclass_default_points(
        self,
        spec: dict,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
    ) -> Optional[PointsToSet]:
        """Materialize a dataclass field default for the abstract heap."""
        expr = spec.get("factory") or spec.get("default")
        if expr is None:
            return None
        token = stable_token(class_obj) + ":" + spec["name"]
        if isinstance(expr, ast.Constant):
            obj = ConstantObject(
                instance_ctx,
                AllocSite(f"<dataclass-default:{token}>", AllocKind.CONSTANT),
                expr.value,
            )
            return PointsToSet.singleton(obj, self.state.arena)
        factory_name = None
        if isinstance(expr, ast.Name):
            factory_name = expr.id
        elif isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Name):
                factory_name = func.id
            elif isinstance(func, ast.Attribute):
                factory_name = func.attr
        kind = {
            "list": (ListObject, AllocKind.LIST),
            "dict": (DictObject, AllocKind.DICT),
            "set": (SetObject, AllocKind.SET),
            "tuple": (TupleObject, AllocKind.TUPLE),
            "frozenset": (SetObject, AllocKind.SET),
        }.get(factory_name or "")
        if kind is not None:
            object_type, alloc_kind = kind
            obj = object_type(
                instance_ctx,
                AllocSite(f"<dataclass-default:{token}>", alloc_kind),
            )
            return PointsToSet.singleton(obj, self.state.arena)
        # A user-provided default expression or factory is not evaluated here.
        # Keep a conservative object and mark the field incomplete.
        field_ctx = self.state.get_field(
            instance_scope, instance_ctx, instance_obj, attr(spec["name"])
        )
        self.mark_semantic_incomplete(
            variables=(field_ctx,),
            kind="dataclass_default",
            message=f"dataclass field {spec['name']} default was not modeled",
        )
        return None

    def _dataclass_state_defaults(
        self,
        class_obj: ClassObject,
        name: str,
        spec: dict,
        instance_ctx: AbstractContext,
        target_vars: Tuple[Any, ...] = (),
        target_scope: Optional[Scope] = None,
        instance_obj: Optional[InstanceObject] = None,
        on_field_change: Optional[Any] = None,
    ) -> Optional[PointsToSet]:
        """Read a dataclass field default from the analyzed class namespace.

        Class-body defaults have already been lowered to temporaries (for
        example ``items = $tmp_2`` where ``$tmp_2 = field(default_factory=list)``).
        Reading the class field's abstract value is more reliable than trying to
        recover the original AST expression again.
        """
        state = self.state
        factory_name = spec.get("factory_name")
        object_type = {
            "list": (ListObject, AllocKind.LIST),
            "dict": (DictObject, AllocKind.DICT),
            "set": (SetObject, AllocKind.SET),
            "tuple": (TupleObject, AllocKind.TUPLE),
            "frozenset": (SetObject, AllocKind.SET),
        }.get(factory_name or "")
        if object_type is not None:
            obj_type, alloc_kind = object_type
            return PointsToSet.singleton(
                obj_type(
                    instance_ctx,
                    AllocSite(
                        f"<dataclass-factory:{stable_token(class_obj)}:{name}>",
                        alloc_kind,
                    ),
                ),
                state.arena,
            )
        default_owner = spec.get("owner", class_obj)
        class_scope = state.get_internal_scope(default_owner)
        is_field_call = bool(spec.get("is_field_call"))
        default_name = spec.get("default_name")

        def _invoke_or_collect_factories(factory_values) -> None:
            for factory in factory_values:
                if isinstance(factory, InstanceObject) and (
                    getattr(factory.class_obj.ir, "get_qualname", lambda: "")().rsplit(".", 1)[-1]
                    == "_DataclassSentinel"
                ):
                    continue
                f_name = getattr(factory, "builtin_name", None)
                f_name = f_name or getattr(factory, "function_name", None)
                obj_type_pair = {
                    "list": (ListObject, AllocKind.LIST),
                    "dict": (DictObject, AllocKind.DICT),
                    "set": (SetObject, AllocKind.SET),
                    "tuple": (TupleObject, AllocKind.TUPLE),
                    "frozenset": (SetObject, AllocKind.SET),
                }.get(f_name or "")
                if obj_type_pair is not None:
                    obj_type, alloc_kind = obj_type_pair
                    defaults.append(
                        obj_type(
                            instance_ctx,
                            AllocSite(
                                f"<dataclass-factory:{stable_token(class_obj)}:{name}>",
                                alloc_kind,
                            ),
                        )
                    )
                elif (
                    target_vars
                    and target_scope is not None
                    and isinstance(
                        factory,
                        (
                            FunctionObject,
                            MethodObject,
                            ClassObject,
                            InstanceObject,
                            NativeObject,
                        ),
                    )
                ):
                    call_key = (
                        "dataclass-factory-call",
                        class_obj,
                        name,
                        instance_obj,
                        factory,
                        tuple(target_vars),
                    )
                    if call_key not in self._scheduled_optional_calls:
                        self._scheduled_optional_calls.add(call_key)
                        call_ctx = target_scope.context
                        callee_var = Variable(
                            name=(
                                f"$dataclass_factory_fn@{stable_token(class_obj)}:{name}"
                                f"@{stable_token(instance_obj)}@{stable_token(factory)}"
                            ),
                            kind=VariableKind.TEMPORARY,
                        )
                        callee_ctx = state.get_variable(target_scope, call_ctx, callee_var)
                        self.handle_new_points_to(
                            callee_ctx,
                            target_scope,
                            PointsToSet.singleton(factory, arena=state.arena),
                        )
                        result_var = Variable(
                            name=(
                                f"$dataclass_factory_res@{stable_token(class_obj)}:{name}"
                                f"@{stable_token(instance_obj)}@{stable_token(factory)}"
                            ),
                            kind=VariableKind.TEMPORARY,
                        )
                        result_ctx = state.get_variable(target_scope, call_ctx, result_var)
                        for dst in target_vars:
                            state._add_var_points_flow(result_ctx, dst)
                        self.add_constraint(
                            target_scope,
                            call_ctx,
                            CallConstraint(
                                callee=callee_var,
                                args=(),
                                kwargs=(),
                                target=result_var,
                                call_site=CallSite(
                                    statement=class_obj.ir,
                                    scope_name=class_obj.ir.get_qualname(),
                                    index=41,
                                ),
                            ),
                        )
                else:
                    fallback_scope = target_scope or class_scope
                    self.mark_semantic_incomplete(
                        variables=target_vars,
                        scopes=(
                            ()
                            if target_vars
                            else ((fallback_scope,) if fallback_scope is not None else ())
                        ),
                        kind="dataclass_default",
                        message=(f"dataclass field {name} default_factory " "was not modeled"),
                    )

        defaults = []
        if is_field_call:
            owner_scope = class_scope or default_owner.container_scope
            if factory_name:
                factory_var_kind = (
                    VariableKind.TEMPORARY if factory_name.startswith("$") else VariableKind.GLOBAL
                )
                factory_ctxs = [
                    state.get_variable(
                        owner_scope,
                        owner_scope.context,
                        Variable(factory_name, factory_var_kind),
                    )
                ]
                if class_scope is not None:
                    local_ctx = state.get_variable(
                        class_scope,
                        class_scope.context,
                        Variable(factory_name, VariableKind.LOCAL),
                    )
                    if local_ctx not in factory_ctxs:
                        factory_ctxs.append(local_ctx)
                if on_field_change is not None:
                    state.dependencies.subscribe(
                        ("dataclass-factory-var", class_obj, name, instance_obj),
                        tuple(factory_ctxs),
                        on_field_change,
                        run_initial=False,
                    )
                direct_factories = []
                for f_ctx in factory_ctxs:
                    direct_factories.extend(state.get_points_to(f_ctx))
                if direct_factories:
                    _invoke_or_collect_factories(dict.fromkeys(direct_factories))
                if not defaults:
                    return None
                return PointsToSet.from_objects(defaults, arena=state.arena)
            if default_name:
                default_var = Variable(
                    default_name,
                    VariableKind.TEMPORARY if default_name.startswith("$") else VariableKind.GLOBAL,
                )
                default_ctx = state.get_variable(owner_scope, owner_scope.context, default_var)
                direct_defaults = state.get_points_to(default_ctx)
                if direct_defaults.is_empty():
                    return None
                return direct_defaults
            # ``field(...)`` with neither ``default`` nor ``default_factory`` (e.g. ``field(init=False)``)
            return None

        candidate_values = []
        if default_name:
            owner_scope = class_scope or default_owner.container_scope
            default_var = Variable(
                default_name,
                VariableKind.TEMPORARY if default_name.startswith("$") else VariableKind.GLOBAL,
            )
            default_ctx = state.get_variable(owner_scope, owner_scope.context, default_var)
            candidate_values.extend(state.get_points_to(default_ctx))
        if class_scope is not None:
            class_field = state.raw_field(
                class_scope, default_owner.context, default_owner, attr(name)
            )
            candidate_values.extend(state.get_points_to(class_field))
        if not candidate_values:
            return None

        for obj in dict.fromkeys(candidate_values):
            if isinstance(obj, InstanceObject):
                owner_name = getattr(obj.class_obj.ir, "get_qualname", lambda: "")()
                short_name = owner_name.rsplit(".", 1)[-1]
                if short_name == "_DataclassSentinel":
                    continue
                if short_name == "Field":
                    field_scope = state.get_internal_scope(obj) or class_scope
                    default_field = state.raw_field(field_scope, obj.context, obj, attr("default"))
                    factory_field = state.raw_field(
                        field_scope, obj.context, obj, attr("default_factory")
                    )
                    if on_field_change is not None:
                        state.dependencies.subscribe(
                            ("dataclass-field-attrs", class_obj, name, instance_obj, obj),
                            (default_field, factory_field),
                            on_field_change,
                            run_initial=False,
                        )
                    factory_values = [
                        value
                        for value in state.get_points_to(factory_field)
                        if not (
                            isinstance(value, InstanceObject)
                            and getattr(value.class_obj.ir, "get_qualname", lambda: "")().rsplit(
                                ".", 1
                            )[-1]
                            == "_DataclassSentinel"
                        )
                    ]
                    if factory_values:
                        _invoke_or_collect_factories(factory_values)
                    for default in state.get_points_to(default_field):
                        if (
                            isinstance(default, InstanceObject)
                            and getattr(default.class_obj.ir, "get_qualname", lambda: "")().rsplit(
                                ".", 1
                            )[-1]
                            == "_DataclassSentinel"
                        ):
                            continue
                        defaults.append(default)
                    continue
            defaults.append(obj)

        if not defaults:
            return None
        return PointsToSet.from_objects(defaults, arena=state.arena)

    def _install_dataclass_post_init(
        self,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
        initvar_vars,
        call: CallConstraint,
    ) -> None:
        """Invoke a dataclass ``__post_init__`` with its InitVar values."""
        owners = [class_obj]
        if self.class_hierarchy is not None:
            try:
                owners = [
                    obj
                    for obj in self.class_hierarchy.get_mro(class_obj)
                    if isinstance(obj, ClassObject)
                ]
            except Exception:
                pass
        post_fields = []
        for owner in owners:
            owner_scope = self.state.get_internal_scope(owner)
            if owner_scope is None:
                continue
            post_fields.append(
                self.state.raw_field(owner_scope, owner.context, owner, attr("__post_init__"))
            )
        if not post_fields:
            return

        def schedule() -> None:
            for post_field in post_fields:
                for method in self.state.get_points_to(post_field):
                    if not isinstance(method, MethodObject):
                        continue
                    key = ("dataclass-post-init", instance_obj, method)
                    if key in self._scheduled_optional_calls:
                        continue
                    self._scheduled_optional_calls.add(key)
                    bound = method.deliver_into(instance_obj)
                    callee = Variable(
                        name=(
                            f"$dataclass_post_init@{stable_token(class_obj)}"
                            f"@{stable_token(instance_obj)}@{stable_token(method)}"
                        ),
                        kind=VariableKind.TEMPORARY,
                    )
                    callee_ctx = self.state.get_variable(instance_scope, instance_ctx, callee)
                    self.handle_new_points_to(
                        callee_ctx,
                        instance_scope,
                        PointsToSet.singleton(bound, arena=self.state.arena),
                    )
                    self.add_constraint(
                        instance_scope,
                        instance_ctx,
                        CallConstraint(
                            callee=callee,
                            args=tuple(initvar_vars),
                            kwargs=(),
                            target=None,
                            call_site=CallSite(
                                statement=class_obj.ir,
                                scope_name=class_obj.ir.get_qualname(),
                                index=40,
                            ),
                        ),
                    )

        self.state.dependencies.subscribe(
            ("dataclass-post-init", class_obj, instance_obj),
            tuple(post_fields),
            schedule,
            run_initial=True,
        )

    def _install_dataclass_fields(
        self,
        scope: Scope,
        context: AbstractContext,
        call: CallConstraint,
        class_obj: ClassObject,
        instance_obj: InstanceObject,
        instance_scope: Scope,
        instance_ctx: AbstractContext,
    ) -> None:
        """Bind constructor arguments and defaults to dataclass instance fields."""
        specs = self._dataclass_field_specs(class_obj)
        self._dataclass_field_names[class_obj].update(
            spec["name"] for spec in specs if not spec.get("initvar")
        )
        positional = [
            (self.state.get_variable(scope, context, arg), starred)
            for arg, starred in call.iter_args()
        ]
        keywords = {
            name: self.state.get_variable(scope, context, arg)
            for name, arg in call.kwargs
            if name is not None
        }
        arg_index = 0
        tuple_index = 0
        is_namedtuple = self._is_namedtuple_class(class_obj)
        initvar_vars = []
        for spec in specs:
            name = spec["name"]
            source = None
            if spec["init"] and not spec["kw_only"] and arg_index < len(positional):
                candidate, starred = positional[arg_index]
                arg_index += 1
                if not starred:
                    source = candidate
            if source is None and name in keywords:
                source = keywords[name]
            if spec.get("initvar"):
                temp = Variable(
                    name=f"$dataclass_initvar@{stable_token(class_obj)}:{name}",
                    kind=VariableKind.TEMPORARY,
                )
                temp_ctx = self.state.get_variable(instance_scope, instance_ctx, temp)
                initvar_vars.append(temp)
                if source is not None:
                    self.state._add_var_points_flow(source, temp_ctx)
                else:
                    defaults = self._dataclass_state_defaults(
                        class_obj,
                        name,
                        spec,
                        instance_ctx,
                        target_vars=(temp_ctx,),
                        target_scope=instance_scope,
                    )
                    if defaults is not None:
                        self.handle_new_points_to(temp_ctx, instance_scope, defaults)
                    else:
                        default_owner = spec.get("owner", class_obj)
                        class_scope = self.state.get_internal_scope(default_owner)
                        source_cells = []
                        if spec.get("default_name"):
                            source_scope = class_scope or default_owner.container_scope
                            source_cells.append(
                                self.state.get_variable(
                                    source_scope,
                                    source_scope.context,
                                    Variable(
                                        spec["default_name"],
                                        (
                                            VariableKind.TEMPORARY
                                            if spec["default_name"].startswith("$")
                                            else VariableKind.GLOBAL
                                        ),
                                    ),
                                )
                            )
                        if class_scope is not None:
                            source_cells.append(
                                self.state.raw_field(
                                    class_scope, default_owner.context, default_owner, attr(name)
                                )
                            )

                        def _make_fill_initvar(
                            field_name: str,
                            field_spec: dict,
                            target_ctx,
                        ):
                            def _fill_initvar() -> None:
                                values = self._dataclass_state_defaults(
                                    class_obj,
                                    field_name,
                                    field_spec,
                                    instance_ctx,
                                    target_vars=(target_ctx,),
                                    target_scope=instance_scope,
                                    instance_obj=instance_obj,
                                    on_field_change=_fill_initvar,
                                )
                                if values is not None:
                                    self.handle_new_points_to(target_ctx, instance_scope, values)

                            return _fill_initvar

                        self.state.dependencies.subscribe(
                            ("dataclass-initvar", class_obj, name, instance_obj),
                            tuple(source_cells),
                            _make_fill_initvar(name, spec, temp_ctx),
                            run_initial=True,
                        )
                continue
            field_ctx = self.state.get_field(instance_scope, instance_ctx, instance_obj, attr(name))
            if is_namedtuple:
                # Mirror positional NamedTuple fields into tuple indexing and
                # iteration cells so ``p[i]``, ``for x in p``, and unpacking work.
                key_ctx = self.state.get_field(
                    instance_scope, instance_ctx, instance_obj, key(tuple_index)
                )
                elem_ctx = self.state.get_field(instance_scope, instance_ctx, instance_obj, elem())
                self.state._add_var_points_flow(field_ctx, key_ctx)
                self.state._add_var_points_flow(field_ctx, elem_ctx)
                tuple_index += 1
            if source is not None:
                self.state._add_var_points_flow(source, field_ctx)
                continue
            default_owner = spec.get("owner", class_obj)
            class_scope = self.state.get_internal_scope(default_owner)
            source_cells = []
            if spec.get("default_name"):
                default_name = spec["default_name"]
                source_scope = class_scope or default_owner.container_scope
                source_cells.append(
                    self.state.get_variable(
                        source_scope,
                        source_scope.context,
                        Variable(
                            default_name,
                            (
                                VariableKind.TEMPORARY
                                if default_name.startswith("$")
                                else VariableKind.GLOBAL
                            ),
                        ),
                    )
                )
            if class_scope is not None:
                source_cells.append(
                    self.state.raw_field(
                        class_scope, default_owner.context, default_owner, attr(name)
                    )
                )

            def _make_fill_default(
                field_name: str,
                field_spec: dict,
                target_field_ctx,
            ):
                def _fill_default() -> None:
                    defaults = self._dataclass_state_defaults(
                        class_obj,
                        field_name,
                        field_spec,
                        instance_ctx,
                        target_vars=(target_field_ctx,),
                        target_scope=instance_scope,
                        instance_obj=instance_obj,
                        on_field_change=_fill_default,
                    )
                    if defaults is None:
                        return
                    temp = Variable(
                        name=f"$dataclass_default@{stable_token(class_obj)}:{field_name}",
                        kind=VariableKind.TEMPORARY,
                    )
                    temp_ctx = self.state.get_variable(instance_scope, instance_ctx, temp)
                    self.handle_new_points_to(temp_ctx, instance_scope, defaults)
                    self.state._add_var_points_flow(temp_ctx, target_field_ctx)

                return _fill_default

            self.state.dependencies.subscribe(
                ("dataclass-default", class_obj, name, instance_obj),
                tuple(source_cells),
                _make_fill_default(name, spec, field_ctx),
                run_initial=True,
            )
            if not source_cells and spec.get("init"):
                self._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"dataclass field {name} was not provided and has no modeled default",
                    context=class_obj.ir.get_qualname(),
                )
        self._install_dataclass_post_init(
            class_obj,
            instance_obj,
            instance_scope,
            instance_ctx,
            initvar_vars,
            call,
        )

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
        has_custom_new = any(
            isinstance(owner, ClassObject)
            and any(
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__new__"
                for stmt in owner.ir.get_ast().body
            )
            for owner in constructor_owners
        )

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
                declared_ir = self.ir_translator.scope_manager.get_subscope(owner.ir, special_name)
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
            ("unbound-init", call.call_site), (ctx_init_callee,), schedule_unbound_init
        )
        schedule_unbound_init()

        return True

    def _handle_builtin_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_obj: "AbstractObject",
        *,
        allow_empty_attr_name: bool = False,
    ) -> bool:
        """Handle builtin call: use builtin API handler to generate constraints.

        This method delegates to the BuiltinAPIHandler which creates appropriate
        constraints and PFG edges for builtin operations.
        """
        if not self.builtin_manager:
            logger.debug("Cannot handle builtin call: no builtin manager")
            return False

        # Get the builtin API handler
        handler = self.builtin_manager.get_handler()
        if not handler:
            logger.debug("Builtin handler not initialized")
            return False

        if (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_obj.method_name == "__get__"
            and isinstance(getattr(builtin_obj, "receiver", None), SuperObject)
        ):
            super_recv = builtin_obj.receiver
            if call.target is None:
                return True
            target = self.state.get_variable(scope, context, call.target)
            inst_ctx = (
                self.state.get_variable(scope, context, call.args[0])
                if len(call.args) >= 1
                else None
            )
            owner_ctx = (
                self.state.get_variable(scope, context, call.args[1])
                if len(call.args) >= 2
                else None
            )

            def bind_super() -> None:
                cand_objs = []
                if inst_ctx is not None:
                    cand_objs.extend(
                        o
                        for o in self.state.get_points_to(inst_ctx)
                        if not (isinstance(o, ConstantObject) and o.value is None)
                    )
                if not cand_objs and owner_ctx is not None:
                    cand_objs.extend(self.state.get_points_to(owner_ctx))
                bound_super_objects = [
                    SuperObject(
                        context=super_recv.context,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.OBJECT),
                        start_type=super_recv.start_type,
                        receiver=recv_obj,
                        receiver_type=self.state.types.instance_type(recv_obj),
                    )
                    for recv_obj in cand_objs
                ]
                if bound_super_objects:
                    self.handle_new_points_to(
                        target,
                        scope,
                        PointsToSet.from_objects(bound_super_objects, self.state.arena),
                    )

            deps = tuple(d for d in (inst_ctx, owner_ctx) if d is not None)
            if deps:
                self.state.dependencies.subscribe(
                    ("super-get", scope, context, call, super_recv), deps, bind_super
                )
            bind_super()
            return True

        if (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_obj.method_name == "__class_getitem__"
        ):
            receiver = getattr(builtin_obj, "receiver", None)
            if (
                isinstance(receiver, (ClassObject, BuiltinClassObject, BuiltinFunctionObject))
                and call.target is not None
            ):
                target = self.state.get_variable(scope, context, call.target)
                self.handle_new_points_to(
                    target, scope, PointsToSet.singleton(receiver, arena=self.state.arena)
                )
                return True

        if isinstance(builtin_obj, BuiltinMethodObject) and builtin_obj.method_name in {
            "__new__",
            "__init__",
            "__init_subclass__",
        }:
            receiver = getattr(builtin_obj, "receiver", None)
            if isinstance(receiver, BuiltinFunctionObject):
                if receiver.function_name in (
                    {"object"}
                    | self.state.BUILTIN_METHOD_BASES
                    | {"int", "float", "bool"}
                    | BUILTIN_EXCEPTION_NAMES
                ):
                    if builtin_obj.method_name == "__new__":
                        handled = self._handle_object_new_call(scope, context, call)
                        if (
                            receiver.function_name in BUILTIN_EXCEPTION_NAMES
                            and call.target is not None
                        ):
                            self._populate_exception_args(
                                scope, context, call, call.target, call.args[1:]
                            )
                        if (
                            receiver.function_name in {"list", "dict", "set", "frozenset", "tuple"}
                            and len(call.args) >= 2
                            and call.target is not None
                        ):
                            elem_var = self.variable_factory.make_variable(
                                f"$builtin_new_elem@{call.call_site.short_id()}"
                            )
                            self.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=call.args[1], field=elem(), target=elem_var),
                            )
                            self.add_constraint(
                                scope,
                                context,
                                StoreConstraint(base=call.target, field=elem(), source=elem_var),
                            )
                            if receiver.function_name == "dict":
                                keys_var = self.variable_factory.make_variable(
                                    f"$builtin_new_keys@{call.call_site.short_id()}"
                                )
                                self.add_constraint(
                                    scope,
                                    context,
                                    LoadConstraint(
                                        base=call.args[1], field=dict_keys(), target=keys_var
                                    ),
                                )
                                self.add_constraint(
                                    scope,
                                    context,
                                    StoreConstraint(
                                        base=call.target, field=dict_keys(), source=keys_var
                                    ),
                                )
                        return handled
                    if receiver.function_name in BUILTIN_EXCEPTION_NAMES:
                        recv_var = getattr(builtin_obj, "receiver_var", None)
                        is_bound_self = recv_var is not None and any(
                            isinstance(obj, InstanceObject)
                            for obj in self.state.get_points_to(
                                self.state.get_variable(scope, context, recv_var)
                            )
                        )
                        if is_bound_self:
                            self._populate_exception_args(scope, context, call, recv_var, call.args)
                        elif call.args:
                            self._populate_exception_args(
                                scope, context, call, call.args[0], call.args[1:]
                            )
                    return True
                if receiver.function_name == "type" and builtin_obj.method_name == "__new__":
                    return self._handle_type_new_call(scope, context, call)

        builtin_name = getattr(builtin_obj, "function_name", None) or getattr(
            builtin_obj, "builtin_name", None
        )
        if builtin_name in {"exec", "eval", "compile"}:
            return self._handle_dynamic_code_builtin(scope, context, call, builtin_name)
        if builtin_name == "type" and len(call.args) >= 3:
            return self._handle_dynamic_type_call(scope, context, call)
        if builtin_name in {"getattr", "setattr", "delattr", "hasattr"} and len(call.args) >= 2:
            name_ctx = self.state.get_variable(scope, context, call.args[1])
            self.state.dependencies.subscribe(
                ("builtin-attribute-name", scope, context, call, builtin_obj),
                (name_ctx,),
                lambda: self._handle_builtin_call(scope, context, call, builtin_obj),
            )
            if not allow_empty_attr_name and self.state.get_points_to(name_ctx).is_empty():
                self._pending_empty_attr_builtins.append((scope, context, call, builtin_obj))
                return True

        # Delegate to handler to generate constraints
        try:
            constraints = handler.handle_builtin_call(scope, context, call, builtin_obj)

            # Add all generated constraints to the solver
            for constraint in constraints:
                self.add_constraint(scope, context, constraint)

            return len(constraints) > 0 or handler.is_precise_builtin(builtin_obj)
        finally:
            ...
        # except Exception as e:
        #     logger.warning(f"Error handling builtin call: {e}")
        #     return False

    def _populate_exception_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        exc_var: "Variable",
        pos_args: Tuple["Variable", ...],
    ) -> None:
        """Populate ``exc.args`` tuple when calling ``Exception.__new__``/``__init__``."""
        all_args = tuple(pos_args) + tuple(arg for _, arg in call.kwargs)
        args_var = self.variable_factory.make_variable(
            f"$exc_super_args@{call.call_site.short_id()}"
        )
        tuple_site_stmt = IRCall(
            ast.Call(func=ast.Name(id="tuple", ctx=ast.Load()), args=[], keywords=[])
        )
        self.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=args_var,
                alloc_site=AllocSite(stmt=tuple_site_stmt, kind=AllocKind.TUPLE),
            ),
        )
        self.add_constraint(
            scope,
            context,
            StoreConstraint(base=exc_var, field=attr("args"), source=args_var),
        )
        for index, argument in enumerate(all_args):
            self.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=key(index), source=argument),
            )
            self.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=elem(), source=argument),
            )

    def _handle_object_new_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Model ``object.__new__(cls, *args)`` as an instance of ``cls``."""
        if not call.args or call.target is None:
            return True
        cls_var = self.state.get_variable(scope, context, call.args[0])
        target = self.state.get_variable(scope, context, call.target)

        def allocate() -> None:
            for obj in self.state.get_points_to(cls_var):
                if not isinstance(obj, ClassObject):
                    continue
                fact = (target, call.call_site, obj)
                if fact in self._scheduled_optional_calls:
                    continue
                self._scheduled_optional_calls.add(fact)
                alloc_site = AllocSite(call.call_site.statement, AllocKind.INSTANCE)
                alloc_context = context
                if self.context_selector:
                    alloc_context = self.context_selector.select_alloc_context(
                        context, alloc_site, obj
                    )
                instance = InstanceObject(alloc_context, alloc_site, obj)
                self.handle_new_points_to(
                    target, scope, PointsToSet.singleton(instance, arena=self.state.arena)
                )

        self.state.dependencies.subscribe(
            ("object-new", call.call_site, cls_var), (cls_var,), allocate
        )
        allocate()
        return True

    def _handle_type_new_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Model ``type.__new__(mcls, name, bases, ns)``.

        The concrete class is owned by the class-construction machinery, so
        publish a marker and let that machinery substitute the class object it
        is currently building.  This keeps ``super().__new__(...)`` working in
        metaclasses without inventing a fresh class identity.
        """
        if call.target is None:
            return True
        target = self.state.get_variable(scope, context, call.target)
        marker = TypeNewObject(
            context=context,
            alloc_site=AllocSite(call.call_site.statement, AllocKind.CLASS),
        )
        self.handle_new_points_to(
            target, scope, PointsToSet.singleton(marker, arena=self.state.arena)
        )
        return True

    def _handle_dynamic_type_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Model 3-argument ``type(name, bases, namespace)`` dynamic classes."""
        if call.target is None:
            return True
        name_ctx = self.state.get_variable(scope, context, call.args[0])
        dyn_name = "<dynamic_type>"
        for name_obj in self.state.get_points_to(name_ctx):
            if isinstance(name_obj, ConstantObject) and isinstance(name_obj.value, str):
                dyn_name = name_obj.value
                break

        ir_cls = self._dynamic_type_irs.get(call.call_site)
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
            self._dynamic_type_irs[call.call_site] = ir_cls

        cls_key = (scope, context, call.call_site)
        dyn_cls = self._dynamic_type_classes.get(cls_key)
        if dyn_cls is None:
            dyn_bases_var = self.variable_factory.make_variable(
                f"$dynamic_bases@{call.call_site.short_id()}"
            )
            alloc_site = AllocSite(stmt=ir_cls, kind=AllocKind.CLASS)
            alloc_ctx = self.context_selector.select_alloc_context(context, alloc_site)
            dyn_cls = ClassObject(
                context=alloc_ctx,
                alloc_site=alloc_site,
                container_scope=scope,
                ir=ir_cls,
                base_variables=(dyn_bases_var,),
            )
            self._dynamic_type_classes[cls_key] = dyn_cls
            if self.class_hierarchy is not None:
                self.class_hierarchy.add_class(dyn_cls)
            cls_scope = Scope.new(dyn_cls, scope.module, alloc_ctx, ir_cls, scope)
            self.state.set_internal_scope(dyn_cls, cls_scope)

        target = self.state.get_variable(scope, context, call.target)
        self.handle_new_points_to(
            target, scope, PointsToSet.singleton(dyn_cls, arena=self.state.arena)
        )

        bases_ctx = self.state.get_variable(scope, context, call.args[1])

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

        def sync_bases() -> None:
            bases_pts = self.state.get_points_to(bases_ctx)
            if bases_pts.is_empty():
                return
            for bases_obj in bases_pts:
                if isinstance(bases_obj, TupleObject):
                    stmt = getattr(bases_obj.alloc_site, "stmt", None)
                    rval = stmt.get_rval() if isinstance(stmt, IRAssign) else None
                    if isinstance(rval, ast.Tuple):
                        length = len(rval.elts)
                        if length == 0:
                            self.state.record_effective_base_sequence(dyn_cls, 0, ())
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

                        def sync_tuple_elems(ctxs=elem_ctxs) -> None:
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
                                            dyn_cls, 0, (ref,)
                                        )
                                return
                            for seq in product(*pos_options):
                                self.state.record_effective_base_sequence(dyn_cls, 0, tuple(seq))

                        self.state.dependencies.subscribe(
                            ("dyn-type-tuple-bases", dyn_cls, bases_obj),
                            elem_ctxs,
                            sync_tuple_elems,
                            run_initial=True,
                        )
                        continue
                elem_ctx = self.state.raw_field(scope, context, bases_obj, elem())

                def sync_seq_elems(e_ctx=elem_ctx) -> None:
                    refs = [
                        ref
                        for ref in (_base_ref(o) for o in self.state.get_points_to(e_ctx))
                        if ref is not None
                    ]
                    if not refs:
                        self.state.record_effective_base_sequence(dyn_cls, 0, ())
                    else:
                        for ref in refs:
                            self.state.record_effective_base_sequence(dyn_cls, 0, (ref,))

                self.state.dependencies.subscribe(
                    ("dyn-type-seq-bases", dyn_cls, bases_obj),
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

        ns_ctx = self.state.get_variable(scope, context, call.args[2])

        def sync_namespace() -> None:
            for ns_obj in self.state.get_points_to(ns_ctx):
                dict_keys_ctx = self.state.raw_field(scope, context, ns_obj, dict_keys())

                def sync_keys(n_obj=ns_obj, dk_ctx=dict_keys_ctx) -> None:
                    for k_obj in self.state.get_points_to(dk_ctx):
                        if not isinstance(k_obj, ConstantObject) or not isinstance(
                            k_obj.value, str
                        ):
                            continue
                        attr_name = k_obj.value
                        ns_key_field = self.state.raw_field(scope, context, n_obj, key(attr_name))
                        cls_attr_field = self.state.raw_field(
                            dyn_cls.container_scope,
                            dyn_cls.container_scope.context,
                            dyn_cls,
                            attr(attr_name),
                        )
                        self.state._add_var_points_flow(ns_key_field, cls_attr_field)
                        self.state.mark_field_presence(dyn_cls, attr(attr_name), must_exist=False)

                self.state.dependencies.subscribe(
                    ("dyn-type-ns", dyn_cls, ns_obj),
                    (dict_keys_ctx,),
                    sync_keys,
                    run_initial=True,
                )

        self.state.dependencies.subscribe(
            ("dyn-type-ns-ctx", dyn_cls, ns_ctx),
            (ns_ctx,),
            sync_namespace,
            run_initial=True,
        )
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

                        from pyflow.analysis.alias.kcfa.analysis.transform.three_address import (
                            ThreeAddressTransformer,
                        )
                        from pyflow.analysis.alias.kcfa.analysis.transform.ir import (
                            IRTransformer,
                        )

                        token = stable_token((call.call_site, source_text))
                        three_address = ThreeAddressTransformer()
                        three_address.reset(
                            v_tmpl=f"$dynamic_tmp_{token}_%d",
                            fn_tmpl=f"$dynamic_func_{token}_%d",
                            c_tmpl=f"$dynamic_const_{token}_%d",
                        )
                        lowered = three_address.visit_stmt_list(parsed_statements)
                        constant_statements = [
                            ast.Assign(
                                targets=[ast.Name(id=name, ctx=ast.Store())],
                                value=ast.Constant(value=value_),
                            )
                            for name, value_ in three_address.const_colle.dump()
                        ]
                        ir_transformer = IRTransformer(scope.stmt)
                        ir_transformer.process_stmts([*constant_statements, *lowered])
                        old_scope = self.ir_translator._current_scope
                        self.ir_translator._current_scope = scope.stmt
                        try:
                            for statement in ir_transformer.get_stmts():
                                for constraint in self.ir_translator._process_stmt(statement):
                                    self.add_constraint(scope, context, constraint)
                        finally:
                            self.ir_translator._current_scope = old_scope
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

    def query(self) -> ISolverQuery:
        """Return a read-only query facade over the current fixed-point state."""
        return SolverQuery(
            self.state,
            self._stats,
            self._unknown_tracker,
            self._fixpoint_complete,
            self._frontend_complete,
            self._semantic_complete,
            self._incomplete_variables,
            self._incomplete_scopes,
            tuple(self._global_incomplete_reasons),
        )


class SolverQuery(ISolverQuery):
    """Expose points-to, alias, call-graph, and diagnostic solver results."""

    def __init__(
        self,
        state: "PointerAnalysisState",
        stats: Dict[str, int],
        unknown_tracker: "UnknownTracker",
        fixpoint_complete: bool,
        frontend_complete: bool,
        semantic_complete: bool,
        incomplete_variables,
        incomplete_scopes,
        global_incomplete_reasons,
    ):
        self._state = state
        self._stats = stats
        self._unknown_tracker = unknown_tracker
        self._fixpoint_complete = fixpoint_complete
        self._frontend_complete = frontend_complete
        self._semantic_complete = semantic_complete
        self._incomplete_variables = incomplete_variables
        self._incomplete_scopes = incomplete_scopes
        self._global_incomplete_reasons = global_incomplete_reasons
        self._complete = fixpoint_complete and frontend_complete and semantic_complete
        self._statistics_cache: Dict[str, Any] | None = None
        self._completeness_transfer_succs = None

    def points_to(self, var: "Variable") -> "PointsToSet":
        return self._state.get_points_to(var)

    def get_field(self, obj: "AbstractObject", field: "Field") -> "PointsToSet":
        return self._state.raw_field_points_to(obj, field)

    def may_alias(self, v1: "Variable", v2: "Variable") -> bool:
        pts1 = self._state.get_points_to(v1)
        pts2 = self._state.get_points_to(v2)

        if not pts1.intersection(pts2).is_empty():
            return True
        # A negative answer from a partial fixed point is not sound.
        return not self._complete

    def call_graph(self) -> "AbstractCallGraph":
        return self._state.call_graph

    def get_statistics(self) -> Dict[str, Any]:
        if self._statistics_cache is None:
            state_stats = self._state.get_statistics()
            unknown_stats = self._unknown_tracker.get_summary()
            stop_reason = "fixpoint" if self._fixpoint_complete else "solver_budget"
            if self._complete:
                incomplete_reason = None
            elif not self._fixpoint_complete:
                incomplete_reason = "solver_budget"
            elif not self._frontend_complete:
                incomplete_reason = "frontend_incomplete"
            else:
                incomplete_reason = "semantic_incomplete"
            self._statistics_cache = {
                **state_stats,
                **self._stats,
                "fixpoint_complete": self._fixpoint_complete,
                "frontend_complete": self._frontend_complete,
                "semantic_complete": self._semantic_complete,
                "complete": self._complete,
                "stop_reason": stop_reason,
                "incomplete_reason": incomplete_reason,
                **unknown_stats,
            }
        return dict(self._statistics_cache)

    def get_unknown_summary(self) -> Dict[str, int]:
        return self._unknown_tracker.get_summary()

    def get_unknown_details(self) -> List[Dict]:
        return self._unknown_tracker.get_detailed_report()

    def _load_completeness_successors(self):
        """Build conservative base-to-result edges for reads absent from the PFG."""
        if self._completeness_transfer_succs is not None:
            return self._completeness_transfer_succs
        successors = defaultdict(set)
        for scope, context, constraint in self._state.constraint_definitions:
            if isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                bases = (constraint.base,)
                target = constraint.target
            elif isinstance(constraint, LoadSubscrConstraint):
                bases = (constraint.base, constraint.index)
                target = constraint.target
            else:
                continue
            target_node = NormalNode(self._state.get_variable(scope, context, target))
            for base in bases:
                base_node = NormalNode(self._state.get_variable(scope, context, base))
                successors[base_node].add(target_node)
        self._completeness_transfer_succs = successors
        return successors

    def completeness_for(self, variables) -> Tuple[bool, Tuple[Dict, ...]]:
        """Return completeness for the dataflow region reaching variables."""
        reasons = list(self._global_incomplete_reasons)
        if not self._fixpoint_complete:
            reasons.append(
                {
                    "kind": UnknownKind.SOLVER_BUDGET.value,
                    "message": "solver did not reach a fixed point",
                }
            )
        if not self._frontend_complete:
            reasons.append(
                {
                    "kind": UnknownKind.TRANSLATION_ERROR.value,
                    "message": "frontend translation was incomplete",
                }
            )

        graph = self._state.pointer_flow_graph
        transfer_succs = self._load_completeness_successors()
        targets = set(variables)
        target_nodes = {NormalNode(target) for target in targets}

        def reaches_any_target(start_nodes) -> bool:
            queue = deque(start_nodes)
            seen = set(queue)
            while queue:
                node = queue.popleft()
                if node in target_nodes:
                    return True
                successors = [edge.target for edge in graph.succs.get(node, ())]
                successors.extend(transfer_succs.get(node, ()))
                for successor in successors:
                    if successor not in seen:
                        seen.add(successor)
                        queue.append(successor)
            return False

        for incomplete_scope, scope_reasons in self._incomplete_scopes.items():
            starts = [
                node
                for node in graph.nodes
                if isinstance(node, NormalNode) and node.var.scope == incomplete_scope
            ]
            if any(target.scope == incomplete_scope for target in targets) or reaches_any_target(
                starts
            ):
                reasons.extend(scope_reasons)

        for source, source_reasons in self._incomplete_variables.items():
            if reaches_any_target((NormalNode(source),)):
                reasons.extend(source_reasons)

        unique = []
        for reason in reasons:
            if reason not in unique:
                unique.append(reason)
        return not unique, tuple(unique)
