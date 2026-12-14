"""Core constraint-based pointer analysis fixpoint solver."""

from __future__ import annotations

import ast
import logging
import random
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import IRClass
from pyflow.analysis.alias.kcfa.utils.scc import extract_nontrivial_sccs, nuutila_sccs

from ..builtin_handlers import BuiltinSummaryManager
from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..class_hierarchy import ClassHierarchyManager
from ..config import Config
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    AwaitConstraint,
    CallConstraint,
    Constraint,
    ContainerPreciseConstraint,
    CopyConstraint,
    GuardNarrowConstraint,
    InheritanceConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    SemanticGapConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
)
from ..context import AbstractContext, CallSite, Ctx, Scope
from ..context_selector import ContextSelector
from ..debug_monitor import DebugMonitor
from ..heap_model import attr, dict_keys, dynamic_attr, elem, elem_only, key
from ..translator import IRTranslator
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    CoroutineObject,
    DictObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    ObjectFactory,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode, PointerFlowNode
from ..points_to_set import PointsToSet
from ..processor import Processor
from ..solver_interface import ISolverQuery
from ..stable_key import stable_token
from ..state import PointerAnalysisState
from ..unknown_tracker import UnknownKind, UnknownTracker
from ..variable import Variable, VariableFactory, VariableKind

from .guards import _SolverGuardsMixin
from .allocations import _SolverAllocationsMixin
from .class_construction import _SolverClassConstructionMixin
from .modules import _SolverModulesMixin
from .fields import _SolverFieldsMixin
from .calls_and_native import _SolverCallsAndNativeMixin
from .dataclasses import _SolverDataclassesMixin
from .instantiation_and_dynamic import _SolverInstantiationAndDynamicMixin
from .query import SolverQuery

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


class PointerSolver(
    _SolverGuardsMixin,
    _SolverAllocationsMixin,
    _SolverClassConstructionMixin,
    _SolverModulesMixin,
    _SolverFieldsMixin,
    _SolverCallsAndNativeMixin,
    _SolverDataclassesMixin,
    _SolverInstantiationAndDynamicMixin,
):
    """Compute a fixed point over constraints and pointer-flow edges."""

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

    from ..object import summarize_object

    _DUNDER_GET = attr("__get__")
    _DUNDER_SET = attr("__set__")
    _DUNDER_DELETE = attr("__delete__")
    _DUNDER_GETATTRIBUTE = attr("__getattribute__")
    _DUNDER_GETATTR = attr("__getattr__")
    _DUNDER_SETATTR = attr("__setattr__")
    _DUNDER_DELATTR = attr("__delattr__")
    _DYNAMIC_ATTR_FIELD = dynamic_attr()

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

    @staticmethod
    def _module_descriptor_builtin_refs(scope: "Scope") -> Optional[Set[str]]:
        """Collect descriptor builtin references excluding bare skipped decorators."""
        module = getattr(getattr(scope, "stmt", None), "stmt", None)
        if not isinstance(module, ast.Module):
            return None
        skipped_decorator_nodes: Set[int] = set()
        descriptor_names = {"classmethod", "staticmethod", "property"}
        accessor_attrs = {"getter", "setter", "deleter"}
        for node in ast.walk(module):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decs = getattr(node, "decorator_list", ()) or ()
            if not decs:
                continue
            all_descriptor = all(
                (isinstance(d, ast.Name) and d.id in descriptor_names)
                or (isinstance(d, ast.Attribute) and d.attr in accessor_attrs)
                for d in decs
            )
            if all_descriptor:
                for d in decs:
                    if isinstance(d, ast.Name) and d.id in descriptor_names:
                        skipped_decorator_nodes.add(id(d))
        names: Set[str] = set()
        for node in ast.walk(module):
            if isinstance(node, ast.Name) and id(node) not in skipped_decorator_nodes:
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
            descriptor_refs = (
                self._module_descriptor_builtin_refs(scope) if referenced is not None else None
            )
            needed = [
                name
                for name in descriptor_builtins
                if name not in shadowed and (descriptor_refs is None or name in descriptor_refs)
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
        self._guard_target_sources: Dict[Ctx[Any], Ctx[Any]] = {}
        self._pending_guard_arg_calls: list = []
        self._pending_guard_arg_call_keys: Set[Any] = set()
        self._flushed_guard_arg_calls: Set[Any] = set()
        self._installed_slot_descriptors = set()
        self._dynamic_type_irs: Dict[Any, IRClass] = {}
        self._dynamic_type_classes: Dict[Tuple[Any, ...], ClassObject] = {}
        self._expanded_dynamic_code = set()
        self._compiled_code_sources: Dict[AbstractObject, Ctx[Any]] = {}
        self._sys_modules_watched: Set[Tuple[Any, ...]] = set()
        self._pending_sys_modules_subs: List[Tuple[Any, ...]] = []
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
        self._hydrated_sequence_copy_sources: Dict[Any, Set[Any]] = defaultdict(set)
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
        self._pending_dynamic_types: list = []
        self._flushed_dynamic_types: Set[Any] = set()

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

    def _flush_pending_dynamic_types(self) -> bool:
        if not self._pending_dynamic_types:
            return False
        added = False
        pending = self._pending_dynamic_types
        self._pending_dynamic_types = []
        for dyn_key, flush_cb in pending:
            if dyn_key in self._flushed_dynamic_types:
                continue
            self._flushed_dynamic_types.add(dyn_key)
            if flush_cb():
                added = True
        return added

    def _flush_pending_guard_arg_calls(self) -> bool:
        if not self._pending_guard_arg_calls:
            return False
        added = False
        pending = self._pending_guard_arg_calls
        self._pending_guard_arg_calls = []
        for scope, variable, c in pending:
            key = (scope, variable, c)
            if key in self._flushed_guard_arg_calls or key in self._summarized_constraints:
                continue
            self._flushed_guard_arg_calls.add(key)
            context = scope.context
            plain_guard_vars = [
                a for a in c.args if not (c.starred is not None and a == c.starred)
            ] + [kv for kn, kv in c.kwargs if kn is not None]
            has_proven_dead_guard_arg = False
            for av in plain_guard_vars:
                ctx_av = self.state.get_variable(scope, context, av)
                if not av.name.startswith("$guard@") and ctx_av not in self._guard_target_sources:
                    continue
                if not self.state.get_points_to(ctx_av).is_empty():
                    continue
                if ctx_av in self._dead_guarded_vars:
                    has_proven_dead_guard_arg = True
                    break
                src_av = self._guard_target_sources.get(ctx_av)
                if src_av is not None and not self.state.get_points_to(src_av).is_empty():
                    has_proven_dead_guard_arg = True
                    break
            if has_proven_dead_guard_arg:
                continue
            pts = self.state.get_points_to(variable)
            if not pts.is_empty():
                if self._apply_call(scope, variable, c, pts, allow_empty_guard_args=True):
                    added = True
        return added

    def _reset_iteration_state(self) -> None:
        self._iteration = 0
        self._fixpoint_complete = False
        self._complete = False
        self._stats = {
            "iterations": 0,
            "constraints_applied": 0,
            "cycle_elimination_runs": 0,
            "cycle_nodes_collapsed": 0,
        }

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

            wired_coros = set()
            target_ctx = (
                self.state.get_variable(scope, context, target) if target is not None else None
            )
            caught_ctx = self.state.get_variable(
                scope,
                context,
                self.variable_factory.make_variable("$caught_exception", VariableKind.TEMPORARY),
            )
            raised_ctx = self.state.get_variable(
                scope,
                context,
                self.variable_factory.make_variable("$raised_exception", VariableKind.TEMPORARY),
            )

            def install_user_await_protocol() -> None:
                for awaitable_obj in self.state.get_points_to(awaitable):
                    if isinstance(awaitable_obj, (CoroutineObject, GeneratorObject)) or (
                        getattr(getattr(awaitable_obj, "alloc_site", None), "kind", None)
                        is AllocKind.COROUTINE
                    ):
                        if awaitable_obj not in wired_coros:
                            wired_coros.add(awaitable_obj)
                            coro_raised = self.state.raw_field(
                                scope, context, awaitable_obj, attr("$raised_exception")
                            )
                            self.state._add_var_points_flow(coro_raised, caught_ctx)
                            self.state._add_var_points_flow(coro_raised, raised_ctx)
                            if target_ctx is not None and isinstance(
                                awaitable_obj, GeneratorObject
                            ):
                                yf_return = self.state.raw_field(
                                    scope, context, awaitable_obj, attr("$yield_from_return")
                                )
                                self.state._add_var_points_flow(yf_return, target_ctx)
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
                    lazy_tok = stable_token(
                        constraint.callee,
                        constraint.args,
                        constraint.kwargs,
                        constraint.target,
                        constraint.call_site,
                        constraint.starred,
                    )
                    lazy_callee = self.variable_factory.make_variable(
                        f"$call_lazy@{constraint.call_site.short_id()}@{constraint.callee.name}@{lazy_tok}",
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
            flushed_dyn = self._flush_pending_dynamic_types()
            if flushed_sub or flushed_attr or flushed_guards or flushed_dyn:
                has_work = (
                    not self.state._worklist.empty()
                    or bool(self.state._static_constraints)
                    or self.state.dependencies.has_pending()
                )
            elif self._flush_pending_guard_arg_calls():
                has_work = (
                    not self.state._worklist.empty()
                    or bool(self.state._static_constraints)
                    or self.state.dependencies.has_pending()
                )
        if has_work and self._iteration < self.config.max_iterations:
            pfg = self.state.pointer_flow_graph
            if (
                self.config.enable_cycle_elimination
                and not self.state._static_constraints
                and not self.state.dependencies.has_pending()
                and pfg.should_eliminate_cycles(
                    min_edges=self.config.cycle_elimination_min_edges,
                    factor=self.config.cycle_elimination_factor,
                )
            ):
                self._eliminate_pfg_cycles()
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

    def _sync_normal_member(
        self,
        member_node: NormalNode,
        fallback_scope: Optional["Scope"],
        pts: "PointsToSet",
        diff: "PointsToSet",
        *,
        widened: bool,
    ) -> None:
        """Apply a new points-to delta to one member of a collapsed SCC."""
        if diff.is_empty():
            return
        member_scope = member_node.var.scope or fallback_scope
        if widened:
            self.state.replace_points_to(member_node, pts)
        else:
            self.state.set_points_to(member_node, diff)
        self.processor.handle_pts(self, member_node.var, member_scope, diff)
        if widened:
            self.state.replace_points_to(member_node.var, pts)
        else:
            self.state.set_points_to(member_node.var, diff)
        for constraint_scope, constraint in self.state.constraints.iter_scoped_by_variable(
            member_node.var
        ):
            self._apply_constraint(constraint_scope, member_node.var, constraint, diff)

    def _eliminate_pfg_cycles(self) -> None:
        """Collapse strongly connected components of NORMAL edges in the PFG."""
        pfg = self.state.pointer_flow_graph
        roots = list(dict.fromkeys(pfg.get_representative(n) for n in pfg._nodes_with_new_edges))
        pfg._nodes_with_new_edges.clear()
        pfg.cycle_elimination_runs += 1
        self._stats["cycle_elimination_runs"] = pfg.cycle_elimination_runs
        if not roots:
            pfg._prev_num_edges = len(pfg.edges)
            return

        reps_rev_topo, node_to_rep = nuutila_sccs(roots, pfg.normal_succs)
        sccs = extract_nontrivial_sccs(reps_rev_topo, node_to_rep)
        if not sccs:
            pfg._prev_num_edges = len(pfg.edges)
            return

        collapsed_reps: List[NormalNode] = []
        for comp_rep, members in sccs:
            rep = pfg.get_representative(comp_rep)
            for member in members:
                m_rep = pfg.get_representative(member)
                if m_rep == rep:
                    continue
                if m_rep in self._widened_points_to_nodes:
                    self._widened_points_to_nodes.add(rep)
                pfg.redirect_node(m_rep, rep)
            collapsed_reps.append(rep)

        pfg._nodes_with_new_edges.clear()
        pfg._prev_num_edges = len(pfg.edges)
        self._stats["cycle_nodes_collapsed"] = pfg.cycle_nodes_collapsed
        self.state._worklist.retarget_nodes(pfg.get_representative)

        for rep in collapsed_reps:
            rep = pfg.get_representative(rep)
            eq_members = pfg.equivalence_members(rep)
            union_pts = self.state._empty_pts
            for member in eq_members:
                union_pts = union_pts.union(self.state.get_points_to(member))
            if union_pts.is_empty():
                continue
            union_pts, _ = self._widen_points_to_if_needed(rep, union_pts)
            widened = rep in self._widened_points_to_nodes
            for member in eq_members:
                member_diff = union_pts - self.state.get_points_to(member.var)
                if member_diff.is_empty() and widened:
                    member_diff = union_pts - self.state.get_points_to(member)
                self._sync_normal_member(
                    member,
                    member.var.scope,
                    union_pts,
                    member_diff,
                    widened=widened,
                )
            for succ, succ_pts in pfg.propagate(rep, union_pts):
                succ_rep = pfg.get_representative(succ)
                delta = succ_pts - self.state.get_points_to(succ_rep)
                if delta.is_empty():
                    continue
                succ_scope = succ_rep.var.scope if isinstance(succ_rep, NormalNode) else None
                self.state._worklist.add((succ_scope, succ_rep, delta))

    def _apply_dynamic(
        self, scope: "Scope", node: "PointerFlowNode", pts: "PointsToSet"
    ) -> "PointerAnalysisState":
        pfg = self.state.pointer_flow_graph
        node = pfg.get_representative(node)
        if isinstance(node, NormalNode):
            assert isinstance(node.var, Ctx), f"node.var must be a Ctx, but got {type(node.var)}"
        pts, diff = self._widen_points_to_if_needed(node, pts)
        if not diff.is_empty():
            widened = node in self._widened_points_to_nodes
            if isinstance(node, NormalNode):
                for member_node in pfg.equivalence_members(node):
                    member_diff = (
                        diff
                        if member_node is node
                        else (pts - self.state.get_points_to(member_node.var))
                    )
                    self._sync_normal_member(member_node, scope, pts, member_diff, widened=widened)
            elif widened:
                self.state.replace_points_to(node, pts)
            else:
                self.state.set_points_to(node, diff)

            for succ, succ_pts in pfg.propagate(node, diff):
                succ_rep = pfg.get_representative(succ)
                succ_pts = succ_pts - self.state.get_points_to(succ_rep)
                if succ_pts.is_empty():
                    continue
                succ_scope = succ_rep.var.scope if isinstance(succ_rep, NormalNode) else None
                self.state._worklist.add((succ_scope, succ_rep, succ_pts))
        return self.state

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

    def handle_new_points_to(self, target: "Ctx[Any]", scope: "Scope", pts: "PointsToSet") -> None:
        if not self.processor.handle_new_points_to(self, target, scope, pts):
            node = self.state.pointer_flow_graph.get_representative(self.state.normal_node(target))
            delta = pts - self.state.get_points_to(node)
            if not delta.is_empty():
                node_scope = node.var.scope if isinstance(node, NormalNode) else scope
                self.state._worklist.add((node_scope, node, delta))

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
