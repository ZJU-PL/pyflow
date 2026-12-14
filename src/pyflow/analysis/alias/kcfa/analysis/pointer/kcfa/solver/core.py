"""Core constraint-based pointer analysis fixpoint solver."""

from __future__ import annotations

import ast
import logging
import random
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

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
    DictObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    ObjectFactory,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode, PointerFlowNode
from ..points_to_set import PointsToSet
from ..processor import Processor
from ..processor.calls.frame_channels import connect_awaitable_variable
from ..solver_interface import ISolverQuery
from ..stable_key import stable_token
from ..state import PointerAnalysisState
from ..unknown_tracker import UnknownKind, UnknownTracker
from ..variable import Variable, VariableFactory, VariableKind

from .modules import _SolverModulesMixin
from .query import SolverQuery
from ..propagators.base import PropagatorChain, build_default_propagators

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


class PointerSolver(_SolverModulesMixin):
    """Minimal k-CFA fixpoint kernel coordinating constraints, PFG, and semantic propagators."""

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
        facts = self.state.facts
        self._iteration = 0
        self._fixpoint_complete = False
        self._complete = False
        self._analyzed_functions = set()
        self._stats: Dict[str, int] = {"iterations": 0, "constraints_applied": 0}
        self._modules = set()
        self._module_objects = {}
        self._dispatched_class_factories = facts.get_or_create_set(
            "solver.dispatched_class_factories",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_original_bases = facts.get_or_create_map(
            "solver.class_original_bases",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_namespaces = facts.get_or_create_map(
            "solver.class_namespaces",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_name_variables = facts.get_or_create_map(
            "solver.class_name_variables",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._class_object_variables = facts.get_or_create_map(
            "solver.class_object_variables",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._installed_class_variant_hooks = facts.get_or_create_set(
            "solver.installed_class_variant_hooks",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._installed_class_owner_hooks = facts.get_or_create_set(
            "solver.installed_class_owner_hooks",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._published_type_new = facts.get_or_create_set(
            "solver.published_type_new",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._scheduled_optional_calls = facts.get_or_create_set(
            "solver.scheduled_optional_calls",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._dead_guarded_vars = set()
        self._guard_target_sources: Dict[Ctx[Any], Ctx[Any]] = facts.get_or_create_map(
            "solver.guard_target_sources",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._installed_slot_descriptors = facts.get_or_create_set("installed_slot_descriptors")
        self._dynamic_type_irs: Dict[Any, IRClass] = facts.get_or_create_map(
            "solver.dynamic_type_irs",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._dynamic_type_classes: Dict[Tuple[Any, ...], ClassObject] = facts.get_or_create_map(
            "solver.dynamic_type_classes",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._expanded_dynamic_code = facts.get_or_create_set(
            "solver.expanded_dynamic_code",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._compiled_code_sources: Dict[AbstractObject, Ctx[Any]] = facts.get_or_create_map(
            "solver.compiled_code_sources",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._sys_modules_watched: Set[Tuple[Any, ...]] = facts.get_or_create_set(
            "solver.sys_modules_watched",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._pending_sys_modules_subs: List[Tuple[Any, ...]] = []
        self._widened_points_to_nodes = facts.get_or_create_set(
            "solver.widened_points_to_nodes",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._enum_members_installed = facts.get_or_create_set("enum_members_installed")
        self._enum_bound_classes = facts.get_or_create_set("enum_bound_classes")
        self._opaque_isinstance_classes = facts.get_or_create_set(
            "solver.opaque_isinstance_classes",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._enum_member_names = facts.get_or_create_multimap("enum_member_names")
        self._dataclass_field_names = facts.get_or_create_multimap("dataclass_field_names")
        facts.get_or_create_map("class_hierarchy_bases")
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
        self._post_fixpoint_checks: list = []
        self._fallback_rules: Dict[int, list] = defaultdict(list)
        self._scheduled_fallbacks: Set[Tuple[int, Any]] = set()
        self._flushed_fallbacks: Set[Tuple[int, Any]] = set()
        self._attr_base_names_cache: Dict[str, Set[str]] = {}
        self._attr_base_cursors: Dict[Any, int] = {LoadConstraint: 0, AttrReadConstraint: 0}
        self._unresolved_calls: Set[Tuple[Any, Any]] = set()
        self._call_index_cursor: int = 0
        self._resolved_callable_sites: Set[str] = set()
        self._unresolved_subscripts: Set[Tuple[Any, Any]] = set()
        self._subscript_index_cursor: int = 0
        self._dead_derived_by_source: Dict[Any, Set[Tuple[Any, Any]]] = defaultdict(set)
        self._dead_derived_attr_cursor: int = 0
        self._dead_derived_copy_cursor: int = 0
        self._dead_derived_def_cursor: int = 0
        self._init_propagators()

    def _init_propagators(self) -> None:
        if isinstance(self.processor, PropagatorChain):
            self._custom_processor = False
            self._kernel_chain = self.processor
        else:
            self._custom_processor = True
            self._kernel_chain = build_default_propagators(
                index_sensitive=self.config.index_sensitive
            )
        self._kernel_chain.attach(self)
        self.attributes = self._kernel_chain.attributes
        self.classes = self._kernel_chain.classes
        self.containers = self._kernel_chain.containers
        self.calls = self._kernel_chain.calls
        self.dynamic = self._kernel_chain.dynamic

    # Thin compatibility delegates for tests/internal cross-calls.
    def _apply_alloc(self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"):
        return self.dynamic._apply_alloc(scope, context, c)

    def _apply_load(self, scope: "Scope", variable: "Ctx", c: "LoadConstraint", pts: "PointsToSet"):
        return self.attributes._apply_load(scope, variable, c, pts)

    def _apply_store(
        self, scope: "Scope", variable: "Ctx", c: "StoreConstraint", pts: "PointsToSet"
    ):
        return self.attributes._apply_store(scope, variable, c, pts)

    def _apply_call(
        self,
        scope: "Scope",
        variable: "Ctx",
        c: "CallConstraint",
        pts: "PointsToSet",
        *,
        allow_empty_guard_args: bool = False,
    ) -> bool:
        return self.calls._apply_call(
            scope, variable, c, pts, allow_empty_guard_args=allow_empty_guard_args
        )

    def _apply_guard_narrow(self, scope, context, c):
        return self.dynamic._apply_guard_narrow(scope, context, c)

    def _apply_inheritance(self, scope, variable, c, pts):
        return self.classes._apply_inheritance(scope, variable, c, pts)

    def _handle_builtin_call(self, scope, context, call, callee_obj):
        return self.calls._handle_builtin_call(scope, context, call, callee_obj)

    def _handle_native_call(self, scope, context, call, native_obj):
        return self.calls._handle_native_call(scope, context, call, native_obj)

    def _handle_class_instantiation(self, scope, context, call, class_obj):
        return self.classes._handle_class_instantiation(scope, context, call, class_obj)

    def _handle_dynamic_type_call(self, scope, context, call, *, metaclass_obj=None):
        return self.dynamic._handle_dynamic_type_call(
            scope, context, call, metaclass_obj=metaclass_obj
        )

    def _install_optional_object_method_call(self, *args, **kwargs):
        return self.classes._install_optional_object_method_call(*args, **kwargs)

    def _schedule_optional_call(self, *args, **kwargs):
        return self.classes._schedule_optional_call(*args, **kwargs)

    def _is_enum_class(self, *args, **kwargs):
        return self.classes._is_enum_class(*args, **kwargs)

    def _is_dataclass_class(self, *args, **kwargs):
        return self.classes._is_dataclass_class(*args, **kwargs)

    def _is_namedtuple_class(self, *args, **kwargs):
        return self.classes._is_namedtuple_class(*args, **kwargs)

    def _dataclass_field_specs(self, *args, **kwargs):
        return self.classes._dataclass_field_specs(*args, **kwargs)

    def _enum_class_defines_new(self, *args, **kwargs):
        return self.classes._enum_class_defines_new(*args, **kwargs)

    def _install_enum_members(self, *args, **kwargs):
        return self.classes._install_enum_members(*args, **kwargs)

    def _subscribe_sys_modules(self, *args, **kwargs):
        return self.dynamic._subscribe_sys_modules(*args, **kwargs)

    def _flush_pending_sys_modules(self, *args, **kwargs):
        return self.dynamic._flush_pending_sys_modules(*args, **kwargs)

    def register_post_fixpoint_check(self, check) -> None:
        self._post_fixpoint_checks.append(check)

    def schedule_fallback(
        self,
        key: Any,
        callback: Callable[[], bool],
        *,
        stratum: int = 1,
    ) -> bool:
        """Register a stratified default/fallback callback executed once per key."""
        full_key = (stratum, key)
        if full_key in self._scheduled_fallbacks or full_key in self._flushed_fallbacks:
            return False
        self._scheduled_fallbacks.add(full_key)
        self._fallback_rules[stratum].append((key, callback))
        return True

    def _flush_fallback_strata(self) -> bool:
        for stratum in sorted(self._fallback_rules):
            pending = self._fallback_rules.pop(stratum, None)
            if not pending:
                continue
            progressed = False
            for key, callback in pending:
                full_key = (stratum, key)
                self._scheduled_fallbacks.discard(full_key)
                if full_key in self._flushed_fallbacks:
                    continue
                self._flushed_fallbacks.add(full_key)
                if callback():
                    progressed = True
            if (
                progressed
                or not self.state._worklist.empty()
                or self.state._static_constraints
                or self.state._pending_call_activations
                or self.state.dependencies.has_pending()
            ):
                return True
        return False

    def record_empty_subscript(self, scope: "Scope", constraint: "Constraint") -> None:
        def flush_empty_subscript() -> bool:
            if (scope, constraint) in self._summarized_constraints:
                return False
            index = self.state.get_variable(scope, scope.context, constraint.index)
            if not self.state.get_points_to(index).is_empty():
                return False
            if isinstance(constraint, LoadSubscrConstraint):
                # Emulate unresolved subscript load through ContainerProcessor
                # once normal work drains so resolved indices stay precise.
                self.add_constraint(
                    scope,
                    scope.context,
                    LoadConstraint(constraint.base, elem(), constraint.target),
                )
                return True
            if isinstance(constraint, StoreSubscrConstraint):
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
                return True
            return False

        self.schedule_fallback(
            ("empty-subscript", scope, constraint), flush_empty_subscript, stratum=1
        )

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
        if self._custom_processor:
            handled = bool(self.processor.handle_new_constraint(self, scope, constraint))
        else:
            handled = self.processor.dispatch_new_constraint(self, scope, context, constraint)
        if handled:
            return
        if isinstance(constraint, (CopyConstraint, GuardNarrowConstraint, AllocConstraint)):
            self.state._static_constraints.append((scope, context, constraint))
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
        elif self._custom_processor:
            self._kernel_chain.dispatch_new_constraint(self, scope, context, constraint)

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
            and not self.state._pending_call_activations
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
        on_done = getattr(self.processor, "on_fixpoint_complete", None)
        if callable(on_done):
            on_done(self)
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

    def _record_callable_site_if_resolved(
        self, scope: "Scope", constraint: "CallConstraint", pts: "PointsToSet"
    ) -> None:
        if pts.is_empty() or constraint.callee.name.startswith(("$call@", "$metaclass_call@")):
            return
        arena = self.state.arena
        target_mask = arena.callable_target_mask
        if not target_mask:
            return
        pts_arena = pts.arena
        mask = target_mask if pts_arena is arena else pts_arena.callable_target_mask
        if (pts.objs_mask | pts.classmethods_mask | pts.instancemethods_mask) & mask:
            self._resolved_callable_sites.add(str(constraint.call_site))

    def _track_unresolved_call(self, scope: "Scope", constraint: "CallConstraint") -> None:
        if (scope, constraint) in self._summarized_constraints:
            return
        if constraint.callee.name.startswith(_INTERNAL_CALL_PREFIXES):
            return
        self._unresolved_calls.add((scope, constraint))

    def _mark_call_resolved(
        self, scope: "Scope", constraint: "CallConstraint", pts: "PointsToSet"
    ) -> None:
        self._unresolved_calls.discard((scope, constraint))
        self._record_callable_site_if_resolved(scope, constraint, pts)

    def _sync_call_index(self) -> None:
        items = self.state.constraints._by_type.get(CallConstraint, ())
        total = len(items)
        if self._call_index_cursor >= total:
            return
        for sc, c in items[self._call_index_cursor :]:
            if (sc, c) in self._summarized_constraints:
                continue
            callee = self.state.get_variable(sc, sc.context, c.callee)
            pts = self.state.get_points_to(callee)
            if not pts.is_empty():
                self._mark_call_resolved(sc, c, pts)
            else:
                self._track_unresolved_call(sc, c)
        self._call_index_cursor = total

    def _track_unresolved_subscript(
        self, scope: "Scope", constraint: "LoadSubscrConstraint"
    ) -> None:
        if (scope, constraint) not in self._summarized_constraints:
            self._unresolved_subscripts.add((scope, constraint))

    def _mark_subscript_resolved(self, scope: "Scope", constraint: "LoadSubscrConstraint") -> None:
        self._unresolved_subscripts.discard((scope, constraint))

    def _sync_subscript_index(self) -> None:
        items = self.state.constraints._by_type.get(LoadSubscrConstraint, ())
        total = len(items)
        if self._subscript_index_cursor >= total:
            return
        for sc, c in items[self._subscript_index_cursor :]:
            if (sc, c) in self._summarized_constraints:
                continue
            index_ctx = self.state.get_variable(sc, sc.context, c.index)
            if self.state.get_points_to(index_ctx).is_empty():
                self._unresolved_subscripts.add((sc, c))
            else:
                self._unresolved_subscripts.discard((sc, c))
        self._subscript_index_cursor = total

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
        """Incrementally map each attribute-load target name to loaded base names."""
        by_type = self.state.constraints._by_type
        for cls in (LoadConstraint, AttrReadConstraint):
            items = by_type.get(cls, ())
            start = self._attr_base_cursors[cls]
            if start < len(items):
                cache = self._attr_base_names_cache
                for _scope, constraint in items[start:]:
                    target = getattr(constraint, "target", None)
                    base = getattr(constraint, "base", None)
                    if target is None or base is None:
                        continue
                    cache.setdefault(target.name, set()).add(base.name)
                self._attr_base_cursors[cls] = len(items)
        return self._attr_base_names_cache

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
        self, constraints: Optional[Any] = None
    ) -> Set[Tuple["Scope", "Variable"]]:
        """Incrementally index variables populated by one-step attribute/copy from dead vars."""
        dead_vars = self._dead_guarded_vars
        if not dead_vars:
            return set()
        get_var = self.state.get_variable
        by_type = self.state.constraints._by_type
        derived_by_source = self._dead_derived_by_source

        attr_reads = by_type.get(AttrReadConstraint, ())
        if self._dead_derived_attr_cursor < len(attr_reads):
            for sc, c in attr_reads[self._dead_derived_attr_cursor :]:
                derived_by_source[get_var(sc, sc.context, c.base)].add((sc, c.target))
            self._dead_derived_attr_cursor = len(attr_reads)

        copy_constraints = by_type.get(CopyConstraint, ())
        if self._dead_derived_copy_cursor < len(copy_constraints):
            for sc, c in copy_constraints[self._dead_derived_copy_cursor :]:
                derived_by_source[get_var(sc, sc.context, c.source)].add((sc, c.target))
            self._dead_derived_copy_cursor = len(copy_constraints)

        defs = self.state._constraint_definitions
        if self._dead_derived_def_cursor < len(defs):
            for sc, _ctx, c in defs[self._dead_derived_def_cursor :]:
                if isinstance(c, CopyConstraint):
                    derived_by_source[get_var(sc, sc.context, c.source)].add((sc, c.target))
            self._dead_derived_def_cursor = len(defs)

        derived: Set[Tuple[Scope, Variable]] = set()
        for dead_v in dead_vars:
            targets = derived_by_source.get(dead_v)
            if targets:
                derived.update(targets)
        return derived

    def _is_guard_pruned_callee(
        self, scope: "Scope", constraint: "CallConstraint", callee: Ctx[Any]
    ) -> bool:
        """Return True when ``callee`` stems from a branch guard proven false in ``scope``."""
        if not self._dead_guarded_vars:
            return False
        if callee in self._dead_guarded_vars:
            return True
        return (scope, constraint.callee) in self._dead_guarded_derived_targets()

    def _record_empty_callees(self) -> None:
        """Make unresolved calls fail-visible after the points-to fixpoint."""
        self._sync_call_index()
        if not self._unresolved_calls:
            return
        still_empty = []
        for scope, constraint in tuple(self._unresolved_calls):
            if (scope, constraint) in self._summarized_constraints:
                self._unresolved_calls.discard((scope, constraint))
                continue
            callee = self.state.get_variable(scope, scope.context, constraint.callee)
            pts = self.state.get_points_to(callee)
            if not pts.is_empty():
                self._mark_call_resolved(scope, constraint, pts)
            else:
                still_empty.append((scope, constraint, callee))
        if not still_empty:
            return
        super_names = self._super_bound_variable_names()
        attribute_bases = self._attribute_base_names() if super_names else {}
        dead_guarded_vars = self._dead_guarded_vars
        dead_derived_targets = self._dead_guarded_derived_targets() if dead_guarded_vars else set()
        callable_sites = self._resolved_callable_sites
        seen = set()
        for scope, constraint, callee in still_empty:
            if constraint.callee.name.startswith(("$call@", "$metaclass_call@")) and (
                str(constraint.call_site) in callable_sites
            ):
                continue
            if super_names and self._is_super_attribute_probe(
                constraint, super_names, attribute_bases
            ):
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
        """Make subscripts with no resolvable index fail-visible incrementally."""
        self._sync_subscript_index()
        if not self._unresolved_subscripts:
            return
        for scope, constraint in tuple(self._unresolved_subscripts):
            if (scope, constraint) in self._summarized_constraints:
                self._unresolved_subscripts.discard((scope, constraint))
                continue
            index = self.state.get_variable(scope, scope.context, constraint.index)
            if not self.state.get_points_to(index).is_empty():
                self._unresolved_subscripts.discard((scope, constraint))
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
            or self.state._pending_call_activations
            or self.state.dependencies.has_pending()
        )
        if not has_work and self._iteration < self.config.max_iterations:
            if self._flush_fallback_strata():
                has_work = (
                    not self.state._worklist.empty()
                    or bool(self.state._static_constraints)
                    or bool(self.state._pending_call_activations)
                    or self.state.dependencies.has_pending()
                )
        if has_work and self._iteration < self.config.max_iterations:
            pfg = self.state.pointer_flow_graph
            if (
                self.config.enable_cycle_elimination
                and not self.state._static_constraints
                and not self.state._pending_call_activations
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
            if self.state._pending_call_activations:
                available.append("activation")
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
            if selected == "activation":
                scope, callee_ctx, call_c, init_pts = self.state.pop_pending_call_activation()
                self._apply_call(scope, callee_ctx, call_c, init_pts)
                return self.state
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
        if self.processor.handle_constraint(self, variable, scope, constraint, diff):
            return True
        if self._custom_processor:
            return self._kernel_chain.handle_constraint(self, variable, scope, constraint, diff)
        return False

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
