"""Core model/types for constraint-based call graph analysis.

The analysis tracks sets of `AbstractValue` objects in environments and heap-
like maps. The solver computes a fixpoint over these sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Dict,
    FrozenSet,
    List,
    Literal,
    Mapping,
    Optional,
    Set,
    Tuple,
    TypeAlias,
)

from pyflow.ir.canonical import ClassMetadata, FuncMetadata, IRScopeGraph, ScopeLexicalInfo

if TYPE_CHECKING:
    from pyflow.frontend.canonical import CanonicalLoweringSession

FUNC_KIND = "func"
CLASS_KIND = "class"
INSTANCE_KIND = "instance"
MODULE_KIND = "module"
CONTAINER_KIND = "container"
PARTIAL_KIND = "partial"
BOUND_METHOD_KIND = "bound_method"
BOUND_CLASS_METHOD_KIND = "bound_class_method"
COROUTINE_KIND = "coroutine"
GENERATOR_KIND = "generator"
STRING_KIND = "string"
BOOL_KIND = "bool"
NONE_KIND = "none"
UNKNOWN_KIND = "unknown"

ContextKey: TypeAlias = Tuple[str, ...]
GLOBAL_CONTEXT: ContextKey = ("<global>",)


@dataclass(frozen=True, slots=True)
class AbstractValue:
    """Single abstract atom flowing through constraints."""

    kind: str
    name: str
    # Definition context for closures allocated while evaluating decorators.
    closure_context: Optional[ContextKey] = None


UNKNOWN_VALUE = AbstractValue(UNKNOWN_KIND, "<unknown>")
NONE_VALUE = AbstractValue(NONE_KIND, "None")
BOOL_VALUE = AbstractValue(BOOL_KIND, "bool")


@dataclass(frozen=True)
class AnalysisOptions:
    """Behavioral knobs for precision/runtime tradeoffs and diagnostics."""

    context_sensitive: bool = False
    context_depth: int = 1
    fixpoint_max_iterations: Optional[int] = None
    default_fixpoint_iteration_budget: int = 50000
    warn_on_fixpoint_truncation: bool = True
    allocation_site_sensitive_instances: bool = False
    use_type_hints: bool = True
    use_typeinfo_facts: bool = True
    refine_type_guards: bool = True
    allow_fixture_graph_loading: bool = True
    max_values_per_binding: int = 128
    max_concrete_string_length: int = 256
    max_contexts_per_scope: int = 64
    requeue_policy: Literal["fifo", "priority"] = "priority"
    emit_solver_stats: bool = False
    strict_precision_mode: bool = False
    semi_naive_presolve: bool = True
    skip_stdlib_modules: bool = True
    skip_external_modules: bool = False
    follow_imports: bool = True
    analyze_reachable_only: bool = False
    seed_entry_file_scopes: bool = False
    fixpoint_max_seconds: Optional[float] = 60.0

    def __post_init__(self) -> None:
        if self.fixpoint_max_seconds is not None and (
            not math.isfinite(self.fixpoint_max_seconds) or self.fixpoint_max_seconds < 0
        ):
            raise ValueError("fixpoint_max_seconds must be finite and non-negative, or None")


@dataclass
class SolverStats:
    """Fixpoint/scheduling telemetry for diagnostics and tuning."""

    iterations: int = 0
    iteration_budget: int = 0
    states_analyzed: int = 0
    states_requeued: int = 0
    max_queue_size: int = 0
    bindings_capped: int = 0
    contexts_capped: int = 0
    dynamic_summary_edges: int = 0
    closure_context_fallbacks: int = 0
    semi_naive_constraints: int = 0
    semi_naive_facts: int = 0
    semi_naive_edges: int = 0


@dataclass
class ModuleInfo:
    """Loaded module lowering session, IR graph, and optional filesystem path."""

    name: str
    session: CanonicalLoweringSession
    graph: IRScopeGraph
    path: Optional[str]
    imported_modules: Tuple[str, ...] = ()


@dataclass
class ClassInfo:
    """Collected class metadata used for attribute/method resolution."""

    qualname: str
    module: str
    ir_qualname: str
    lexical: ScopeLexicalInfo
    class_meta: ClassMetadata
    parent_scope: Optional[str]
    global_names: set[str]
    nonlocal_names: set[str]
    closure_vars: set[str]
    bases_raw: List[str]
    metaclass_raw: Optional[str]
    bases: List[str]
    metaclass: Optional[str]
    methods: Dict[str, str]
    static_methods: Set[str]
    class_methods: Set[str]


@dataclass
class FunctionInfo:
    """Collected function/lambda metadata from symbol collection."""

    qualname: str
    module: str
    ir_qualname: str
    lexical: ScopeLexicalInfo
    func_meta: FuncMetadata
    posonly_params: List[str]
    pos_or_kw_params: List[str]
    kwonly_params: List[str]
    params: List[str]
    vararg: Optional[str]
    kwarg: Optional[str]
    is_method: bool
    is_staticmethod: bool
    is_classmethod: bool
    owner_class: Optional[str]
    global_names: set[str]
    nonlocal_names: set[str]
    parent_scope: Optional[str]
    closure_vars: set[str]
    param_annotations: Dict[str, str]
    return_annotation: Optional[str]
    is_async: bool
    is_generator: bool
    is_lambda: bool = False
    is_stub_body: bool = False


@dataclass
class ScopeInfo:
    """Executable scope view backed by canonical ``IRScopeGraph``."""

    name: str
    module: str
    ir_qualname: str
    graph: Optional[IRScopeGraph]
    posonly_params: List[str]
    pos_or_kw_params: List[str]
    kwonly_params: List[str]
    params: List[str]
    vararg: Optional[str]
    kwarg: Optional[str]
    method_self_param: Optional[str]
    method_cls_param: Optional[str]
    global_names: set[str]
    nonlocal_names: set[str]
    parent_scope: Optional[str]
    closure_vars: set[str]
    param_annotations: Dict[str, str]
    class_owner: Optional[str]
    is_async: bool
    is_generator: bool
    is_stub_body: bool = False
    positional_params: Tuple[str, ...] = ()
    pos_or_kw_set: FrozenSet[str] = frozenset()
    kwonly_set: FrozenSet[str] = frozenset()
    posonly_set: FrozenSet[str] = frozenset()
    referenced_names: Optional[FrozenSet[str]] = None
    referenced_names_computed: bool = True

    def __post_init__(self) -> None:
        if not self.positional_params and (self.posonly_params or self.pos_or_kw_params):
            self.positional_params = (*self.posonly_params, *self.pos_or_kw_params)
        if not self.pos_or_kw_set and self.pos_or_kw_params:
            self.pos_or_kw_set = frozenset(self.pos_or_kw_params)
        if not self.kwonly_set and self.kwonly_params:
            self.kwonly_set = frozenset(self.kwonly_params)
        if not self.posonly_set and self.posonly_params:
            self.posonly_set = frozenset(self.posonly_params)


@dataclass(frozen=True, slots=True)
class CallSpec:
    """AST-free call-site descriptor produced by canonical IR evaluation or protocols."""

    lineno: int = -1
    col_offset: int = -1
    end_lineno: int = -1
    end_col_offset: int = -1
    site_id: Optional[int] = None
    callee_name: Optional[str] = None
    receiver_values: Tuple[AbstractValue, ...] = ()
    receiver_root: Optional[str] = None
    subscript_root: Optional[str] = None
    attr_receiver_root: Optional[str] = None
    first_arg_annotation_text: Optional[str] = None
    is_decorator_call: bool = False
    is_optional: bool = False
    is_synthetic: bool = False
    arg_values: Tuple[Set[AbstractValue], ...] = ()
    star_arg_values: Tuple[Set[AbstractValue], ...] = ()
    kwarg_values: Optional[Mapping[str, Set[AbstractValue]]] = None
    dynamic_kwarg_values: Optional[Set[AbstractValue]] = None


@dataclass
class ScopeResult:
    """Per-scope fixpoint delta returned by `_analyze_scope`."""

    callees: Set[str]
    returns: Set[AbstractValue]
    input_changed_scope_contexts: Set[Tuple[str, ContextKey]]
    module_binding_changed: bool
    changed_instance_fields: Set[Tuple[str, str]]
    changed_class_fields: Set[Tuple[str, str]]
    changed_container_keys: Set[Tuple[str, str]]
    nonlocal_binding_changed: bool
    singledispatch_changed: bool
    flow_binding_changed: bool


@dataclass(frozen=True, slots=True)
class ConstraintCallSite:
    """Source-level call site with context and stable per-scope ordinal."""

    caller_scope: str
    caller_context: ContextKey
    line: int
    column: int
    ordinal: int
    source_path: Optional[str] = None
    is_module_scope: bool = False
    end_line: int = -1
    end_column: int = -1


CallSiteEdgeIndex: TypeAlias = Mapping[ConstraintCallSite, FrozenSet[str]]


def make_value(kind: str, name: str) -> AbstractValue:
    return AbstractValue(kind, name)


def make_func(name: str, closure_context: Optional[ContextKey] = None) -> AbstractValue:
    return AbstractValue(FUNC_KIND, name, closure_context)


def make_class(name: str) -> AbstractValue:
    return make_value(CLASS_KIND, name)


INSTANCE_ALLOC_SEPARATOR = "##"


def make_instance(name: str, allocation_site: Optional[str] = None) -> AbstractValue:
    """Create an instance abstract value (optionally allocation-site-sensitive)."""
    if allocation_site:
        return make_value(INSTANCE_KIND, f"{name}{INSTANCE_ALLOC_SEPARATOR}{allocation_site}")
    return make_value(INSTANCE_KIND, name)


def parse_instance_name(name: str) -> Tuple[str, Optional[str]]:
    """Split encoded instance name into `(class_name, allocation_site)`."""
    class_name, separator, allocation_site = name.partition(INSTANCE_ALLOC_SEPARATOR)
    if not separator:
        return name, None
    return class_name, allocation_site or None


def instance_class_name(value: AbstractValue) -> str:
    """Return the class component for an instance abstract value."""
    name = value.name
    idx = name.find(INSTANCE_ALLOC_SEPARATOR)
    if idx < 0:
        return name
    return name[:idx]


def make_module(name: str) -> AbstractValue:
    return make_value(MODULE_KIND, name)


def make_container(name: str) -> AbstractValue:
    return make_value(CONTAINER_KIND, name)


def make_partial(kind: str, name: str) -> AbstractValue:
    return make_value(PARTIAL_KIND, f"{kind}|{name}")


def parse_partial(value: AbstractValue) -> Tuple[str, str]:
    kind, _sep, name = value.name.partition("|")
    return kind, name


def make_string(name: str) -> AbstractValue:
    return make_value(STRING_KIND, name)


def make_coroutine(name: str) -> AbstractValue:
    return make_value(COROUTINE_KIND, name)


def make_generator(name: str) -> AbstractValue:
    return make_value(GENERATOR_KIND, name)


def make_none() -> AbstractValue:
    return NONE_VALUE


def make_bound_method(method_qualname: str, receiver_class: str) -> AbstractValue:
    return make_value(BOUND_METHOD_KIND, f"{method_qualname}|{receiver_class}")


def parse_bound_method(value: AbstractValue) -> Tuple[str, str]:
    method, receiver_class = value.name.split("|", 1)
    return method, receiver_class


def make_bound_class_method(method_qualname: str, receiver_class: str) -> AbstractValue:
    return make_value(BOUND_CLASS_METHOD_KIND, f"{method_qualname}|{receiver_class}")


def parse_bound_class_method(value: AbstractValue) -> Tuple[str, str]:
    method, receiver_class = value.name.split("|", 1)
    return method, receiver_class


def copy_env(env: Mapping[str, Set[AbstractValue]]) -> Dict[str, Set[AbstractValue]]:
    """Shallow-copy environment where each symbol set is cloned."""
    return {name: set(values) for name, values in env.items()}


def join_envs(
    left: Mapping[str, Set[AbstractValue]], right: Mapping[str, Set[AbstractValue]]
) -> Dict[str, Set[AbstractValue]]:
    """Pointwise union join of two environments."""
    out: Dict[str, Set[AbstractValue]] = {name: set(values) for name, values in left.items()}
    for name, values in right.items():
        existing = out.get(name)
        if existing is None:
            out[name] = set(values)
        else:
            existing.update(values)
    return out
