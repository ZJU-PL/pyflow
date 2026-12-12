"""Analysis state for pointer analysis.

This module defines the state maintained during pointer analysis including
the environment (variable points-to sets) and heap (object field points-to sets).
"""

from calendar import c
import ast
from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Tuple,
    Set,
    Optional,
    Iterable,
    Any,
    List,
    TYPE_CHECKING,
    Union,
    Deque,
)
from collections import defaultdict, deque
from itertools import product
from queue import Queue
import random

from pyflow.analysis.alias.kcfa.utils.common import Box
from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRClass,
    IRFunc,
    IRImport,
    IRModule,
    IRStatement,
)
from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph, CallEdge
from .object import *
from .variable import VariableFactory, VariableKind, FieldAccess, Variable
from .context import CallSite, Ctx, AbstractContext, Scope
from .constraints import ConstraintManager, Constraint, InheritanceConstraint, AllocConstraint
from .heap_model import HeapModel, Field, FieldKind, attr, dynamic_attr, elem_only, key
from .pointer_flow_graph import (
    PointerFlowGraph,
    NormalNode,
    SelectorNode,
    PointerFlowEdge,
    PointerFlowNode,
    PointerFlowKind,
)
from .points_to_set import AnalysisArena, PointsToSet
from .dependency import DependencyManager
from .type_ref import (
    ClassConstructionKind,
    ClassConstructionState,
    ClassVariant,
    InvalidClassVariant,
    TypeRef,
    TypeRefKind,
)

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager

__all__ = ["PointerAnalysisState"]


_DYNAMIC_ATTR_FIELD = dynamic_attr()
_PROTOCOL_HOOK_FIELDS = frozenset(
    {
        attr("__getattribute__"),
        attr("__getattr__"),
        attr("__setattr__"),
        attr("__delattr__"),
        attr("__get__"),
        attr("__set__"),
        attr("__delete__"),
    }
)
_EMPTY_BUILTIN_METHODS: FrozenSet[str] = frozenset()
_BUILTIN_METHODS_BY_TYPE: Dict[str, FrozenSet[str]] = {
    "list": frozenset(
        {
            "append",
            "extend",
            "insert",
            "remove",
            "pop",
            "clear",
            "index",
            "count",
            "sort",
            "reverse",
            "copy",
            "__getitem__",
            "__setitem__",
            "__delitem__",
            "__iter__",
            "__len__",
            "__add__",
            "__mul__",
            "__iadd__",
            "__imul__",
        }
    ),
    "dict": frozenset(
        {
            "get",
            "pop",
            "popitem",
            "clear",
            "update",
            "setdefault",
            "fromkeys",
            "keys",
            "values",
            "items",
            "copy",
            "__getitem__",
            "__setitem__",
            "__delitem__",
            "__iter__",
            "__len__",
            "__contains__",
            "__or__",
            "__ior__",
        }
    ),
    "set": frozenset(
        {
            "add",
            "remove",
            "discard",
            "pop",
            "clear",
            "copy",
            "union",
            "intersection",
            "difference",
            "symmetric_difference",
            "update",
            "intersection_update",
            "difference_update",
            "symmetric_difference_update",
            "__iter__",
            "__len__",
            "__contains__",
            "__and__",
            "__sub__",
            "__xor__",
            "__or__",
            "__iand__",
            "__isub__",
            "__ixor__",
            "__ior__",
        }
    ),
    "tuple": frozenset(
        {
            "count",
            "index",
            "__getitem__",
            "__iter__",
            "__len__",
            "__add__",
            "__mul__",
        }
    ),
    "file": frozenset(
        {
            "read",
            "readline",
            "readlines",
            "write",
            "writelines",
            "close",
            "flush",
            "seek",
            "tell",
            "truncate",
            "isatty",
            "fileno",
            "readable",
            "writable",
            "seekable",
            "reconfigure",
            "detach",
            "__enter__",
            "__exit__",
            "__iter__",
            "__next__",
        }
    ),
    "generator": frozenset(
        {
            "send",
            "throw",
            "close",
            "__next__",
            "__iter__",
        }
    ),
    "async_generator": frozenset(
        {
            "asend",
            "athrow",
            "aclose",
            "__aiter__",
            "__anext__",
        }
    ),
    "int": frozenset(
        {
            "__add__",
            "__sub__",
            "__mul__",
            "__truediv__",
            "__floordiv__",
            "__mod__",
            "__pow__",
            "__and__",
            "__or__",
            "__xor__",
            "__lshift__",
            "__rshift__",
            "__neg__",
            "__pos__",
            "__invert__",
            "__abs__",
            "__index__",
            "__int__",
            "__hash__",
            "__bool__",
            "__str__",
            "__repr__",
        }
    ),
    "float": frozenset(
        {
            "__add__",
            "__sub__",
            "__mul__",
            "__truediv__",
            "__floordiv__",
            "__mod__",
            "__pow__",
            "__neg__",
            "__pos__",
            "__abs__",
            "__float__",
            "__hash__",
            "__bool__",
            "__str__",
            "__repr__",
        }
    ),
    "bool": frozenset(
        {
            "__add__",
            "__sub__",
            "__mul__",
            "__truediv__",
            "__floordiv__",
            "__mod__",
            "__and__",
            "__or__",
            "__xor__",
            "__lshift__",
            "__rshift__",
            "__neg__",
            "__pos__",
            "__invert__",
            "__abs__",
            "__int__",
            "__index__",
            "__hash__",
            "__bool__",
            "__str__",
            "__repr__",
        }
    ),
    "str": frozenset(
        {
            "upper",
            "lower",
            "strip",
            "lstrip",
            "rstrip",
            "casefold",
            "capitalize",
            "title",
            "swapcase",
            "split",
            "rsplit",
            "splitlines",
            "partition",
            "rpartition",
            "join",
            "replace",
            "removeprefix",
            "removesuffix",
            "startswith",
            "endswith",
            "find",
            "rfind",
            "index",
            "rindex",
            "count",
            "format",
            "format_map",
            "encode",
            "decode",
            "zfill",
            "center",
            "ljust",
            "rjust",
            "expandtabs",
            "isdigit",
            "isalpha",
            "isalnum",
            "isspace",
            "isidentifier",
            "islower",
            "isupper",
            "isnumeric",
            "isdecimal",
            "__getitem__",
            "__iter__",
            "__len__",
            "__contains__",
            "__add__",
            "__mul__",
            "__mod__",
            "__str__",
            "__repr__",
        }
    ),
    "dict_keys": frozenset(
        {
            "__iter__",
            "__len__",
            "__contains__",
            "__and__",
            "__sub__",
            "__xor__",
            "__or__",
        }
    ),
}
_BUILTIN_METHODS_BY_TYPE["bytes"] = _BUILTIN_METHODS_BY_TYPE["str"] | frozenset({"hex", "fromhex"})
_BUILTIN_METHODS_BY_TYPE["bytearray"] = (
    _BUILTIN_METHODS_BY_TYPE["list"] | _BUILTIN_METHODS_BY_TYPE["bytes"]
)
_BUILTIN_METHODS_BY_TYPE["memoryview"] = frozenset(
    {
        "tolist",
        "tobytes",
        "toreadonly",
        "cast",
        "hex",
        "release",
        "__getitem__",
        "__setitem__",
        "__iter__",
        "__len__",
        "__enter__",
        "__exit__",
    }
)
_BUILTIN_METHODS_BY_TYPE["frozenset"] = _BUILTIN_METHODS_BY_TYPE["set"] - frozenset(
    {
        "add",
        "remove",
        "discard",
        "pop",
        "clear",
        "update",
        "intersection_update",
        "difference_update",
        "symmetric_difference_update",
        "__ior__",
        "__iand__",
        "__isub__",
        "__ixor__",
    }
)


@dataclass(frozen=True)
class AttributePresence:
    """Abstract presence and value information for an object attribute."""

    may_exist: bool
    must_exist: bool
    points_to: PointsToSet


# TODO to be done
class PointerCallGraph(AbstractCallGraph[Ctx[CallSite], Scope]):
    """Call graph with a context-insensitive edge index for fast deduplication."""

    def __init__(self):
        super().__init__()
        self.plain_edges = set()

    def add_edge(self, edge: CallEdge[Ctx[IRStatement], Scope]):
        super().add_edge(edge)
        self.plain_edges.add((edge.callsite.content, edge.callee.stmt))

    def has_edge(self, edge: CallEdge[Ctx[IRStatement], Scope]):
        return (edge.callsite.content, edge.callee.stmt) in self.plain_edges

    def num_plain_edges(self):
        return len(self.plain_edges)


class Worklist:
    """Coalescing worklist with a configurable scheduling policy.

    Scheduling is deliberately configurable so tests can enforce the solver's
    semantic requirement that every fair order reaches the same fixed point.
    """

    items_list: Deque[Dict[str, Any]]
    items_dict: Dict[PointerFlowNode, Dict[str, Any]]  # Maps node to index in list

    def __init__(
        self,
        policy: str = "fifo",
        seed: int = 0,
        arena: Optional[AnalysisArena] = None,
    ):
        if policy not in ("fifo", "lifo", "random"):
            raise ValueError(f"unsupported worklist policy: {policy}")
        self.policy = policy
        self._random = random.Random(seed)
        self.arena = arena
        self.items_list = deque()
        self.items_dict = {}
        self._next_index = 0

    def add(self, content: Tuple[Scope, PointerFlowNode, PointsToSet]):
        scope, node, pts = content
        assert isinstance(node, PointerFlowNode), f"node must be a PFNode, but got {type(node)}"
        if isinstance(node, NormalNode):
            assert isinstance(node.var, Ctx), f"node.var must be a Ctx, but got {type(node.var)}"
        if self.arena is not None and pts.arena is not self.arena:
            pts = pts.rebase(self.arena)

        # Check if node already in worklist
        if node in self.items_dict:
            item = self.items_dict[node]
            # Merge points-to sets
            item[2].val = item[2].val.union(pts)
        else:
            # Add new item
            worklist_item: Tuple[Scope, PointerFlowNode, Box[PointsToSet]] = (scope, node, Box(pts))
            self.items_list.append(worklist_item)
            self.items_dict[node] = worklist_item

    def pop(self) -> Tuple[Scope, PointerFlowNode, PointsToSet]:
        if not self.items_list:
            raise IndexError("pop from empty worklist")

        if self.policy == "fifo":
            scope, node, pts = self.items_list.popleft()
        elif self.policy == "lifo":
            scope, node, pts = self.items_list.pop()
        else:
            index = self._random.randrange(len(self.items_list))
            self.items_list.rotate(-index)
            scope, node, pts = self.items_list.popleft()
            self.items_list.rotate(index)
        del self.items_dict[node]

        return scope, node, pts.val

    def empty(self) -> bool:
        return len(self.items_list) == 0

    def __len__(self) -> int:
        return len(self.items_list)


_MISSING_CACHE = object()


class PointerAnalysisState:
    """Unified analysis state container.

    Maintains the environment (variable points-to information), heap (object
    field points-to information), call graph, and constraint manager.
    """

    MAX_BASE_COMBINATIONS = 64

    def __init__(
        self,
        debug_monitor=None,
        *,
        worklist_policy: str = "fifo",
        worklist_seed: int = 0,
        arena: Optional[AnalysisArena] = None,
    ):
        """Initialize empty analysis state.

        Args:
            debug_monitor: Optional DebugMonitor instance for tracking
        """
        self.arena = arena if arena is not None else AnalysisArena()
        self._empty_pts = PointsToSet.empty(self.arena)
        from .type_universe import TypeUniverse

        self._builtin_base_name_cache: Dict[Any, Optional[str]] = {}
        self.types = TypeUniverse(self)
        self._env: Dict["Variable", PointsToSet] = {}
        self._heap = HeapModel()
        self._call_graph: "PointerCallGraph" = PointerCallGraph()
        self._constraints: ConstraintManager = ConstraintManager()
        self.dependencies = DependencyManager()
        self._call_edges = []  # List of CallEdge objects tracked during analysis
        self._pointer_flow_graph: PointerFlowGraph = PointerFlowGraph()
        self._field_accesses: Dict[Tuple["AbstractObject", "Field"], FieldAccess] = {}
        self._field_ctx_cache: Dict[Tuple["AbstractObject", "Field"], Ctx[FieldAccess]] = {}
        self._normal_nodes: Dict[Ctx[Any], NormalNode] = {}
        self._field_presence: Dict[Tuple["AbstractObject", "Field"], Tuple[bool, bool]] = {}
        self._dynamic_attr_written: Set["AbstractObject"] = set()
        self._pending_dynamic_attr_readers: Dict[
            "AbstractObject", List[Tuple["Scope", "AbstractContext", Ctx[Any]]]
        ] = defaultdict(list)
        self._dynamic_attr_wildcard_readers: Dict["AbstractObject", List[Ctx[Any]]] = defaultdict(
            list
        )
        self._named_attr_writers: Dict["AbstractObject", List[Ctx[FieldAccess]]] = defaultdict(list)
        self._named_attr_writer_seen: Set[Tuple["AbstractObject", Ctx[FieldAccess]]] = set()
        self._populated_protocol_fields: Set[Tuple["AbstractObject", "Field"]] = set()
        self._protocol_field_listeners: Dict[Tuple["AbstractObject", "Field"], List[Any]] = (
            defaultdict(list)
        )
        #: Literal containers whose key(i) cells mirror their generic elem()
        #: cells.  Constant-index loads can then skip the imprecise elem()
        #: fallback until a mutation introduces an elem-only value.
        self._precise_container_objects: Set["AbstractObject"] = set()
        self._precise_container_targets: Set["Ctx[Variable]"] = set()
        self._length_mutated_lists: Set["AbstractObject"] = set()
        self._sequence_copy_sources: Dict[
            "AbstractObject", Tuple["Scope", "AbstractContext", "Variable", "Variable"]
        ] = {}
        self._sequence_copy_indices: Dict["AbstractObject", Set[int]] = defaultdict(set)
        self._sequence_copy_wired: Set[Tuple["AbstractObject", "AbstractObject", int]] = set()
        self._sequence_copy_precise_wired: Set[Tuple["AbstractObject", "AbstractObject"]] = set()
        self._sequence_copy_elem_only_wired: Set["AbstractObject"] = set()
        self._module_globals_dicts: Dict["Scope", "AbstractObject"] = {}
        self._effective_base_sequences = defaultdict(set)
        self._class_variants = defaultdict(set)
        self._invalid_class_variants = defaultdict(set)
        self._class_inheritance_lookups = defaultdict(set)
        self._pending_class_bindings = defaultdict(list)
        self._class_slots = {}
        self._variable_factory: VariableFactory = VariableFactory()
        self._worklist: Worklist = Worklist(worklist_policy, worklist_seed, arena=self.arena)
        self._static_policy = worklist_policy
        self._static_random = random.Random(worklist_seed + 1)
        self._static_constraints: Deque[Tuple["Scope", "AbstractContext", "Constraint"]] = deque()
        self._constraint_definitions = []
        self._constraint_definition_set = set()
        self._constant_alloc_definitions: Dict[Tuple[Any, Any, str], Any] = {}
        self._ast_constant_assigns: Dict[Any, Dict[str, Any]] = {}
        self._internal_scope = {}
        self.obj_scope = {}
        self.class_hierarchy = None
        self._semantic_events = []
        self._escaped_objects = set()
        self._construction_inputs_sealed = False
        self._ssa_live_bindings: Dict[Tuple[Any, str], FrozenSet[Variable]] = {}
        self._dirty_env_keys: Optional[Set[Any]] = None
        self._dirty_field_access_keys: Optional[Set[Any]] = None
        self._dirty_field_presence_keys: Optional[Set[Any]] = None
        self._dirty_internal_scope_keys: Optional[Set[Any]] = None
        self._dirty_ssa_live_keys: Optional[Set[Any]] = None
        self._super_vars: Set[Any] = set()
        from .class_semantics import ClassSemantics

        self.classes = ClassSemantics(self)

        # Debug monitoring
        self._debug_monitor = debug_monitor

        # Note: scope_manager is set lazily when needed
        self._scope_manager = None

    def pop_static_constraint(self):
        """Pop a pending static constraint using the configured schedule."""
        if self._static_policy == "fifo":
            return self._static_constraints.popleft()
        if self._static_policy == "lifo":
            return self._static_constraints.pop()
        index = self._static_random.randrange(len(self._static_constraints))
        item = self._static_constraints[index]
        del self._static_constraints[index]
        return item

    def record_ssa_live_variables(
        self, ir_scope: Any, name: str, live_vars: Iterable[Variable]
    ) -> None:
        """Record final/live SSA variable versions for source-level queries."""
        key = (ir_scope, name)
        self._ssa_live_bindings[key] = frozenset(live_vars)
        if self._dirty_ssa_live_keys is not None:
            self._dirty_ssa_live_keys.add(key)

    def is_superseded_ssa_variable(self, ir_scope: Any, var: Any) -> bool:
        """Return True when ``var`` is a strongly-updated intermediate SSA version."""
        name = getattr(var, "name", None)
        if name is None or ir_scope is None:
            return False
        live = self._ssa_live_bindings.get((ir_scope, name))
        if live is None:
            return False
        return var not in live

    def mark_escaped(self, objects: Iterable["AbstractObject"]) -> None:
        self._escaped_objects.update(objects)

    def is_escaped(self, obj: "AbstractObject") -> bool:
        return obj in self._escaped_objects

    def mark_list_length_mutated(self, obj: "AbstractObject") -> None:
        """Record that ``obj`` had its length mutated, invalidating literal negative indexing."""
        if obj not in self._length_mutated_lists:
            self._length_mutated_lists.add(obj)
            self.dependencies.notify_growth(("list-length-mutated", obj))

    def is_list_length_mutated(self, obj: "AbstractObject") -> bool:
        return obj in self._length_mutated_lists

    @property
    def semantic_events(self):
        """Return the ordered semantic operations observed during solving."""
        return tuple(self._semantic_events)

    def record_semantic_event(self, event) -> None:
        """Record a load/store/call event for downstream semantic analyses."""
        self._semantic_events.append(event)

    @property
    def constraint_definitions(self):
        """Return every source constraint with its defining scope/context."""
        return tuple(self._constraint_definitions)

    def _index_constraint_definition(self, scope, context, constraint) -> None:
        if type(constraint) is AllocConstraint:
            stmt = getattr(constraint.alloc_site, "stmt", None)
            rval = stmt.get_rval() if hasattr(stmt, "get_rval") else None
            if isinstance(rval, ast.Constant):
                target_name = getattr(constraint.target, "name", None)
                if target_name is not None:
                    self._constant_alloc_definitions.setdefault(
                        (scope, context, target_name),
                        rval.value,
                    )

    def record_constraint_definition(self, scope, context, constraint) -> bool:
        key = (scope, context, constraint)
        if key in self._constraint_definition_set:
            return False
        self._constraint_definition_set.add(key)
        self._constraint_definitions.append(key)
        self._index_constraint_definition(scope, context, constraint)
        return True

    def set_internal_scope(self, obj, scope):
        self._internal_scope[obj] = scope
        if self._dirty_internal_scope_keys is not None:
            self._dirty_internal_scope_keys.add(obj)

    def get_internal_scope(self, obj) -> Scope:
        return self._internal_scope.get(obj, None)

    def get_points_to(self, var: Union["Ctx[Any]", "PointerFlowNode"]) -> PointsToSet:
        """Get points-to set for variable.

        Args:
            var: Variable to query

        Returns:
            Points-to set for variable (empty if not found)
        """
        pts = self._env.get(var)
        if pts is not None:
            return pts
        if type(var) is NormalNode:
            cvar = var.var
            var_pts = self._env.get(cvar)
            if var_pts is not None:
                self._normal_nodes.setdefault(cvar, var)
                self._env[var] = var_pts
                return var_pts
        return self._empty_pts

    def normal_node(self, var: Ctx[Any]) -> NormalNode:
        node = self._normal_nodes.get(var)
        if node is None:
            node = NormalNode(var)
            self._normal_nodes[var] = node
            var_pts = self._env.get(var)
            if var_pts is not None:
                self._env[node] = var_pts
        return node

    def _notify_field_population(self, fa: FieldAccess) -> None:
        fld = fa.field
        if fld == _DYNAMIC_ATTR_FIELD:
            self._activate_dynamic_attr_obj(fa.obj)
        elif fld in _PROTOCOL_HOOK_FIELDS:
            key = (fa.obj, fld)
            if key not in self._populated_protocol_fields:
                self._populated_protocol_fields.add(key)
            listeners = self._protocol_field_listeners.pop(key, ())
            for callback in listeners:
                callback()

    def _activate_dynamic_attr_obj(
        self,
        obj: "AbstractObject",
        dynamic_field: Optional[Ctx[FieldAccess]] = None,
    ) -> None:
        if obj in self._dynamic_attr_written and not self._pending_dynamic_attr_readers.get(obj):
            return
        self._dynamic_attr_written.add(obj)
        pending = self._pending_dynamic_attr_readers.pop(obj, ())
        if not pending:
            return
        if dynamic_field is None:
            r_scope, r_ctx, _ = pending[0]
            dynamic_field = self.raw_field(r_scope, r_ctx, obj, _DYNAMIC_ATTR_FIELD)
        for _r_scope, _r_ctx, target_ctx in pending:
            self._add_var_points_flow(dynamic_field, target_ctx)

    def register_dynamic_attr_reader(
        self,
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        target_ctx: Ctx[Any],
    ) -> None:
        if base_obj in self._dynamic_attr_written:
            dynamic_field = self.raw_field(scope, context, base_obj, _DYNAMIC_ATTR_FIELD)
            self._add_var_points_flow(dynamic_field, target_ctx)
        else:
            self._pending_dynamic_attr_readers[base_obj].append((scope, context, target_ctx))

    def activate_dynamic_attr_writer(
        self,
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
    ) -> Ctx[FieldAccess]:
        dynamic_field = self.raw_field(scope, context, base_obj, _DYNAMIC_ATTR_FIELD)
        self._activate_dynamic_attr_obj(base_obj, dynamic_field)
        return dynamic_field

    def register_dynamic_attr_wildcard_reader(
        self,
        base_obj: "AbstractObject",
        target_ctx: Ctx[Any],
    ) -> None:
        """Forward all existing and future non-dunder writes on ``base_obj`` to ``getattr(obj, dyn)``."""
        readers = self._dynamic_attr_wildcard_readers[base_obj]
        if target_ctx not in readers:
            readers.append(target_ctx)
        for field_ctx in self._named_attr_writers.get(base_obj, ()):
            self._add_var_points_flow(field_ctx, target_ctx)

    def register_named_attr_writer(
        self,
        base_obj: "AbstractObject",
        field_ctx: Ctx[FieldAccess],
    ) -> None:
        """Record a non-dunder named write on ``base_obj`` and notify any wildcard ``getattr`` readers."""
        key_pair = (base_obj, field_ctx)
        if key_pair not in self._named_attr_writer_seen:
            self._named_attr_writer_seen.add(key_pair)
            self._named_attr_writers[base_obj].append(field_ctx)
        for target_ctx in self._dynamic_attr_wildcard_readers.get(base_obj, ()):
            self._add_var_points_flow(field_ctx, target_ctx)

    def is_protocol_field_populated(self, obj: "AbstractObject", field: "Field") -> bool:
        return (obj, field) in self._populated_protocol_fields

    def register_protocol_field_listener(
        self,
        obj: "AbstractObject",
        field: "Field",
        callback: Any,
    ) -> None:
        key = (obj, field)
        if key in self._populated_protocol_fields:
            callback()
            return
        self._protocol_field_listeners[key].append(callback)

    def set_points_to(self, var: Union["Ctx[Any]", "PointerFlowNode"], pts: PointsToSet) -> bool:
        """Set points-to set for variable.

        Performs union with existing points-to set.

        Args:
            var: Variable to update
            pts: Points-to set to add

        Returns:
            True if points-to set changed
        """
        if pts.arena is not self.arena:
            pts = pts.rebase(self.arena)
        old_pts = self._env.get(var)
        if old_pts is None:
            if pts.is_empty():
                return False
            if type(var) is NormalNode:
                var_pts = self._env.get(var.var)
                if var_pts is not None:
                    self._normal_nodes.setdefault(var.var, var)
                    old_pts = var_pts
        if old_pts is None:
            self._env[var] = pts
            new_pts = pts
        else:
            new_pts = old_pts.union(pts)
            if new_pts == old_pts:
                if type(var) is NormalNode and var not in self._env:
                    self._env[var] = old_pts
                return False
            self._env[var] = new_pts

        raw_var = var.var if type(var) is NormalNode else var
        if self._dirty_env_keys is not None:
            self._dirty_env_keys.add(raw_var)
        super_mask = self.arena.super_mask
        if super_mask and (new_pts.objs_mask & super_mask):
            self._super_vars.add(raw_var)

        self.dependencies.notify_growth(raw_var)
        if var is not raw_var:
            self.dependencies.notify_growth(var)
        if type(raw_var) is Ctx and type(raw_var.content) is FieldAccess:
            self._notify_field_population(raw_var.content)

        # Debug monitoring
        if self._debug_monitor and self._debug_monitor.enabled:
            diff = new_pts - old_pts if old_pts is not None else new_pts
            added_objs = [str(obj) for obj in diff]
            self._debug_monitor.record_points_to_update(
                variable_str=str(var),
                old_size=len(old_pts) if old_pts is not None else 0,
                new_size=len(new_pts),
                added_objects=added_objs,
            )

        return True

    def replace_points_to(
        self,
        var: Union["Ctx[Any]", "PointerFlowNode"],
        pts: PointsToSet,
    ) -> bool:
        """Replace a points-to value after an explicit widening step.

        Ordinary propagation is monotone and must use :meth:`set_points_to`.
        Widening changes the abstraction itself, replacing concrete objects
        with summary objects that subsume them, so it needs a distinct and
        deliberately narrow update operation.
        """
        if pts.arena is not self.arena:
            pts = pts.rebase(self.arena)
        old_pts = self._env.get(var)
        if old_pts is None and type(var) is NormalNode:
            var_pts = self._env.get(var.var)
            if var_pts is not None:
                self._normal_nodes.setdefault(var.var, var)
                old_pts = var_pts
        if old_pts is None:
            old_pts = self._empty_pts
        if pts == old_pts:
            if type(var) is NormalNode and var not in self._env and old_pts is not self._empty_pts:
                self._env[var] = old_pts
            return False
        self._env[var] = pts
        raw_var = var.var if type(var) is NormalNode else var
        if self._dirty_env_keys is not None:
            self._dirty_env_keys.add(raw_var)
        super_mask = self.arena.super_mask
        if super_mask and (pts.objs_mask & super_mask):
            self._super_vars.add(raw_var)
        self.dependencies.notify_growth(raw_var)
        if var is not raw_var:
            self.dependencies.notify_growth(var)
        if not pts.is_empty() and type(raw_var) is Ctx and type(raw_var.content) is FieldAccess:
            self._notify_field_population(raw_var.content)
        return True

    def has_field(
        self, scope: "Scope", context: "AbstractContext", obj: "AbstractObject", field: "Field"
    ) -> Optional["FieldAccess"]:
        """Check if the field access exists in the object.

        Args:
            obj: Object to query
            field: Field to query

        Returns:
            Points-to set for field (empty if not found)
        """
        # TODO here is just a trivial mock and did not consider the complex features such as inheritance and MRO.

        field_access = self._field_accesses.get((obj, field), None)
        return field_access

    def mark_field_presence(
        self,
        obj: "AbstractObject",
        field: "Field",
        *,
        must_exist: bool = False,
    ) -> None:
        """Record a monotone may/must-exist fact for ``obj.field``."""
        key_pair = (obj, field)
        _, old_must = self._field_presence.get(key_pair, (False, False))
        self._field_presence[key_pair] = (True, old_must or must_exist)
        if self._dirty_field_presence_keys is not None:
            self._dirty_field_presence_keys.add(key_pair)

    def get_attribute_presence(
        self,
        obj: "AbstractObject",
        field: "Field",
    ) -> AttributePresence:
        may_exist, must_exist = self._field_presence.get((obj, field), (False, False))
        field_ctx = self._field_ctx_cache.get((obj, field))
        if field_ctx is not None:
            points_to = self.get_points_to(field_ctx)
        else:
            field_access = self._field_accesses.get((obj, field))
            if field_access is not None:
                field_ctx = Ctx(obj.context, None, field_access)
                self._field_ctx_cache[(obj, field)] = field_ctx
                points_to = self.get_points_to(field_ctx)
            else:
                points_to = self._empty_pts
        if not points_to.is_empty():
            may_exist = True
        return AttributePresence(may_exist, must_exist, points_to)

    def sync_sequence_copy_sources(self, seq_obj: "AbstractObject") -> None:
        """Synchronize positional ``key(i)`` and fallback ``elem_only()`` edges for ``seq_obj``."""
        entry = self._sequence_copy_sources.get(seq_obj)
        if entry is None:
            return
        src_scope, src_context, src_var, elem_var = entry
        src_ctx = self.get_variable(src_scope, src_context, src_var)
        elem_ctx = self.get_variable(src_scope, src_context, elem_var)
        seq_elem_only = self.get_field(src_scope, src_context, seq_obj, elem_only())
        indices = list(self._sequence_copy_indices.get(seq_obj, ()))
        for src_obj in self.get_points_to(src_ctx):
            is_precise_seq = (
                isinstance(src_obj, (ListObject, TupleObject))
                and src_obj in self._precise_container_objects
            )
            if not is_precise_seq:
                if seq_obj not in self._sequence_copy_elem_only_wired:
                    self._sequence_copy_elem_only_wired.add(seq_obj)
                    self._add_var_points_flow(elem_ctx, seq_elem_only)
                continue
            precise_pair = (seq_obj, src_obj)
            if precise_pair not in self._sequence_copy_precise_wired:
                self._sequence_copy_precise_wired.add(precise_pair)
                src_elem_only = self.get_field(src_scope, src_context, src_obj, elem_only())
                self._add_var_points_flow(src_elem_only, seq_elem_only)
            for idx in indices:
                edge_key = (seq_obj, src_obj, idx)
                if edge_key in self._sequence_copy_wired:
                    continue
                self._sequence_copy_wired.add(edge_key)
                if src_obj in self._sequence_copy_sources:
                    self.ensure_sequence_copy_index(src_obj, idx)
                src_key = self.get_field(src_scope, src_context, src_obj, key(idx))
                dst_key = self.get_field(src_scope, src_context, seq_obj, key(idx))
                self._add_var_points_flow(src_key, dst_key)

    def ensure_sequence_copy_index(self, seq_obj: "AbstractObject", index: int) -> None:
        """Demand-propagate positional ``key(index)`` across ``list(src)``/``tuple(src)`` copies."""
        pending = [seq_obj]
        seen = set()
        while pending:
            cur = pending.pop()
            if cur in seen:
                continue
            seen.add(cur)
            entry = self._sequence_copy_sources.get(cur)
            if entry is None:
                continue
            self._sequence_copy_indices[cur].add(index)
            src_scope, src_context, src_var, _elem_var = entry
            src_ctx = self.get_variable(src_scope, src_context, src_var)
            dst_key = self.get_field(src_scope, src_context, cur, key(index))
            for src_obj in self.get_points_to(src_ctx):
                if (
                    isinstance(src_obj, (ListObject, TupleObject))
                    and src_obj in self._precise_container_objects
                ):
                    edge_key = (cur, src_obj, index)
                    if edge_key not in self._sequence_copy_wired:
                        self._sequence_copy_wired.add(edge_key)
                        src_key = self.get_field(src_scope, src_context, src_obj, key(index))
                        self._add_var_points_flow(src_key, dst_key)
                    if (
                        src_obj in self._sequence_copy_sources
                        and index not in self._sequence_copy_indices.get(src_obj, ())
                    ):
                        pending.append(src_obj)

    def record_class_slots(self, class_obj: "ClassObject", names: Iterable[str]) -> None:
        """Record a resolved fixed slot layout for a class."""
        self._class_slots[class_obj] = frozenset(names)

    def class_slots(self, class_obj: "ClassObject") -> Optional[FrozenSet[str]]:
        return self._class_slots.get(class_obj)

    def instance_field_allowed(self, class_obj: "ClassObject", field: "Field") -> bool:
        """Whether an ordinary instance-dict cell may exist for ``field``."""
        if field.kind is not FieldKind.ATTRIBUTE or not field.name:
            return True
        slots = self.class_slots(class_obj)
        if slots is None or "__dict__" in slots:
            return True
        # A base without a fixed slot-only layout supplies an instance dict.
        # Keep inherited layouts conservative until every alternative is
        # proven slot-only.
        if class_obj.base_variables:
            return True
        return field.name in slots

    def _type_ref(self, obj: "AbstractObject") -> TypeRef:
        """Compatibility shim; new semantic code uses ``state.types``."""
        return self.types.ref(obj)

    def _metaclass_refs_for_class(
        self,
        class_obj: "ClassObject",
        seen: Optional[Set["ClassObject"]] = None,
    ) -> Tuple[TypeRef, ...]:
        return self.classes.metaclass_refs_for_class(class_obj, seen)

    def _select_metaclass(
        self,
        candidates: Iterable[TypeRef],
    ) -> Tuple[Optional[TypeRef], Optional[str]]:
        return self.classes.select_metaclass(candidates)

    def refresh_class_variants(self, owner: "ClassObject") -> None:
        """Compatibility facade for the extracted class service."""
        self.classes.refresh_variants(owner)

    def notify_class_variants_growth(self, owner: "ClassObject") -> None:
        """Notify owner-specific and global class-hierarchy subscribers."""
        self.types._user_mro_cache.pop(owner, None)
        self._builtin_base_name_cache.pop(owner, None)
        self.dependencies.notify_growth(("class-variants", owner))
        self.dependencies.notify_growth(("class-variants-any",))

    def class_variants(self, owner: "ClassObject") -> FrozenSet[ClassVariant]:
        """Compatibility facade; semantic clients should use ``classes``."""
        return self.classes.variants(owner)

    def invalid_class_variants(self, owner: "ClassObject") -> FrozenSet[InvalidClassVariant]:
        return self.classes.invalid_variants(owner)

    def class_construction_state(self, owner: "ClassObject") -> ClassConstructionState:
        """Return the single construction state consumed by call semantics."""
        return self.classes.construction_state(owner)

    def refresh_class_inheritance(
        self,
        owner: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
    ) -> None:
        """Add field flows for every currently known concrete base tuple."""
        variants = self.class_variants(owner)
        if variants:
            for variant in variants:
                index = 0
                for type_ref in variant.mro[1:]:
                    if type_ref.kind is not TypeRefKind.USER or not isinstance(
                        type_ref.target, ClassObject
                    ):
                        continue
                    base_obj = type_ref.target
                    self._add_inherited_field_candidate(base_obj, field, selector, index)
                    index += 1
                    if self.get_attribute_presence(base_obj, field).must_exist:
                        break
            return

        sequence_options = []
        for position, base_var in enumerate(owner.base_variables):
            base_ctx = self.get_variable(
                owner.container_scope,
                owner.container_scope.context,
                base_var,
            )
            options = {
                (self.types.ref(obj),)
                for obj in self.get_points_to(base_ctx)
                if self.types.is_subclassable(self.types.ref(obj)) is True
            }
            options.update(self._effective_base_sequences.get((owner, position), set()))
            if not options:
                return
            sequence_options.append(tuple(options))

        combination_count = 1
        for options in sequence_options:
            combination_count *= len(options)

        if combination_count > self.MAX_BASE_COMBINATIONS:
            index = 0
            for options in sequence_options:
                for sequence in options:
                    for base_ref in sequence:
                        if base_ref.kind is not TypeRefKind.USER or not isinstance(
                            base_ref.target, ClassObject
                        ):
                            continue
                        self._add_inherited_field_candidate(base_ref.target, field, selector, index)
                        index += 1
            return

        from .class_hierarchy import MROError

        for selected_sequences in product(*sequence_options):
            concrete_bases = tuple(
                base_ref for sequence in selected_sequences for base_ref in sequence
            )
            try:
                mro_bases = self.types.c3_mro_for_bases(concrete_bases)
            except MROError:
                continue

            for index, base_ref in enumerate(mro_bases):
                if base_ref.kind is not TypeRefKind.USER or not isinstance(
                    base_ref.target, ClassObject
                ):
                    continue
                base_obj = base_ref.target
                self._add_inherited_field_candidate(base_obj, field, selector, index)
                if self.get_attribute_presence(base_obj, field).must_exist:
                    break

    def register_class_inheritance_lookup(
        self,
        owner: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
    ) -> None:
        """Remember a lookup that depends on the owner's effective bases."""
        self._class_inheritance_lookups[owner].add((field, selector))

    def record_effective_base_sequence(
        self,
        owner: "ClassObject",
        position: int,
        sequence: Tuple[TypeRef, ...],
    ) -> bool:
        """Record one monotone ``__mro_entries__`` expansion alternative."""
        key = (owner, position)
        if sequence in self._effective_base_sequences[key]:
            return False
        self._effective_base_sequences[key].add(sequence)
        self._builtin_base_name_cache.clear()

        self._update_singleton_class_hierarchy(owner)
        self.refresh_class_variants(owner)
        self.notify_class_variants_growth(owner)

        if position < len(owner.effective_base_variables):
            effective_var = owner.effective_base_variables[position]
            effective_ctx = self.get_variable(
                owner.container_scope,
                owner.container_scope.context,
                effective_var,
            )
            if sequence:
                targets = tuple(ref.target for ref in sequence if ref.target is not None)
                self._worklist.add(
                    (
                        owner.container_scope,
                        NormalNode(effective_ctx),
                        PointsToSet.from_objects(targets, arena=self.arena),
                    )
                )

        for field, selector in self._class_inheritance_lookups.get(owner, ()):
            self.refresh_class_inheritance(owner, field, selector)
        self.release_class_binding_if_feasible(owner)
        return True

    def defer_class_binding(
        self,
        owner: "ClassObject",
        scope: "Scope",
        target: "Ctx[Variable]",
    ) -> None:
        """Delay publishing a class name until some base tuple is feasible."""
        binding = (scope, target)
        if binding not in self._pending_class_bindings[owner]:
            self._pending_class_bindings[owner].append(binding)

    def release_class_binding_if_feasible(
        self,
        owner: "ClassObject",
    ) -> bool:
        """Publish a deferred class object after effective-base validation."""
        self.refresh_class_variants(owner)
        variants = self.class_variants(owner)
        if not variants:
            return False
        if all(self.classes.variant_has_custom_metaclass_new(v) for v in variants):
            # A definitely selected user-defined metaclass ``__new__`` owns
            # the class statement's result.  Its arbitrary return value flows
            # to the deferred target through the construction call instead of
            # leaking this provisional ClassObject.
            return False
        bindings = self._pending_class_bindings.pop(owner, ())
        for scope, target in bindings:
            self._worklist.add(
                (
                    scope,
                    self.normal_node(target),
                    PointsToSet.singleton(owner, arena=self.arena),
                )
            )
        return bool(bindings)

    def _variant_has_custom_metaclass_new(self, variant: ClassVariant) -> bool:
        return self.classes.variant_has_custom_metaclass_new(variant)

    def _update_singleton_class_hierarchy(
        self,
        owner: "ClassObject",
    ) -> None:
        """Publish hierarchy edges once every base position is unambiguous."""
        if self.class_hierarchy is None:
            return
        selected = []
        for position in range(len(owner.base_variables)):
            options = self._effective_base_sequences.get((owner, position), set())
            if len(options) != 1:
                return
            selected.extend(next(iter(options)))
        if any(
            ref.kind is not TypeRefKind.USER or not isinstance(ref.target, ClassObject)
            for ref in selected
        ):
            return
        bases = [ref.target for ref in selected]
        if self.class_hierarchy.has_class(owner):
            self.class_hierarchy.update_bases(owner, bases)
        else:
            self.class_hierarchy.add_class(owner, bases)
        pending = [owner]
        seen = set()
        while pending:
            cls_obj = pending.pop()
            if cls_obj in seen:
                continue
            seen.add(cls_obj)
            self.dependencies.notify_growth(("class-hierarchy", cls_obj))
            pending.extend(self.class_hierarchy.get_subclasses(cls_obj))

    #: Builtin bases whose method tables the solver models.
    BUILTIN_METHOD_BASES = frozenset({"list", "dict", "set", "frozenset", "tuple", "str"})

    def builtin_base_name(self, class_obj) -> Optional[str]:
        """Return the modelled builtin base of a user class, if any.

        ``class B(list)`` instances expose the list method table; without this
        lookup ``b.append(...)`` on the subclass was an unresolved call.
        """
        if class_obj is None:
            return None
        cached = self._builtin_base_name_cache.get(class_obj, _MISSING_CACHE)
        if cached is not _MISSING_CACHE:
            return cached
        result: Optional[str] = None
        for type_ref in self.types.mro(self.types.ref(class_obj)):
            if getattr(type_ref, "kind", None) is TypeRefKind.BUILTIN and (
                type_ref.name in self.BUILTIN_METHOD_BASES
            ):
                result = type_ref.name
                break
        if result is None:
            pending = [class_obj]
            seen = set()
            while pending:
                cur = pending.pop(0)
                if cur in seen:
                    continue
                seen.add(cur)
                for position in range(len(getattr(cur, "base_variables", ()) or ())):
                    for sequence in self._effective_base_sequences.get((cur, position), ()):
                        for ref in sequence:
                            if getattr(ref, "kind", None) is TypeRefKind.BUILTIN and (
                                ref.name in self.BUILTIN_METHOD_BASES
                            ):
                                result = ref.name
                                break
                            if getattr(ref, "kind", None) is TypeRefKind.USER and isinstance(
                                ref.target, ClassObject
                            ):
                                pending.append(ref.target)
                        if result is not None:
                            break
                    if result is not None:
                        break
                if result is not None:
                    break
        self._builtin_base_name_cache[class_obj] = result
        return result

    def class_base_validity(
        self,
        owner: "ClassObject",
    ) -> Optional[bool]:
        """Return True/False for feasible/invalid, or None while unresolved."""
        self.refresh_class_variants(owner)
        if self.class_variants(owner):
            return True
        if not owner.base_variables:
            return False if self.invalid_class_variants(owner) else None
        sequence_options = []
        for position in range(len(owner.base_variables)):
            options = tuple(self._effective_base_sequences.get((owner, position), set()))
            if not options:
                return None
            sequence_options.append(options)

        count = 1
        for options in sequence_options:
            count *= len(options)
        if count > self.MAX_BASE_COMBINATIONS:
            return True

        from .class_hierarchy import MROError

        for selected_sequences in product(*sequence_options):
            concrete_bases = tuple(
                base_ref for sequence in selected_sequences for base_ref in sequence
            )
            try:
                self.types.c3_mro_for_bases(concrete_bases)
                return True
            except MROError:
                continue
        return False

    def _add_inherited_field_candidate(
        self,
        base_obj: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
        index: int,
    ) -> None:
        base_scope = self.get_internal_scope(base_obj)
        if base_scope is None:
            return
        base_field = self.get_field(base_scope, base_obj.context, base_obj, field)
        edge = PointerFlowEdge(NormalNode(base_field), selector, PointerFlowKind.NORMAL)
        selector.add_edge(edge, index)
        self._add_points_flow_edge(edge)

    def raw_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
    ) -> "Ctx[FieldAccess]":
        """Return the exact heap cell for ``obj`` and ``field``.

        This operation never performs MRO lookup, descriptor dispatch, method
        binding, or ``super`` resolution.  Those are semantic queries layered
        over raw cells by processors.
        """
        cached_ctx = self._field_ctx_cache.get((obj, field))
        if cached_ctx is not None:
            return cached_ctx
        field_access = self._field_accesses.get((obj, field))
        if field_access is None:
            field_access = self._variable_factory.make_field_access(obj, field)
            self.set_field(scope, context, obj, field, field_access)
            return self._field_ctx_cache[(obj, field)]
        cached_ctx = Ctx(obj.context, None, field_access)
        self._field_ctx_cache[(obj, field)] = cached_ctx
        return cached_ctx

    def raw_field_points_to(
        self,
        obj: "AbstractObject",
        field: "Field",
    ) -> PointsToSet:
        """Return the current points-to set for an existing raw field cell.

        Unlike :meth:`raw_field`, this is a read-only fixed-point query: it
        does not allocate a field cell, install pointer-flow edges, or notify
        dependencies when the requested field has never been observed.
        """
        field_ctx = self._field_ctx_cache.get((obj, field))
        if field_ctx is None:
            field_access = self._field_accesses.get((obj, field))
            if field_access is None:
                return self._empty_pts
            field_ctx = Ctx(obj.context, None, field_access)
            self._field_ctx_cache[(obj, field)] = field_ctx
        return self.get_points_to(field_ctx)

    def get_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
    ) -> "Ctx[FieldAccess]":
        """Compatibility alias for exact raw heap storage."""
        return self.raw_field(scope, context, obj, field)

    def _get_builtin_methods_for_type(self, builtin_type: str) -> FrozenSet[str]:
        """Get the set of known methods for a builtin type.

        Args:
            builtin_type: Type name (e.g., "list", "dict", "set")

        Returns:
            Set of method names
        """
        return _BUILTIN_METHODS_BY_TYPE.get(builtin_type, _EMPTY_BUILTIN_METHODS)

    def set_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
        field_access: "FieldAccess",
    ) -> None:
        """Set field access for object field.

        Performs union with existing points-to set.

        Args:
            obj: Object to update
            field: Field to update

        Returns:
            Field access for object field
        """
        assert isinstance(
            field_access, FieldAccess
        ), f"field_access must be a FieldAccess, but got {type(field_access)}"
        key_pair = (obj, field)
        self._field_accesses[key_pair] = field_access
        self._field_ctx_cache[key_pair] = Ctx(obj.context, None, field_access)
        if self._dirty_field_access_keys is not None:
            self._dirty_field_access_keys.add(key_pair)

    @property
    def scope_manager(self) -> "ScopeManager":
        if self._scope_manager is None:
            from pyflow.analysis.alias.kcfa.world import World

            self._scope_manager = World().scope_manager
        return self._scope_manager

    @property
    def constraints(self) -> "ConstraintManager":
        """Get constraint manager.

        Returns:
            Constraint manager

        Raises:
            RuntimeError: If constraints not initialized
        """
        if self._constraints is None:
            raise RuntimeError("Constraints not initialized")
        return self._constraints

    @property
    def pointer_flow_graph(self) -> "PointerFlowGraph":
        """Get pointer flow graph.

        Returns:
            Pointer flow graph
        """
        return self._pointer_flow_graph

    @property
    def call_graph(self) -> "AbstractCallGraph":
        """Get call graph.

        Returns:
            Call graph

        Raises:
            RuntimeError: If call graph not initialized
        """
        if self._call_graph is None:
            raise RuntimeError("Call graph not initialized")
        return self._call_graph

    def get_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable"
    ) -> "Ctx[Variable]":
        var_kind = var.kind
        var_name = var.name
        ssa_version = var.ssa_version
        if (
            ssa_version is None
            and var_kind in (VariableKind.LOCAL, VariableKind.PARAMETER, VariableKind.TEMPORARY)
            and not var_name.startswith("$const")
        ):
            registers = self._heap.heap.get((context, scope))
            if registers is not None:
                cvar = registers.get(var_name)
                if cvar is not None:
                    return cvar
            resolved_var = (
                var
                if type(var) is Variable
                else self._variable_factory.make_variable(var_name, var_kind)
            )
            cvar = Ctx(context, scope, resolved_var)
            if registers is None:
                self._heap.heap[(context, scope)] = {var_name: cvar}
            else:
                registers[var_name] = cvar
            return cvar

        owner_scope = scope
        owner_context = context

        if var_kind == VariableKind.GLOBAL:
            owner_scope = scope.module
            owner_context = scope.module.context
        elif var_kind == VariableKind.NONLOCAL:
            from .object import FunctionObject

            func_obj = getattr(scope, "obj", None)
            if isinstance(func_obj, FunctionObject):
                captured = self._heap.get_nonlocal_vars(func_obj).get(var.name)
                if captured is not None:
                    return captured
            cur = scope.parent
            seen_scopes = set()
            first_func: Optional["Scope"] = None
            while cur is not None and cur not in seen_scopes:
                seen_scopes.add(cur)
                if cur is scope.module or isinstance(getattr(cur, "stmt", None), IRModule):
                    break
                cur_stmt = getattr(cur, "stmt", None)
                if isinstance(cur_stmt, IRFunc):
                    if first_func is None:
                        first_func = cur
                    if var.name in cur_stmt.get_global_vars():
                        break
                    for candidate_kind in (
                        VariableKind.CELL,
                        VariableKind.LOCAL,
                        VariableKind.PARAMETER,
                    ):
                        found = self._get_variable_direct(
                            cur, cur.context, var.name, candidate_kind
                        )
                        if found is not None:
                            return found
                    if self._ir_func_binds_name(cur_stmt, var.name):
                        return self.get_variable(
                            cur,
                            cur.context,
                            self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                        )
                cur = getattr(cur, "parent", None)
            if first_func is not None:
                return self.get_variable(
                    first_func,
                    first_func.context,
                    self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                )
            owner_scope = scope.parent
            owner_context = scope.parent.context
            var_kind = VariableKind.LOCAL
        elif var_kind == VariableKind.CELL:
            from .object import FunctionObject, GeneratorObject, CoroutineObject

            # For closure-captured variables, first try to resolve from the
            # function object's captured cell vars before falling back.
            func_obj = getattr(scope, "obj", None)
            if isinstance(func_obj, (GeneratorObject, CoroutineObject)):
                func_obj = func_obj.func_obj
            if isinstance(func_obj, FunctionObject):
                captured = self._heap.get_cell_vars(func_obj).get(var.name)
                if captured is not None:
                    return captured
            owner_scope = scope.parent or scope
            owner_context = owner_scope.context if owner_scope else context
            cur = owner_scope
            seen_scopes = set()
            while cur is not None and cur not in seen_scopes:
                seen_scopes.add(cur)
                if cur is scope.module or isinstance(getattr(cur, "stmt", None), IRModule):
                    break
                cur_stmt = getattr(cur, "stmt", None)
                if isinstance(cur_stmt, IRFunc) and var.name in cur_stmt.get_global_vars():
                    break
                for candidate_kind in (
                    VariableKind.CELL,
                    VariableKind.LOCAL,
                    VariableKind.PARAMETER,
                ):
                    found = self._get_variable_direct(cur, cur.context, var.name, candidate_kind)
                    if found is not None:
                        return found
                if isinstance(cur_stmt, IRFunc) and self._ir_func_binds_name(cur_stmt, var.name):
                    return self.get_variable(
                        cur,
                        cur.context,
                        self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                    )
                cur = getattr(cur, "parent", None)
            module_scope = (
                getattr(getattr(func_obj, "container_scope", None), "module", None)
                if isinstance(func_obj, FunctionObject)
                else None
            ) or scope.module
            if module_scope is not None:
                return self.get_variable(
                    module_scope,
                    module_scope.context,
                    self._variable_factory.make_variable(var.name, VariableKind.GLOBAL),
                )
        else:
            owner_scope = scope
            owner_context = context

        ssa_version = getattr(var, "ssa_version", None)
        if (
            var.name.startswith("$const_")
            and var.name[7:].isdigit()
            and ssa_version is None
            and scope.module
        ):
            owner_scope = scope.module
            owner_context = scope.module.context
            var_kind = VariableKind.TEMPORARY
        elif (
            var.name.startswith("$const")
            and ssa_version is None
            and scope.module
            and scope != scope.module
        ):
            module_cvar = self._get_variable_direct(
                scope.module, scope.module.context, var.name, var_kind, ssa_version=ssa_version
            )
            if module_cvar is not None:
                return module_cvar

        cvar = self._get_variable_direct(
            owner_scope, owner_context, var.name, var_kind, ssa_version=ssa_version
        )
        if cvar is None:
            resolved_var = (
                var
                if type(var) is Variable and var.kind == var_kind
                else self._variable_factory.make_variable(
                    var.name, var_kind, ssa_version=ssa_version
                )
            )
            cvar = Ctx(owner_context, owner_scope, resolved_var)
            self.set_variable(owner_scope, owner_context, resolved_var, cvar)
        return cvar

    def _ir_func_binds_name(self, func_ir: IRFunc, name: str) -> bool:
        """Return whether ``name`` is bound as a local/parameter in ``func_ir``."""
        if name in func_ir.get_global_vars() or name in func_ir.get_nonlocal_vars():
            return False
        if name in func_ir.get_arg_names():
            return True
        scope_mgr = getattr(self, "scope_manager", None)
        stmts = scope_mgr.get_ir(func_ir, "ir") if scope_mgr is not None else None
        if not stmts:
            return False
        for stmt in stmts:
            if isinstance(stmt, (IRFunc, IRClass)) and stmt.name == name:
                return True
            if isinstance(stmt, IRImport):
                bound = stmt.asname if stmt.asname is not None else stmt.name.split(".", 1)[0]
                if bound == name:
                    return True
            elif name in (stmt.get_stores() or ()):
                return True
        return False

    def set_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable", ctx_var: "Ctx[Variable]"
    ):
        self._heap.set_variable(scope, context, var, ctx_var)

    def get_cell_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_cell_vars(obj).get(name, None)

    def get_nonlocal_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_nonlocal_vars(obj).get(name, None)

    def get_global_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_global_vars(obj).get(name, None)

    def get_cell_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_cell_vars(obj)

    def get_nonlocal_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_nonlocal_vars(obj)

    def get_global_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_global_vars(obj)

    def set_cell_vars(self, obj: FunctionObject, vars):
        self._heap.cell_vars[obj] = vars

    def set_nonlocal_vars(self, obj: FunctionObject, vars):
        self._heap.nonlocal_vars[obj] = vars

    def set_global_vars(self, obj: FunctionObject, vars):
        self._heap.global_vars[obj] = vars

    def _get_variable_direct(
        self,
        scope: "Scope",
        context: "AbstractContext",
        var_name: str,
        var_kind: VariableKind,
        ssa_version: Optional[int] = None,
    ) -> Optional["Ctx[Variable]"]:
        assert isinstance(var_name, str), f"var_name must be a string, but got {type(var_name)}"

        return self._heap.get_variable_direct(
            scope, context, var_name, var_kind, ssa_version=ssa_version
        )

    def _add_var_points_flow(self, src: Ctx[Any], tgt: Ctx[Any]):
        assert isinstance(src, Ctx), f"src must be a Ctx, but got {type(src)}"
        assert isinstance(tgt, Ctx), f"tgt must be a Ctx, but got {type(tgt)}"
        if src != tgt:
            self._add_points_flow_edge(
                PointerFlowEdge(
                    self.normal_node(src),
                    self.normal_node(tgt),
                    PointerFlowKind.NORMAL,
                )
            )

    def _add_points_flow_edge(self, edge: PointerFlowEdge):
        if self.pointer_flow_graph.add_edge(edge):
            src = edge.source
            src_pts = self.get_points_to(src)
            if src_pts.is_empty():
                return
            tgt = edge.target
            pts = self.pointer_flow_graph.flow_through_edge(edge, src_pts) - self.get_points_to(tgt)
            if not pts.is_empty():
                scope = tgt.var.scope if isinstance(tgt, NormalNode) else None
                self._worklist.add((scope, tgt, pts))

    def get_statistics(self) -> Dict[str, int]:
        """Get state statistics.

        Returns:
            Dictionary with statistics:
            - num_variables: Number of variables tracked
            - num_objects: Number of unique objects
            - num_heap_locations: Number of heap locations
        """
        objects = set(self._heap.objects.values())
        for pts in self._env.values():
            objects.update(pts.objects)

        return {
            # ``_env`` also stores pointer-flow nodes, so counting its raw
            # length over-reports the number of program variables.
            "num_variables": sum(1 for var in self._env if isinstance(var, Ctx)),
            "num_objects": len(objects),
            "num_heap_locations": len(self._heap.objects),
            "num_call_edges": self._call_graph.num_plain_edges(),
        }

    def get_detailed_statistics(self) -> Dict[str, Any]:
        """Get detailed state statistics for debugging.

        Returns:
            Dictionary with detailed statistics including:
            - Points-to set size distribution
            - Variables with empty/singleton/large sets
            - Object type breakdown
            - Call graph metrics
        """
        from collections import defaultdict

        # Collect points-to set sizes
        pts_sizes = []
        empty_vars = []
        singleton_vars = []
        large_vars = []  # > 10 objects

        for var, pts in self._env.items():
            size = len(pts)
            pts_sizes.append(size)

            if size == 0:
                empty_vars.append(str(var))
            elif size == 1:
                singleton_vars.append(str(var))
            elif size > 10:
                large_vars.append(str(var))

        # Size distribution
        size_dist = defaultdict(int)
        for size in pts_sizes:
            if size == 0:
                bucket = "0"
            elif size == 1:
                bucket = "1"
            elif size <= 5:
                bucket = "2-5"
            elif size <= 10:
                bucket = "6-10"
            elif size <= 50:
                bucket = "11-50"
            else:
                bucket = "51+"
            size_dist[bucket] += 1

        # Object type breakdown
        obj_by_kind = defaultdict(int)
        all_objects = set()
        for pts in self._env.values():
            for obj in pts:
                all_objects.add(obj)
                obj_by_kind[obj.kind.value] += 1

        return {
            "num_variables": sum(1 for var in self._env if isinstance(var, Ctx)),
            "num_heap_locations": len(self._heap.objects),
            "num_call_edges": self._call_graph.get_number_of_edges(),
            "num_pfg_nodes": len(self._pointer_flow_graph.get_nodes()),
            "num_pfg_edges": len(self._pointer_flow_graph.get_edges()),
            "points_to": {
                "avg_size": sum(pts_sizes) / len(pts_sizes) if pts_sizes else 0.0,
                "max_size": max(pts_sizes) if pts_sizes else 0,
                "min_size": min(pts_sizes) if pts_sizes else 0,
                "empty_count": len(empty_vars),
                "singleton_count": len(singleton_vars),
                "large_count": len(large_vars),
                "size_distribution": dict(size_dist),
                "empty_variables": empty_vars[:20],  # Limit output
                "singleton_variables": singleton_vars[:20],
                "large_variables": large_vars[:20],
            },
            "objects": {"total": len(all_objects), "by_kind": dict(obj_by_kind)},
        }
