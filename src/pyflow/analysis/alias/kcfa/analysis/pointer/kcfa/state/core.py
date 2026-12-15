"""Core PointerAnalysisState assembling class-state and field/variable mixins."""

from __future__ import annotations

import random
from collections import defaultdict, deque
from typing import (
    Any,
    Deque,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
)

from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph

from ..constraints import AllocConstraint, Constraint, ConstraintManager
from ..context import AbstractContext, Ctx, Scope
from ..dependency import DependencyManager
from ..heap_model import Field, HeapModel, key
from ..object import AbstractObject
from ..pointer_flow_graph import NormalNode, PointerFlowGraph, PointerFlowNode
from ..points_to_set import AnalysisArena, PointsToSet
from ..variable import FieldAccess, Variable, VariableFactory

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager

from .structures import PointerCallGraph, Worklist
from .class_state import _ClassStateMixin
from .fields_and_vars import _FieldsAndVarsStateMixin
from .relations import FactStore

__all__ = ["PointerAnalysisState"]


def _merge_field_presence(
    old_val: Tuple[bool, bool], new_val: Tuple[bool, bool]
) -> Tuple[Tuple[bool, bool], bool]:
    merged = (bool(old_val[0] or new_val[0]), bool(old_val[1] or new_val[1]))
    return merged, merged != old_val


def _merge_frozenset(
    old_val: FrozenSet[Any], new_val: FrozenSet[Any]
) -> Tuple[FrozenSet[Any], bool]:
    merged = old_val | new_val
    return merged, merged != old_val


class PointerAnalysisState(
    _ClassStateMixin,
    _FieldsAndVarsStateMixin,
):
    """Mutable state maintained during k-CFA pointer analysis."""

    def __init__(
        self,
        debug_monitor=None,
        *,
        worklist_policy: str = "fifo",
        worklist_seed: int = 0,
        arena: Optional[AnalysisArena] = None,
        track_local_deltas: bool = False,
    ):
        """Initialize empty analysis state.

        Args:
            debug_monitor: Optional DebugMonitor instance for tracking
            track_local_deltas: Whether ``facts`` records local vs hydrated deltas
        """
        self.arena = arena if arena is not None else AnalysisArena()
        self._empty_pts = PointsToSet.empty(self.arena)
        from ..type_universe import TypeUniverse

        self._builtin_base_name_cache: Dict[Any, Optional[str]] = {}
        self.types = TypeUniverse(self)
        self.facts = FactStore(track_local=track_local_deltas)
        self._points_to_rel = self.facts.points_to_relation(
            "points_to",
            empty_pts=self._empty_pts,
            export_in_summary=False,
            hydrate_in_summary=True,
        )
        self._env: Dict["Variable", PointsToSet] = self._points_to_rel.data
        self._heap = HeapModel(
            objects=self.facts.get_or_create_map("heap_objects"),
            cell_vars=self.facts.get_or_create_map("cell_vars", value_filter=bool),
            global_vars=self.facts.get_or_create_map("global_vars", value_filter=bool),
            nonlocal_vars=self.facts.get_or_create_map("nonlocal_vars", value_filter=bool),
        )
        self._call_graph: "PointerCallGraph" = PointerCallGraph()
        self._constraints: ConstraintManager = ConstraintManager()
        self.dependencies = DependencyManager()
        self._call_edges = []  # List of CallEdge objects tracked during analysis
        self._pointer_flow_graph: PointerFlowGraph = PointerFlowGraph()
        self._field_accesses = self.facts.get_or_create_map("field_accesses")
        self._field_ctx_cache: Dict[Tuple["AbstractObject", "Field"], Ctx[FieldAccess]] = {}
        self._object_attr_fields: Dict["AbstractObject", Set[str]] = defaultdict(set)
        self._normal_nodes: Dict[Ctx[Any], NormalNode] = {}
        self._field_presence = self.facts.get_or_create_map(
            "field_presence",
            merge_fn=_merge_field_presence,
        )
        self._dynamic_attr_written = self.facts.get_or_create_set("dynamic_attr_written")
        self._pending_dynamic_attr_readers: Dict[
            "AbstractObject", List[Tuple["Scope", "AbstractContext", Ctx[Any]]]
        ] = defaultdict(list)
        # Either side of this join can arrive from a different SCC. Existing
        # PFG edges only cover pairs already seen together in the same solver.
        self._dynamic_attr_wildcard_readers = self.facts.get_or_create_multimap(
            "dynamic_attr_wildcard_readers", ordered=True
        )
        self._named_attr_writers = self.facts.get_or_create_multimap(
            "named_attr_writers", ordered=True
        )
        self._dynamic_attr_wildcard_readers.subscribe(self._connect_new_wildcard_readers)
        self._named_attr_writers.subscribe(self._connect_new_named_writers)
        self._dynamic_class_readers = self.facts.get_or_create_multimap(
            "dynamic_class_readers", hydrate_in_summary=False
        )
        self._dynamic_class_readers.subscribe(self._watch_dynamic_class_readers)
        self._summary_class_accesses = self.facts.get_or_create_multimap(
            "summary_class_accesses", hydrate_in_summary=False
        )
        self._summary_default_slots = self.facts.get_or_create_set(
            "summary_default_slots", hydrate_in_summary=False
        )
        self._summary_key_comparisons = self.facts.get_or_create_set(
            "summary_key_comparisons", hydrate_in_summary=False
        )
        self._summary_namespace_views = self.facts.get_or_create_set(
            "summary_namespace_views", hydrate_in_summary=False
        )
        self._summary_default_calls = self.facts.get_or_create_set(
            "summary_default_calls", hydrate_in_summary=False
        )
        self._class_reassignment_accesses = self.facts.get_or_create_multimap(
            "class_reassignment_accesses", ordered=True
        )
        self._populated_protocol_fields = self.facts.get_or_create_set("populated_protocol_fields")
        self._protocol_field_listeners: Dict[Tuple["AbstractObject", "Field"], List[Any]] = (
            defaultdict(list)
        )
        #: Literal containers whose key(i) cells mirror their generic elem()
        #: cells.  Constant-index loads can then skip the imprecise elem()
        #: fallback until a mutation introduces an elem-only value.
        self._precise_container_objects = self.facts.get_or_create_set("precise_container_objects")
        self._precise_container_targets = self.facts.get_or_create_set(
            "precise_container_targets",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._length_mutated_lists = self.facts.get_or_create_set("length_mutated_lists")
        self._sequence_copy_sources = self.facts.get_or_create_multimap(
            "sequence_copy_sources",
            ordered=True,
        )
        self._sequence_copy_indices = self.facts.get_or_create_multimap("sequence_copy_indices")
        self._sequence_copy_wired = self.facts.get_or_create_set(
            "sequence_copy_wired",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._sequence_copy_precise_wired = self.facts.get_or_create_set(
            "sequence_copy_precise_wired",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._sequence_copy_elem_only_wired = self.facts.get_or_create_set(
            "sequence_copy_elem_only_wired",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._module_globals_dicts = self.facts.get_or_create_map("module_globals_dicts")
        self._effective_base_sequences = self.facts.get_or_create_multimap(
            "effective_base_sequences"
        )
        self._class_variants = self.facts.get_or_create_multimap("class_variants")
        self._invalid_class_variants = self.facts.get_or_create_multimap("invalid_class_variants")
        self._class_inheritance_lookups = self.facts.get_or_create_multimap(
            "class_inheritance_lookups",
            hydrate_in_summary=False,
        )
        self._pending_class_bindings = defaultdict(list)
        self._class_slots = self.facts.get_or_create_map("class_slots")
        self._variable_factory: VariableFactory = VariableFactory()
        self._worklist: Worklist = Worklist(
            worklist_policy,
            worklist_seed,
            arena=self.arena,
            resolve_node=self._resolve_pfg_node,
        )
        self._static_policy = worklist_policy
        self._static_random = random.Random(worklist_seed + 1)
        self._static_constraints: Deque[Tuple["Scope", "AbstractContext", "Constraint"]] = deque()
        self._pending_call_activations: Deque[Tuple["Scope", Ctx[Any], Any, PointsToSet]] = deque()
        self._constraint_definitions = self.facts.get_or_create_seq(
            "constraint_definitions",
            dedup=True,
            hydrate_in_summary=False,
        )
        self._constraint_definition_set = self._constraint_definitions._seen
        self._constant_alloc_definitions = self.facts.get_or_create_map(
            "constant_alloc_definitions",
            export_in_summary=False,
            hydrate_in_summary=False,
        )
        self._canon_constant_assigns: Dict[Any, Dict[str, Any]] = {}
        self._internal_scope = self.facts.get_or_create_map("internal_scopes")
        self.obj_scope = self.facts.get_or_create_map("obj_scopes")
        self._traceback_sources = self.facts.get_or_create_set("traceback_sources")
        self._traceback_scopes = None
        self._traceback_frames = {}
        self.class_hierarchy = None
        self._semantic_events = self.facts.get_or_create_seq(
            "semantic_events",
            hydrate_in_summary=False,
        )
        self._escaped_objects = self.facts.get_or_create_set("escaped_objects")
        self._construction_inputs_sealed = False
        self._ssa_live_bindings = self.facts.get_or_create_map(
            "ssa_live_bindings",
            merge_fn=_merge_frozenset,
        )
        self._super_vars = self.facts.get_or_create_set("super_vars")
        from ..class_semantics import ClassSemantics

        self.classes = ClassSemantics(self)

        # Debug monitoring
        self._debug_monitor = debug_monitor

        # Note: scope_manager is set lazily when needed
        self._scope_manager = None

    def _resolve_pfg_node(self, node: PointerFlowNode) -> PointerFlowNode:
        return self._pointer_flow_graph.get_representative(node)

    def _pop_deque(self, queue: Deque[Any]):
        if self._static_policy == "fifo":
            return queue.popleft()
        if self._static_policy == "lifo":
            return queue.pop()
        index = self._static_random.randrange(len(queue))
        item = queue[index]
        del queue[index]
        return item

    def pop_static_constraint(self):
        """Pop a pending static constraint using the configured schedule."""
        return self._pop_deque(self._static_constraints)

    def pop_pending_call_activation(self):
        """Pop a direct call-constraint activation using the configured schedule."""
        return self._pop_deque(self._pending_call_activations)

    def record_ssa_live_variables(
        self, ir_scope: Any, name: str, live_vars: Iterable[Variable]
    ) -> None:
        """Record final/live SSA variable versions for source-level queries."""
        key = (ir_scope, name)
        self._ssa_live_bindings[key] = frozenset(live_vars)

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
        if type(constraint) is AllocConstraint and constraint.alloc_site.has_constant_value:
            target_name = getattr(constraint.target, "name", None)
            if target_name is not None:
                self._constant_alloc_definitions.setdefault(
                    (scope, context, target_name),
                    constraint.alloc_site.constant_value,
                )

    def record_constraint_definition(self, scope, context, constraint) -> bool:
        key = (scope, context, constraint)
        if not self._constraint_definitions.append_item(key):
            return False
        self._index_constraint_definition(scope, context, constraint)
        return True

    def set_internal_scope(self, obj, scope):
        self._internal_scope[obj] = scope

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
