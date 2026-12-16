"""Pointer-flow graph nodes, edges, and propagation operations.

The graph records inclusion relationships between context-qualified variables.
Special nodes filter flow for inheritance, descriptor, and MRO semantics before
new points-to facts are placed on the solver worklist.
"""

from dataclasses import dataclass, field
from typing import (
    Dict,
    FrozenSet,
    Tuple,
    Set,
    Optional,
    Iterable,
    Any,
    TYPE_CHECKING,
    List,
    Callable,
)
from enum import Enum

from .context import Ctx
from .object import InstanceObject, ClassObject
from .points_to_set import PointsToSet

if TYPE_CHECKING:
    from .object import AbstractObject, AllocSite
    from .variable import Variable, FieldAccess
    from .heap_model import Field
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager
    from .constraints import ConstraintManager
    from pyflow.analysis.alias.kcfa.ir import IRModule
    from .variable import VariableFactory, VariableKind
    from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph, CallEdge
    from .context import CallSite, AbstractContext, Scope

__all__ = [
    "PointerFlowGraph",
    "PointerFlowEdge",
    "PointerFlowNode",
    "NormalNode",
    "GuardNode",
    "SelectorNode",
    "ClassBindingNode",
    "InstanceBindingNode",
    "PointerFlowKind",
]


class PointerFlowKind(Enum):
    """Kinds of points-to flow in pointer flow graph."""

    NORMAL = "normal"
    INHERIT = "inherit"
    INSTANCE = "instance"


@dataclass(frozen=True, eq=False)
class PointerFlowEdge:
    """A directed, typed points-to flow between two graph nodes.

    ``INHERIT`` edges rebind methods and class-owned objects to a subclass;
    ``INSTANCE`` edges bind class members to an instance; normal edges preserve
    the incoming points-to set unchanged.
    """

    source: "PointerFlowNode"
    target: "PointerFlowNode"
    kind: PointerFlowKind
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        assert isinstance(self.source, PointerFlowNode)
        assert isinstance(self.target, PointerFlowNode)
        assert (
            self.source != self.target
        ), f"source and target cannot be the same: {self.source} -> {self.target}"
        if self.kind == PointerFlowKind.INHERIT:
            assert isinstance(self.target, NormalNode) and isinstance(
                self.target.var.content.obj, ClassObject
            )
        if self.kind == PointerFlowKind.INSTANCE:
            assert isinstance(self.target, NormalNode) and isinstance(
                self.target.var.content.obj, InstanceObject
            )
        object.__setattr__(self, "_cached_hash", hash((self.source, self.target, self.kind)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not PointerFlowEdge:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return (
            self.kind == other.kind and self.target == other.target and self.source == other.source
        )

    def flow_through(self, pts: "PointsToSet") -> "PointsToSet":
        if self.kind == PointerFlowKind.INHERIT:
            return pts.inherit_to(self.target.var.content.obj)
        elif self.kind == PointerFlowKind.INSTANCE:
            return pts.deliver_into(self.target.var.content.obj)
        else:
            return pts


class PointerFlowNode:
    """Base class for nodes that may transform incoming points-to facts."""

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class NormalNode(PointerFlowNode):
    """A context-qualified variable node that accepts all incoming objects."""

    var: Ctx[Any]
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        assert isinstance(self.var, Ctx), f"var must be a Ctx, but got {type(self.var)}"
        object.__setattr__(self, "_cached_hash", hash(self.var))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not NormalNode:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.var == other.var

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        return pts


@dataclass(frozen=True, eq=False)
class ClassBindingNode(PointerFlowNode):
    """Rebind inherited method objects to the class being looked up."""

    class_obj: ClassObject
    lookup_key: Any
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_cached_hash", hash((self.class_obj, self.lookup_key)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not ClassBindingNode:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.class_obj == other.class_obj and self.lookup_key == other.lookup_key

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        return pts.inherit_to(self.class_obj)


@dataclass(frozen=True, eq=False)
class InstanceBindingNode(PointerFlowNode):
    """Bind method objects to an instance without inventing a heap field."""

    instance_obj: InstanceObject
    lookup_key: Any
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_cached_hash", hash((self.instance_obj, self.lookup_key)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not InstanceBindingNode:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.instance_obj == other.instance_obj and self.lookup_key == other.lookup_key

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        return pts.deliver_into(self.instance_obj)


class GuardNode(PointerFlowNode):
    """Filter incoming objects with a caller-provided guard function."""

    def __init__(self, guard: "Callable[[PointerFlowEdge, PointsToSet], PointsToSet]"):
        self.guard = guard
        # Guards may bind methods or depend on solver state. Retain the
        # accepted bits so validation never replays their callbacks.
        self.accepted_mask = 0

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        accepted = self.guard(edge, pts)
        self.accepted_mask |= (
            accepted.objs_mask | accepted.classmethods_mask | accepted.instancemethods_mask
        )
        return accepted


class SelectorNode(PointerFlowNode):
    """Monotonically merge priority candidates.

    Priority cannot safely be inferred from the first non-empty points-to set:
    an earlier candidate may become non-empty later, after lower-priority facts
    have already escaped into the union-only solver.  Definite precedence is
    therefore resolved structurally by the caller; this node conservatively
    merges all remaining ``may exist`` candidates and is independent of
    worklist order.
    """

    edges: Dict[PointerFlowEdge, int]
    least_index: int

    def __init__(self, least_index: int = -1):
        self.edges = {}
        self.least_index = least_index

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def add_edge(self, edge: PointerFlowEdge, index: int):
        self.edges[edge] = index

    def flow_through(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        """Pass every candidate selected by the caller's presence analysis."""
        assert edge in self.edges, f"edge {edge} not found in selector node"
        return pts


_EMPTY_EDGES = frozenset()


class PointerFlowGraph:
    """Store and evaluate points-to inclusion edges.

    The graph owns no points-to sets itself.  :meth:`propagate` transforms a
    delta along outgoing edges and returns the target/delta pairs that the
    solver should enqueue.
    """

    # TODO maybe object can be grouped by age, and too old objects should not be propagated.

    succs: Dict[PointerFlowNode, Set[PointerFlowEdge]]
    preds: Dict[PointerFlowNode, Set[PointerFlowEdge]]
    nodes: Set[PointerFlowNode]
    edges: Set[PointerFlowEdge]

    def __init__(self, debug_monitor=None):
        """Initialize pointer flow graph.

        Args:
            debug_monitor: Optional DebugMonitor instance for tracking
        """
        self.succs = {}
        self.preds = {}
        self.nodes = set()
        self.edges = set()
        self._edge_ids: Dict[PointerFlowEdge, str] = {}
        self._redirections: Dict[NormalNode, NormalNode] = {}
        self._scc_members: Dict[NormalNode, List[NormalNode]] = {}
        self._nodes_with_new_edges: Set[NormalNode] = set()
        self._prev_num_edges: int = 0
        self.cycle_elimination_runs: int = 0
        self.cycle_nodes_collapsed: int = 0

        # Debug monitoring
        self._debug_monitor = debug_monitor
        self._edge_activation_counts: Dict[PointerFlowEdge, int] = {}
        self._edge_object_flow: Dict[PointerFlowEdge, int] = {}

    def propagate(
        self, node: PointerFlowNode, pts: "PointsToSet"
    ) -> "List[Tuple[PointerFlowNode, PointsToSet]]":
        """Propagate a points-to delta through every live outgoing edge."""
        assert isinstance(node, PointerFlowNode), f"node must be a PFNode, but got {type(node)}"
        edges = self.succs.get(node)
        if not edges:
            return []
        result = []
        edge_counts = self._edge_activation_counts
        edge_flow = self._edge_object_flow
        debug_monitor = self._debug_monitor
        track_debug = bool(debug_monitor and debug_monitor.enabled and debug_monitor.track_pfg)
        if debug_monitor is not None:
            for succ_edge in edges:
                succ_pts = succ_edge.flow_through(pts)
                if succ_pts.is_empty():
                    continue
                target = succ_edge.target
                succ_pts = target.flow_through(succ_edge, succ_pts)
                if succ_pts.is_empty():
                    continue

                num_objects = len(succ_pts)
                edge_counts[succ_edge] = edge_counts.get(succ_edge, 0) + 1
                edge_flow[succ_edge] = edge_flow.get(succ_edge, 0) + num_objects

                if track_debug:
                    edge_id = self._edge_ids.get(succ_edge)
                    if edge_id is None:
                        edge_id = f"pfg-edge-{len(self._edge_ids)}"
                        self._edge_ids[succ_edge] = edge_id
                    debug_monitor.record_pfg_edge_activated(edge_id, num_objects)

                result.append((target, succ_pts))
        else:
            for succ_edge in edges:
                succ_pts = succ_edge.flow_through(pts)
                if succ_pts.is_empty():
                    continue
                target = succ_edge.target
                succ_pts = target.flow_through(succ_edge, succ_pts)
                if not succ_pts.is_empty():
                    result.append((target, succ_pts))
        return result

    def representative(self, node: PointerFlowNode) -> PointerFlowNode:
        """Read a representative without rewriting parent links during queries."""
        while node in self._redirections:
            node = self._redirections[node]
        return node

    def get_representative(self, node: PointerFlowNode) -> PointerFlowNode:
        """Return the current cycle-collapsed representative for ``node``."""
        if type(node) is not NormalNode:
            return node
        redirections = self._redirections
        parent = redirections.get(node)
        if parent is None:
            return node
        root = parent
        while True:
            nxt = redirections.get(root)
            if nxt is None:
                break
            root = nxt
        cur = node
        while cur is not root:
            nxt = redirections[cur]
            redirections[cur] = root
            cur = nxt
        return root

    def equivalence_members(self, node: PointerFlowNode) -> Tuple[PointerFlowNode, ...]:
        """Return all nodes sharing ``node``'s collapsed equivalence class."""
        rep = self.get_representative(node)
        if type(rep) is not NormalNode:
            return (rep,)
        extra = self._scc_members.get(rep)
        if not extra:
            return (rep,)
        return (rep, *extra)

    def normal_succs(self, node: PointerFlowNode) -> List[NormalNode]:
        """Return successors connected via ``NORMAL`` edges to ``NormalNode``s."""
        edges = self.succs.get(node)
        if not edges:
            return []
        return [
            edge.target
            for edge in edges
            if edge.kind is PointerFlowKind.NORMAL and type(edge.target) is NormalNode
        ]

    def should_eliminate_cycles(self, *, min_edges: int = 100, factor: float = 1.2) -> bool:
        """Return True when new edges warrant an SCC cycle-elimination pass."""
        if not self._nodes_with_new_edges:
            return False
        num_edges = len(self.edges)
        return num_edges >= min_edges and num_edges >= self._prev_num_edges * factor

    def add_edge(self, edge: PointerFlowEdge) -> bool:
        """Add ``edge`` and return whether it was new to the graph."""
        if edge in self.edges:
            return False
        self.edges.add(edge)
        src = edge.source
        tgt = edge.target
        succ_set = self.succs.get(src)
        if succ_set is None:
            self.succs[src] = {edge}
        else:
            succ_set.add(edge)
        pred_set = self.preds.get(tgt)
        if pred_set is None:
            self.preds[tgt] = {edge}
        else:
            pred_set.add(edge)
        self.nodes.add(src)
        self.nodes.add(tgt)
        if (
            edge.kind is PointerFlowKind.NORMAL
            and type(src) is NormalNode
            and type(tgt) is NormalNode
        ):
            self._nodes_with_new_edges.add(src)
        if self._debug_monitor is not None:
            self._edge_ids[edge] = f"pfg-edge-{len(self._edge_ids)}"
        return True

    def remove_edge(self, edge: PointerFlowEdge) -> None:
        """Remove ``edge`` from adjacency indices and the edge set."""
        if edge not in self.edges:
            return
        self.edges.remove(edge)
        src = edge.source
        tgt = edge.target
        succ_set = self.succs.get(src)
        if succ_set is not None:
            succ_set.discard(edge)
            if not succ_set:
                del self.succs[src]
        pred_set = self.preds.get(tgt)
        if pred_set is not None:
            pred_set.discard(edge)
            if not pred_set:
                del self.preds[tgt]

    def redirect_node(self, node: NormalNode, rep: NormalNode) -> None:
        """Collapse ``node`` into ``rep``, rewiring edges and preserving invariants."""
        if node == rep:
            return
        self._nodes_with_new_edges.discard(node)

        for edge in list(self.succs.get(node, ())):
            self.remove_edge(edge)
            tgt = edge.target
            if edge.kind is PointerFlowKind.NORMAL and type(tgt) is NormalNode:
                tgt_rep = self.get_representative(tgt)
                if tgt_rep != rep:
                    self.add_edge(PointerFlowEdge(rep, tgt_rep, PointerFlowKind.NORMAL))
            elif tgt != rep:
                new_edge = PointerFlowEdge(rep, tgt, edge.kind)
                if isinstance(tgt, SelectorNode):
                    idx = tgt.edges.get(edge)
                    if idx is not None:
                        tgt.add_edge(new_edge, idx)
                self.add_edge(new_edge)

        for edge in list(self.preds.get(node, ())):
            if edge.kind is not PointerFlowKind.NORMAL:
                # INHERIT/INSTANCE targets carry ClassObject/InstanceObject
                # invariants; keep those edges and resolve target on flow.
                continue
            self.remove_edge(edge)
            src = edge.source
            src_rep = self.get_representative(src) if type(src) is NormalNode else src
            if src_rep != rep:
                self.add_edge(PointerFlowEdge(src_rep, rep, PointerFlowKind.NORMAL))

        self._redirections[node] = rep
        members = self._scc_members.setdefault(rep, [])
        members.append(node)
        absorbed = self._scc_members.pop(node, None)
        if absorbed:
            for sub in absorbed:
                self._redirections[sub] = rep
                members.append(sub)
        self.cycle_nodes_collapsed += 1
        if node not in self.succs and node not in self.preds:
            self.nodes.discard(node)

    def collapsed_equivalence_edges(self) -> List[PointerFlowEdge]:
        """Return bidirectional ``NORMAL`` edges representing collapsed SCCs."""
        edges: List[PointerFlowEdge] = []
        for rep, members in self._scc_members.items():
            for member in members:
                edges.append(PointerFlowEdge(rep, member, PointerFlowKind.NORMAL))
                edges.append(PointerFlowEdge(member, rep, PointerFlowKind.NORMAL))
        return edges

    def flow_through_edge(self, edge: PointerFlowEdge, pts: "PointsToSet") -> "PointsToSet":
        """Apply both edge-level and target-node flow transformations."""
        return edge.target.flow_through(edge, edge.flow_through(pts))

    def get_succs(self, var: PointerFlowNode) -> Set[PointerFlowEdge]:
        """Return outgoing edges for ``var``."""
        return self.succs.get(var, _EMPTY_EDGES)

    def get_preds(self, var: PointerFlowNode) -> Set[PointerFlowEdge]:
        """Return incoming edges for ``var``."""
        return self.preds.get(var, _EMPTY_EDGES)

    def get_nodes(self) -> Set[PointerFlowNode]:
        """Return all nodes currently present in the graph."""
        return self.nodes

    def get_edges(self) -> Set[PointerFlowEdge]:
        """Return all edges currently present in the graph."""
        return self.edges

    def get_edge_statistics(self) -> Dict[str, Any]:
        """Get PFG edge activation statistics.

        Returns:
            Dictionary with edge statistics:
            - total_edges: Total number of edges
            - activated_edges: Number of edges that activated at least once
            - dead_edges: Number of edges that never activated
            - total_activations: Sum of all activation counts
            - total_object_flow: Total objects flowed through all edges
            - most_active_edges: Top edges by activation count
            - least_active_edges: Edges with low activation
        """
        activated = [e for e, count in self._edge_activation_counts.items() if count > 0]
        dead = [e for e in self.edges if e not in self._edge_activation_counts]

        # Sort by activation count
        sorted_by_count = sorted(
            self._edge_activation_counts.items(), key=lambda x: x[1], reverse=True
        )

        # Sort by object flow
        sorted_by_flow = sorted(self._edge_object_flow.items(), key=lambda x: x[1], reverse=True)

        return {
            "total_edges": len(self.edges),
            "activated_edges": len(activated),
            "dead_edges": len(dead),
            "activation_rate": len(activated) / len(self.edges) if self.edges else 0.0,
            "total_activations": sum(self._edge_activation_counts.values()),
            "total_object_flow": sum(self._edge_object_flow.values()),
            "avg_activations_per_edge": (
                sum(self._edge_activation_counts.values()) / len(activated) if activated else 0.0
            ),
            "avg_object_flow_per_edge": (
                sum(self._edge_object_flow.values()) / len(activated) if activated else 0.0
            ),
            "most_active_edges": [
                {"edge_id": self._edge_ids[e], "kind": e.kind.value, "count": count}
                for e, count in sorted_by_count[:10]
            ],
            "highest_flow_edges": [
                {"edge_id": self._edge_ids[e], "kind": e.kind.value, "objects": flow}
                for e, flow in sorted_by_flow[:10]
            ],
        }
