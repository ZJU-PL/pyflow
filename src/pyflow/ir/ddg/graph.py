"""Data Dependence Graph (DDG) data structures.

This module defines the core data structures for representing Data Dependence
Graphs (``DDGNode``, ``DDGEdge``, ``DataDependenceGraph``) along with the
lightweight IR operation/slot descriptors used when projecting CFGs and
explicit slot graphs into DDGs.
"""

from typing import Any, Dict, List, Set


class OpNode:
    """Base descriptor for an operation node wrapped by a ``DDGNode``."""

    __slots__ = ()

    def __init__(self, _hyperblock: Any = None):
        pass

    def forward(self):
        return ()

    def reverse(self):
        return ()


class Entry(OpNode):
    """Function entry operation anchor."""

    __slots__ = ()

    def __init__(self, _hyperblock: Any = None):
        pass

    def __repr__(self) -> str:
        return "entry()"


class Exit(OpNode):
    """Function exit operation anchor."""

    __slots__ = ()

    def __init__(self, _hyperblock: Any = None):
        pass

    def __repr__(self) -> str:
        return "exit()"


class GenericOp(OpNode):
    """Operation node wrapping an underlying AST/CFG operation."""

    __slots__ = ("op",)

    def __init__(self, _hyperblock: Any = None, op: Any = None):
        self.op = op if op is not None else _hyperblock

    def __repr__(self) -> str:
        return f"op({self.op!r})"


class SlotNode:
    """Base descriptor for a storage slot wrapped by a ``DDGNode``."""

    __slots__ = ()

    def __init__(self, _hyperblock: Any = None):
        pass

    def forward(self):
        return ()

    def reverse(self):
        return ()


class ExistingNode(SlotNode):
    """Slot node for pre-existing constant or external objects."""

    __slots__ = ("name", "ref")

    def __init__(self, name: Any, ref: Any = None):
        self.name = name
        self.ref = ref

    def __repr__(self) -> str:
        return f"exist({self.name!r})"


class LocalNode(SlotNode):
    """Slot node representing one or more local symbol occurrences."""

    __slots__ = ("names",)

    def __init__(self, _hyperblock: Any = None, names: Any = ()):
        self.names = names

    def __repr__(self) -> str:
        return "lcl(" + ", ".join(repr(name) for name in self.names) + ")"


class FieldNode(SlotNode):
    """Slot node representing an abstract heap/attribute/subscript storage key."""

    __slots__ = ("name",)

    def __init__(self, _hyperblock: Any = None, name: Any = None):
        self.name = name

    def __repr__(self) -> str:
        return f"field({self.name!r})"


class DDGEdge(object):
    """
    Represents a data dependence edge in the DDG.

    A DDG edge connects two nodes and represents a data dependence relationship.
    The edge kind indicates the type of dependence.

    **Edge Kinds:**
    - "def-use": Definition-use dependence (operation defines slot, another uses it)
    - "memory": Memory dependence (RAW, WAR, or WAW hazard)
    - "phi": Phi node dependence (for SSA form)

    **Edge Direction:**
    Edges point from producer (source) to consumer (target), indicating that
    the target depends on data produced by the source.

    Attributes:
        source: Source node (producer/definer)
        target: Target node (consumer/user)
        kind: Edge kind ("def-use", "memory", "phi", etc.)
        label: Optional label for additional information (e.g., slot name, "RAW")
    """

    __slots__ = ("source", "target", "kind", "label", "location")

    def __init__(
        self,
        source: "DDGNode",
        target: "DDGNode",
        kind: str,
        label: str = "",
        location: Any = None,
    ):
        """
        Initialize a data dependence edge.

        Args:
            source: Source node (producer)
            target: Target node (consumer)
            kind: Edge kind ("def-use", "memory", etc.)
            label: Optional label for additional information
        """
        self.source = source
        self.target = target
        self.kind = kind  # e.g., "def-use", "mem-read", "mem-write", "phi"
        self.label = label
        self.location = location

    def __repr__(self):
        return "DDGEdge(%r -> %r, %s)" % (self.source, self.target, self.kind)

    def __hash__(self):
        return hash((self.source, self.target, self.kind, self.label, self.location))

    def __eq__(self, other):
        return (
            isinstance(other, DDGEdge)
            and self.source is other.source
            and self.target is other.target
            and self.kind == other.kind
            and self.label == other.label
            and self.location == other.location
        )


class DDGNode(object):
    """
    Represents a node in the Data Dependence Graph.

    A DDG node wraps a DDG IR descriptor (either an OpNode or SlotNode) and
    tracks its data dependencies through incoming and outgoing edges.

    **Node Categories:**
    - "op": Operation node (wraps OpNode)
    - "slot": Slot node (wraps SlotNode)
    - "phi": Phi node (for SSA form, not currently used)

    **Dependency Tracking:**
    - edges_in: Edges from nodes this node depends on (producers)
    - edges_out: Edges to nodes that depend on this node (consumers)

    **Bidirectional Edges:**
    Edges are stored in both source and target nodes for efficient traversal
    in both directions (forward: find consumers, backward: find producers).

    Attributes:
        node_id: Unique identifier for this DDG node
        ir_node: The underlying OpNode or SlotNode descriptor
        category: Node category ("op", "slot", "phi")
        edges_in: Set of incoming edges (dependencies)
        edges_out: Set of outgoing edges (dependents)
    """

    __slots__ = (
        "node_id",
        "semantic_id",
        "ir_node",
        "category",
        "edges_in",
        "edges_out",
    )

    def __init__(
        self,
        node_id: int,
        ir_node: Any,
        category: str,
        semantic_id: Any = None,
    ):
        """
        Initialize a DDG node.

        Args:
            node_id: Unique identifier
            ir_node: The underlying OpNode or SlotNode descriptor
            category: Node category ("op", "slot", or "phi")
        """
        self.node_id = node_id
        self.semantic_id = semantic_id
        self.ir_node = ir_node  # OpNode, SlotNode, or SSA Phi/Local
        self.category = category  # "op", "slot", "phi"
        self.edges_in: Set[DDGEdge] = set()
        self.edges_out: Set[DDGEdge] = set()

    def add_edge_to(self, other: "DDGNode", kind: str, label: str = "", location: Any = None):
        """
        Add an edge from this node to another node.

        Creates a bidirectional edge, adding it to both nodes' edge sets.

        Args:
            other: Target node
            kind: Edge kind ("def-use", "memory", etc.)
            label: Optional edge label

        Returns:
            The created DDGEdge
        """
        edge = DDGEdge(self, other, kind, label, location)
        self.edges_out.add(edge)
        other.edges_in.add(edge)
        return edge

    def __repr__(self):
        return "DDGNode(%d,%s)" % (self.node_id, self.category)

    @property
    def stable_id(self) -> str:
        return str(self.semantic_id) if self.semantic_id is not None else f"ddg.{self.node_id}"

    def __hash__(self):
        return object.__hash__(self)

    def __eq__(self, other):
        return self is other


class DataDependenceGraph(object):
    """
    Main Data Dependence Graph class.

    This class represents a complete Data Dependence Graph constructed from
    a CFG or explicit op/slot graph. It maintains mappings from IR descriptors
    to DDG nodes and provides methods to query and manipulate the graph.

    **Node Management:**
    The graph maintains separate mappings for operation nodes and slot nodes,
    allowing efficient lookup by descriptor. Nodes are created on-demand
    and cached to ensure each descriptor has a unique DDG node.

    **Edge Management:**
    Provides convenience methods for adding common edge types:
    - add_def_use: Add definition-use edges
    - add_mem_dep: Add memory dependence edges

    **Graph Statistics:**
    The stats() method provides summary information about the graph structure.

    Attributes:
        nodes: List of all DDG nodes
        _id: Counter for generating unique node IDs
        op_node_map: Mapping from OpNode descriptor to DDGNode
        slot_node_map: Mapping from SlotNode descriptor to DDGNode
    """

    __slots__ = (
        "nodes",
        "_id",
        "op_node_map",
        "slot_node_map",
        "code",
        "catalog",
        "_semantic_counts",
        "assumptions",
    )

    def __init__(self, code=None):
        """Initialize an empty Data Dependence Graph."""
        self.nodes: List[DDGNode] = []
        self._id = 0
        self.op_node_map: Dict[Any, DDGNode] = {}
        self.slot_node_map: Dict[Any, DDGNode] = {}
        self.code = code
        self.catalog = getattr(code, "ir_catalog", None)
        self._semantic_counts: Dict[str, int] = {}
        self.assumptions = {}

    def _semantic_id(self, ir_node: Any, category: str):
        if self.catalog is None or self.code is None:
            return None
        operation = getattr(ir_node, "op", None)
        if operation is not None and self.catalog.has_node(operation, self.code):
            return self.catalog.node_id(operation, self.code)
        if category == "slot":
            for reference in getattr(ir_node, "names", ()):
                if self.catalog.has_value(reference, self.code):
                    return self.catalog.value_id(reference, self.code)
                if self.catalog.has_symbol(reference, self.code):
                    return self.catalog.symbol_id(reference, self.code)
        return None

    def _unique_semantic_id(self, identity: Any):
        """Disambiguate semantic identities shared by several IR versions.

        Catalog node/value identities are not unique for every DDG node:
        several value versions of one local can share a symbol id, and one AST
        operation may lower to multiple dataflow operations.  ``stable_id`` is
        used as the node identifier in text/JSON dumps, so duplicate identities
        must receive a deterministic ordinal suffix.
        """
        if identity is None:
            return None
        key = str(identity)
        count = self._semantic_counts.get(key, 0)
        self._semantic_counts[key] = count + 1
        return identity if count == 0 else f"{key}#{count}"

    def _new_id(self) -> int:
        """
        Generate a new unique node ID.

        Returns:
            Unique integer ID
        """
        nid = self._id
        self._id += 1
        return nid

    def get_or_create_op_node(self, ir_op: Any) -> DDGNode:
        """
        Get or create a DDG node for an operation descriptor.

        If a node already exists for this operation, returns it.
        Otherwise, creates a new node and caches it.

        Args:
            ir_op: OpNode descriptor

        Returns:
            DDGNode for the operation
        """
        node = self.op_node_map.get(ir_op)
        if node is None:
            node = DDGNode(
                self._new_id(),
                ir_op,
                "op",
                self._unique_semantic_id(self._semantic_id(ir_op, "op")),
            )
            self.nodes.append(node)
            self.op_node_map[ir_op] = node
        return node

    def get_or_create_slot_node(self, ir_slot: Any) -> DDGNode:
        """
        Get or create a DDG node for a slot descriptor.

        If a node already exists for this slot, returns it.
        Otherwise, creates a new node and caches it.

        Args:
            ir_slot: SlotNode descriptor

        Returns:
            DDGNode for the slot
        """
        node = self.slot_node_map.get(ir_slot)
        if node is None:
            node = DDGNode(
                self._new_id(),
                ir_slot,
                "slot",
                self._unique_semantic_id(self._semantic_id(ir_slot, "slot")),
            )
            self.nodes.append(node)
            self.slot_node_map[ir_slot] = node
        return node

    def add_def_use(self, def_node: DDGNode, use_node: DDGNode, label: str = ""):
        """
        Add a definition-use edge.

        Creates an edge from a defining operation to a using operation,
        indicating that the use depends on the definition.

        Args:
            def_node: Node that defines a value
            use_node: Node that uses the value
            label: Optional label (typically the slot name)

        Returns:
            The created DDGEdge
        """
        return def_node.add_edge_to(use_node, "def-use", label)

    def add_mem_dep(self, src: DDGNode, dst: DDGNode, label: str = "", location: Any = None):
        """
        Add a memory dependence edge.

        Creates an edge representing a memory dependence (RAW, WAR, or WAW).
        The label typically indicates the type ("RAW", "WAR", "WAW").

        Args:
            src: Source node (earlier operation)
            dst: Destination node (later operation)
            label: Dependence type ("RAW", "WAR", "WAW")

        Returns:
            The created DDGEdge
        """
        return src.add_edge_to(dst, "memory", label, location)

    def all_edges(self) -> List[DDGEdge]:
        """
        Get all edges in the graph.

        Returns:
            List of all DDGEdge objects
        """
        result: List[DDGEdge] = []
        for n in self.nodes:
            result.extend(n.edges_out)
        return sorted(
            result,
            key=lambda edge: (
                edge.source.node_id,
                edge.target.node_id,
                edge.kind,
                edge.label,
                repr(edge.location),
            ),
        )

    def stats(self) -> Dict[str, Any]:
        """
        Get statistics about the graph.

        Returns:
            Dictionary containing:
            - nodes: Total number of nodes
            - edges: Total number of edges
            - ops: Number of operation nodes
            - slots: Number of slot nodes
        """
        return {
            "nodes": len(self.nodes),
            "edges": len(self.all_edges()),
            "ops": sum(1 for n in self.nodes if n.category == "op"),
            "slots": sum(1 for n in self.nodes if n.category == "slot"),
        }
