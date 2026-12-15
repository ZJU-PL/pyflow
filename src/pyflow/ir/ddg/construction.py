"""
Data Dependence Graph (DDG) construction.

Constructs Data Dependence Graphs from control-flow graphs (via
``construct_from_cfg``) or explicit operation/slot graphs (via
``construct_from_graph``).
"""

from collections import deque
from typing import Any, Dict, List, Set, Tuple

from pyflow.ir.cfg import graph as cfg_graph
from pyflow.ir.core import ensure_code_indexed
from pyflow.ir.core.storage import (
    AttributeStorage,
    GlobalStorage,
    LocalStorage,
    SubscriptStorage,
    UnknownStorage,
)
from .graph import DataDependenceGraph, DDGNode, Entry, Exit, OpNode, SlotNode
from .options import DDGConstructionOptions


class MalformedForwardingCycleError(ValueError):
    """Raised when a dataflow slot's forwarding chain contains a cycle."""


def _memory_slot_key(
    slot: Any, aliases=None, parameter_symbols=(), *, assume_distinct_parameters=True
) -> Any:
    """Return a stable identity for the storage location of *slot*.

    Dataflow slots are value versions, not storage locations: a store to a
    field creates a fresh ``FieldNode`` and a later load may canonicalize to
    that version.  Memory dependences must group all versions of the same
    storage (for example ``AttributeStorage(base=c, field='x')``), otherwise
    a later write never shares a key with an earlier read/write and WAR/WAW
    edges disappear.
    """

    def canonicalize(value):
        seen: List[Any] = []
        while value is not None:
            if any(candidate is value for candidate in seen):
                raise MalformedForwardingCycleError(
                    f"cyclic forwarding chain for {type(value).__qualname__}"
                )
            seen.append(value)
            replacement = value
            if hasattr(replacement, "getForward"):
                replacement = replacement.getForward()
            if hasattr(replacement, "canonical"):
                try:
                    replacement = replacement.canonical()
                except AttributeError:
                    # A dead Split may have been optimized away while a
                    # removed slot still points at it.  Treat the slot as
                    # unforwarded instead of aborting DDG construction.
                    replacement = None
            if replacement is value:
                break
            value = replacement
        return value

    canonical = canonicalize(slot)

    aliases = aliases or {}
    parameter_symbols = parameter_symbols or ()

    def canonical_storage(storage, seen=None):
        # Alias maps can be cyclic (a = b.x; b = a.y).  Track the concrete
        # storage objects on the current resolution path and collapse cycles
        # to one conservative location instead of recursing forever.
        seen = set() if seen is None else seen
        marker = id(storage)
        if marker in seen:
            return ("alias-cycle",)
        seen.add(marker)
        if isinstance(storage, GlobalStorage):
            return ("global", storage.name)
        if isinstance(storage, LocalStorage):
            symbol = aliases.get(storage.symbol, storage.symbol)
            seen_symbols = set()
            while hasattr(symbol, "scope") and symbol in aliases:
                if symbol in seen_symbols:
                    return ("alias-cycle",)
                seen_symbols.add(symbol)
                replacement = aliases[symbol]
                if replacement == symbol:
                    break
                symbol = replacement
            if isinstance(symbol, tuple):
                return symbol
            if isinstance(symbol, (AttributeStorage, LocalStorage, SubscriptStorage)):
                return canonical_storage(symbol, seen)
            if symbol in parameter_symbols and not assume_distinct_parameters:
                # Parameters may alias at the call site.  Treat their field
                # bases as a single conservative parameter location.
                return ("parameter-base",)
            return LocalStorage(symbol)
        if isinstance(storage, AttributeStorage):
            return AttributeStorage(canonical_storage(storage.base, seen), storage.field)
        if isinstance(storage, SubscriptStorage):
            return SubscriptStorage(canonical_storage(storage.base, seen), storage.key)
        return storage

    slot_name = canonicalize(getattr(canonical, "name", None))
    if isinstance(slot_name, UnknownStorage):
        # Opaque calls model reads and writes with different UnknownStorage
        # kinds (call-read / call-write).  They still refer to the same
        # unrefined heap, so all unknown storage aliases conservatively.
        return UnknownStorage("unknown")
    if slot_name is not None and (hasattr(slot_name, "object") or hasattr(slot_name, "slotName")):
        return slot_name

    slot_object = canonicalize(getattr(canonical, "object", None))
    if slot_object is not None:
        return (slot_object, slot_name)

    if slot_name is not None:
        # Immutable StorageLocation identities (LocalStorage,
        # AttributeStorage, GlobalStorage, ...) already distinguish the base
        # object and the field, and they are shared by every value version.
        return canonical_storage(slot_name)

    names = canonicalize(getattr(canonical, "names", None))
    if names:
        return tuple(names)

    return canonical


class DDGConstructor(object):
    """Constructs Data Dependence Graphs from CFGs or explicit op/slot graphs."""

    __slots__ = ("ddg", "options")

    def __init__(self, options: DDGConstructionOptions = DDGConstructionOptions()):
        """Initialize a DDG constructor."""
        self.ddg = DataDependenceGraph()
        self.options = options

    def construct_from_graph(self, source_graph: Any) -> DataDependenceGraph:
        """Construct a DDG from an explicit operation/slot graph."""
        code = getattr(source_graph, "code", None)
        if code is not None:
            try:
                ensure_code_indexed(code)
            except (KeyError, ValueError, AttributeError):
                pass
        self.ddg = DataDependenceGraph(code)

        self._index_graph(source_graph)
        self._connect_def_use()
        self._connect_memory_dependencies()
        self._prune_unconnected_nodes()
        return self.ddg

    def construct_from_cfg(self, cfg):
        """Build source dependences from cyclic CFG control-flow paths."""
        from .cfg_construction import CFGDependences

        ensure_code_indexed(cfg.code)
        self.ddg = DataDependenceGraph(cfg.code)
        self.ddg.assumptions = {
            "primitive_intrinsics": self.options.assume_primitive_intrinsics,
            "distinct_parameters": self.options.assume_distinct_parameters,
        }
        result = CFGDependences(self, cfg).construct()
        self._prune_unconnected_nodes()
        return result

    def _prune_unconnected_nodes(self) -> None:
        """Drop isolated nodes, retaining Entry/Exit anchors."""
        kept = []
        removed = set()
        for node in self.ddg.nodes:
            if node.edges_in or node.edges_out or isinstance(node.ir_node, (Entry, Exit)):
                kept.append(node)
            else:
                removed.add(node)
        if not removed:
            return
        self.ddg.nodes = kept
        self.ddg.op_node_map = {
            ir: node for ir, node in self.ddg.op_node_map.items() if node not in removed
        }
        self.ddg.slot_node_map = {
            ir: node for ir, node in self.ddg.slot_node_map.items() if node not in removed
        }

    def _index_op(self, op: OpNode) -> DDGNode:
        return self.ddg.get_or_create_op_node(op)

    def _index_slot(self, slot: SlotNode) -> DDGNode:
        return self.ddg.get_or_create_slot_node(slot)

    def _index_graph(self, source_graph: Any) -> None:
        """Index all operations and slots reachable from graph roots."""
        roots = [source_graph.entry]
        existing = getattr(source_graph, "existing", None)
        if isinstance(existing, dict):
            roots.extend(existing.values())
        for optional_attr in ("null", "exit"):
            node = getattr(source_graph, optional_attr, None)
            if node is not None:
                roots.append(node)

        visited = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)

            if isinstance(node, OpNode):
                self._index_op(node)
            elif isinstance(node, SlotNode):
                self._index_slot(node)

            for nxt in node.forward():
                if nxt not in visited:
                    stack.append(nxt)

    def _connect_def_use(self) -> None:
        """
        Connect definition-use pairs in the DDG.

        For each slot, creates explicit def-use edges through the slot node.
        Definitions flow from the defining operation into the slot; uses flow
        from the slot into each consuming operation.

        **Def-Use Connection:**
        - A slot's definition is stored in its `defn` attribute (the operation that defines it)
        - A slot's uses are found via `forward()` traversal (operations that read from it)
        - Creates edges: def_op -> slot -> use_op

        **Edge Labels:**
        Edges are labeled with the slot representation for debugging and
        visualization purposes.
        """
        # Materialize slot nodes in the DDG instead of leaving them isolated.
        # Definitions flow into the slot node; each use flows out of it.
        label_cache: Dict[int, Tuple[Any, str]] = {}

        def slot_label(ir_slot: Any) -> str:
            # Versions of a local share one ``names`` set, and repr() of a
            # merged local lists every name.  Cache per shared set so label
            # construction stays linear, and truncate the debug-only text so a
            # large module does not embed a huge label in every edge.
            names = getattr(ir_slot, "names", None)
            anchor = names if names else ir_slot
            cached = label_cache.get(id(anchor))
            if cached is not None and cached[0] is anchor:
                return cached[1]
            label = repr(ir_slot)
            if len(label) > 120:
                label = label[:117] + "..."
            label_cache[id(anchor)] = (anchor, label)
            return label

        for ir_slot, slot_node in list(self.ddg.slot_node_map.items()):
            label = slot_label(slot_node.ir_node)
            if hasattr(ir_slot, "defn") and ir_slot.defn is not None:
                def_op = ir_slot.defn
                def_ddg = self.ddg.get_or_create_op_node(def_op)
                def_ddg.add_edge_to(slot_node, "def-use", label=label)

            # DDG slots expose forward() returning operations that read from them.
            for user in ir_slot.forward():
                use_ddg = self.ddg.get_or_create_op_node(user)
                slot_node.add_edge_to(use_ddg, "def-use", label=label)

    def _connect_memory_dependencies(self) -> None:
        """Add conservative memory dependencies for heap operations."""
        ir_ops = list(self.ddg.op_node_map)
        op_nodes = {ir: self.ddg.get_or_create_op_node(ir) for ir in ir_ops}
        op_set = set(ir_ops)

        def operation_successors(ir_op):
            result = set()
            for child in ir_op.forward():
                if isinstance(child, OpNode):
                    result.add(child)
                elif isinstance(child, SlotNode):
                    result.update(user for user in child.forward() if isinstance(user, OpNode))
            return result & op_set

        # Three distinct categories: true reads (RAW), pseudo reads (WAR),
        # and writes (WAW).  Treating pseudo reads as true reads made every
        # write emit a spurious RAW edge from the previous write.
        accesses: Dict[Any, Tuple[Set[Any], Set[Any], Set[Any]]] = {}
        ops_by_location: Dict[Any, List[Any]] = {}
        for ir in ir_ops:
            values: List[Any] = []
            for attribute in ("heapReads", "heapPsedoReads", "heapModifies"):
                entries = getattr(ir, attribute, None)
                values.append(entries.values() if isinstance(entries, dict) else ())
            true_reads, pseudo_reads, writes = (
                {
                    _memory_slot_key(
                        slot,
                        assume_distinct_parameters=self.options.assume_distinct_parameters,
                    )
                    for slot in group
                }
                for group in values
            )
            accesses[ir] = (true_reads, pseudo_reads, writes)
            for key in true_reads | pseudo_reads | writes:
                ops_by_location.setdefault(key, []).append(ir)

        successors: Dict[Any, Set[Any]] = {ir: operation_successors(ir) for ir in ir_ops}

        predecessors: Dict[Any, Set[Any]] = {ir: set() for ir in ir_ops}
        for source, targets in successors.items():
            for target in targets:
                predecessors[target].add(source)

        relevant_locations: List[Any] = []
        external_locations: List[Any] = []
        for key, accessing_ops in ops_by_location.items():
            # Opaque calls all conservatively touch the same external heap.
            # Expanding that single summary location into every pair of
            # accesses is quadratic. Track nearest predecessor accesses on
            # each graph path, preserving branch alternatives and back-edges.
            if isinstance(key, UnknownStorage):
                external_locations.append(key)
                continue
            writes_count = sum(1 for ir in accessing_ops if key in accesses[ir][2])
            # Even a single write can produce a loop-carried WAW self-edge.
            if writes_count > 0:
                relevant_locations.append(key)

        for key in external_locations:
            accessing_ops = set(ops_by_location[key])
            incoming, outgoing = {}, {}
            pending = deque(accessing_ops)
            queued = set(pending)
            while pending:
                ir = pending.popleft()
                queued.discard(ir)
                before = frozenset(
                    earlier
                    for predecessor in predecessors[ir]
                    for earlier in outgoing.get(predecessor, ())
                )
                after = frozenset((ir,)) if ir in accessing_ops else before
                if (
                    incoming.get(ir, frozenset()) == before
                    and outgoing.get(ir, frozenset()) == after
                ):
                    continue
                incoming[ir], outgoing[ir] = before, after
                for successor in successors[ir]:
                    if successor not in queued:
                        queued.add(successor)
                        pending.append(successor)
            for later in accessing_ops:
                for earlier in incoming.get(later, ()):
                    self.ddg.add_mem_dep(
                        op_nodes[earlier], op_nodes[later], label="EXTERNAL", location=key
                    )

        # Solve one abstract location at a time.  The forward state tracks
        # only reaching writes: a write kills all earlier writes, so this set
        # stays proportional to the number of open paths (join fan-in) rather
        # than growing along a long chain of reads.  Reads-since-write are
        # recovered backwards from each write instead; storing them in every
        # forward state caused quadratic set copying for long read sequences.
        empty_state: Any = frozenset()
        for key in sorted(relevant_locations, key=repr):
            in_writes: Dict[Any, Any] = {}
            out_writes: Dict[Any, Any] = {}
            start_ops = ops_by_location[key]
            worklist = deque(start_ops)
            queued = set(start_ops)

            while worklist:
                ir = worklist.popleft()
                queued.discard(ir)

                reaching_writes = set()
                for predecessor in predecessors[ir]:
                    reaching_writes.update(out_writes.get(predecessor, empty_state))
                incoming = frozenset(reaching_writes)

                _, _, writes = accesses[ir]
                if key in writes:
                    outgoing = frozenset((ir,))
                else:
                    outgoing = incoming

                if incoming == in_writes.get(ir, empty_state) and outgoing == out_writes.get(
                    ir, empty_state
                ):
                    continue
                in_writes[ir] = incoming
                out_writes[ir] = outgoing
                for successor in successors[ir]:
                    if successor not in queued:
                        queued.add(successor)
                        worklist.append(successor)

            def reads_reaching(write_op):
                """True/pseudo reads that reach *write_op* before any write."""
                readers = set()
                visited = set()
                pending = list(predecessors[write_op])
                while pending:
                    current = pending.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    current_writes = accesses[current][2]
                    if key not in current_writes:
                        current_reads = accesses[current][0] | accesses[current][1]
                        if key in current_reads:
                            readers.add(current)
                        pending.extend(predecessors[current])
                return readers

            for ir in start_ops:
                true_reads, _, writes = accesses[ir]
                op = op_nodes[ir]
                reaching_writes = in_writes.get(ir, empty_state)
                if key in true_reads:
                    for writer in reaching_writes:
                        self.ddg.add_mem_dep(op_nodes[writer], op, label="RAW", location=key)
                if key in writes:
                    for writer in reaching_writes:
                        self.ddg.add_mem_dep(op_nodes[writer], op, label="WAW", location=key)
                    for reader in reads_reaching(ir):
                        self.ddg.add_mem_dep(op_nodes[reader], op, label="WAR", location=key)


def construct_ddg(
    target: Any,
    *,
    options: DDGConstructionOptions = DDGConstructionOptions(),
) -> DataDependenceGraph:
    """Construct a DDG from a CFG or explicit operation/slot graph."""
    constructor = DDGConstructor(options)
    if isinstance(target, cfg_graph.Code):
        return constructor.construct_from_cfg(target)
    return constructor.construct_from_graph(target)
