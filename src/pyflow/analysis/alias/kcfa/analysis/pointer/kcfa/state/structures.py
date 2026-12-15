"""Core state data structures: Worklist, PointerCallGraph, AttributePresence, builtin tables."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, FrozenSet, Optional, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph, CallEdge
from pyflow.analysis.alias.kcfa.utils.common import Box

from ..builtin_types import BUILTIN_EXCEPTION_NAMES, INT_CONVERSION_METHODS
from ..context import CallSite, Ctx, Scope
from ..heap_model import attr, dynamic_attr
from ..pointer_flow_graph import NormalNode, PointerFlowNode
from ..points_to_set import AnalysisArena, PointsToSet

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager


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
            "__rmul__",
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
            "issubset",
            "issuperset",
            "isdisjoint",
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
            "__rmul__",
        }
    ),
    "iterator": frozenset({"__iter__", "__next__"}),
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
            "__rmul__",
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
            "__rmul__",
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
            "__rmul__",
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
            "translate",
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
            "__rmul__",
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
    "dict_values": frozenset(
        {
            "__iter__",
            "__len__",
            "__contains__",
        }
    ),
}
_BUILTIN_METHODS_BY_TYPE["int"] |= INT_CONVERSION_METHODS
_BUILTIN_METHODS_BY_TYPE["slice"] = frozenset({"indices"})
_BUILTIN_METHODS_BY_TYPE["bool"] |= INT_CONVERSION_METHODS
_BUILTIN_METHODS_BY_TYPE["dict_items"] = _BUILTIN_METHODS_BY_TYPE["dict_keys"]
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
_BUILTIN_METHODS_BY_TYPE["UnionType"] = frozenset({"__or__", "__ror__"})
_BUILTIN_METHODS_BY_TYPE["ExceptionGroup"] = frozenset({"split", "subgroup", "derive"})
_BUILTIN_METHODS_BY_TYPE["BaseExceptionGroup"] = _BUILTIN_METHODS_BY_TYPE["ExceptionGroup"]
for _exc_name in BUILTIN_EXCEPTION_NAMES:
    _BUILTIN_METHODS_BY_TYPE[_exc_name] = _BUILTIN_METHODS_BY_TYPE.get(_exc_name, frozenset()) | {
        "add_note",
        "with_traceback",
    }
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

    def add_edge(self, edge: CallEdge[Ctx[CallSite], Scope]):
        super().add_edge(edge)
        self.plain_edges.add((edge.callsite.content, edge.callee.stmt))

    def has_edge(self, edge: CallEdge[Ctx[CallSite], Scope]):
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
        resolve_node: Optional[Callable[[PointerFlowNode], PointerFlowNode]] = None,
    ):
        if policy not in ("fifo", "lifo", "random"):
            raise ValueError(f"unsupported worklist policy: {policy}")
        self.policy = policy
        self._random = random.Random(seed)
        self.arena = arena
        self._resolve_node = resolve_node
        self.items_list = deque()
        self.items_dict = {}
        self._next_index = 0

    def add(self, content: Tuple[Scope, PointerFlowNode, PointsToSet]):
        scope, node, pts = content
        if self._resolve_node is not None:
            node = self._resolve_node(node)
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

    def retarget_nodes(self, get_rep: Callable[[PointerFlowNode], PointerFlowNode]) -> None:
        """Merge queued entries for cycle-collapsed nodes onto their representatives."""
        if not self.items_dict:
            return
        retargeted = []
        for node in list(self.items_dict):
            rep = get_rep(node)
            if rep is not node and rep != node:
                scope, _, box = self.items_dict.pop(node)
                retargeted.append((scope, rep, box.val))
        if not retargeted:
            return
        self.items_list = deque(item for item in self.items_list if item[1] in self.items_dict)
        for scope, rep, pts in retargeted:
            rep_scope = rep.var.scope if isinstance(rep, NormalNode) else scope
            self.add((rep_scope, rep, pts))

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
