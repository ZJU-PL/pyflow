"""
Data Dependence Graph (DDG) for PyFlow.

Constructs intraprocedural Data Dependence Graphs directly from CFGs (and
explicit operation/slot graphs), tracking both local def-use edges and
conservative memory hazards (RAW, WAR, WAW, and opaque-call ordering).
"""

from .graph import (
    DataDependenceGraph,
    DDGEdge,
    DDGNode,
    Entry,
    ExistingNode,
    Exit,
    FieldNode,
    GenericOp,
    LocalNode,
    OpNode,
    SlotNode,
)
from .construction import construct_ddg, DDGConstructor, MalformedForwardingCycleError
from .dump import dump_ddg, DDGDumper, dump_ddg_to_directory
from .options import DDGConstructionOptions

__all__ = [
    "DataDependenceGraph",
    "DDGNode",
    "DDGEdge",
    "DDGConstructor",
    "DDGConstructionOptions",
    "Entry",
    "Exit",
    "ExistingNode",
    "FieldNode",
    "GenericOp",
    "LocalNode",
    "OpNode",
    "SlotNode",
    "MalformedForwardingCycleError",
    "construct_ddg",
    "DDGDumper",
    "dump_ddg",
    "dump_ddg_to_directory",
]
