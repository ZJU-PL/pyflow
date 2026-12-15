"""Canonical basic-block CFG construction for Python dataflow analyses."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Mapping

from pyflow.frontend.canonical import lower_function_to_graph, lower_module_to_graph
from pyflow.ir.canonical import BasicBlock, Branch, Exit, IRScopeGraph, Jump, Raise, Return

from ..solver import CFGEdge, ControlFlowGraph, EdgeKind

__all__ = [
    "CanonicalCFGBuilder",
    "CanonicalProcedureGraph",
    "find_function",
]


@dataclass(frozen=True)
class CanonicalProcedureGraph:
    """Canonical ``IRScopeGraph`` adapted onto the dataflow solver's CFG interface."""

    procedure: str
    ir_graph: IRScopeGraph
    graph: ControlFlowGraph[BasicBlock]
    normal_exit: BasicBlock
    blocks_by_id: Mapping[int, BasicBlock]


class CanonicalCFGBuilder:
    """Build a canonical :class:`ControlFlowGraph` from a Python AST function or module."""

    def __init__(self, procedure: str) -> None:
        self.procedure = procedure

    def build_from_graph(self, ir_graph: IRScopeGraph) -> CanonicalProcedureGraph:
        bmap = ir_graph.block_map()
        normal_exit = BasicBlock(
            block_id=-1,
            instrs=(),
            terminator=Exit(span=ir_graph.span),
            label="exit",
        )
        nodes = frozenset((*ir_graph.blocks, normal_exit))
        edges: list[CFGEdge[BasicBlock]] = []

        for blk in ir_graph.blocks:
            term = blk.terminator
            if isinstance(term, Jump):
                target = bmap.get(term.target)
                if target is not None:
                    edges.append(CFGEdge(blk, target, EdgeKind.NORMAL))
            elif isinstance(term, Branch):
                t_blk = bmap.get(term.true_target)
                f_blk = bmap.get(term.false_target)
                if t_blk is not None:
                    edges.append(CFGEdge(blk, t_blk, EdgeKind.TRUE))
                if f_blk is not None:
                    edges.append(CFGEdge(blk, f_blk, EdgeKind.FALSE))
            elif isinstance(term, (Return, Exit)):
                edges.append(CFGEdge(blk, normal_exit, EdgeKind.NORMAL))
            elif isinstance(term, Raise):
                pass

        for exc_edge in ir_graph.exception_edges:
            handler = bmap.get(exc_edge.handler_block)
            if handler is None:
                continue
            for pred_id in sorted(exc_edge.protected_blocks):
                pred = bmap.get(pred_id)
                if pred is not None:
                    edges.append(CFGEdge(pred, handler, EdgeKind.EXCEPTION))

        entry = bmap[ir_graph.entry_block]
        cfg = ControlFlowGraph(
            entry=entry,
            nodes=nodes,
            edges=tuple(dict.fromkeys(edges)),
        )
        return CanonicalProcedureGraph(
            procedure=self.procedure,
            ir_graph=ir_graph,
            graph=cfg,
            normal_exit=normal_exit,
            blocks_by_id=bmap,
        )

    def build(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Module,
        *,
        filename: str = "<unknown>",
        module_tree: ast.Module | None = None,
    ) -> CanonicalProcedureGraph:
        if isinstance(function, ast.Module):
            ir_graph = lower_module_to_graph(
                function,
                qualname=self.procedure,
                filename=filename,
                flow_sensitive_ssa=False,
            )
        else:
            ir_graph = lower_function_to_graph(
                function,
                qualname=self.procedure,
                module_tree=module_tree,
                filename=filename,
                flow_sensitive_ssa=False,
            )
        return self.build_from_graph(ir_graph)


def find_function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Locate the first function definition matching the leaf name of ``name``."""
    leaf_name = name.rsplit(".", 1)[-1]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == leaf_name:
            return node
    return None
