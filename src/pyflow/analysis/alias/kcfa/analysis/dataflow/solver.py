from dataclasses import dataclass
from typing import Any, Dict, Generic, Tuple, Type, TypeVar
from abc import ABC, abstractmethod
from collections import deque

from .analysis import DataflowAnalysis
from pyflow.analysis.alias.kcfa.graph.cfg import BaseBlock
from pyflow.analysis.alias.kcfa.ir.canonical import BasicBlock, Exit, IRScopeGraph, Raise, Return

Fact = TypeVar("Fact")


@dataclass(frozen=True)
class _CanonicalEdge:
    src: BasicBlock
    tgt: BasicBlock


class _CanonicalCFGAdapter:
    """Adapt an ``IRScopeGraph`` to the node/edge layout used by dataflow solvers."""

    is_canonical = True

    def __init__(self, graph: IRScopeGraph) -> None:
        bmap = graph.block_map()
        self.blks = list(graph.blocks)
        self.entry_blk = bmap[graph.entry_block]
        self.in_edges: Dict[Any, list] = {blk: [] for blk in self.blks}
        self.out_edges: Dict[Any, list] = {blk: [] for blk in self.blks}
        for blk in self.blks:
            seen_succs = set()
            for s_id in (
                *graph.normal_successors(blk.block_id),
                *graph.exception_successors(blk.block_id),
            ):
                if s_id in seen_succs or s_id not in bmap:
                    continue
                seen_succs.add(s_id)
                tgt = bmap[s_id]
                edge = _CanonicalEdge(blk, tgt)
                self.out_edges[blk].append(edge)
                self.in_edges[tgt].append(edge)
        self.super_exit_blk = BasicBlock(
            block_id=-1, instrs=(), terminator=Exit(), label="<super_exit>"
        )
        self.blks.append(self.super_exit_blk)
        self.in_edges[self.super_exit_blk] = []
        self.out_edges[self.super_exit_blk] = []
        for blk in list(graph.blocks):
            if isinstance(blk.terminator, (Return, Raise, Exit)) or not self.out_edges[blk]:
                edge = _CanonicalEdge(blk, self.super_exit_blk)
                self.out_edges[blk].append(edge)
                self.in_edges[self.super_exit_blk].append(edge)


def _unwrap_cfg(cfg):
    if isinstance(cfg, IRScopeGraph):
        return _CanonicalCFGAdapter(cfg)
    return cfg


class Solver(Generic[Fact], ABC):
    solver_dict: Dict[str, "Type[Solver[Fact]]"] = {}

    def __init_subclass__(cls) -> None:
        cls.solver_dict[cls.__name__] = cls

    @classmethod
    def get_solver(cls, id):
        return cls.solver_dict[id]

    @classmethod
    def init(
        cls, analysis: DataflowAnalysis[Fact]
    ) -> Tuple[Dict[BaseBlock, Fact], Dict[BaseBlock, Fact]]:
        if analysis.is_forward:
            in_facts, out_facts = cls.init_forward(analysis)
        else:
            in_facts, out_facts = cls.init_backward(analysis)
        return in_facts, out_facts

    @classmethod
    def init_forward(
        cls, analysis: DataflowAnalysis[Fact]
    ) -> Tuple[Dict[BaseBlock, Fact], Dict[BaseBlock, Fact]]:
        in_facts, out_facts = {}, {}
        cfg = _unwrap_cfg(analysis.get_cfg())
        for node in cfg.blks:
            if node == cfg.entry_blk:
                in_facts[node] = analysis.new_boundary_fact()
                out_facts[node] = analysis.new_boundary_fact()
            else:
                in_facts[node] = analysis.new_init_fact()
                out_facts[node] = analysis.new_init_fact()
        return in_facts, out_facts

    @classmethod
    def init_backward(
        cls, analysis: DataflowAnalysis[Fact]
    ) -> Tuple[Dict[BaseBlock, Fact], Dict[BaseBlock, Fact]]:
        in_facts, out_facts = {}, {}
        cfg = _unwrap_cfg(analysis.get_cfg())
        for node in cfg.blks:
            if node == cfg.super_exit_blk:
                in_facts[node] = analysis.new_boundary_fact()
                out_facts[node] = analysis.new_boundary_fact()
            else:
                in_facts[node] = analysis.new_init_fact()
                out_facts[node] = analysis.new_init_fact()
        return in_facts, out_facts

    @classmethod
    def solve(cls, analysis: DataflowAnalysis[Fact]):
        in_facts, out_facts = cls.init(analysis)
        if analysis.is_forward:
            cls.solve_forward(analysis, in_facts, out_facts)
        else:
            cls.solve_backward(analysis, in_facts, out_facts)
        return in_facts, out_facts

    @classmethod
    @abstractmethod
    def solve_forward(
        cls,
        analysis: DataflowAnalysis[Fact],
        in_facts: Dict[BaseBlock, Fact],
        out_facts: Dict[BaseBlock, Fact],
    ):
        pass

    @classmethod
    @abstractmethod
    def solve_backward(
        cls,
        analysis: DataflowAnalysis[Fact],
        in_facts: Dict[BaseBlock, Fact],
        out_facts: Dict[BaseBlock, Fact],
    ):
        pass


class WorklistSolver(Generic[Fact], Solver[Fact]):
    @classmethod
    def _cfg_postorder(cls, cfg) -> list[BaseBlock]:
        """Return a successor DFS postorder covering every CFG block."""
        postorder = []
        visited = set()
        out_edges_map = cfg.out_edges

        def visit(root):
            visited.add(root)
            stack = [[root, iter(out_edges_map[root])]]
            while stack:
                frame = stack[-1]
                try:
                    edge = next(frame[1])
                except StopIteration:
                    postorder.append(frame[0])
                    stack.pop()
                    continue
                successor = edge.tgt
                if successor not in visited:
                    visited.add(successor)
                    stack.append([successor, iter(out_edges_map[successor])])

        visit(cfg.entry_blk)
        for block in cfg.blks:
            if block not in visited:
                visit(block)
        return postorder

    @classmethod
    def init_forward(
        cls, analysis: DataflowAnalysis[Fact]
    ) -> Tuple[Dict[BaseBlock, Fact], Dict[BaseBlock, Fact]]:
        in_facts, out_facts = {}, {}
        cfg = _unwrap_cfg(analysis.get_cfg())
        entry_blk = cfg.entry_blk
        in_edges_map = cfg.in_edges
        need_transfer_edge = analysis.need_transfer_edge
        new_init_fact = analysis.new_init_fact
        for node in cfg.blks:
            if node == entry_blk:
                in_facts[node] = analysis.new_boundary_fact()
                out_facts[node] = (
                    new_init_fact()
                    if getattr(cfg, "is_canonical", False)
                    else analysis.new_boundary_fact()
                )
            else:
                in_edges = in_edges_map[node]
                if len(in_edges) == 1:
                    e = in_edges[0]
                    if not need_transfer_edge(e):
                        src = e.src
                        if src not in out_facts:
                            out_facts[src] = new_init_fact()
                        in_facts[node] = out_facts[src]
                else:
                    in_facts[node] = new_init_fact()
                if node not in out_facts:
                    out_facts[node] = new_init_fact()
        return in_facts, out_facts

    @classmethod
    def solve_forward(
        cls,
        analysis: DataflowAnalysis[Fact],
        in_facts: Dict[BaseBlock, Fact],
        out_facts: Dict[BaseBlock, Fact],
    ):
        cfg = _unwrap_cfg(analysis.get_cfg())
        postorder = cls._cfg_postorder(cfg)
        is_canon = getattr(cfg, "is_canonical", False)
        work_list = deque(
            blk
            for blk in reversed(postorder)
            if (is_canon and blk != cfg.super_exit_blk) or (not is_canon and blk != cfg.entry_blk)
        )
        queued = set(work_list)
        in_edges_map = cfg.in_edges
        need_transfer_edge = analysis.need_transfer_edge
        meet = analysis.meet
        transfer_node = analysis.transfer_node
        out_edges_map = cfg.out_edges
        while work_list:
            cur = work_list.popleft()
            queued.remove(cur)
            in_edges = in_edges_map[cur]
            if cur == cfg.entry_blk and not in_edges:
                fact_in = in_facts[cur]
            elif len(in_edges) == 1 and not need_transfer_edge(in_edges[0]):
                fact_in = out_facts[in_edges[0].src]
            else:
                fact_in = in_facts[cur]
                if in_edges:
                    for e in in_edges:
                        fact = out_facts[e.src]
                        if need_transfer_edge(e):
                            fact = analysis.transfer_edge(e, fact)
                        fact_in = meet(fact, fact_in)
            in_facts[cur] = fact_in
            fact_out = transfer_node(cur, fact_in)
            if fact_out != out_facts[cur]:
                out_facts[cur] = fact_out
                for e in out_edges_map[cur]:
                    succ = e.tgt
                    if succ not in queued:
                        queued.add(succ)
                        work_list.append(succ)

    @classmethod
    def init_backward(
        cls, analysis: DataflowAnalysis[Fact]
    ) -> Tuple[Dict[BaseBlock, Fact], Dict[BaseBlock, Fact]]:
        in_facts, out_facts = {}, {}
        cfg = _unwrap_cfg(analysis.get_cfg())
        super_exit_blk = cfg.super_exit_blk
        out_edges_map = cfg.out_edges
        need_transfer_edge = analysis.need_transfer_edge
        new_init_fact = analysis.new_init_fact
        for node in cfg.blks:
            if node == super_exit_blk:
                in_facts[node] = analysis.new_boundary_fact()
                out_facts[node] = analysis.new_boundary_fact()
            else:
                out_edges = out_edges_map[node]
                if len(out_edges) == 1:
                    e = out_edges[0]
                    if not need_transfer_edge(e):
                        tgt = e.tgt
                        if tgt not in in_facts:
                            in_facts[tgt] = new_init_fact()
                        out_facts[node] = in_facts[tgt]
                else:
                    out_facts[node] = new_init_fact()
                if node not in in_facts:
                    in_facts[node] = new_init_fact()
        return in_facts, out_facts

    @classmethod
    def solve_backward(
        cls,
        analysis: DataflowAnalysis[Fact],
        in_facts: Dict[BaseBlock, Fact],
        out_facts: Dict[BaseBlock, Fact],
    ):
        cfg = _unwrap_cfg(analysis.get_cfg())
        postorder = cls._cfg_postorder(cfg)
        work_list = deque(blk for blk in postorder if blk != cfg.super_exit_blk)
        queued = set(work_list)
        out_edges_map = cfg.out_edges
        need_transfer_edge = analysis.need_transfer_edge
        meet = analysis.meet
        transfer_node = analysis.transfer_node
        in_edges_map = cfg.in_edges
        while work_list:
            cur = work_list.popleft()
            queued.remove(cur)
            out_edges = out_edges_map[cur]
            if len(out_edges) == 1 and not need_transfer_edge(out_edges[0]):
                fact_out = in_facts[out_edges[0].tgt]
            else:
                fact_out = out_facts[cur]
                if out_edges:
                    for e in out_edges:
                        fact = in_facts[e.tgt]
                        if need_transfer_edge(e):
                            fact = analysis.transfer_edge(e, fact)
                        fact_out = meet(fact, fact_out)
            out_facts[cur] = fact_out
            fact_in = transfer_node(cur, fact_out)
            if fact_in != in_facts[cur]:
                in_facts[cur] = fact_in
                for e in in_edges_map[cur]:
                    pred = e.src
                    if pred not in queued:
                        queued.add(pred)
                        work_list.append(pred)
