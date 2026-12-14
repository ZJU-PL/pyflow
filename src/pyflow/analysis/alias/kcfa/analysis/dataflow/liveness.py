from dataclasses import fields
from typing import Set, Union

from pyflow.analysis.alias.kcfa.graph.cfg import BaseBlock, ControlFlowGraph
from pyflow.analysis.alias.kcfa.ir.canonical import (
    BasicBlock,
    ConstOperand,
    IRInstr,
    IRScopeGraph,
    MakeClass,
    MakeFunc,
    Phi,
    Reg,
    StorageKind,
    Terminator,
)
from pyflow.analysis.alias.kcfa.ir import IRScope
from . import DataflowAnalysis


def _collect_regs(value, out: Set[str]) -> None:
    if isinstance(value, Reg):
        if value.name and not value.name.startswith("$"):
            out.add(value.name)
        return
    if isinstance(value, (ConstOperand, str, int, float, bool, bytes)) or value is None:
        return
    if isinstance(value, tuple):
        for item in value:
            _collect_regs(item, out)
        return
    if hasattr(value, "__dataclass_fields__"):
        for f in fields(value):
            _collect_regs(getattr(value, f.name), out)


class LivenessAnalysis(DataflowAnalysis[Set[str]]):
    def __init__(self, scope, cfg: Union[ControlFlowGraph, IRScopeGraph], config):
        self.is_forward = False
        self.inter_procedure = False
        self._subscope_map = (
            {sub.qualname: sub for sub in cfg.subscopes} if isinstance(cfg, IRScopeGraph) else {}
        )
        super().__init__(scope, cfg, config)

    def new_boundary_fact(self) -> Set[str]:
        return self.new_init_fact()

    def new_init_fact(self) -> Set[str]:
        return {*()}

    def meet(self, fact_1: Set[str], fact_2: Set[str]) -> Set[str]:
        return fact_1.union(fact_2)

    def need_transfer_edge(self, edge):
        return False

    def _transfer_canonical_block(self, node: BasicBlock, fact: Set[str]) -> Set[str]:
        fact_out = fact.copy()
        _collect_regs(node.terminator, fact_out)
        for stmt in reversed(node.instrs):
            tgt = getattr(stmt, "target", None)
            if isinstance(tgt, Reg) and tgt.name and not tgt.name.startswith("$"):
                fact_out.discard(tgt.name)
            for f in fields(stmt):
                if f.name == "target":
                    continue
                _collect_regs(getattr(stmt, f.name), fact_out)
            if isinstance(stmt, (MakeFunc, MakeClass)):
                sub = self._subscope_map.get(stmt.scope_qualname)
                if sub is not None:
                    fact_out.update(sub.get_cell_vars())
                    fact_out.update(sub.get_nonlocal_vars())
                    fact_out.update(sub.get_free_vars())
        return fact_out

    def transfer_node(self, node: Union[BaseBlock, BasicBlock], fact: Set[str]) -> Set[str]:
        if isinstance(node, BasicBlock):
            return self._transfer_canonical_block(node, fact)
        fact_out = fact.copy()
        for stmt in reversed(node.stmts):
            stores = set(stmt.get_stores() or ())
            if getattr(stmt, "_is_ir_scope", False) and getattr(stmt, "name", None):
                stores.add(stmt.name)
            if stores:
                fact_out.difference_update(stores)
            nostores = stmt.get_nostores()
            if nostores:
                fact_out.update(nostores)
            if getattr(stmt, "_is_ir_scope", False):
                cell_vars = stmt.get_cell_vars()
                if cell_vars:
                    fact_out.update(cell_vars)
                nonlocal_vars = stmt.get_nonlocal_vars()
                if nonlocal_vars:
                    fact_out.update(nonlocal_vars)
        return fact_out
