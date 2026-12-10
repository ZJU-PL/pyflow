from typing import Set

from pyflow.analysis.alias.kcfa.graph.cfg import BaseBlock, ControlFlowGraph
from . import DataflowAnalysis
from pyflow.analysis.alias.kcfa.ir import IRScope


class LivenessAnalysis(DataflowAnalysis[Set[str]]):
    def __init__(self, scope, cfg: ControlFlowGraph, config):
        self.is_forward = False
        self.inter_procedure = False
        super().__init__(scope, cfg, config)

    def new_boundary_fact(self) -> Set[str]:
        return self.new_init_fact()

    def new_init_fact(self) -> Set[str]:
        return {*()}

    def meet(self, fact_1: Set[str], fact_2: Set[str]) -> Set[str]:
        return fact_1.union(fact_2)

    def need_transfer_edge(self, edge):
        return False

    def transfer_node(self, node: BaseBlock, fact: Set[str]) -> Set[str]:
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
