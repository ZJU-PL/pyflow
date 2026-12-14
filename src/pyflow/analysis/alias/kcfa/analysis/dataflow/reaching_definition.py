from typing import Set, Dict, Union, Any

from pyflow.analysis.alias.kcfa.graph.cfg import BaseBlock, ControlFlowGraph
from pyflow.analysis.alias.kcfa.ir import IRScope, IRStatement
from pyflow.analysis.alias.kcfa.ir.canonical import BasicBlock, IRInstr, IRScopeGraph, Reg
from .analysis import DataflowAnalysis


class ReachingDefinitionAnalysis(DataflowAnalysis[Set[Any]]):
    defs: Dict[str, Set[Any]]

    def __init__(self, scope, cfg, config):
        self.is_forward = True
        self.inter_procedure = False

        if cfg is None:
            from pyflow.analysis.alias.kcfa.world import World

            cfg = World().scope_manager.get_ir(scope, "cfg") or World().scope_manager.get_ir(
                scope, "canonical_ir"
            )
        self.defs = self.compute_defs(scope, cfg)
        super().__init__(scope, cfg, config)

    def new_boundary_fact(self) -> Set[Any]:
        return self.new_init_fact()

    def new_init_fact(self) -> Set[Any]:
        return {*()}

    def meet(self, fact_1: Set[Any], fact_2: Set[Any]) -> Set[Any]:
        return fact_1.union(fact_2)

    def need_transfer_edge(self, edge):
        return False

    def compute_defs(self, scope: IRScope, cfg: Union[ControlFlowGraph, IRScopeGraph]):
        defs: Dict[str, Set[Any]] = {}
        if isinstance(cfg, IRScopeGraph):
            for _, ins in cfg.iter_instrs():
                tgt = getattr(ins, "target", None)
                if isinstance(tgt, Reg):
                    defs.setdefault(tgt.name, set()).add(ins)
            return defs
        for cur_stmt in cfg.stmts:
            for var_id in cur_stmt.get_stores():
                if var_id in defs:
                    defs[var_id].add(cur_stmt)
                else:
                    defs[var_id] = {cur_stmt}
        return defs

    def transfer_node(self, node: Union[BaseBlock, BasicBlock], fact: Set[Any]) -> Set[Any]:
        fact_out = fact.copy()
        if isinstance(node, BasicBlock):
            for ins in node.instrs:
                tgt = getattr(ins, "target", None)
                if isinstance(tgt, Reg):
                    if tgt.name in self.defs:
                        fact_out.difference_update(self.defs[tgt.name])
                    fact_out.add(ins)
            return fact_out
        for cur_stmt in node.stmts:
            for var_id in cur_stmt.get_stores():
                if var_id in self.defs:
                    fact_out.difference_update(self.defs[var_id])
                    fact_out.add(cur_stmt)
        return fact_out
