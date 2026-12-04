from collections import deque
from typing import List, Dict, Optional, Tuple, Any

from ..analysis import AnalysisConfig
from .transform import Transform
from pyflow.analysis.alias.kcfa._pythonstan.graph.cfg import *
from pyflow.analysis.alias.kcfa._pythonstan.world import World
from pyflow.analysis.alias.kcfa._pythonstan.ir import *

__all__ = ["STAGE_NAME", "BlockCFG", "BlockCFGBuilder"]
STAGE_NAME = "block cfg"


_SPLIT_AFTER_TYPES = frozenset({Goto, JumpIfTrue, JumpIfFalse, IRCatchException, IRReturn, IRRaise})
_GOTO_STMT_TYPES = frozenset({Goto, JumpIfTrue, JumpIfFalse, IRCatchException})
_JUMP_STOP_TYPES = frozenset({Goto, IRReturn, IRRaise})


class BlockCFG(Transform):
    transformer: "BlockCFGBuilder"

    def __init__(self, config: AnalysisConfig):
        super().__init__(config)

    def transform(self, module: IRModule):
        scope_manager = World().scope_manager
        module_ir: List[IRStatement] = scope_manager.get_ir(module, "ir")
        q = deque([(module, module_ir)])
        while q:
            cur_scope, cur_ir = q.popleft()
            transformer = BlockCFGBuilder(cur_scope)
            transformer.build_graph(cur_ir)
            scope_manager.set_ir(cur_scope, STAGE_NAME, transformer.cfg)
            for subscope in scope_manager.get_subscopes(cur_scope):
                if scope_manager.get_ir(subscope, STAGE_NAME) is None:
                    subscope_ir = scope_manager.get_ir(subscope, "ir")
                    q.append((subscope, subscope_ir))


class BaseBlockHelper:
    @staticmethod
    def get_goto_stmts(blk: BaseBlock) -> List[IRStatement]:
        return [s for s in blk.stmts if type(s) in _GOTO_STMT_TYPES]

    @staticmethod
    def will_directly_jump(blk: BaseBlock) -> bool:
        stmts = blk.stmts
        return bool(stmts) and type(stmts[-1]) in _JUMP_STOP_TYPES

    @staticmethod
    def will_return(blk: BaseBlock) -> bool:
        return any(type(s) is IRReturn for s in blk.stmts)

    @staticmethod
    def retrive_label(blk: BaseBlock) -> Optional[Label]:
        for stmt in blk.stmts:
            if type(stmt) is Label:
                return stmt
        return None


class BlockCFGBuilder:
    cfg: ControlFlowGraph
    scope: IRScope
    lab2blk: Dict[Label, BaseBlock]
    blk_count: int

    def __init__(self, scope: IRScope):
        self.scope = scope
        self.lab2blk = {}
        self.blk_count = 0

    def split_stmts(self, stmts: List[IRStatement]) -> List[List[IRStatement]]:
        cur_blk: List[IRStatement] = []
        ret_blks = [cur_blk]
        split_after = _SPLIT_AFTER_TYPES
        for stmt in stmts:
            stmt_type = type(stmt)
            if stmt_type is Label:
                cur_blk = [stmt]
                ret_blks.append(cur_blk)
            elif stmt_type in split_after:
                cur_blk.append(stmt)
                cur_blk = []
                ret_blks.append(cur_blk)
            else:
                cur_blk.append(stmt)
        return ret_blks

    def build_graph(self, stmts: List[IRStatement]):
        entry_blk = self.new_blk([])
        self.cfg = ControlFlowGraph(entry_blk)
        stmts_list = self.split_stmts(stmts)
        blk_list = []
        goto_types = _GOTO_STMT_TYPES
        jump_stop = _JUMP_STOP_TYPES
        blk_meta = []
        for cur_stmts in stmts_list:
            blk = self.new_blk(cur_stmts)
            blk_label = None
            has_return = False
            gotos = []
            for stmt in cur_stmts:
                st = type(stmt)
                if st is Label and blk_label is None:
                    blk_label = stmt
                elif st is IRReturn:
                    has_return = True
                if st in goto_types:
                    gotos.append(stmt)
            if blk_label is not None:
                self.lab2blk[blk_label] = blk
                self.cfg.add_label(blk_label, blk)
            self.cfg.add_blk(blk)
            if blk.idx == 1:
                self.cfg.add_edge(NormalEdge(entry_blk, blk))
            blk_list.append(blk)
            blk_meta.append(
                (bool(cur_stmts) and type(cur_stmts[-1]) in jump_stop, has_return, gotos)
            )
        n_blks = len(blk_list)
        lab2blk = self.lab2blk
        add_edge = self.cfg.add_edge
        for idx, blk in enumerate(blk_list):
            directly_jumps, has_return, gotos = blk_meta[idx]
            if idx + 1 < n_blks and not directly_jumps:
                add_edge(NormalEdge(blk, blk_list[idx + 1]))
            for stmt in gotos:
                st = type(stmt)
                if st is Goto:
                    tgt_blk = lab2blk.get(stmt.label)
                    if tgt_blk is not None:
                        add_edge(NormalEdge(blk, tgt_blk))
                elif st is JumpIfTrue:
                    tgt_blk = lab2blk.get(stmt.label)
                    if tgt_blk is not None:
                        add_edge(IfEdge(blk, tgt_blk, stmt.test, True))
                elif st is JumpIfFalse:
                    tgt_blk = lab2blk.get(stmt.label)
                    if tgt_blk is not None:
                        add_edge(IfEdge(blk, tgt_blk, stmt.test, False))
                elif st is IRCatchException:
                    tgt_blk = lab2blk.get(stmt.goto_label)
                    if tgt_blk is not None:
                        add_edge(ExceptionEdge(blk, tgt_blk, stmt.exception))
            if has_return:
                self.cfg.add_exit(blk)
        self.cfg.add_exit(blk_list[-1])
        self.cfg.add_super_exit_blk(self.new_blk([]))

    def new_blk(self, stmts) -> BaseBlock:
        blk = BaseBlock(self.blk_count, stmts)
        self.blk_count += 1
        return blk
