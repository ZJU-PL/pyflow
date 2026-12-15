"""Single-pass direct AST -> IRScopeGraph lowerer with native Braun SSA (Pass C2)."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field, fields, replace
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pyflow.frontend.canonical.scope_binder import (
    BoundScope,
    _TYPING_ONLY_BASES,
    _is_dataclass_decorator,
    _is_typeddict_base,
    bind_module_scopes,
    bind_statements_scope,
    is_stub_body_stmts,
    safe_unparse,
    shadowed_overload_indices,
)
from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    Annotate,
    AssignConst,
    Await,
    BasicBlock,
    BinaryOp,
    BinaryOpKind,
    BlockId,
    Branch,
    Call,
    ClassMetadata,
    CompareOp,
    CompareOpKind,
    ConstOperand,
    ContainerKind,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    DeleteVar,
    ExceptionEdge,
    Exit,
    FormatString,
    FormattedPart,
    FuncMetadata,
    GuardFact,
    GuardNarrow,
    IRInstr,
    IRScopeGraph,
    ImportModule,
    Jump,
    LoadAttr,
    LoadSubscr,
    MakeClass,
    MakeFunc,
    Operand,
    ParamSpec,
    Phi,
    Raise,
    Reg,
    Return,
    StorageKind,
    StoreAttr,
    StoreSubscr,
    Terminator,
    TruthCheck,
    TypeParamSpec,
    UnaryOp,
    UnaryOpKind,
    WrapExceptionGroup,
    Yield,
)
from pyflow.ir.canonical.frame_slots import CAUGHT_EXC_VAR
from pyflow.ir.canonical.source_span import SourceSpan

__all__ = [
    "CanonicalLoweringSession",
    "DeclaredScopeHeader",
    "lower_code_string_to_graph",
    "lower_function_to_graph",
    "lower_module_to_graph",
    "lower_statements_to_graph",
    "prepare_module_lowering",
]


def _short_ast_label(node: ast.AST, *, max_len: int = 120) -> str:
    """Render a deterministic short source label without retaining AST nodes."""
    try:
        text = " ".join(ast.unparse(node).splitlines()).strip()
    except Exception:
        return ""
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


_UNARY_OP_MAP: Dict[type, UnaryOpKind] = {
    ast.UAdd: UnaryOpKind.POS,
    ast.USub: UnaryOpKind.NEG,
    ast.Not: UnaryOpKind.NOT,
    ast.Invert: UnaryOpKind.INVERT,
}

_BIN_OP_MAP: Dict[type, BinaryOpKind] = {
    ast.Add: BinaryOpKind.ADD,
    ast.Sub: BinaryOpKind.SUB,
    ast.Mult: BinaryOpKind.MULT,
    ast.Div: BinaryOpKind.DIV,
    ast.FloorDiv: BinaryOpKind.FLOORDIV,
    ast.Mod: BinaryOpKind.MOD,
    ast.Pow: BinaryOpKind.POW,
    ast.LShift: BinaryOpKind.LSHIFT,
    ast.RShift: BinaryOpKind.RSHIFT,
    ast.BitOr: BinaryOpKind.BITOR,
    ast.BitXor: BinaryOpKind.BITXOR,
    ast.BitAnd: BinaryOpKind.BITAND,
    ast.MatMult: BinaryOpKind.MATMULT,
}

_CMP_OP_MAP: Dict[type, CompareOpKind] = {
    ast.Eq: CompareOpKind.EQ,
    ast.NotEq: CompareOpKind.NE,
    ast.Lt: CompareOpKind.LT,
    ast.LtE: CompareOpKind.LE,
    ast.Gt: CompareOpKind.GT,
    ast.GtE: CompareOpKind.GE,
    ast.In: CompareOpKind.IN,
    ast.NotIn: CompareOpKind.NOT_IN,
    ast.Is: CompareOpKind.IS,
    ast.IsNot: CompareOpKind.IS_NOT,
}

_INPLACE_DUNDERS: Dict[type, str] = {
    ast.Add: "__iadd__",
    ast.Sub: "__isub__",
    ast.Mult: "__imul__",
    ast.MatMult: "__imatmul__",
    ast.Div: "__itruediv__",
    ast.FloorDiv: "__ifloordiv__",
    ast.Mod: "__imod__",
    ast.Pow: "__ipow__",
    ast.LShift: "__ilshift__",
    ast.RShift: "__irshift__",
    ast.BitOr: "__ior__",
    ast.BitXor: "__ixor__",
    ast.BitAnd: "__iand__",
}


@dataclass
class _MutablePhi:
    target: Reg
    var_name: str
    span: SourceSpan
    incoming: List[Tuple[BlockId, Operand]] = field(default_factory=list)


@dataclass
class _MutableBlock:
    block_id: BlockId
    label: str = ""
    phis: List[_MutablePhi] = field(default_factory=list)
    instrs: List[IRInstr] = field(default_factory=list)
    terminator: Optional[Terminator] = None
    preds: List[BlockId] = field(default_factory=list)
    pred_set: Set[BlockId] = field(default_factory=set)
    sealed: bool = False
    may_have_raised: bool = False

    def add_pred(self, pred_id: BlockId) -> None:
        if pred_id not in self.pred_set:
            self.pred_set.add(pred_id)
            self.preds.append(pred_id)


@dataclass
class _LoopFrame:
    break_target: BlockId
    continue_target: BlockId
    finally_depth: int


@dataclass
class _TryFrame:
    protected_blocks: Set[BlockId] = field(default_factory=set)


@dataclass
class _FinallyFrame:
    finalbody: Sequence[ast.stmt]
    loc_node: ast.AST


def _replace_operands_in_value(value: Any, alias_map: Dict[Reg, Operand]) -> Any:
    """Resolve trivial-Phi aliases inside immutable canonical IR nodes."""
    if not alias_map:
        return value
    if isinstance(value, Reg):
        cur: Operand = value
        seen: Set[Reg] = set()
        while isinstance(cur, Reg) and cur in alias_map and cur not in seen:
            seen.add(cur)
            cur = alias_map[cur]
        return cur
    if isinstance(value, (ConstOperand, SourceSpan, str, int, float, bool, bytes)) or value is None:
        return value
    if isinstance(value, tuple):
        return tuple(_replace_operands_in_value(item, alias_map) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_replace_operands_in_value(item, alias_map) for item in value)
    if isinstance(value, Copy):
        new_src = _replace_operands_in_value(value.src, alias_map)
        if isinstance(new_src, ConstOperand):
            return AssignConst(target=value.target, value=new_src, span=value.span)
        return (
            Copy(target=value.target, src=new_src, span=value.span)
            if new_src is not value.src
            else value
        )
    if isinstance(value, GuardNarrow):
        new_src = _replace_operands_in_value(value.src, alias_map)
        if isinstance(new_src, ConstOperand):
            return AssignConst(target=value.target, value=new_src, span=value.span)
        new_guard = _replace_operands_in_value(value.guard, alias_map)
        if new_src is not value.src or new_guard is not value.guard:
            return GuardNarrow(target=value.target, src=new_src, guard=new_guard, span=value.span)
        return value
    if isinstance(value, Branch):
        new_cond = _replace_operands_in_value(value.cond, alias_map)
        new_tg = tuple(
            g
            for g in (_replace_operands_in_value(x, alias_map) for x in value.true_guards)
            if isinstance(g.var, Reg)
        )
        new_fg = tuple(
            g
            for g in (_replace_operands_in_value(x, alias_map) for x in value.false_guards)
            if isinstance(g.var, Reg)
        )
        return replace(
            value,
            cond=new_cond,
            true_guards=new_tg,
            false_guards=new_fg,
        )
    if hasattr(value, "__dataclass_fields__"):
        updates = {}
        changed = False
        for f in fields(value):
            old_val = getattr(value, f.name)
            new_val = _replace_operands_in_value(old_val, alias_map)
            if new_val is not old_val:
                updates[f.name] = new_val
                changed = True
        return replace(value, **updates) if changed else value
    return value


class _ScopeLowerer:
    """Single-pass AST -> IRScopeGraph builder for one Python lexical scope."""

    def __init__(
        self,
        bound: BoundScope,
        *,
        filename: str,
        node_map: Dict[int, BoundScope],
        flow_sensitive_ssa: bool = True,
        comp_var_map: Optional[Dict[str, str]] = None,
        shared_comp_counter: Optional[List[int]] = None,
        comp_cell_names: Optional[Set[str]] = None,
        token: str = "",
        deferred_callbacks: Optional[Dict[str, Callable[[], IRScopeGraph]]] = None,
    ) -> None:
        self.bound = bound
        self.filename = filename
        self.node_map = node_map
        self.flow_sensitive_ssa = flow_sensitive_ssa
        self.token = token
        self._comp_var_map: Dict[str, str] = dict(comp_var_map or {})
        self._comp_counter: List[int] = (
            shared_comp_counter if shared_comp_counter is not None else [0]
        )
        self._comp_cell_names: Set[str] = comp_cell_names if comp_cell_names is not None else set()
        self._deferred_callbacks = deferred_callbacks

        self._blocks: Dict[BlockId, _MutableBlock] = {}
        self._next_block_id = 0
        self._temp_counter = 0
        self._ssa_versions: Dict[str, int] = defaultdict(int)
        self._current_def: Dict[str, Dict[BlockId, Operand]] = defaultdict(dict)
        self._incomplete_phis: Dict[BlockId, Dict[str, _MutablePhi]] = defaultdict(dict)
        self._phi_aliases: Dict[Reg, Operand] = {}
        self._exception_edges: List[ExceptionEdge] = []
        self._subscopes: List[IRScopeGraph] = []

        self._ssa_eligible: Set[str] = self._compute_ssa_eligible()
        self._user_written_module_vars: Set[str] = set()
        self._last_published_global: Dict[Tuple[BlockId, str], Operand] = {}
        self._const_tuple_elements: Dict[Reg, Tuple[Reg, ...]] = {}
        self._loop_stack: List[_LoopFrame] = []
        self._try_stack: List[_TryFrame] = []
        self._finally_stack: List[_FinallyFrame] = []
        self._finally_inline_depth = 0
        self._match_args_cache: Dict[str, Optional[Tuple[str, ...]]] = {}

        # Initialize entry block B0.
        entry = self._new_block("entry", sealed=True)
        self._cur_blk = entry
        if self.bound.kind == "function":
            self._init_function_params()

    def _spawn_child(
        self,
        child_bound: BoundScope,
        *,
        comp_var_map: Optional[Dict[str, str]] = None,
    ) -> "_ScopeLowerer":
        return _ScopeLowerer(
            child_bound,
            filename=self.filename,
            node_map=self.node_map,
            flow_sensitive_ssa=self.flow_sensitive_ssa,
            comp_var_map=self._comp_var_map if comp_var_map is None else comp_var_map,
            shared_comp_counter=self._comp_counter,
            comp_cell_names=self._comp_cell_names,
            token=self.token,
            deferred_callbacks=self._deferred_callbacks,
        )

    def _span(self, node: Optional[ast.AST]) -> SourceSpan:
        if node is None:
            return self.bound.span
        return SourceSpan.from_node(node, filename=self.filename, qualname=self.bound.qualname)

    def _compute_ssa_eligible(self) -> Set[str]:
        if not self.flow_sensitive_ssa or self.bound.has_dynamic_exec:
            return set()
        if self.bound.kind == "class":
            return set()
        if self.bound.kind == "module":
            return (
                set(self.bound.locals)
                - set(self.bound.globals)
                - set(self.bound.subscope_mutated_globals)
                - set(self.bound.single_write_globals())
            )
        excluded = (
            set(self.bound.globals)
            | set(self.bound.nonlocals)
            | set(self.bound.cell_vars)
            | set(self.bound.free_vars)
        )
        eligible = (set(self.bound.locals) | set(self.bound.arg_names)) - excluded
        return eligible

    def _storage_for_var(self, name: str) -> StorageKind:
        if name.startswith("$"):
            return StorageKind.TEMPORARY
        if name in self._comp_cell_names:
            return StorageKind.CELL_SLOT
        if name in self._ssa_eligible:
            return StorageKind.LOCAL_SSA
        if name in self.bound.globals:
            return StorageKind.GLOBAL_SLOT
        if (
            name in self.bound.nonlocals
            or name in self.bound.free_vars
            or name in self.bound.cell_vars
        ):
            return StorageKind.CELL_SLOT
        if self.bound.kind == "class" and name in self.bound.locals:
            return StorageKind.CLASS_SLOT
        if self.bound.kind == "function" and name in self.bound.locals:
            return StorageKind.LOCAL_SSA
        return StorageKind.GLOBAL_SLOT

    def _fresh_temp(self) -> Reg:
        idx = self._temp_counter
        self._temp_counter += 1
        prefix = f"$t{self.token}_" if self.token else "$t"
        return Reg(f"{prefix}{idx}", version=None, storage=StorageKind.TEMPORARY)

    def _fresh_ssa_reg(self, name: str) -> Reg:
        self._ssa_versions[name] += 1
        return Reg(name, version=self._ssa_versions[name], storage=StorageKind.LOCAL_SSA)

    def _entry_reg(self, name: str) -> Reg:
        if self.bound.kind == "function" and name in self.bound.arg_names:
            return Reg(name, version=0, storage=StorageKind.PARAM)
        if self.bound.kind == "module":
            return Reg(name, version=None, storage=StorageKind.GLOBAL_SLOT)
        storage = self._storage_for_var(name)
        if storage is StorageKind.LOCAL_SSA and name in self._ssa_eligible:
            return Reg(name, version=0, storage=StorageKind.LOCAL_SSA)
        return Reg(name, version=None, storage=storage)

    def _init_function_params(self) -> None:
        entry_id = self._cur_blk.block_id
        for pname in self.bound.arg_names:
            param_reg = Reg(pname, version=0, storage=StorageKind.PARAM)
            if pname in self.bound.cell_vars:
                cell_reg = Reg(pname, version=None, storage=StorageKind.CELL_SLOT)
                self._emit(Copy(target=cell_reg, src=param_reg, span=self.bound.span))
            elif pname in self._ssa_eligible:
                self._write_var_at(pname, entry_id, param_reg)

    def _new_block(self, label: str = "", *, sealed: bool = False) -> _MutableBlock:
        blk_id = self._next_block_id
        self._next_block_id += 1
        blk = _MutableBlock(block_id=blk_id, label=label, sealed=sealed)
        self._blocks[blk_id] = blk
        for tframe in self._try_stack:
            tframe.protected_blocks.add(blk_id)
        return blk

    def _switch_to(self, blk: _MutableBlock) -> None:
        self._cur_blk = blk

    def _ensure_open_block(self) -> _MutableBlock:
        if self._cur_blk.terminator is not None:
            dead = self._new_block("unreachable", sealed=True)
            self._cur_blk = dead
        return self._cur_blk

    def _emit(self, instr: IRInstr, *, may_raise: bool = False) -> None:
        if (
            self.bound.kind == "module"
            and self.bound.subscope_read_globals
            and self._user_written_module_vars
            and isinstance(
                instr,
                (
                    Call,
                    MakeClass,
                    ImportModule,
                    LoadAttr,
                    StoreAttr,
                    LoadSubscr,
                    StoreSubscr,
                    DeleteAttr,
                    DeleteSubscr,
                    BinaryOp,
                    CompareOp,
                    UnaryOp,
                    Yield,
                    Await,
                ),
            )
        ):
            self._publish_module_globals_if_needed(instr.span)
        blk = self._ensure_open_block()
        blk.instrs.append(instr)
        if may_raise and self._try_stack:
            blk.may_have_raised = True

    def _publish_module_globals_if_needed(self, span: SourceSpan) -> None:
        candidates = (
            self.bound.subscope_read_globals & self._user_written_module_vars & self._ssa_eligible
        )
        if not candidates:
            return
        blk_id = self._cur_blk.block_id
        for name in sorted(candidates):
            cur_val = self._read_var(name, blk_id)
            key = (blk_id, name)
            if self._last_published_global.get(key) == cur_val:
                continue
            self._last_published_global[key] = cur_val
            global_reg = Reg(name, version=None, storage=StorageKind.GLOBAL_SLOT)
            self._emit_assign(global_reg, cur_val, span)

    def _terminate(self, term: Terminator) -> _MutableBlock:
        if (
            self.bound.kind == "module"
            and self.bound.subscope_read_globals
            and self._user_written_module_vars
            and isinstance(term, (Branch, Raise))
        ):
            self._publish_module_globals_if_needed(term.span)
        blk = self._ensure_open_block()
        blk.terminator = term
        if isinstance(term, Jump):
            self._blocks[term.target].add_pred(blk.block_id)
        elif isinstance(term, Branch):
            self._blocks[term.true_target].add_pred(blk.block_id)
            self._blocks[term.false_target].add_pred(blk.block_id)
        return blk

    def _split_if_try_raised_before_store(self, span: SourceSpan) -> None:
        if not self._try_stack:
            return
        blk = self._ensure_open_block()
        if not blk.may_have_raised:
            return
        nxt = self._new_block("try_post_call", sealed=False)
        self._terminate(Jump(target=nxt.block_id, span=span))
        self._seal_block(nxt.block_id)
        self._switch_to(nxt)

    def _write_var_at(self, name: str, blk_id: BlockId, operand: Operand) -> None:
        self._current_def[name][blk_id] = operand

    def _resolve_phi_alias(self, op: Operand) -> Operand:
        cur = op
        seen: Set[Reg] = set()
        while isinstance(cur, Reg) and cur in self._phi_aliases and cur not in seen:
            seen.add(cur)
            cur = self._phi_aliases[cur]
        return cur

    def _try_remove_trivial_phi(self, phi: _MutablePhi) -> Operand:
        same: Optional[Operand] = None
        for _, op in phi.incoming:
            resolved = self._resolve_phi_alias(op)
            if resolved == phi.target or resolved == same:
                continue
            if same is not None:
                return phi.target
            same = resolved
        replacement: Operand = same if same is not None else self._entry_reg(phi.var_name)
        self._phi_aliases[phi.target] = replacement
        return replacement

    def _drive_read_work(
        self,
        name: str,
        initial_stack: List[Tuple[BlockId, int, object]],
    ) -> None:
        stack: List[Tuple[BlockId, int, object]] = initial_stack
        while stack:
            cur_id, phase, payload = stack.pop()
            if phase == 1:
                phi = payload
                assert isinstance(phi, _MutablePhi)
                blk = self._blocks[cur_id]
                for pred_id in list(blk.preds):
                    pred_op = self._current_def[name].get(pred_id)
                    if pred_op is None:
                        pred_op = self._entry_reg(name)
                    else:
                        pred_op = self._resolve_phi_alias(pred_op)
                    phi.incoming.append((pred_id, pred_op))
                self._try_remove_trivial_phi(phi)
                continue
            if phase == 2:
                probe, chain = payload  # type: ignore[misc]
                resolved_op = self._resolve_phi_alias(
                    self._current_def[name].get(probe, self._entry_reg(name))
                )
                for cid in chain:
                    self._write_var_at(name, cid, resolved_op)
                continue

            cur_def = self._current_def[name].get(cur_id)
            if cur_def is not None:
                continue
            blk = self._blocks[cur_id]
            if not blk.sealed:
                phi = _MutablePhi(
                    target=self._fresh_ssa_reg(name), var_name=name, span=self.bound.span
                )
                blk.phis.append(phi)
                self._incomplete_phis[cur_id][name] = phi
                self._write_var_at(name, cur_id, phi.target)
                continue
            if len(blk.preds) == 0:
                self._write_var_at(name, cur_id, self._entry_reg(name))
                continue
            if len(blk.preds) == 1:
                chain: List[BlockId] = []
                probe = cur_id
                terminal_op: Optional[Operand] = None
                while True:
                    existing = self._current_def[name].get(probe)
                    if existing is not None:
                        terminal_op = self._resolve_phi_alias(existing)
                        break
                    pblk = self._blocks[probe]
                    if not pblk.sealed:
                        p = _MutablePhi(
                            target=self._fresh_ssa_reg(name), var_name=name, span=self.bound.span
                        )
                        pblk.phis.append(p)
                        self._incomplete_phis[probe][name] = p
                        self._write_var_at(name, probe, p.target)
                        terminal_op = p.target
                        break
                    if len(pblk.preds) == 0:
                        terminal_op = self._entry_reg(name)
                        self._write_var_at(name, probe, terminal_op)
                        break
                    if len(pblk.preds) == 1:
                        pred = pblk.preds[0]
                        if pred in chain or pred == probe:
                            terminal_op = self._entry_reg(name)
                            break
                        chain.append(probe)
                        probe = pred
                        continue
                    break
                if terminal_op is not None:
                    for cid in chain:
                        self._write_var_at(name, cid, terminal_op)
                else:
                    stack.append((cur_id, 2, (probe, chain)))
                    stack.append((probe, 0, None))
                continue

            phi = _MutablePhi(target=self._fresh_ssa_reg(name), var_name=name, span=self.bound.span)
            blk.phis.append(phi)
            self._write_var_at(name, cur_id, phi.target)
            stack.append((cur_id, 1, phi))
            for pred_id in reversed(list(blk.preds)):
                if self._current_def[name].get(pred_id) is None:
                    stack.append((pred_id, 0, None))

    def _add_phi_operands(self, name: str, phi: _MutablePhi, blk_id: BlockId) -> Operand:
        blk = self._blocks[blk_id]
        initial: List[Tuple[BlockId, int, object]] = [(blk_id, 1, phi)]
        for pred_id in reversed(list(blk.preds)):
            if self._current_def[name].get(pred_id) is None:
                initial.append((pred_id, 0, None))
        self._drive_read_work(name, initial)
        return self._resolve_phi_alias(phi.target)

    def _seal_block(self, blk_id: BlockId) -> None:
        blk = self._blocks[blk_id]
        if blk.sealed:
            return
        blk.sealed = True
        inc_map = self._incomplete_phis.pop(blk_id, None)
        if inc_map:
            for name, phi in inc_map.items():
                self._add_phi_operands(name, phi, blk_id)

    def _read_var(self, name: str, blk_id: BlockId) -> Operand:
        if name not in self._ssa_eligible:
            return self._entry_reg(name)
        cur_def = self._current_def[name].get(blk_id)
        if cur_def is not None:
            return self._resolve_phi_alias(cur_def)
        self._drive_read_work(name, [(blk_id, 0, None)])
        return self._resolve_phi_alias(self._current_def[name].get(blk_id, self._entry_reg(name)))

    def _resolve_var_name(self, raw_name: str, *, allow_comp_alias: bool = True) -> str:
        if allow_comp_alias and raw_name in self._comp_var_map:
            return self._comp_var_map[raw_name]
        return raw_name

    def _read_named(
        self, raw_name: str, span: SourceSpan, *, allow_comp_alias: bool = True
    ) -> Operand:
        name = self._resolve_var_name(raw_name, allow_comp_alias=allow_comp_alias)
        if name in self._ssa_eligible:
            op = self._read_var(name, self._cur_blk.block_id)
            if isinstance(op, Reg):
                return op
        return Reg(name, version=None, storage=self._storage_for_var(name))

    def _prepare_direct_store_reg(self, raw_name: str, span: SourceSpan) -> Reg:
        name = self._resolve_var_name(raw_name)
        if name.startswith("$"):
            return Reg(name, version=None, storage=StorageKind.TEMPORARY)
        self._split_if_try_raised_before_store(span)
        if name in self._ssa_eligible:
            return self._fresh_ssa_reg(name)
        return Reg(name, version=None, storage=self._storage_for_var(name))

    def _commit_direct_store_reg(self, raw_name: str, reg: Reg) -> None:
        name = self._resolve_var_name(raw_name)
        if name.startswith("$"):
            return
        if self.bound.kind == "module" and name in self.bound.locals:
            self._user_written_module_vars.add(name)
        if name in self._ssa_eligible:
            self._write_var_at(name, self._cur_blk.block_id, reg)

    def _store_named(
        self,
        raw_name: str,
        value: Operand,
        span: SourceSpan,
        *,
        allow_comp_alias: bool = True,
    ) -> Reg:
        name = self._resolve_var_name(raw_name, allow_comp_alias=allow_comp_alias)
        if name.startswith("$"):
            reg = Reg(name, version=None, storage=StorageKind.TEMPORARY)
            self._emit_assign(reg, value, span)
            return reg
        self._split_if_try_raised_before_store(span)
        if self.bound.kind == "module" and name in self.bound.locals:
            self._user_written_module_vars.add(name)
        if name in self._ssa_eligible:
            reg = self._fresh_ssa_reg(name)
            self._emit_assign(reg, value, span)
            self._write_var_at(name, self._cur_blk.block_id, reg)
            return reg
        reg = Reg(name, version=None, storage=self._storage_for_var(name))
        self._emit_assign(reg, value, span)
        return reg

    def _emit_assign(self, target: Reg, value: Operand, span: SourceSpan) -> None:
        if isinstance(value, ConstOperand):
            self._emit(AssignConst(target=target, value=value, span=span))
        elif value != target:
            self._emit(Copy(target=target, src=value, span=span))
        if isinstance(value, Reg) and value in self._const_tuple_elements:
            self._const_tuple_elements[target] = self._const_tuple_elements[value]

    def _materialize_reg(self, op: Operand, span: SourceSpan) -> Reg:
        if isinstance(op, Reg):
            return op
        tmp = self._fresh_temp()
        self._emit(AssignConst(target=tmp, value=op, span=span))
        return tmp

    def _add_exception_edge(
        self,
        protected_blocks: FrozenSet[BlockId],
        handler_block: BlockId,
        exc_types: Tuple[Operand, ...] = (),
        *,
        is_with_cleanup: bool = False,
        is_trystar: bool = False,
        is_finally: bool = False,
    ) -> None:
        if not protected_blocks:
            return
        self._exception_edges.append(
            ExceptionEdge(
                protected_blocks=protected_blocks,
                handler_block=handler_block,
                exc_types=exc_types,
                is_with_cleanup=is_with_cleanup,
                is_trystar=is_trystar,
                is_finally=is_finally,
            )
        )
        handler = self._blocks[handler_block]
        for pblk in protected_blocks:
            handler.add_pred(pblk)

    # ------------------------------------------------------------------
    # Top-level scope body + statements
    # ------------------------------------------------------------------

    def lower_scope_body(self, stmts: Sequence[ast.stmt]) -> IRScopeGraph:
        self._lower_stmt_list(stmts)
        if self._cur_blk.terminator is None:
            if self.bound.kind == "module":
                self._emit_module_publish_copies()
            self._terminate(Exit(span=self.bound.span))
        return self._finalize()

    def _emit_module_publish_copies(self) -> None:
        if not self._user_written_module_vars:
            return
        for name in sorted(self._user_written_module_vars):
            if name not in self._ssa_eligible:
                continue
            cur_val = self._read_var(name, self._cur_blk.block_id)
            global_reg = Reg(name, version=None, storage=StorageKind.GLOBAL_SLOT)
            self._emit_assign(global_reg, cur_val, self.bound.span)

    def _lower_stmt_list(self, stmts: Sequence[ast.stmt]) -> None:
        if not stmts:
            return
        skipped = shadowed_overload_indices(
            stmts, self.bound.typing_module_names, self.bound.typing_overload_names
        )
        for idx, stmt in enumerate(stmts):
            if idx in skipped:
                continue
            self._lower_stmt(stmt)

    def _lower_stmt(self, stmt: ast.stmt) -> None:
        span = self._span(stmt)
        if isinstance(stmt, ast.Pass) or isinstance(stmt, (ast.Global, ast.Nonlocal)):
            return
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value)
            return
        if isinstance(stmt, ast.Assign):
            if (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set, ast.Dict))
            ):
                tname = stmt.targets[0].id
                if isinstance(stmt.value, ast.Dict):
                    reg = self._lower_dict_literal(
                        stmt.value, direct_target_name=tname, direct_span=span
                    )
                else:
                    reg = self._lower_sequence_literal(
                        stmt.value, direct_target_name=tname, direct_span=span
                    )
                self._commit_direct_store_reg(tname, reg)
                return
            if len(stmt.targets) == 1 and self._can_destructure_literal(
                stmt.targets[0], stmt.value
            ):
                staged = self._stage_literal_rhs(stmt.targets[0], stmt.value)
                self._assign_staged_literal(stmt.targets[0], staged, span)
                return
            rhs = self._eval_expr(stmt.value)
            for target in stmt.targets:
                self._assign_target(target, rhs, span)
            return
        if isinstance(stmt, ast.AnnAssign):
            rhs: Optional[Operand] = None
            if stmt.value is not None:
                rhs = self._eval_expr(stmt.value)
            ann_text = safe_unparse(stmt.annotation)
            ann_op = (
                self._eval_expr(stmt.annotation)
                if stmt.annotation is not None and self.bound.kind != "function"
                else None
            )
            if rhs is not None:
                self._assign_target(stmt.target, rhs, span, annotation_text=ann_text)
            if isinstance(stmt.target, ast.Name):
                target_reg = self._read_named(stmt.target.id, span)
                if isinstance(target_reg, Reg):
                    self._emit(
                        Annotate(
                            target=target_reg,
                            annotation=ann_op,
                            annotation_text=ann_text,
                            has_value=stmt.value is not None,
                            span=span,
                        )
                    )
            return
        if isinstance(stmt, ast.AugAssign):
            self._lower_aug_assign(stmt)
            return
        if hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            self._lower_type_alias(stmt)
            return
        if isinstance(stmt, ast.Delete):
            self._lower_delete(stmt)
            return
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value) if stmt.value is not None else ConstOperand(None)
            self._run_finally_for_early_exit(0)
            in_fin = bool(self._finally_stack)
            self._terminate(Return(value=val, in_finally=in_fin, span=span))
            return
        if isinstance(stmt, ast.Raise):
            exc = self._eval_expr(stmt.exc) if stmt.exc is not None else None
            cause = self._eval_expr(stmt.cause) if stmt.cause is not None else None
            self._terminate(Raise(exc=exc, cause=cause, span=span))
            return
        if isinstance(stmt, ast.Assert):
            self._lower_assert(stmt)
            return
        if isinstance(stmt, ast.Break):
            if self._loop_stack:
                loop = self._loop_stack[-1]
                self._run_finally_for_early_exit(loop.finally_depth)
                self._terminate(Jump(target=loop.break_target, span=span))
            return
        if isinstance(stmt, ast.Continue):
            if self._loop_stack:
                loop = self._loop_stack[-1]
                self._run_finally_for_early_exit(loop.finally_depth)
                self._terminate(Jump(target=loop.continue_target, span=span))
            return
        if isinstance(stmt, ast.If):
            self._lower_if(stmt)
            return
        if isinstance(stmt, ast.While):
            self._lower_while(stmt)
            return
        if isinstance(stmt, ast.For):
            self._lower_for(stmt, is_async=False)
            return
        if isinstance(stmt, ast.AsyncFor):
            self._lower_for(stmt, is_async=True)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            self._lower_with(stmt, is_async=isinstance(stmt, ast.AsyncWith))
            return
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            self._lower_try(stmt, is_trystar=isinstance(stmt, ast.TryStar))
            return
        if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            self._lower_match(stmt)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._lower_func_def(stmt)
            return
        if isinstance(stmt, ast.ClassDef):
            self._lower_class_def(stmt)
            return
        if isinstance(stmt, ast.Import):
            self._lower_import(stmt)
            return
        if isinstance(stmt, ast.ImportFrom):
            self._lower_import_from(stmt)
            return

    def _run_finally_for_early_exit(self, keep_depth: int) -> None:
        if len(self._finally_stack) <= keep_depth or self._finally_inline_depth > 4:
            return
        pending = list(reversed(self._finally_stack[keep_depth:]))
        saved_stack = list(self._finally_stack)
        self._finally_inline_depth += 1
        try:
            self._finally_stack = saved_stack[:keep_depth]
            for frame in pending:
                if self._cur_blk.terminator is not None:
                    break
                self._lower_stmt_list(frame.finalbody)
        finally:
            self._finally_stack = saved_stack
            self._finally_inline_depth -= 1

    # ------------------------------------------------------------------
    # Assignments, deletions, imports, annotations, type alias
    # ------------------------------------------------------------------

    @staticmethod
    def _can_destructure_literal(target: ast.AST, value: ast.AST) -> bool:
        return (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and not any(isinstance(elt, ast.Starred) for elt in value.elts)
            and len(target.elts) == len(value.elts)
        )

    def _stage_literal_rhs(self, target: ast.AST, value: ast.AST) -> Any:
        if self._can_destructure_literal(target, value):
            assert isinstance(target, (ast.Tuple, ast.List))
            assert isinstance(value, (ast.Tuple, ast.List))
            return tuple(
                self._stage_literal_rhs(elt, val) for elt, val in zip(target.elts, value.elts)
            )
        return self._eval_expr(value)  # type: ignore[arg-type]

    def _assign_staged_literal(self, target: ast.AST, staged: Any, span: SourceSpan) -> None:
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(staged, tuple):
            for elt, item in zip(target.elts, staged):
                if isinstance(elt, ast.Starred):
                    if isinstance(item, tuple):
                        # Flatten nested tuple literal passed to a starred slot.
                        flat_ops = self._flatten_staged_ops(item, span)
                        seq = flat_ops
                    else:
                        seq = item
                    list_reg = self._fresh_temp()
                    self._emit(
                        AllocSequence(
                            target=list_reg,
                            kind=ContainerKind.LIST,
                            elements=((seq, False),),
                            span=span,
                        )
                    )
                    self._assign_target(elt.value, list_reg, span)
                else:
                    self._assign_staged_literal(elt, item, span)
            return
        self._assign_target(target, staged, span)

    def _flatten_staged_ops(self, staged: tuple, span: SourceSpan) -> Operand:
        elts: List[Tuple[Operand, bool]] = []
        for item in staged:
            if isinstance(item, tuple):
                elts.append((self._flatten_staged_ops(item, span), False))
            else:
                elts.append((item, False))
        tup = self._fresh_temp()
        self._emit(
            AllocSequence(target=tup, kind=ContainerKind.TUPLE, elements=tuple(elts), span=span)
        )
        return tup

    def _assign_target(
        self,
        target: ast.AST,
        rhs: Operand,
        span: SourceSpan,
        *,
        annotation_text: Optional[str] = None,
    ) -> None:
        if isinstance(target, ast.Name):
            self._store_named(target.id, rhs, span)
            return
        if isinstance(target, ast.Attribute):
            base = self._eval_expr(target.value)
            self._emit(
                StoreAttr(
                    base=base,
                    attr=target.attr,
                    value=rhs,
                    annotation_text=annotation_text,
                    span=span,
                ),
                may_raise=True,
            )
            return
        if isinstance(target, ast.Subscript):
            base = self._eval_expr(target.value)
            idx = self._eval_slice_or_expr(target.slice)
            self._emit(
                StoreSubscr(
                    base=base,
                    index=idx,
                    value=rhs,
                    annotation_text=annotation_text,
                    span=span,
                ),
                may_raise=True,
            )
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            list_fn = self._read_named("list", span, allow_comp_alias=False)
            seq_rhs = self._fresh_temp()
            self._emit(
                Call(
                    callee=list_fn,
                    pos_args=((rhs, False),),
                    target=seq_rhs,
                    is_synthetic=True,
                    span=span,
                ),
                may_raise=True,
            )
            elts = target.elts
            star_idx = next((i for i, e in enumerate(elts) if isinstance(e, ast.Starred)), None)
            total = len(elts)
            for i, elt in enumerate(elts):
                if isinstance(elt, ast.Starred):
                    after = total - 1 - i
                    if i == 0 and after == 0:
                        self._assign_target(elt.value, seq_rhs, span)
                    else:
                        lower_op: Optional[Operand] = ConstOperand(i) if i > 0 else None
                        upper_op: Optional[Operand] = ConstOperand(-after) if after > 0 else None
                        slc = self._fresh_temp()
                        self._emit(
                            AllocSlice(target=slc, lower=lower_op, upper=upper_op, span=span)
                        )
                        slice_val = self._fresh_temp()
                        self._emit(
                            LoadSubscr(target=slice_val, base=seq_rhs, index=slc, span=span),
                            may_raise=True,
                        )
                        starred_list = self._fresh_temp()
                        self._emit(
                            Call(
                                callee=list_fn,
                                pos_args=((slice_val, False),),
                                target=starred_list,
                                is_synthetic=True,
                                span=span,
                            ),
                            may_raise=True,
                        )
                        self._assign_target(elt.value, starred_list, span)
                else:
                    index_num = i - total if (star_idx is not None and i > star_idx) else i
                    elem = self._fresh_temp()
                    self._emit(
                        LoadSubscr(
                            target=elem, base=seq_rhs, index=ConstOperand(index_num), span=span
                        ),
                        may_raise=True,
                    )
                    self._assign_target(elt, elem, span)
            return
        if isinstance(target, ast.Starred):
            self._assign_target(target.value, rhs, span)

    def _lower_aug_assign(self, stmt: ast.AugAssign) -> None:
        span = self._span(stmt)
        bin_op = _BIN_OP_MAP.get(type(stmt.op))
        inplace_name = _INPLACE_DUNDERS.get(type(stmt.op))
        target = stmt.target
        if (
            bin_op is None
            or inplace_name is None
            or not isinstance(target, (ast.Name, ast.Attribute, ast.Subscript))
        ):
            rhs = self._eval_expr(stmt.value)
            lhs = self._eval_expr(ast.copy_location(self._target_as_load(target), target))
            if bin_op is not None:
                res = self._fresh_temp()
                self._emit(
                    BinaryOp(target=res, op=bin_op, left=lhs, right=rhs, span=span), may_raise=True
                )
            else:
                res = rhs
            self._assign_target(target, res, span)
            return

        if isinstance(target, ast.Name):
            orig = self._read_named(target.id, span)
            write_fn = lambda val: self._store_named(target.id, val, span)
        elif isinstance(target, ast.Attribute):
            base = self._eval_expr(target.value)
            orig = self._fresh_temp()
            self._emit(
                LoadAttr(target=orig, base=base, attr=target.attr, span=span), may_raise=True
            )
            write_fn = lambda val: self._emit(
                StoreAttr(base=base, attr=target.attr, value=val, span=span), may_raise=True
            )
        else:
            base = self._eval_expr(target.value)
            idx = self._eval_slice_or_expr(target.slice)
            orig = self._fresh_temp()
            self._emit(LoadSubscr(target=orig, base=base, index=idx, span=span), may_raise=True)
            write_fn = lambda val: self._emit(
                StoreSubscr(base=base, index=idx, value=val, span=span), may_raise=True
            )

        rhs = self._eval_expr(stmt.value)
        bin_res = self._fresh_temp()
        self._emit(
            BinaryOp(target=bin_res, op=bin_op, left=orig, right=rhs, span=span), may_raise=True
        )
        inplace_callee = self._fresh_temp()
        self._emit(
            LoadAttr(target=inplace_callee, base=orig, attr=inplace_name, span=span), may_raise=True
        )
        inplace_res = self._fresh_temp()
        self._emit(
            Call(
                callee=inplace_callee,
                pos_args=((rhs, False),),
                target=inplace_res,
                is_optional=True,
                span=span,
            ),
            may_raise=True,
        )

        # Nondeterministically choose binary result vs inplace result, merging in continuation.
        branch_bin = self._new_block("aug_bin", sealed=False)
        branch_inp = self._new_block("aug_inp", sealed=False)
        merge = self._new_block("aug_merge", sealed=False)
        self._terminate(
            Branch(
                cond=ConstOperand(True),
                true_target=branch_bin.block_id,
                false_target=branch_inp.block_id,
                is_nondet=True,
                span=span,
            )
        )
        self._seal_block(branch_bin.block_id)
        self._seal_block(branch_inp.block_id)

        self._switch_to(branch_bin)
        write_fn(bin_res)
        self._terminate(Jump(target=merge.block_id, span=span))

        self._switch_to(branch_inp)
        write_fn(inplace_res)
        self._terminate(Jump(target=merge.block_id, span=span))

        self._seal_block(merge.block_id)
        self._switch_to(merge)

    @staticmethod
    def _target_as_load(target: ast.AST) -> ast.expr:
        if isinstance(target, ast.Name):
            return ast.Name(id=target.id, ctx=ast.Load())
        if isinstance(target, ast.Attribute):
            return ast.Attribute(value=target.value, attr=target.attr, ctx=ast.Load())
        if isinstance(target, ast.Subscript):
            return ast.Subscript(value=target.value, slice=target.slice, ctx=ast.Load())
        return ast.Constant(None)

    def _lower_delete(self, stmt: ast.Delete) -> None:
        span = self._span(stmt)
        stack: List[ast.AST] = list(reversed(stmt.targets))
        while stack:
            target = stack.pop()
            if isinstance(target, (ast.Tuple, ast.List)):
                stack.extend(reversed(target.elts))
            elif isinstance(target, ast.Name):
                name = self._resolve_var_name(target.id)
                self._emit(DeleteVar(name=name, storage=self._storage_for_var(name), span=span))
            elif isinstance(target, ast.Attribute):
                base = self._eval_expr(target.value)
                self._emit(DeleteAttr(base=base, attr=target.attr, span=span), may_raise=True)
            elif isinstance(target, ast.Subscript):
                base = self._eval_expr(target.value)
                idx = self._eval_slice_or_expr(target.slice)
                self._emit(DeleteSubscr(base=base, index=idx, span=span), may_raise=True)

    def _lower_import(self, stmt: ast.Import) -> None:
        span = self._span(stmt)
        for alias in stmt.names:
            if alias.asname is None and "." in alias.name:
                parts = alias.name.split(".")
                root_tmp = self._fresh_temp()
                self._emit(
                    ImportModule(
                        module=None,
                        names=((parts[0], parts[0]),),
                        target=root_tmp,
                        level=0,
                        is_star=False,
                        span=span,
                    ),
                    may_raise=True,
                )
                root_reg = self._store_named(parts[0], root_tmp, span)
                parent: Operand = root_reg
                for idx in range(1, len(parts)):
                    mod_reg = self._fresh_temp()
                    full_sub = ".".join(parts[: idx + 1])
                    self._emit(
                        ImportModule(
                            module=None,
                            names=((full_sub, None),),
                            target=mod_reg,
                            level=0,
                            is_star=False,
                            span=span,
                        ),
                        may_raise=True,
                    )
                    self._emit(StoreAttr(base=parent, attr=parts[idx], value=mod_reg, span=span))
                    parent = mod_reg
            else:
                target_name = alias.asname or alias.name
                reg = self._fresh_temp()
                self._emit(
                    ImportModule(
                        module=None,
                        names=((alias.name, alias.asname),),
                        target=reg,
                        level=0,
                        is_star=False,
                        span=span,
                    ),
                    may_raise=True,
                )
                self._store_named(target_name, reg, span)

    def _lower_import_from(self, stmt: ast.ImportFrom) -> None:
        span = self._span(stmt)
        for alias in stmt.names:
            if alias.name == "*":
                self._emit(
                    ImportModule(
                        module=stmt.module,
                        names=(("*", None),),
                        target=None,
                        level=stmt.level,
                        is_star=True,
                        span=span,
                    ),
                    may_raise=True,
                )
            else:
                bound_name = alias.asname or alias.name
                reg = self._fresh_temp()
                self._emit(
                    ImportModule(
                        module=stmt.module,
                        names=((alias.name, alias.asname),),
                        target=reg,
                        level=stmt.level,
                        is_star=False,
                        span=span,
                    ),
                    may_raise=True,
                )
                self._store_named(bound_name, reg, span)

    def _lower_type_alias(self, stmt: Any) -> None:
        span = self._span(stmt)
        raw_tp = getattr(stmt, "type_params", ()) or ()
        tp_regs, _tp_specs = self._lower_type_params(raw_tp, span)
        saved_comp_map = dict(self._comp_var_map)
        try:
            for tp, tp_reg in zip(raw_tp, tp_regs):
                self._comp_var_map[tp.name] = tp_reg.name
            obj_fn = self._read_named("object", span, allow_comp_alias=False)
            alias_reg = self._fresh_temp()
            self._emit(
                Call(callee=obj_fn, pos_args=(), target=alias_reg, is_synthetic=True, span=span)
            )
            if isinstance(stmt.value, ast.Subscript):
                origin_op = self._eval_expr(stmt.value.value)
                slice_expr = stmt.value.slice
                arg_exprs = (
                    list(slice_expr.elts) if isinstance(slice_expr, ast.Tuple) else [slice_expr]
                )
                arg_ops = [(self._eval_expr(a), False) for a in arg_exprs]
                args_reg = self._fresh_temp()
                self._emit(
                    AllocSequence(
                        target=args_reg,
                        kind=ContainerKind.TUPLE,
                        elements=tuple(arg_ops),
                        span=span,
                    )
                )
                val_op: Operand = self._fresh_temp()
                self._emit(
                    Call(callee=obj_fn, pos_args=(), target=val_op, is_synthetic=True, span=span)
                )
                self._emit(StoreAttr(base=val_op, attr="__origin__", value=origin_op, span=span))
                self._emit(StoreAttr(base=val_op, attr="__args__", value=args_reg, span=span))
            elif isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.BitOr):
                l_op = self._eval_expr(stmt.value.left)
                r_op = self._eval_expr(stmt.value.right)
                args_reg = self._fresh_temp()
                self._emit(
                    AllocSequence(
                        target=args_reg,
                        kind=ContainerKind.TUPLE,
                        elements=((l_op, False), (r_op, False)),
                        span=span,
                    )
                )
                val_op = self._fresh_temp()
                self._emit(
                    Call(callee=obj_fn, pos_args=(), target=val_op, is_synthetic=True, span=span)
                )
                self._emit(StoreAttr(base=val_op, attr="__args__", value=args_reg, span=span))
            else:
                val_op = self._eval_expr(stmt.value)
            if tp_regs:
                tp_tuple = self._fresh_temp()
                self._emit(
                    AllocSequence(
                        target=tp_tuple,
                        kind=ContainerKind.TUPLE,
                        elements=tuple((r, False) for r in tp_regs),
                        span=span,
                    )
                )
                self._emit(
                    StoreAttr(base=alias_reg, attr="__type_params__", value=tp_tuple, span=span)
                )
            self._emit(StoreAttr(base=alias_reg, attr="__value__", value=val_op, span=span))
            self._store_named(stmt.name.id, alias_reg, span)
        finally:
            self._comp_var_map = saved_comp_map

    # ------------------------------------------------------------------
    # Guards + structured control flow
    # ------------------------------------------------------------------

    def _type_checking_constant(self, node: ast.expr) -> Optional[bool]:
        if isinstance(node, ast.Name) and node.id in self.bound.type_checking_names:
            return False
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "TYPE_CHECKING"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.bound.typing_module_names
        ):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sub = self._type_checking_constant(node.operand)
            return None if sub is None else not sub
        return None

    def _extract_guard_types(self, expr: ast.expr) -> Tuple[Reg, ...]:
        op = self._eval_expr(expr)
        if not isinstance(op, Reg):
            return ()
        if op in self._const_tuple_elements:
            return self._const_tuple_elements[op]
        return (op,)

    def _apply_guards(self, guards: Tuple[GuardFact, ...], span: SourceSpan) -> None:
        for guard in guards:
            var = guard.var
            if var.name not in self._ssa_eligible:
                continue
            narrowed = self._fresh_ssa_reg(var.name)
            self._emit(GuardNarrow(target=narrowed, src=var, guard=guard, span=span))
            self._write_var_at(var.name, self._cur_blk.block_id, narrowed)

    def _eval_cond_with_guards(
        self, expr: ast.expr
    ) -> Tuple[Operand, Tuple[GuardFact, ...], Tuple[GuardFact, ...]]:
        span = self._span(expr)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            sub_op, t_g, f_g = self._eval_cond_with_guards(expr.operand)
            res = self._fresh_temp()
            self._emit(UnaryOp(target=res, op=UnaryOpKind.NOT, operand=sub_op, span=span))
            return res, f_g, t_g

        if (
            isinstance(expr, ast.Compare)
            and len(expr.ops) == 1
            and len(expr.comparators) == 1
            and isinstance(expr.ops[0], (ast.Is, ast.IsNot))
        ):
            left, right = expr.left, expr.comparators[0]
            l_op = self._eval_expr(left)
            r_op = self._eval_expr(right)
            res = self._fresh_temp()
            cmp_kind = CompareOpKind.IS if isinstance(expr.ops[0], ast.Is) else CompareOpKind.IS_NOT
            self._emit(CompareOp(target=res, op=cmp_kind, left=l_op, right=r_op, span=span))
            target_reg: Optional[Reg] = None
            if (
                isinstance(left, ast.Name)
                and isinstance(l_op, Reg)
                and isinstance(right, ast.Constant)
                and right.value is None
            ):
                target_reg = l_op
            elif (
                isinstance(right, ast.Name)
                and isinstance(r_op, Reg)
                and isinstance(left, ast.Constant)
                and left.value is None
            ):
                target_reg = r_op
            if target_reg is not None and target_reg.name in self._ssa_eligible:
                guard = (GuardFact(var=target_reg, exclude_none=True),)
                if cmp_kind is CompareOpKind.IS_NOT:
                    return res, guard, ()
                return res, (), guard
            return res, (), ()

        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.keywords:
            fname = expr.func.id
            if (
                fname == "isinstance"
                and "isinstance" not in self._ssa_eligible
                and len(expr.args) == 2
                and not isinstance(expr.args[0], ast.Starred)
                and not isinstance(expr.args[1], ast.Starred)
            ):
                callee_op = self._read_named("isinstance", span, allow_comp_alias=False)
                val_op = self._eval_expr(expr.args[0])
                cls_arg_op = self._eval_expr(expr.args[1])
                cls_regs = (
                    self._const_tuple_elements.get(cls_arg_op, (cls_arg_op,))
                    if isinstance(cls_arg_op, Reg)
                    else ()
                )
                res = self._fresh_temp()
                self._emit(
                    Call(
                        callee=callee_op,
                        pos_args=((val_op, False), (cls_arg_op, False)),
                        target=res,
                        span=span,
                    ),
                    may_raise=True,
                )
                if (
                    isinstance(expr.args[0], ast.Name)
                    and isinstance(val_op, Reg)
                    and val_op.name in self._ssa_eligible
                    and cls_regs
                ):
                    tg = (GuardFact(var=val_op, include_types=cls_regs),)
                    fg = (GuardFact(var=val_op, exclude_types=cls_regs),)
                    return res, tg, fg
                return res, (), ()
            if (
                fname == "callable"
                and "callable" not in self._ssa_eligible
                and len(expr.args) == 1
                and not isinstance(expr.args[0], ast.Starred)
            ):
                callee_op = self._read_named("callable", span, allow_comp_alias=False)
                val_op = self._eval_expr(expr.args[0])
                res = self._fresh_temp()
                self._emit(
                    Call(
                        callee=callee_op,
                        pos_args=((val_op, False),),
                        target=res,
                        span=span,
                    ),
                    may_raise=True,
                )
                if isinstance(expr.args[0], ast.Name) and isinstance(val_op, Reg):
                    if val_op.name in self._ssa_eligible:
                        return res, (GuardFact(var=val_op, require_callable=True),), ()
                return res, (), ()

        if isinstance(expr, ast.Name):
            op = self._eval_expr(expr)
            if isinstance(op, Reg) and op.name in self._ssa_eligible:
                return op, (GuardFact(var=op, exclude_none=True),), ()
            return op, (), ()

        op = self._eval_expr(expr)
        return op, (), ()

    def _emit_cond_branch(
        self,
        expr: ast.expr,
        true_blk: _MutableBlock,
        false_blk: _MutableBlock,
    ) -> None:
        """Emit branch chain for ``expr``, landing in single-pred guard blocks or directly into targets."""
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            self._emit_cond_branch(expr.operand, false_blk, true_blk)
            return

        if isinstance(expr, ast.BoolOp) and len(expr.values) >= 2:
            if isinstance(expr.op, ast.And):
                for idx, part in enumerate(expr.values):
                    is_last = idx == len(expr.values) - 1
                    next_blk = true_blk if is_last else self._new_block("and_rhs", sealed=False)
                    self._emit_cond_branch(part, next_blk, false_blk)
                    if not is_last:
                        self._seal_block(next_blk.block_id)
                        self._switch_to(next_blk)
                return
            if isinstance(expr.op, ast.Or):
                for idx, part in enumerate(expr.values):
                    is_last = idx == len(expr.values) - 1
                    next_blk = false_blk if is_last else self._new_block("or_rhs", sealed=False)
                    self._emit_cond_branch(part, true_blk, next_blk)
                    if not is_last:
                        self._seal_block(next_blk.block_id)
                        self._switch_to(next_blk)
                return

        span = self._span(expr)
        cond_op, t_guards, f_guards = self._eval_cond_with_guards(expr)

        # If guards exist and target block already has >1 potential preds, route via trampoline block.
        if t_guards:
            t_tramp = self._new_block("guard_true", sealed=False)
            t_id = t_tramp.block_id
        else:
            t_tramp = None
            t_id = true_blk.block_id

        if f_guards:
            f_tramp = self._new_block("guard_false", sealed=False)
            f_id = f_tramp.block_id
        else:
            f_tramp = None
            f_id = false_blk.block_id

        self._terminate(
            Branch(
                cond=cond_op,
                true_target=t_id,
                false_target=f_id,
                true_guards=t_guards,
                false_guards=f_guards,
                span=span,
            )
        )
        if t_tramp is not None:
            self._seal_block(t_tramp.block_id)
            self._switch_to(t_tramp)
            self._apply_guards(t_guards, span)
            self._terminate(Jump(target=true_blk.block_id, span=span))
        if f_tramp is not None:
            self._seal_block(f_tramp.block_id)
            self._switch_to(f_tramp)
            self._apply_guards(f_guards, span)
            self._terminate(Jump(target=false_blk.block_id, span=span))

    def _lower_if(self, stmt: ast.If) -> None:
        # Iteratively flatten if/elif chains to avoid stack overflow on giant dispatch ladders.
        frames: List[Tuple[ast.If, _MutableBlock, _MutableBlock]] = []
        current: Optional[ast.If] = stmt
        tail_stmts: Sequence[ast.stmt] = ()
        while current is not None:
            tc_val = self._type_checking_constant(current.test)
            if tc_val is not None:
                chosen = current.body if tc_val else current.orelse
                if len(chosen) == 1 and isinstance(chosen[0], ast.If):
                    current = chosen[0]
                    continue
                tail_stmts = chosen
                break

            then_blk = self._new_block("if_then", sealed=False)
            else_blk = self._new_block("if_else", sealed=False)
            self._emit_cond_branch(current.test, then_blk, else_blk)
            self._seal_block(then_blk.block_id)
            self._seal_block(else_blk.block_id)
            frames.append((current, then_blk, else_blk))
            self._switch_to(else_blk)
            if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
                current = current.orelse[0]
                continue
            tail_stmts = current.orelse
            break

        merge_blk = self._new_block("if_merge", sealed=False)
        if not frames:
            self._lower_stmt_list(tail_stmts)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=merge_blk.block_id, span=self._span(stmt)))
            self._seal_block(merge_blk.block_id)
            self._switch_to(merge_blk)
            return

        # Lower tail else block first while cur_blk is already the last else_blk.
        if tail_stmts:
            self._lower_stmt_list(tail_stmts)
        if self._cur_blk.terminator is None:
            self._terminate(Jump(target=merge_blk.block_id, span=self._span(stmt)))

        for if_node, then_blk, _else_blk in frames:
            self._switch_to(then_blk)
            self._lower_stmt_list(if_node.body)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=merge_blk.block_id, span=self._span(if_node)))

        self._seal_block(merge_blk.block_id)
        self._switch_to(merge_blk)

    def _lower_while(self, stmt: ast.While) -> None:
        span = self._span(stmt)
        header = self._new_block("while_hdr", sealed=False)
        body = self._new_block("while_body", sealed=False)
        orelse = self._new_block("while_else", sealed=False) if stmt.orelse else None
        after = self._new_block("while_after", sealed=False)
        false_tgt = orelse if orelse is not None else after

        self._terminate(Jump(target=header.block_id, span=span))
        self._switch_to(header)
        self._emit_cond_branch(stmt.test, body, false_tgt)
        self._seal_block(body.block_id)

        self._loop_stack.append(
            _LoopFrame(
                break_target=after.block_id,
                continue_target=header.block_id,
                finally_depth=len(self._finally_stack),
            )
        )
        self._switch_to(body)
        self._lower_stmt_list(stmt.body)
        self._loop_stack.pop()
        if self._cur_blk.terminator is None:
            self._terminate(Jump(target=header.block_id, span=span))

        self._seal_block(header.block_id)
        if orelse is not None:
            self._seal_block(orelse.block_id)
            self._switch_to(orelse)
            self._lower_stmt_list(stmt.orelse)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=after.block_id, span=span))
        self._seal_block(after.block_id)
        self._switch_to(after)

    def _lower_for(self, stmt: Union[ast.For, ast.AsyncFor], *, is_async: bool) -> None:
        span = self._span(stmt)
        iter_val = self._eval_expr(stmt.iter)
        if is_async:
            aiter_m = self._fresh_temp()
            self._emit(
                LoadAttr(target=aiter_m, base=iter_val, attr="__aiter__", span=span), may_raise=True
            )
            iter_reg = self._fresh_temp()
            self._emit(
                Call(callee=aiter_m, pos_args=(), target=iter_reg, span=span), may_raise=True
            )
        else:
            iter_fn = self._read_named("iter", span, allow_comp_alias=False)
            iter_reg = self._fresh_temp()
            self._emit(
                Call(
                    callee=iter_fn,
                    pos_args=((iter_val, False),),
                    target=iter_reg,
                    is_synthetic=True,
                    span=span,
                ),
                may_raise=True,
            )

        header = self._new_block("for_hdr", sealed=False)
        body = self._new_block("for_body", sealed=False)
        orelse = self._new_block("for_else", sealed=False) if stmt.orelse else None
        after = self._new_block("for_after", sealed=False)
        false_tgt = orelse if orelse is not None else after

        self._terminate(Jump(target=header.block_id, span=span))
        self._switch_to(header)
        item_reg = self._fresh_temp()
        if is_async:
            anext_m = self._fresh_temp()
            self._emit(
                LoadAttr(target=anext_m, base=iter_reg, attr="__anext__", span=span), may_raise=True
            )
            aw = self._fresh_temp()
            self._emit(Call(callee=anext_m, pos_args=(), target=aw, span=span), may_raise=True)
            self._emit(Await(value=aw, target=item_reg, span=span), may_raise=True)
        else:
            next_fn = self._read_named("next", span, allow_comp_alias=False)
            self._emit(
                Call(
                    callee=next_fn,
                    pos_args=((iter_reg, False), (ConstOperand(None), False)),
                    target=item_reg,
                    is_synthetic=True,
                    span=span,
                ),
                may_raise=True,
            )
        cond_reg = self._fresh_temp()
        self._emit(
            CompareOp(
                target=cond_reg,
                op=CompareOpKind.IS_NOT,
                left=item_reg,
                right=ConstOperand(None),
                span=span,
            )
        )
        self._terminate(
            Branch(
                cond=cond_reg,
                true_target=body.block_id,
                false_target=false_tgt.block_id,
                span=span,
            )
        )
        self._seal_block(body.block_id)

        self._loop_stack.append(
            _LoopFrame(
                break_target=after.block_id,
                continue_target=header.block_id,
                finally_depth=len(self._finally_stack),
            )
        )
        self._switch_to(body)
        self._assign_target(stmt.target, item_reg, self._span(stmt.target))
        self._lower_stmt_list(stmt.body)
        self._loop_stack.pop()
        if self._cur_blk.terminator is None:
            self._terminate(Jump(target=header.block_id, span=span))

        self._seal_block(header.block_id)
        if orelse is not None:
            self._seal_block(orelse.block_id)
            self._switch_to(orelse)
            self._lower_stmt_list(stmt.orelse)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=after.block_id, span=span))
        self._seal_block(after.block_id)
        self._switch_to(after)

    def _lower_assert(self, stmt: ast.Assert) -> None:
        span = self._span(stmt)
        pass_blk = self._new_block("assert_ok", sealed=False)
        fail_blk = self._new_block("assert_fail", sealed=False)
        self._emit_cond_branch(stmt.test, pass_blk, fail_blk)
        self._seal_block(fail_blk.block_id)
        self._seal_block(pass_blk.block_id)

        self._switch_to(fail_blk)
        msg_op = self._eval_expr(stmt.msg) if stmt.msg is not None else None
        err_cls = self._read_named("AssertionError", span, allow_comp_alias=False)
        exc_reg = self._fresh_temp()
        pos = ((msg_op, False),) if msg_op is not None else ()
        self._emit(
            Call(
                callee=err_cls,
                pos_args=pos,
                target=exc_reg,
                is_synthetic=True,
                span=span,
            ),
            may_raise=True,
        )
        self._terminate(Raise(exc=exc_reg, span=span))

        self._switch_to(pass_blk)

    def _lower_try(self, stmt: Union[ast.Try, ast.TryStar], *, is_trystar: bool) -> None:
        span = self._span(stmt)
        handler_exc_types: List[Tuple[Operand, ...]] = []
        for h in stmt.handlers:
            if h.type is None:
                handler_exc_types.append(())
            else:
                t_op = self._eval_expr(h.type)
                handler_exc_types.append(
                    self._const_tuple_elements.get(t_op, (t_op,))
                    if isinstance(t_op, Reg)
                    else (t_op,)
                )

        has_finally = bool(stmt.finalbody)
        fin_entry = self._new_block("try_finally", sealed=False) if has_finally else None
        after = self._new_block("try_after", sealed=False)
        normal_exit_tgt = fin_entry if fin_entry is not None else after

        try_frame = _TryFrame()
        body_entry = self._new_block("try_body", sealed=False)
        self._terminate(Jump(target=body_entry.block_id, span=span))
        self._seal_block(body_entry.block_id)

        if has_finally:
            self._finally_stack.append(_FinallyFrame(stmt.finalbody, stmt))
        try_frame.protected_blocks.add(body_entry.block_id)
        self._try_stack.append(try_frame)
        self._switch_to(body_entry)
        self._lower_stmt_list(stmt.body)
        body_open = self._cur_blk if self._cur_blk.terminator is None else None
        self._try_stack.pop()

        else_entry: Optional[_MutableBlock] = None
        if body_open is not None:
            if stmt.orelse:
                else_entry = self._new_block("try_else", sealed=False)
                self._terminate(Jump(target=else_entry.block_id, span=span))
            else:
                self._terminate(Jump(target=normal_exit_tgt.block_id, span=span))

        protected = frozenset(try_frame.protected_blocks)
        all_before_finally = set(protected)

        # Handler blocks may themselves raise to outer try or this try's finalbody.
        handler_entries: List[Tuple[_MutableBlock, ast.ExceptHandler, Tuple[Operand, ...]]] = []
        for idx, handler in enumerate(stmt.handlers):
            h_blk = self._new_block(f"except_{idx}", sealed=False)
            self._add_exception_edge(
                protected,
                h_blk.block_id,
                handler_exc_types[idx],
                is_with_cleanup=False,
                is_trystar=is_trystar,
            )
            self._seal_block(h_blk.block_id)
            handler_entries.append((h_blk, handler, handler_exc_types[idx]))

        if else_entry is not None:
            self._seal_block(else_entry.block_id)
            self._switch_to(else_entry)
            self._lower_stmt_list(stmt.orelse)
            all_before_finally.add(else_entry.block_id)
            if self._cur_blk.terminator is None:
                all_before_finally.add(self._cur_blk.block_id)
                self._terminate(Jump(target=normal_exit_tgt.block_id, span=span))

        fin_uncaught_frame = _TryFrame() if has_finally else None
        if fin_uncaught_frame is not None:
            self._try_stack.append(fin_uncaught_frame)
        for h_blk, handler, _ in handler_entries:
            all_before_finally.add(h_blk.block_id)
            h_span = self._span(handler)
            self._switch_to(h_blk)
            if handler.name:
                caught = Reg(CAUGHT_EXC_VAR, version=None, storage=StorageKind.TEMPORARY)
                if is_trystar:
                    wrapped = self._fresh_temp()
                    self._emit(WrapExceptionGroup(target=wrapped, exc=caught, span=h_span))
                    self._store_named(handler.name, wrapped, h_span)
                else:
                    self._store_named(handler.name, caught, h_span)
            self._lower_stmt_list(handler.body)
            if handler.name and self._cur_blk.terminator is None:
                del_name = self._resolve_var_name(handler.name)
                self._emit(
                    DeleteVar(name=del_name, storage=self._storage_for_var(del_name), span=h_span)
                )
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=normal_exit_tgt.block_id, span=h_span))
        if fin_uncaught_frame is not None:
            self._try_stack.pop()
            all_before_finally.update(fin_uncaught_frame.protected_blocks)

        if has_finally:
            self._finally_stack.pop()
            assert fin_entry is not None
            self._add_exception_edge(
                frozenset(all_before_finally),
                fin_entry.block_id,
                exc_types=(),
                is_with_cleanup=False,
                is_trystar=is_trystar,
                is_finally=True,
            )
            self._seal_block(fin_entry.block_id)
            self._switch_to(fin_entry)
            self._lower_stmt_list(stmt.finalbody)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=after.block_id, span=span))

        self._seal_block(after.block_id)
        self._switch_to(after)

    def _lower_with(self, stmt: Union[ast.With, ast.AsyncWith], *, is_async: bool) -> None:
        self._lower_with_items(stmt.items, stmt.body, stmt, is_async=is_async)

    def _lower_with_items(
        self,
        items: Sequence[ast.withitem],
        body: Sequence[ast.stmt],
        node: ast.AST,
        *,
        is_async: bool,
    ) -> None:
        if not items:
            self._lower_stmt_list(body)
            return
        span = self._span(node)
        item, rest = items[0], items[1:]
        mgr = self._eval_expr(item.context_expr)
        enter_attr = "__aenter__" if is_async else "__enter__"
        exit_attr = "__aexit__" if is_async else "__exit__"

        enter_m = self._fresh_temp()
        self._emit(LoadAttr(target=enter_m, base=mgr, attr=enter_attr, span=span), may_raise=True)
        enter_call = self._fresh_temp()
        self._emit(
            Call(callee=enter_m, pos_args=(), target=enter_call, is_optional=True, span=span),
            may_raise=True,
        )
        if is_async:
            entered = self._fresh_temp()
            self._emit(Await(value=enter_call, target=entered, span=span), may_raise=True)
        else:
            entered = enter_call

        if item.optional_vars is not None:
            self._assign_target(item.optional_vars, entered, self._span(item.optional_vars))

        body_blk = self._new_block("with_body", sealed=False)
        cleanup_blk = self._new_block("with_cleanup", sealed=False)
        after_blk = self._new_block("with_after", sealed=False)
        self._terminate(Jump(target=body_blk.block_id, span=span))
        self._seal_block(body_blk.block_id)

        try_frame = _TryFrame(protected_blocks={body_blk.block_id})
        self._try_stack.append(try_frame)
        self._switch_to(body_blk)
        self._lower_with_items(rest, body, node, is_async=is_async)
        normal_done = self._cur_blk if self._cur_blk.terminator is None else None
        if normal_done is not None:
            self._terminate(Jump(target=cleanup_blk.block_id, span=span))
        self._try_stack.pop()

        self._add_exception_edge(
            frozenset(try_frame.protected_blocks),
            cleanup_blk.block_id,
            exc_types=(),
            is_with_cleanup=True,
        )
        self._seal_block(cleanup_blk.block_id)
        self._switch_to(cleanup_blk)

        # In cleanup, pass CAUGHT_EXC_VAR if entered via exception or None if normal path.
        exc_arg: Operand = Reg(CAUGHT_EXC_VAR, version=None, storage=StorageKind.TEMPORARY)
        exit_m = self._fresh_temp()
        self._emit(LoadAttr(target=exit_m, base=mgr, attr=exit_attr, span=span), may_raise=True)
        exit_call = self._fresh_temp()
        self._emit(
            Call(
                callee=exit_m,
                pos_args=(
                    (ConstOperand(None), False),
                    (exc_arg, False),
                    (ConstOperand(None), False),
                ),
                target=exit_call,
                is_optional=True,
                span=span,
            ),
            may_raise=True,
        )
        if is_async:
            self._emit(Await(value=exit_call, target=self._fresh_temp(), span=span), may_raise=True)
        self._terminate(Jump(target=after_blk.block_id, span=span))
        self._seal_block(after_blk.block_id)
        self._switch_to(after_blk)

    def _resolve_match_args(self, cls_expr: ast.expr) -> Optional[Tuple[str, ...]]:
        if isinstance(cls_expr, ast.Name) and cls_expr.id in {
            "bool",
            "bytearray",
            "bytes",
            "dict",
            "float",
            "frozenset",
            "int",
            "list",
            "set",
            "str",
            "tuple",
        }:
            return (None,)  # type: ignore[return-value]
        if not isinstance(cls_expr, ast.Name):
            return None
        if cls_expr.id in self._match_args_cache:
            return self._match_args_cache[cls_expr.id]
        # Walk up bound scopes to locate class_fields / match_args if known statically.
        cur: Optional[BoundScope] = self.bound
        while cur is not None:
            for ch in cur.children:
                if ch.kind == "class" and ch.name == cls_expr.id:
                    res = ch.match_args
                    if res is None and ch.is_dataclass:
                        res = tuple(
                            f.name
                            for f in ch.class_fields
                            if f.has_annotation and not f.is_classvar and not f.kw_only and f.init
                        )
                    self._match_args_cache[cls_expr.id] = res
                    return res
            cur = cur.parent
        return None

    def _lower_match_pattern(
        self,
        pattern: ast.AST,
        subject: Operand,
        span: SourceSpan,
        *,
        pre_eval_cls: Optional[Operand] = None,
    ) -> None:
        if isinstance(pattern, ast.MatchAs):
            if pattern.pattern is not None:
                self._lower_match_pattern(pattern.pattern, subject, span, pre_eval_cls=pre_eval_cls)
            if pattern.name:
                self._store_named(pattern.name, subject, span)
            return
        if isinstance(pattern, ast.MatchStar):
            if pattern.name:
                list_fn = self._read_named("list", span, allow_comp_alias=False)
                out = self._fresh_temp()
                self._emit(
                    Call(
                        callee=list_fn,
                        pos_args=((subject, False),),
                        target=out,
                        is_synthetic=True,
                        span=span,
                    ),
                    may_raise=True,
                )
                self._store_named(pattern.name, out, span)
            return
        if isinstance(pattern, ast.MatchSequence):
            star_idx = next(
                (i for i, p in enumerate(pattern.patterns) if isinstance(p, ast.MatchStar)),
                None,
            )
            total = len(pattern.patterns)
            for idx, child in enumerate(pattern.patterns):
                if isinstance(child, ast.MatchStar):
                    if not child.name:
                        continue
                    after = total - 1 - idx
                    if idx == 0 and after == 0:
                        src = subject
                    else:
                        lo = ConstOperand(idx) if idx > 0 else None
                        hi = ConstOperand(-after) if after > 0 else None
                        slc = self._fresh_temp()
                        self._emit(AllocSlice(target=slc, lower=lo, upper=hi, span=span))
                        src = self._fresh_temp()
                        self._emit(
                            LoadSubscr(target=src, base=subject, index=slc, span=span),
                            may_raise=True,
                        )
                    list_fn = self._read_named("list", span, allow_comp_alias=False)
                    out = self._fresh_temp()
                    self._emit(
                        Call(
                            callee=list_fn,
                            pos_args=((src, False),),
                            target=out,
                            is_synthetic=True,
                            span=span,
                        ),
                        may_raise=True,
                    )
                    self._store_named(child.name, out, span)
                else:
                    s_idx = idx - total if (star_idx is not None and idx > star_idx) else idx
                    elem = self._fresh_temp()
                    self._emit(
                        LoadSubscr(target=elem, base=subject, index=ConstOperand(s_idx), span=span),
                        may_raise=True,
                    )
                    self._lower_match_pattern(child, elem, span)
            return
        if isinstance(pattern, ast.MatchMapping):
            for key_expr, child in zip(pattern.keys, pattern.patterns):
                k_op = self._eval_expr(key_expr)
                item = self._fresh_temp()
                self._emit(
                    LoadSubscr(target=item, base=subject, index=k_op, span=span), may_raise=True
                )
                self._lower_match_pattern(child, item, span)
            if pattern.rest:
                dict_fn = self._read_named("dict", span, allow_comp_alias=False)
                out = self._fresh_temp()
                self._emit(
                    Call(
                        callee=dict_fn,
                        pos_args=((subject, False),),
                        target=out,
                        is_synthetic=True,
                        span=span,
                    ),
                    may_raise=True,
                )
                self._store_named(pattern.rest, out, span)
            return
        if isinstance(pattern, ast.MatchClass):
            for attr_name, child in zip(pattern.kwd_attrs, pattern.kwd_patterns):
                attr_val = self._fresh_temp()
                self._emit(
                    LoadAttr(target=attr_val, base=subject, attr=attr_name, span=span),
                    may_raise=True,
                )
                self._lower_match_pattern(child, attr_val, span)
            match_args = self._resolve_match_args(pattern.cls)
            cls_op = pre_eval_cls if pre_eval_cls is not None else self._eval_expr(pattern.cls)
            for idx, child in enumerate(pattern.patterns):
                if match_args is not None and idx < len(match_args):
                    attr_name = match_args[idx]
                    if attr_name is None:
                        self._lower_match_pattern(child, subject, span)
                    else:
                        attr_val = self._fresh_temp()
                        self._emit(
                            LoadAttr(target=attr_val, base=subject, attr=attr_name, span=span),
                            may_raise=True,
                        )
                        self._lower_match_pattern(child, attr_val, span)
                else:
                    helper = self._read_named("_match_class_attr", span, allow_comp_alias=False)
                    item = self._fresh_temp()
                    self._emit(
                        Call(
                            callee=helper,
                            pos_args=(
                                (subject, False),
                                (cls_op, False),
                                (ConstOperand(idx), False),
                            ),
                            target=item,
                            is_optional=True,
                            is_synthetic=True,
                            span=span,
                        ),
                        may_raise=True,
                    )
                    self._lower_match_pattern(child, item, span)
            return
        if isinstance(pattern, ast.MatchOr):
            alts = pattern.patterns
            if not alts:
                return
            merge = self._new_block("match_or_merge", sealed=False)
            for i, alt in enumerate(alts):
                is_last = i == len(alts) - 1
                if is_last:
                    self._lower_match_pattern(alt, subject, span)
                    if self._cur_blk.terminator is None:
                        self._terminate(Jump(target=merge.block_id, span=span))
                else:
                    take_blk = self._new_block(f"match_or_{i}", sealed=False)
                    rest_blk = self._new_block(f"match_or_next_{i}", sealed=False)
                    self._terminate(
                        Branch(
                            cond=ConstOperand(True),
                            true_target=take_blk.block_id,
                            false_target=rest_blk.block_id,
                            is_nondet=True,
                            span=span,
                        )
                    )
                    self._seal_block(take_blk.block_id)
                    self._seal_block(rest_blk.block_id)
                    self._switch_to(take_blk)
                    self._lower_match_pattern(alt, subject, span)
                    if self._cur_blk.terminator is None:
                        self._terminate(Jump(target=merge.block_id, span=span))
                    self._switch_to(rest_blk)
            self._seal_block(merge.block_id)
            self._switch_to(merge)

    def _lower_match(self, stmt: Any) -> None:
        span = self._span(stmt)
        subject = self._eval_expr(stmt.subject)
        subject_name = subject.name if isinstance(subject, Reg) else None
        after = self._new_block("match_after", sealed=False)

        for idx, case in enumerate(stmt.cases):
            c_span = self._span(case.pattern)
            cur_subject: Operand = (
                self._read_var(subject_name, self._cur_blk.block_id)
                if subject_name is not None and subject_name in self._ssa_eligible
                else subject
            )
            is_irrefutable = (
                case.guard is None
                and isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
            )
            if is_irrefutable:
                self._lower_match_pattern(case.pattern, cur_subject, c_span)
                self._lower_stmt_list(case.body)
                if self._cur_blk.terminator is None:
                    self._terminate(Jump(target=after.block_id, span=c_span))
                self._seal_block(after.block_id)
                self._switch_to(after)
                return

            inner_pat = case.pattern
            while isinstance(inner_pat, ast.MatchAs) and inner_pat.pattern is not None:
                inner_pat = inner_pat.pattern

            cond_op: Operand = ConstOperand(True)
            is_nondet = True
            t_guards: Tuple[GuardFact, ...] = ()
            f_guards: Tuple[GuardFact, ...] = ()
            pre_eval_cls: Optional[Operand] = None

            if isinstance(inner_pat, ast.MatchClass):
                pre_eval_cls = self._eval_expr(inner_pat.cls)
                isinstance_fn = self._read_named("isinstance", c_span, allow_comp_alias=False)
                cond_reg = self._fresh_temp()
                self._emit(
                    Call(
                        callee=isinstance_fn,
                        pos_args=((cur_subject, False), (pre_eval_cls, False)),
                        target=cond_reg,
                        is_synthetic=True,
                        span=c_span,
                    ),
                    may_raise=True,
                )
                cond_op = cond_reg
                is_nondet = False
                if (
                    isinstance(cur_subject, Reg)
                    and cur_subject.name in self._ssa_eligible
                    and isinstance(pre_eval_cls, Reg)
                ):
                    t_guards = (GuardFact(var=cur_subject, include_types=(pre_eval_cls,)),)
                    if case.guard is None and not inner_pat.patterns and not inner_pat.kwd_patterns:
                        f_guards = (GuardFact(var=cur_subject, exclude_types=(pre_eval_cls,)),)
            elif isinstance(inner_pat, ast.MatchSingleton) and inner_pat.value is None:
                cond_reg = self._fresh_temp()
                self._emit(
                    CompareOp(
                        target=cond_reg,
                        op=CompareOpKind.IS,
                        left=cur_subject,
                        right=ConstOperand(None),
                        span=c_span,
                    )
                )
                cond_op = cond_reg
                is_nondet = False
                if (
                    case.guard is None
                    and isinstance(cur_subject, Reg)
                    and cur_subject.name in self._ssa_eligible
                ):
                    f_guards = (GuardFact(var=cur_subject, exclude_none=True),)

            case_blk = self._new_block(f"match_case_{idx}", sealed=False)
            fallthrough_blk = self._new_block(f"match_next_{idx}", sealed=False)
            t_tramp = self._new_block(f"match_t_{idx}", sealed=False) if t_guards else None
            f_tramp = self._new_block(f"match_f_{idx}", sealed=False) if f_guards else None
            t_id = t_tramp.block_id if t_tramp is not None else case_blk.block_id
            f_id = f_tramp.block_id if f_tramp is not None else fallthrough_blk.block_id

            self._terminate(
                Branch(
                    cond=cond_op,
                    true_target=t_id,
                    false_target=f_id,
                    true_guards=t_guards,
                    false_guards=f_guards,
                    is_nondet=is_nondet,
                    span=c_span,
                )
            )
            case_subject = cur_subject
            if t_tramp is not None:
                self._seal_block(t_tramp.block_id)
                self._switch_to(t_tramp)
                self._apply_guards(t_guards, c_span)
                if subject_name is not None and subject_name in self._ssa_eligible:
                    case_subject = self._read_var(subject_name, t_tramp.block_id)
                self._terminate(Jump(target=case_blk.block_id, span=c_span))
            if f_tramp is not None:
                self._seal_block(f_tramp.block_id)
                self._switch_to(f_tramp)
                self._apply_guards(f_guards, c_span)
                self._terminate(Jump(target=fallthrough_blk.block_id, span=c_span))

            self._seal_block(case_blk.block_id)
            self._switch_to(case_blk)
            self._lower_match_pattern(case.pattern, case_subject, c_span, pre_eval_cls=pre_eval_cls)
            if case.guard is not None:
                guard_pass = self._new_block(f"match_guard_{idx}", sealed=False)
                self._emit_cond_branch(case.guard, guard_pass, fallthrough_blk)
                self._seal_block(guard_pass.block_id)
                self._switch_to(guard_pass)
            self._seal_block(fallthrough_blk.block_id)
            self._lower_stmt_list(case.body)
            if self._cur_blk.terminator is None:
                self._terminate(Jump(target=after.block_id, span=c_span))

            self._switch_to(fallthrough_blk)

        # If no irrefutable tail matched, fallthrough preserves pre-match bindings into after.
        if self._cur_blk.terminator is None:
            self._terminate(Jump(target=after.block_id, span=span))
        self._seal_block(after.block_id)
        self._switch_to(after)

    # ------------------------------------------------------------------
    # Definitions: Functions, Lambdas, Classes, TypeParams
    # ------------------------------------------------------------------

    def _lower_type_params(
        self, type_params: Sequence[ast.AST], span: SourceSpan
    ) -> Tuple[Tuple[Reg, ...], Tuple[TypeParamSpec, ...]]:
        if not type_params:
            return (), ()
        obj_fn = self._read_named("object", span, allow_comp_alias=False)
        tp_regs: List[Reg] = []
        for tp in type_params:
            tp_span = self._span(tp)
            tp_tmp = self._fresh_temp()
            self._emit(Call(callee=obj_fn, pos_args=(), target=tp_tmp, span=tp_span))
            tp_regs.append(tp_tmp)

        tp_specs: List[TypeParamSpec] = []
        for tp, tp_reg in zip(type_params, tp_regs):
            tp_span = self._span(tp)
            bound = getattr(tp, "bound", None)
            bounds: Tuple[Operand, ...] = ()
            if bound is not None:
                b_op = self._eval_expr(bound)
                attr = "__constraints__" if isinstance(bound, ast.Tuple) else "__bound__"
                self._emit(StoreAttr(base=tp_reg, attr=attr, value=b_op, span=tp_span))
                bounds = (b_op,)
            default_expr = getattr(tp, "default_value", None)
            default_op = self._eval_expr(default_expr) if default_expr is not None else None
            if default_op is not None:
                self._emit(
                    StoreAttr(base=tp_reg, attr="__default__", value=default_op, span=tp_span)
                )
            tp_kind: Literal["typevar", "paramspec", "typevartuple"] = "typevar"
            cls_name = type(tp).__name__
            if cls_name == "ParamSpec":
                tp_kind = "paramspec"
            elif cls_name == "TypeVarTuple":
                tp_kind = "typevartuple"
            tp_specs.append(
                TypeParamSpec(name=tp.name, kind=tp_kind, bounds=bounds, default=default_op)
            )
        return tuple(tp_regs), tuple(tp_specs)

    def _lower_arguments_meta(
        self,
        args_node: Optional[ast.arguments],
        defaults_out: List[Operand],
        kw_defaults_out: List[Tuple[str, Operand]],
    ) -> Tuple[ParamSpec, ...]:
        if args_node is None:
            return ()
        specs: List[ParamSpec] = []
        pos_total = len(args_node.posonlyargs) + len(args_node.args)
        pos_defaults = [None] * (pos_total - len(args_node.defaults)) + list(args_node.defaults)
        combined_pos = [(a, "posonly") for a in args_node.posonlyargs] + [
            (a, "pos_or_kw") for a in args_node.args
        ]
        for (arg, kind), d_expr in zip(combined_pos, pos_defaults):
            d_op = self._eval_expr(d_expr) if d_expr is not None else None
            ann_expr = getattr(arg, "annotation", None)
            ann_op = self._eval_expr(ann_expr) if ann_expr is not None else None
            ann_text = safe_unparse(ann_expr)
            if d_op is not None:
                defaults_out.append(d_op)
            specs.append(
                ParamSpec(
                    name=arg.arg,
                    kind=kind,  # type: ignore[arg-type]
                    has_default=d_op is not None,
                    default=d_op,
                    annotation=ann_op,
                    annotation_text=ann_text,
                )
            )
        if args_node.vararg is not None:
            va = args_node.vararg
            va_ann = getattr(va, "annotation", None)
            ann_op = self._eval_expr(va_ann) if va_ann is not None else None
            specs.append(
                ParamSpec(
                    name=va.arg,
                    kind="vararg",
                    annotation=ann_op,
                    annotation_text=safe_unparse(va_ann),
                )
            )
        for arg, kw_d in zip(args_node.kwonlyargs, args_node.kw_defaults):
            d_op = self._eval_expr(kw_d) if kw_d is not None else None
            ann_expr = getattr(arg, "annotation", None)
            ann_op = self._eval_expr(ann_expr) if ann_expr is not None else None
            if d_op is not None:
                kw_defaults_out.append((arg.arg, d_op))
            specs.append(
                ParamSpec(
                    name=arg.arg,
                    kind="kwonly",
                    has_default=d_op is not None,
                    default=d_op,
                    annotation=ann_op,
                    annotation_text=safe_unparse(ann_expr),
                )
            )
        if args_node.kwarg is not None:
            kwa = args_node.kwarg
            kwa_ann = getattr(kwa, "annotation", None)
            ann_op = self._eval_expr(kwa_ann) if kwa_ann is not None else None
            specs.append(
                ParamSpec(
                    name=kwa.arg,
                    kind="varkw",
                    annotation=ann_op,
                    annotation_text=safe_unparse(kwa_ann),
                )
            )
        return tuple(specs)

    @staticmethod
    def _is_descriptor_decorator(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Name) and dec.id in {"staticmethod", "classmethod", "property"}:
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in {"setter", "getter", "deleter"}:
            return True
        return False

    def _lower_func_def(self, stmt: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> None:
        span = self._span(stmt)
        child_bound = self.node_map[id(stmt)]
        has_non_desc = any(not self._is_descriptor_decorator(d) for d in stmt.decorator_list)
        decs = tuple(
            self._eval_expr(d)
            for d in stmt.decorator_list
            if has_non_desc or not self._is_descriptor_decorator(d)
        )
        tp_regs, tp_specs = self._lower_type_params(getattr(stmt, "type_params", ()) or (), span)

        defaults: List[Operand] = []
        kw_defaults: List[Tuple[str, Operand]] = []
        param_specs = self._lower_arguments_meta(stmt.args, defaults, kw_defaults)
        ret_ann = self._eval_expr(stmt.returns) if stmt.returns is not None else None

        func_meta = FuncMetadata(
            params=param_specs,
            type_params=tp_specs,
            return_annotation=ret_ann,
            return_annotation_text=safe_unparse(stmt.returns),
            decorators=decs,
            decorator_labels=tuple(_short_ast_label(d) for d in stmt.decorator_list),
            is_async=child_bound.is_async,
            is_generator=child_bound.is_generator,
            is_lambda=child_bound.is_lambda,
            is_method=child_bound.is_method,
            is_staticmethod=child_bound.is_staticmethod,
            is_classmethod=child_bound.is_classmethod,
            is_property_getter=child_bound.is_property_getter,
            is_property_setter=child_bound.is_property_setter,
            is_property_deleter=child_bound.is_property_deleter,
            is_overload=child_bound.is_overload,
            is_stub_body=is_stub_body_stmts(stmt.body),
        )
        if self._deferred_callbacks is not None:
            comp_snapshot = dict(self._comp_var_map)
            body_stmts = stmt.body

            def _materialize_func(
                _bound: BoundScope = child_bound,
                _body: Sequence[ast.stmt] = body_stmts,
                _meta: FuncMetadata = func_meta,
                _comp_map: Dict[str, str] = comp_snapshot,
            ) -> IRScopeGraph:
                sub = self._spawn_child(_bound, comp_var_map=_comp_map).lower_scope_body(_body)
                return replace(sub, func_meta=_meta)

            self._deferred_callbacks[child_bound.qualname] = _materialize_func
            sub_graph = IRScopeGraph(
                lexical=child_bound.to_lexical_info(),
                blocks=(),
                func_meta=func_meta,
                deferred=True,
            )
        else:
            sub_graph = self._spawn_child(child_bound).lower_scope_body(stmt.body)
            sub_graph = replace(sub_graph, func_meta=func_meta)
        self._subscopes.append(sub_graph)

        if not decs:
            target_reg = self._prepare_direct_store_reg(stmt.name, span)
            self._emit(
                MakeFunc(
                    target=target_reg,
                    scope_qualname=child_bound.qualname,
                    defaults=tuple(defaults),
                    kw_defaults=tuple(kw_defaults),
                    decorators=decs,
                    type_param_values=tp_regs,
                    span=span,
                )
            )
            self._commit_direct_store_reg(stmt.name, target_reg)
            return
        target_reg = self._fresh_temp()
        self._emit(
            MakeFunc(
                target=target_reg,
                scope_qualname=child_bound.qualname,
                defaults=tuple(defaults),
                kw_defaults=tuple(kw_defaults),
                decorators=decs,
                type_param_values=tp_regs,
                span=span,
            )
        )
        self._store_named(stmt.name, target_reg, span)

    def _normalize_class_base(self, base: ast.expr) -> Optional[ast.expr]:
        if isinstance(base, ast.Subscript):
            base = base.value
        final = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", None)
        root = base
        while isinstance(root, ast.Attribute):
            root = root.value
        root_name = getattr(root, "id", None)
        is_namedtuple_typing = (
            isinstance(base, ast.Name) and base.id in self.bound.typing_namedtuple_names
        ) or (final == "NamedTuple" and root_name in self.bound.typing_module_names)
        if is_namedtuple_typing:
            return ast.copy_location(ast.Name(id="tuple", ctx=ast.Load()), base)
        is_typeddict_typing = (
            isinstance(base, ast.Name) and base.id in self.bound.typing_typeddict_names
        ) or (final == "TypedDict" and root_name in self.bound.typing_module_names)
        if is_typeddict_typing:
            return ast.copy_location(ast.Name(id="dict", ctx=ast.Load()), base)
        if isinstance(base, ast.Name) and base.id in self.bound.typing_base_names:
            return None
        if final in _TYPING_ONLY_BASES and root_name in self.bound.typing_module_names:
            return None
        if final in {"Generic", "Protocol"} and isinstance(base, ast.Name):
            return None
        return base

    def _lower_class_def(self, stmt: ast.ClassDef) -> None:
        span = self._span(stmt)
        child_bound = self.node_map[id(stmt)]
        dc_mask = tuple(_is_dataclass_decorator(d) for d in stmt.decorator_list)
        decs = tuple(self._eval_expr(d) for d in stmt.decorator_list)

        bases_out: List[Tuple[Operand, bool]] = []
        for base in stmt.bases:
            if isinstance(base, ast.Starred):
                bases_out.append((self._eval_expr(base.value), True))
            else:
                norm_base = self._normalize_class_base(base)
                if norm_base is None:
                    continue
                bases_out.append((self._eval_expr(norm_base), False))

        is_td_base = any(
            _is_typeddict_base(b, frozenset(self.bound.typing_typeddict_names)) for b in stmt.bases
        )
        kws_out: List[Tuple[Optional[str], Operand]] = []
        for kw in stmt.keywords:
            if is_td_base and kw.arg == "total":
                continue
            kws_out.append((kw.arg, self._eval_expr(kw.value)))

        tp_regs, tp_specs = self._lower_type_params(getattr(stmt, "type_params", ()) or (), span)

        sub_graph = self._spawn_child(child_bound).lower_scope_body(stmt.body)
        raw_base_texts = tuple(
            text for base in stmt.bases if (text := safe_unparse(base)) is not None
        )
        metaclass_text = next(
            (safe_unparse(kw.value) for kw in stmt.keywords if kw.arg == "metaclass"),
            None,
        )
        cls_meta = ClassMetadata(
            bases=tuple(bases_out),
            raw_base_texts=raw_base_texts,
            keywords=tuple(kws_out),
            metaclass_text=metaclass_text,
            decorators=decs,
            decorator_labels=tuple(_short_ast_label(d) for d in stmt.decorator_list),
            type_params=tp_specs,
            is_dataclass=child_bound.is_dataclass,
            is_namedtuple=child_bound.is_namedtuple,
            is_typeddict=child_bound.is_typeddict,
            is_protocol=child_bound.is_protocol,
            defines_init=child_bound.defines_init,
            fields=child_bound.class_fields,
            match_args=child_bound.match_args,
            dataclass_decorator_mask=dc_mask,
        )
        sub_graph = replace(sub_graph, class_meta=cls_meta)
        self._subscopes.append(sub_graph)

        if not decs:
            target_reg = self._prepare_direct_store_reg(stmt.name, span)
            self._emit(
                MakeClass(
                    target=target_reg,
                    scope_qualname=child_bound.qualname,
                    bases=tuple(bases_out),
                    keywords=tuple(kws_out),
                    decorators=decs,
                    type_param_values=tp_regs,
                    span=span,
                )
            )
            self._commit_direct_store_reg(stmt.name, target_reg)
            return
        target_reg = self._fresh_temp()
        self._emit(
            MakeClass(
                target=target_reg,
                scope_qualname=child_bound.qualname,
                bases=tuple(bases_out),
                keywords=tuple(kws_out),
                decorators=decs,
                type_param_values=tp_regs,
                span=span,
            )
        )
        self._store_named(stmt.name, target_reg, span)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _eval_slice_or_expr(self, node: ast.AST) -> Operand:
        if isinstance(node, ast.Slice):
            span = self._span(node)
            lo = self._eval_expr(node.lower) if node.lower is not None else None
            hi = self._eval_expr(node.upper) if node.upper is not None else None
            step = self._eval_expr(node.step) if node.step is not None else None
            reg = self._fresh_temp()
            self._emit(AllocSlice(target=reg, lower=lo, upper=hi, step=step, span=span))
            return reg
        return self._eval_expr(node)  # type: ignore[arg-type]

    def _lower_sequence_literal(
        self,
        expr: Union[ast.List, ast.Tuple, ast.Set],
        *,
        direct_target_name: Optional[str] = None,
        direct_span: Optional[SourceSpan] = None,
    ) -> Reg:
        span = self._span(expr)
        kind = (
            ContainerKind.LIST
            if isinstance(expr, ast.List)
            else ContainerKind.TUPLE if isinstance(expr, ast.Tuple) else ContainerKind.SET
        )
        elts: List[Tuple[Operand, bool]] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Starred):
                elts.append((self._eval_expr(elt.value), True))
            else:
                elts.append((self._eval_expr(elt), False))
        res = (
            self._prepare_direct_store_reg(direct_target_name, direct_span or span)
            if direct_target_name is not None
            else self._fresh_temp()
        )
        self._emit(AllocSequence(target=res, kind=kind, elements=tuple(elts), span=span))
        if (
            kind is ContainerKind.TUPLE
            and elts
            and (res.storage is StorageKind.TEMPORARY or res.version is not None)
            and all(not starred and isinstance(op, Reg) for op, starred in elts)
        ):
            self._const_tuple_elements[res] = tuple(op for op, _ in elts if isinstance(op, Reg))
        return res

    def _lower_dict_literal(
        self,
        expr: ast.Dict,
        *,
        direct_target_name: Optional[str] = None,
        direct_span: Optional[SourceSpan] = None,
    ) -> Reg:
        span = self._span(expr)
        entries: List[Tuple[Optional[Operand], Operand]] = []
        for k_expr, v_expr in zip(expr.keys, expr.values):
            k_op = self._eval_expr(k_expr) if k_expr is not None else None
            v_op = self._eval_expr(v_expr)
            entries.append((k_op, v_op))
        res = (
            self._prepare_direct_store_reg(direct_target_name, direct_span or span)
            if direct_target_name is not None
            else self._fresh_temp()
        )
        self._emit(AllocDict(target=res, entries=tuple(entries), span=span))
        return res

    def _eval_expr(self, expr: ast.expr) -> Operand:
        span = self._span(expr)
        if isinstance(expr, ast.Constant):
            return ConstOperand(expr.value)
        if isinstance(expr, ast.Name):
            return self._read_named(expr.id, span)
        if isinstance(expr, ast.NamedExpr):
            val = self._eval_expr(expr.value)
            if isinstance(expr.target, ast.Name):
                # PEP 572 walrus binds in enclosing non-comprehension scope, never comp alias.
                return self._store_named(expr.target.id, val, span, allow_comp_alias=False)
            return val
        if isinstance(expr, ast.Attribute):
            base = self._eval_expr(expr.value)
            res = self._fresh_temp()
            self._emit(LoadAttr(target=res, base=base, attr=expr.attr, span=span), may_raise=True)
            return res
        if isinstance(expr, ast.Subscript):
            base = self._eval_expr(expr.value)
            idx = self._eval_slice_or_expr(expr.slice)
            res = self._fresh_temp()
            self._emit(LoadSubscr(target=res, base=base, index=idx, span=span), may_raise=True)
            return res
        if isinstance(expr, ast.Slice):
            return self._eval_slice_or_expr(expr)
        if isinstance(expr, ast.Starred):
            return self._eval_expr(expr.value)
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            return self._lower_sequence_literal(expr)
        if isinstance(expr, ast.Dict):
            return self._lower_dict_literal(expr)
        if isinstance(expr, ast.JoinedStr):
            parts: List[FormattedPart] = []
            for v in expr.values:
                if isinstance(v, ast.Constant):
                    parts.append(FormattedPart(value=ConstOperand(v.value)))
                elif isinstance(v, ast.FormattedValue):
                    fv_val = self._eval_expr(v.value)
                    f_spec = self._eval_expr(v.format_spec) if v.format_spec is not None else None
                    parts.append(
                        FormattedPart(value=fv_val, format_spec=f_spec, conversion=v.conversion)
                    )
                else:
                    parts.append(FormattedPart(value=self._eval_expr(v)))
            res = self._fresh_temp()
            self._emit(FormatString(target=res, parts=tuple(parts), span=span))
            return res
        if isinstance(expr, ast.FormattedValue):
            fv_val = self._eval_expr(expr.value)
            f_spec = self._eval_expr(expr.format_spec) if expr.format_spec is not None else None
            res = self._fresh_temp()
            self._emit(
                FormatString(
                    target=res,
                    parts=(
                        FormattedPart(value=fv_val, format_spec=f_spec, conversion=expr.conversion),
                    ),
                    span=span,
                )
            )
            return res
        if isinstance(expr, ast.UnaryOp):
            if (
                isinstance(expr.op, (ast.USub, ast.UAdd, ast.Invert))
                and isinstance(expr.operand, ast.Constant)
                and isinstance(expr.operand.value, (int, float, complex))
                and not isinstance(expr.operand.value, bool)
            ):
                val = expr.operand.value
                if isinstance(expr.op, ast.USub):
                    return ConstOperand(-val)
                if isinstance(expr.op, ast.UAdd):
                    return ConstOperand(+val)
                if isinstance(expr.op, ast.Invert) and isinstance(val, int):
                    return ConstOperand(~val)
            operand = self._eval_expr(expr.operand)
            op_kind = _UNARY_OP_MAP[type(expr.op)]
            res = self._fresh_temp()
            self._emit(
                UnaryOp(target=res, op=op_kind, operand=operand, span=span),
                may_raise=op_kind is not UnaryOpKind.NOT,
            )
            return res
        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left)
            right = self._eval_expr(expr.right)
            op_kind = _BIN_OP_MAP[type(expr.op)]
            res = self._fresh_temp()
            self._emit(
                BinaryOp(target=res, op=op_kind, left=left, right=right, span=span), may_raise=True
            )
            return res
        if isinstance(expr, ast.Compare):
            return self._lower_compare(expr)
        if isinstance(expr, ast.BoolOp):
            return self._lower_boolop_value(expr)
        if isinstance(expr, ast.IfExp):
            return self._lower_ifexp(expr)
        if isinstance(expr, ast.Call):
            callee = self._eval_expr(expr.func)
            pos_args: List[Tuple[Operand, bool]] = []
            for arg in expr.args:
                if isinstance(arg, ast.Starred):
                    pos_args.append((self._eval_expr(arg.value), True))
                else:
                    pos_args.append((self._eval_expr(arg), False))
            kw_args: List[Tuple[Optional[str], Operand]] = []
            for kw in expr.keywords:
                kw_args.append((kw.arg, self._eval_expr(kw.value)))
            callee_label = _short_ast_label(expr.func)
            call_span = replace(span, label=f"{callee_label}()") if callee_label else span
            res = self._fresh_temp()
            self._emit(
                Call(
                    callee=callee,
                    pos_args=tuple(pos_args),
                    kw_args=tuple(kw_args),
                    target=res,
                    span=call_span,
                ),
                may_raise=True,
            )
            return res
        if isinstance(expr, ast.Await):
            val = self._eval_expr(expr.value)
            res = self._fresh_temp()
            self._emit(Await(value=val, target=res, span=span), may_raise=True)
            return res
        if isinstance(expr, ast.Yield):
            val = self._eval_expr(expr.value) if expr.value is not None else None
            res = self._fresh_temp()
            self._emit(Yield(value=val, target=res, is_yield_from=False, span=span), may_raise=True)
            return res
        if isinstance(expr, ast.YieldFrom):
            val = self._eval_expr(expr.value)
            res = self._fresh_temp()
            self._emit(Yield(value=val, target=res, is_yield_from=True, span=span), may_raise=True)
            return res
        if isinstance(expr, ast.Lambda):
            return self._lower_lambda(expr)
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self._lower_comprehension(expr)
        if isinstance(expr, ast.GeneratorExp):
            return self._lower_genexpr(expr)
        return self._fresh_temp()

    def _lower_compare(self, expr: ast.Compare) -> Operand:
        span = self._span(expr)
        left = self._eval_expr(expr.left)
        if len(expr.ops) == 1 and len(expr.comparators) == 1:
            right = self._eval_expr(expr.comparators[0])
            res = self._fresh_temp()
            self._emit(
                CompareOp(
                    target=res,
                    op=_CMP_OP_MAP[type(expr.ops[0])],
                    left=left,
                    right=right,
                    span=span,
                ),
                may_raise=True,
            )
            return res

        # Chained comparison: short-circuit left to right via CFG blocks & Phi.
        cur_left = left
        incoming: List[Tuple[BlockId, Operand]] = []
        merge = self._new_block("cmp_merge", sealed=False)
        for idx, (op_ast, comp_expr) in enumerate(zip(expr.ops, expr.comparators)):
            cur_right = self._eval_expr(comp_expr)
            step_res = self._fresh_temp()
            self._emit(
                CompareOp(
                    target=step_res,
                    op=_CMP_OP_MAP[type(op_ast)],
                    left=cur_left,
                    right=cur_right,
                    span=span,
                ),
                may_raise=True,
            )
            if idx == len(expr.ops) - 1:
                incoming.append((self._cur_blk.block_id, step_res))
                self._terminate(Jump(target=merge.block_id, span=span))
            else:
                cont_blk = self._new_block(f"cmp_cont_{idx}", sealed=False)
                incoming.append((self._cur_blk.block_id, step_res))
                self._terminate(
                    Branch(
                        cond=step_res,
                        true_target=cont_blk.block_id,
                        false_target=merge.block_id,
                        span=span,
                    )
                )
                self._seal_block(cont_blk.block_id)
                self._switch_to(cont_blk)
                cur_left = cur_right

        self._seal_block(merge.block_id)
        self._switch_to(merge)
        out = self._fresh_temp()
        merge.instrs.append(Phi(target=out, incoming=tuple(incoming), span=span))
        return out

    def _lower_boolop_value(self, expr: ast.BoolOp) -> Operand:
        span = self._span(expr)
        is_and = isinstance(expr.op, ast.And)
        merge = self._new_block("boolop_merge", sealed=False)
        incoming: List[Tuple[BlockId, Operand]] = []

        for idx, part in enumerate(expr.values):
            val, t_guards, f_guards = self._eval_cond_with_guards(part)
            is_last = idx == len(expr.values) - 1
            if is_last:
                incoming.append((self._cur_blk.block_id, val))
                self._terminate(Jump(target=merge.block_id, span=span))
            else:
                next_blk = self._new_block(f"boolop_next_{idx}", sealed=False)
                short_blk = self._new_block(f"boolop_short_{idx}", sealed=False)
                if is_and:
                    self._terminate(
                        Branch(
                            cond=val,
                            true_target=next_blk.block_id,
                            false_target=short_blk.block_id,
                            true_guards=t_guards,
                            false_guards=f_guards,
                            span=span,
                        )
                    )
                    cont_guards = t_guards
                else:
                    self._terminate(
                        Branch(
                            cond=val,
                            true_target=short_blk.block_id,
                            false_target=next_blk.block_id,
                            true_guards=t_guards,
                            false_guards=f_guards,
                            span=span,
                        )
                    )
                    cont_guards = f_guards
                self._seal_block(short_blk.block_id)
                self._seal_block(next_blk.block_id)
                self._switch_to(short_blk)
                incoming.append((short_blk.block_id, val))
                self._terminate(Jump(target=merge.block_id, span=span))
                self._switch_to(next_blk)
                if cont_guards:
                    self._apply_guards(cont_guards, span)

        self._seal_block(merge.block_id)
        self._switch_to(merge)
        out = self._fresh_temp()
        merge.instrs.append(Phi(target=out, incoming=tuple(incoming), span=span))
        return out

    def _lower_ifexp(self, expr: ast.IfExp) -> Operand:
        span = self._span(expr)
        then_blk = self._new_block("ifexp_then", sealed=False)
        else_blk = self._new_block("ifexp_else", sealed=False)
        merge = self._new_block("ifexp_merge", sealed=False)
        self._emit_cond_branch(expr.test, then_blk, else_blk)
        self._seal_block(then_blk.block_id)
        self._seal_block(else_blk.block_id)

        self._switch_to(then_blk)
        then_val = self._eval_expr(expr.body)
        then_end = self._cur_blk.block_id
        self._terminate(Jump(target=merge.block_id, span=span))

        self._switch_to(else_blk)
        else_val = self._eval_expr(expr.orelse)
        else_end = self._cur_blk.block_id
        self._terminate(Jump(target=merge.block_id, span=span))

        self._seal_block(merge.block_id)
        self._switch_to(merge)
        out = self._fresh_temp()
        merge.instrs.append(
            Phi(target=out, incoming=((then_end, then_val), (else_end, else_val)), span=span)
        )
        return out

    def _lower_lambda(self, expr: ast.Lambda) -> Operand:
        span = self._span(expr)
        child_bound = self.node_map[id(expr)]
        defaults: List[Operand] = []
        kw_defaults: List[Tuple[str, Operand]] = []
        param_specs = self._lower_arguments_meta(expr.args, defaults, kw_defaults)

        func_meta = FuncMetadata(
            params=param_specs,
            is_lambda=True,
        )
        if self._deferred_callbacks is not None:
            comp_snapshot = dict(self._comp_var_map)
            body_expr = expr.body

            def _materialize_lambda(
                _bound: BoundScope = child_bound,
                _body: ast.expr = body_expr,
                _meta: FuncMetadata = func_meta,
                _span: SourceSpan = span,
                _comp_map: Dict[str, str] = comp_snapshot,
            ) -> IRScopeGraph:
                sub_lowerer = self._spawn_child(_bound, comp_var_map=_comp_map)
                ret_val = sub_lowerer._eval_expr(_body)
                if sub_lowerer._cur_blk.terminator is None:
                    sub_lowerer._terminate(Return(value=ret_val, span=_span))
                return replace(sub_lowerer._finalize(), func_meta=_meta)

            self._deferred_callbacks[child_bound.qualname] = _materialize_lambda
            sub_graph = IRScopeGraph(
                lexical=child_bound.to_lexical_info(),
                blocks=(),
                func_meta=func_meta,
                deferred=True,
            )
        else:
            sub_lowerer = self._spawn_child(child_bound)
            ret_val = sub_lowerer._eval_expr(expr.body)
            if sub_lowerer._cur_blk.terminator is None:
                sub_lowerer._terminate(Return(value=ret_val, span=span))
            sub_graph = replace(sub_lowerer._finalize(), func_meta=func_meta)
        self._subscopes.append(sub_graph)

        target_reg = self._fresh_temp()
        self._emit(
            MakeFunc(
                target=target_reg,
                scope_qualname=child_bound.qualname,
                defaults=tuple(defaults),
                kw_defaults=tuple(kw_defaults),
                span=span,
            )
        )
        return target_reg

    @staticmethod
    def _collect_comp_targets(target: ast.AST) -> List[str]:
        names: List[str] = []
        stack: List[ast.AST] = [target]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.Name):
                if cur.id not in names:
                    names.append(cur.id)
            elif isinstance(cur, (ast.Tuple, ast.List)):
                stack.extend(reversed(cur.elts))
            elif isinstance(cur, ast.Starred):
                stack.append(cur.value)
        return names

    def _lower_comprehension_loops(
        self,
        generators: Sequence[ast.comprehension],
        idx: int,
        emit_body: Any,
        span: SourceSpan,
        *,
        first_iter_op: Optional[Operand] = None,
    ) -> None:
        if idx >= len(generators):
            emit_body()
            return
        comp = generators[idx]
        iter_val = (
            first_iter_op
            if (idx == 0 and first_iter_op is not None)
            else self._eval_expr(comp.iter)
        )
        if comp.is_async:
            aiter_m = self._fresh_temp()
            self._emit(
                LoadAttr(target=aiter_m, base=iter_val, attr="__aiter__", span=span), may_raise=True
            )
            iter_reg = self._fresh_temp()
            self._emit(
                Call(callee=aiter_m, pos_args=(), target=iter_reg, span=span), may_raise=True
            )
        else:
            iter_fn = self._read_named("iter", span, allow_comp_alias=False)
            iter_reg = self._fresh_temp()
            self._emit(
                Call(callee=iter_fn, pos_args=((iter_val, False),), target=iter_reg, span=span),
                may_raise=True,
            )

        header = self._new_block(f"comp_hdr_{idx}", sealed=False)
        body = self._new_block(f"comp_body_{idx}", sealed=False)
        after = self._new_block(f"comp_after_{idx}", sealed=False)

        self._terminate(Jump(target=header.block_id, span=span))
        self._switch_to(header)
        item_reg = self._fresh_temp()
        if comp.is_async:
            anext_m = self._fresh_temp()
            self._emit(
                LoadAttr(target=anext_m, base=iter_reg, attr="__anext__", span=span), may_raise=True
            )
            aw = self._fresh_temp()
            self._emit(Call(callee=anext_m, pos_args=(), target=aw, span=span), may_raise=True)
            self._emit(Await(value=aw, target=item_reg, span=span), may_raise=True)
        else:
            next_fn = self._read_named("next", span, allow_comp_alias=False)
            self._emit(
                Call(
                    callee=next_fn,
                    pos_args=((iter_reg, False), (ConstOperand(None), False)),
                    target=item_reg,
                    span=span,
                ),
                may_raise=True,
            )
        cond_reg = self._fresh_temp()
        self._emit(
            CompareOp(
                target=cond_reg,
                op=CompareOpKind.IS_NOT,
                left=item_reg,
                right=ConstOperand(None),
                span=span,
            )
        )
        self._terminate(
            Branch(cond=cond_reg, true_target=body.block_id, false_target=after.block_id, span=span)
        )
        self._seal_block(body.block_id)
        self._switch_to(body)
        self._assign_target(comp.target, item_reg, span)

        for f_idx, filter_expr in enumerate(comp.ifs):
            keep_blk = self._new_block(f"comp_if_{idx}_{f_idx}", sealed=False)
            self._emit_cond_branch(filter_expr, keep_blk, header)
            self._seal_block(keep_blk.block_id)
            self._switch_to(keep_blk)

        self._lower_comprehension_loops(generators, idx + 1, emit_body, span)
        if self._cur_blk.terminator is None:
            self._terminate(Jump(target=header.block_id, span=span))
        self._seal_block(header.block_id)
        self._seal_block(after.block_id)
        self._switch_to(after)

    def _lower_comprehension(self, expr: Union[ast.ListComp, ast.SetComp, ast.DictComp]) -> Operand:
        span = self._span(expr)
        container = self._fresh_temp()
        if isinstance(expr, ast.ListComp):
            self._emit(
                AllocSequence(target=container, kind=ContainerKind.LIST, elements=(), span=span)
            )
        elif isinstance(expr, ast.SetComp):
            self._emit(
                AllocSequence(target=container, kind=ContainerKind.SET, elements=(), span=span)
            )
        else:
            self._emit(AllocDict(target=container, entries=(), span=span))

        # Evaluate outermost iterator BEFORE pushing comprehension target aliases.
        first_iter_op = self._eval_expr(expr.generators[0].iter) if expr.generators else None

        comp_id = self._comp_counter[0]
        self._comp_counter[0] += 1
        saved_map = dict(self._comp_var_map)
        comp_targets: List[str] = []
        for gen in expr.generators:
            for name in self._collect_comp_targets(gen.target):
                comp_targets.append(name)
        captured_comp_targets: Set[str] = set()
        if comp_targets:
            target_set = set(comp_targets)
            check_roots: List[ast.AST] = []
            if isinstance(expr, ast.DictComp):
                check_roots.extend((expr.key, expr.value))
            else:
                check_roots.append(expr.elt)
            for idx, gen in enumerate(expr.generators):
                if idx > 0:
                    check_roots.append(gen.iter)
                check_roots.extend(gen.ifs)
            for root in check_roots:
                for node in ast.walk(root):
                    if isinstance(node, (ast.Lambda, ast.GeneratorExp)):
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Name) and sub.id in target_set:
                                captured_comp_targets.add(sub.id)
        for name in comp_targets:
            alias = f"__pyflow_comp_{comp_id}_{name}"
            self._comp_var_map[name] = alias
            if name in captured_comp_targets:
                self._comp_cell_names.add(alias)
            elif (
                self.flow_sensitive_ssa
                and not self.bound.has_dynamic_exec
                and self.bound.kind != "class"
            ):
                self._ssa_eligible.add(alias)

        def emit_body() -> None:
            if isinstance(expr, ast.ListComp):
                val = self._eval_expr(expr.elt)
                app_m = self._fresh_temp()
                self._emit(LoadAttr(target=app_m, base=container, attr="append", span=span))
                self._emit(
                    Call(
                        callee=app_m, pos_args=((val, False),), target=self._fresh_temp(), span=span
                    ),
                    may_raise=True,
                )
            elif isinstance(expr, ast.SetComp):
                val = self._eval_expr(expr.elt)
                add_m = self._fresh_temp()
                self._emit(LoadAttr(target=add_m, base=container, attr="add", span=span))
                self._emit(
                    Call(
                        callee=add_m, pos_args=((val, False),), target=self._fresh_temp(), span=span
                    ),
                    may_raise=True,
                )
            else:
                key_val = self._eval_expr(expr.key)
                val_val = self._eval_expr(expr.value)
                self._emit(
                    StoreSubscr(base=container, index=key_val, value=val_val, span=span),
                    may_raise=True,
                )

        try:
            self._lower_comprehension_loops(
                expr.generators, 0, emit_body, span, first_iter_op=first_iter_op
            )
        finally:
            self._comp_var_map = saved_map
        return container

    def _lower_genexpr(self, expr: ast.GeneratorExp) -> Operand:
        span = self._span(expr)
        child_bound = self.node_map[id(expr)]
        outer_iter_op = (
            self._eval_expr(expr.generators[0].iter) if expr.generators else ConstOperand(())
        )

        iter_param_name = ".0"
        func_meta = FuncMetadata(
            params=(ParamSpec(name=iter_param_name, kind="posonly"),),
            is_async=child_bound.is_async,
            is_generator=True,
        )
        if self._deferred_callbacks is not None:
            comp_snapshot = dict(self._comp_var_map)

            def _materialize_genexpr(
                _bound: BoundScope = child_bound,
                _expr: ast.GeneratorExp = expr,
                _meta: FuncMetadata = func_meta,
                _span: SourceSpan = span,
                _comp_map: Dict[str, str] = comp_snapshot,
            ) -> IRScopeGraph:
                sub_lowerer = self._spawn_child(_bound, comp_var_map=_comp_map)
                iter_param = Reg(iter_param_name, version=0, storage=StorageKind.PARAM)

                def emit_yield() -> None:
                    y_val = sub_lowerer._eval_expr(_expr.elt)
                    sub_lowerer._emit(
                        Yield(
                            value=y_val,
                            target=sub_lowerer._fresh_temp(),
                            is_yield_from=False,
                            span=_span,
                        ),
                        may_raise=True,
                    )

                sub_lowerer._lower_comprehension_loops(
                    _expr.generators, 0, emit_yield, _span, first_iter_op=iter_param
                )
                if sub_lowerer._cur_blk.terminator is None:
                    sub_lowerer._terminate(Exit(span=_span))
                return replace(sub_lowerer._finalize(), func_meta=_meta)

            self._deferred_callbacks[child_bound.qualname] = _materialize_genexpr
            sub_graph = IRScopeGraph(
                lexical=child_bound.to_lexical_info(),
                blocks=(),
                func_meta=func_meta,
                deferred=True,
            )
        else:
            # Pass outer iter in as a synthetic parameter or capture cleanly via MakeFunc + Call.
            sub_lowerer = self._spawn_child(child_bound)
            iter_param = Reg(iter_param_name, version=0, storage=StorageKind.PARAM)

            def emit_yield() -> None:
                y_val = sub_lowerer._eval_expr(expr.elt)
                sub_lowerer._emit(
                    Yield(
                        value=y_val,
                        target=sub_lowerer._fresh_temp(),
                        is_yield_from=False,
                        span=span,
                    ),
                    may_raise=True,
                )

            sub_lowerer._lower_comprehension_loops(
                expr.generators, 0, emit_yield, span, first_iter_op=iter_param
            )
            if sub_lowerer._cur_blk.terminator is None:
                sub_lowerer._terminate(Exit(span=span))
            sub_graph = replace(sub_lowerer._finalize(), func_meta=func_meta)
        self._subscopes.append(sub_graph)

        fn_reg = self._fresh_temp()
        self._emit(MakeFunc(target=fn_reg, scope_qualname=child_bound.qualname, span=span))
        gen_reg = self._fresh_temp()
        self._emit(
            Call(
                callee=fn_reg,
                pos_args=((outer_iter_op, False),),
                target=gen_reg,
                is_synthetic=True,
                span=span,
            ),
            may_raise=True,
        )
        return gen_reg

    # ------------------------------------------------------------------
    # Finalization: Reachability pruning, Phi resolution, Freeze
    # ------------------------------------------------------------------

    def _finalize(self) -> IRScopeGraph:
        # Seal any remaining unsealed blocks defensively.
        for blk_id in list(self._blocks):
            self._seal_block(blk_id)

        # Compute normal + exception successors to find reachable blocks from entry B0.
        exc_succs: Dict[BlockId, List[BlockId]] = defaultdict(list)
        for edge in self._exception_edges:
            for pblk in edge.protected_blocks:
                exc_succs[pblk].append(edge.handler_block)

        reachable: Set[BlockId] = {0}
        queue: deque[BlockId] = deque([0])
        while queue:
            cur_id = queue.popleft()
            blk = self._blocks[cur_id]
            succs: List[BlockId] = []
            term = blk.terminator
            if isinstance(term, Jump):
                succs.append(term.target)
            elif isinstance(term, Branch):
                succs.extend((term.true_target, term.false_target))
            succs.extend(exc_succs.get(cur_id, ()))
            for s_id in succs:
                if s_id not in reachable and s_id in self._blocks:
                    reachable.add(s_id)
                    queue.append(s_id)

        # Keep valid edges within reachable blocks and compute exact predecessor sets.
        clean_edges: List[ExceptionEdge] = []
        preds: Dict[BlockId, Set[BlockId]] = {bid: set() for bid in reachable}
        for bid in reachable:
            blk = self._blocks[bid]
            term = blk.terminator
            if isinstance(term, Jump) and term.target in reachable:
                preds[term.target].add(bid)
            elif isinstance(term, Branch):
                if term.true_target in reachable:
                    preds[term.true_target].add(bid)
                if term.false_target in reachable:
                    preds[term.false_target].add(bid)
        for edge in self._exception_edges:
            kept_prot = frozenset(p for p in edge.protected_blocks if p in reachable)
            if not kept_prot or edge.handler_block not in reachable:
                continue
            clean_edges.append(replace(edge, protected_blocks=kept_prot))
            for pblk in kept_prot:
                preds[edge.handler_block].add(pblk)

        # Collapse Phis iteratively until fixpoint (removing unreachable preds and trivial Phis).
        changed = True
        while changed:
            changed = False
            for bid in sorted(reachable):
                blk = self._blocks[bid]
                valid_preds = preds[bid]
                for phi in blk.phis:
                    if phi.target in self._phi_aliases:
                        continue
                    filtered = [
                        (pid, self._resolve_phi_alias(op))
                        for pid, op in phi.incoming
                        if pid in valid_preds
                    ]
                    phi.incoming = filtered
                    same: Optional[Operand] = None
                    is_trivial = True
                    for _, op in filtered:
                        if op == phi.target or op == same:
                            continue
                        if same is not None:
                            is_trivial = False
                            break
                        same = op
                    if is_trivial:
                        self._phi_aliases[phi.target] = (
                            same if same is not None else self._entry_reg(phi.var_name)
                        )
                        changed = True

        frozen_blocks: List[BasicBlock] = []
        for bid in sorted(reachable):
            blk = self._blocks[bid]
            valid_preds = preds[bid]
            final_instrs: List[IRInstr] = []
            for phi in blk.phis:
                if phi.target in self._phi_aliases:
                    continue
                seen_preds: Set[BlockId] = set()
                dedup_incoming: List[Tuple[BlockId, Operand]] = []
                for pid, op in phi.incoming:
                    if pid in valid_preds and pid not in seen_preds:
                        seen_preds.add(pid)
                        dedup_incoming.append(
                            (pid, _replace_operands_in_value(op, self._phi_aliases))
                        )
                final_instrs.append(
                    Phi(
                        target=phi.target,
                        incoming=tuple(dedup_incoming),
                        span=phi.span,
                    )
                )
            for ins in blk.instrs:
                final_instrs.append(_replace_operands_in_value(ins, self._phi_aliases))

            term = blk.terminator if blk.terminator is not None else Exit(span=self.bound.span)
            term = _replace_operands_in_value(term, self._phi_aliases)
            frozen_blocks.append(
                BasicBlock(
                    block_id=bid,
                    instrs=tuple(final_instrs),
                    terminator=term,
                    label=blk.label,
                )
            )

        final_edges = tuple(_replace_operands_in_value(e, self._phi_aliases) for e in clean_edges)
        if self.bound.kind == "function" and self._ssa_eligible:
            non_param_ssa = self._ssa_eligible - set(self.bound.arg_names)
            if non_param_ssa:
                read_regs = self._collect_runtime_read_regs(frozen_blocks, final_edges)
                downgrade_names = {
                    reg.name
                    for reg in read_regs
                    if reg.storage is StorageKind.LOCAL_SSA
                    and reg.version == 0
                    and reg.name in non_param_ssa
                }
                if downgrade_names:
                    frozen_blocks, final_edges = self._downgrade_uninitialized_ssa_locals(
                        frozen_blocks, final_edges, downgrade_names
                    )
                    self._ssa_eligible.difference_update(downgrade_names)
        exit_live = self._compute_exit_live_regs(frozen_blocks, preds)
        return IRScopeGraph(
            lexical=self.bound.to_lexical_info(),
            blocks=tuple(frozen_blocks),
            entry_block=0,
            exception_edges=final_edges,
            subscopes=tuple(self._subscopes),
            exit_live_regs=exit_live,
        )

    @staticmethod
    def _collect_runtime_read_regs(
        frozen_blocks: Sequence[BasicBlock], final_edges: Sequence[ExceptionEdge]
    ) -> Set[Reg]:
        regs: Set[Reg] = set()

        def _walk(val: Any) -> None:
            if isinstance(val, Reg):
                regs.add(val)
                return
            if isinstance(val, (tuple, list, frozenset, set)):
                for item in val:
                    _walk(item)
                return
            if hasattr(val, "__dataclass_fields__"):
                for f in fields(val):
                    if f.name != "target":
                        _walk(getattr(val, f.name))

        for blk in frozen_blocks:
            for ins in blk.instrs:
                if ins.__class__.__name__ == "Annotate":
                    continue
                _walk(ins)
            _walk(blk.terminator)
        for edge in final_edges:
            _walk(edge)
        return regs

    @classmethod
    def _downgrade_ssa_reg_value(cls, value: Any, names: Set[str]) -> Any:
        if isinstance(value, Reg):
            if (
                value.storage is StorageKind.LOCAL_SSA
                and value.version is not None
                and value.name in names
            ):
                return Reg(value.name, None, StorageKind.LOCAL_SSA)
            return value
        if (
            isinstance(value, (ConstOperand, SourceSpan, str, int, float, bool, bytes))
            or value is None
        ):
            return value
        if isinstance(value, tuple):
            return tuple(cls._downgrade_ssa_reg_value(item, names) for item in value)
        if isinstance(value, frozenset):
            return frozenset(cls._downgrade_ssa_reg_value(item, names) for item in value)
        if hasattr(value, "__dataclass_fields__"):
            updates = {}
            changed = False
            for f in fields(value):
                old_val = getattr(value, f.name)
                new_val = cls._downgrade_ssa_reg_value(old_val, names)
                if new_val is not old_val:
                    updates[f.name] = new_val
                    changed = True
            return replace(value, **updates) if changed else value
        return value

    @classmethod
    def _downgrade_uninitialized_ssa_locals(
        cls,
        frozen_blocks: List[BasicBlock],
        final_edges: Tuple[ExceptionEdge, ...],
        downgrade_names: Set[str],
    ) -> Tuple[List[BasicBlock], Tuple[ExceptionEdge, ...]]:
        new_blocks: List[BasicBlock] = []
        for blk in frozen_blocks:
            new_instrs: List[IRInstr] = []
            for ins in blk.instrs:
                if isinstance(ins, Phi) and ins.target.name in downgrade_names:
                    continue
                new_instrs.append(cls._downgrade_ssa_reg_value(ins, downgrade_names))
            new_term = cls._downgrade_ssa_reg_value(blk.terminator, downgrade_names)
            new_blocks.append(
                BasicBlock(
                    block_id=blk.block_id,
                    instrs=tuple(new_instrs),
                    terminator=new_term,
                    label=blk.label,
                )
            )
        new_edges = tuple(
            cls._downgrade_ssa_reg_value(edge, downgrade_names) for edge in final_edges
        )
        return new_blocks, new_edges

    def _compute_exit_live_regs(
        self, frozen_blocks: Sequence[BasicBlock], preds: Dict[BlockId, Set[BlockId]]
    ) -> Tuple[Reg, ...]:
        if not self._ssa_eligible or not frozen_blocks:
            return ()
        exit_bids = [
            blk.block_id for blk in frozen_blocks if isinstance(blk.terminator, (Return, Exit))
        ]
        if not exit_bids:
            return ()

        # Map each (blk_id, var_name) to its last SSA definition inside that block.
        last_def_in_block: Dict[Tuple[BlockId, str], Reg] = {}
        for blk in frozen_blocks:
            for ins in blk.instrs:
                if ins.__class__.__name__ == "Annotate":
                    continue
                tgt = getattr(ins, "target", None)
                if (
                    isinstance(tgt, Reg)
                    and tgt.storage is StorageKind.LOCAL_SSA
                    and tgt.name in self._ssa_eligible
                ):
                    last_def_in_block[(blk.block_id, tgt.name)] = tgt

        live_out: List[Reg] = []
        seen_regs: Set[Reg] = set()
        for name in sorted(self._ssa_eligible):
            entry_reg = self._entry_reg(name)
            queue = deque(exit_bids)
            visited: Set[BlockId] = set()
            while queue:
                bid = queue.popleft()
                if bid in visited:
                    continue
                visited.add(bid)
                blk_def = last_def_in_block.get((bid, name))
                if blk_def is not None:
                    if blk_def not in seen_regs:
                        seen_regs.add(blk_def)
                        live_out.append(blk_def)
                    continue
                blk_preds = preds.get(bid, ())
                if not blk_preds:
                    if (
                        bid == 0
                        and entry_reg.storage is StorageKind.PARAM
                        and entry_reg not in seen_regs
                    ):
                        seen_regs.add(entry_reg)
                        live_out.append(entry_reg)
                else:
                    queue.extend(blk_preds)
        return tuple(live_out)


@dataclass(frozen=True)
class DeclaredScopeHeader:
    """AST-free declaration summary available for every scope before lazy lowering."""

    lexical: ScopeLexicalInfo
    parent_qualname: Optional[str] = None
    func_meta: Optional[FuncMetadata] = None
    class_meta: Optional[ClassMetadata] = None


def _build_declared_headers(
    bound: BoundScope,
    *,
    parent_qualname: Optional[str] = None,
    out: Optional[Dict[str, DeclaredScopeHeader]] = None,
) -> Dict[str, DeclaredScopeHeader]:
    if out is None:
        out = {}
    lexical = bound.to_lexical_info()
    func_meta: Optional[FuncMetadata] = None
    class_meta: Optional[ClassMetadata] = None
    if bound.kind == "class":
        class_meta = ClassMetadata(
            raw_base_texts=bound.raw_base_texts,
            metaclass_text=bound.metaclass_text,
            is_dataclass=bound.is_dataclass,
            is_namedtuple=bound.is_namedtuple,
            is_typeddict=bound.is_typeddict,
            is_protocol=bound.is_protocol,
            defines_init=bound.defines_init,
            fields=bound.class_fields,
            match_args=bound.match_args,
            decorator_labels=bound.decorator_labels,
        )
    elif bound.kind == "function":
        param_specs = tuple(
            ParamSpec(
                name=pname,
                kind=pkind,
                annotation_text=bound.param_annotation_texts.get(pname),
            )
            for pname, pkind in bound.param_kinds
        )
        func_meta = FuncMetadata(
            params=param_specs,
            return_annotation_text=bound.return_annotation_text,
            is_async=bound.is_async,
            is_generator=bound.is_generator,
            is_lambda=bound.is_lambda,
            is_method=bound.is_method,
            is_staticmethod=bound.is_staticmethod,
            is_classmethod=bound.is_classmethod,
            is_property_getter=bound.is_property_getter,
            is_property_setter=bound.is_property_setter,
            is_property_deleter=bound.is_property_deleter,
            is_overload=bound.is_overload,
            is_stub_body=bound.is_stub_body,
            decorator_labels=bound.decorator_labels,
        )
    out[bound.qualname] = DeclaredScopeHeader(
        lexical=lexical,
        parent_qualname=parent_qualname,
        func_meta=func_meta,
        class_meta=class_meta,
    )
    for child in bound.children:
        _build_declared_headers(child, parent_qualname=bound.qualname, out=out)
    return out


@dataclass
class CanonicalLoweringSession:
    """Manages eager or lazy per-function canonical IR lowering for one module."""

    module_graph: IRScopeGraph
    _graphs: Dict[str, IRScopeGraph]
    _deferred: Dict[str, Callable[[], IRScopeGraph]]
    _declared_headers: Dict[str, DeclaredScopeHeader] = field(default_factory=dict)

    def get_graph(self, qualname: str) -> Optional[IRScopeGraph]:
        return self._graphs.get(qualname)

    def get_declared_header(self, qualname: str) -> Optional[DeclaredScopeHeader]:
        return self._declared_headers.get(qualname)

    def declared_headers(self) -> Tuple[DeclaredScopeHeader, ...]:
        return tuple(self._declared_headers.values())

    def is_deferred(self, qualname: str) -> bool:
        return qualname in self._deferred

    def pending_qualnames(self) -> Tuple[str, ...]:
        return tuple(self._deferred.keys())

    def materialize(self, qualname: str) -> Optional[IRScopeGraph]:
        existing = self._graphs.get(qualname)
        if existing is not None and not existing.deferred:
            return existing
        if qualname not in self._deferred:
            chain: List[str] = []
            cur = self._declared_headers.get(qualname)
            cur_parent = cur.parent_qualname if cur is not None else None
            while cur_parent is not None:
                chain.append(cur_parent)
                if cur_parent in self._deferred:
                    break
                p_hdr = self._declared_headers.get(cur_parent)
                cur_parent = p_hdr.parent_qualname if p_hdr is not None else None
            for ancestor in reversed(chain):
                if ancestor in self._deferred:
                    self.materialize(ancestor)
        factory = self._deferred.pop(qualname, None)
        if factory is None:
            graph = self._graphs.get(qualname)
            return None if (graph is None or graph.deferred) else graph
        materialized = factory()
        self._graphs[qualname] = materialized
        for scope in materialized.iter_all_scopes():
            if scope.qualname not in self._graphs or self._graphs[scope.qualname].deferred:
                self._graphs[scope.qualname] = scope
        return materialized


def prepare_module_lowering(
    tree: ast.Module,
    *,
    qualname: str,
    name: Optional[str] = None,
    filename: str = "<module>",
    flow_sensitive_ssa: bool = True,
    lazy_functions: bool = False,
) -> CanonicalLoweringSession:
    """Lower a module AST and optionally defer function/lambda bodies until demanded."""
    bound = bind_module_scopes(tree, qualname=qualname, name=name, filename=filename)
    headers = _build_declared_headers(bound)
    deferred: Dict[str, Callable[[], IRScopeGraph]] = {}
    module_graph = _ScopeLowerer(
        bound,
        filename=filename,
        node_map=bound.node_map,
        flow_sensitive_ssa=flow_sensitive_ssa,
        deferred_callbacks=deferred if lazy_functions else None,
    ).lower_scope_body(tree.body)
    graphs = {scope.qualname: scope for scope in module_graph.iter_all_scopes()}
    return CanonicalLoweringSession(
        module_graph=module_graph,
        _graphs=graphs,
        _deferred=deferred,
        _declared_headers=headers,
    )


def lower_module_to_graph(
    tree: ast.Module,
    *,
    qualname: str,
    name: Optional[str] = None,
    filename: str = "<module>",
    flow_sensitive_ssa: bool = True,
    lazy_functions: bool = False,
) -> IRScopeGraph:
    """Lower a module AST directly to an AST-free ``IRScopeGraph`` with Braun SSA."""
    return prepare_module_lowering(
        tree,
        qualname=qualname,
        name=name,
        filename=filename,
        flow_sensitive_ssa=flow_sensitive_ssa,
        lazy_functions=lazy_functions,
    ).module_graph


def _standalone_param_specs(args_node: ast.arguments) -> Tuple[ParamSpec, ...]:
    specs: List[ParamSpec] = []
    pos = list(args_node.posonlyargs) + list(args_node.args)
    n_pos_defaults = len(args_node.defaults)
    pos_default_start = len(pos) - n_pos_defaults
    for idx, arg in enumerate(pos):
        kind: Literal["posonly", "pos_or_kw"] = (
            "posonly" if idx < len(args_node.posonlyargs) else "pos_or_kw"
        )
        specs.append(
            ParamSpec(
                name=arg.arg,
                kind=kind,
                has_default=idx >= pos_default_start,
                annotation_text=safe_unparse(getattr(arg, "annotation", None)),
            )
        )
    if args_node.vararg is not None:
        specs.append(
            ParamSpec(
                name=args_node.vararg.arg,
                kind="vararg",
                annotation_text=safe_unparse(getattr(args_node.vararg, "annotation", None)),
            )
        )
    for idx, arg in enumerate(args_node.kwonlyargs):
        has_default = idx < len(args_node.kw_defaults) and args_node.kw_defaults[idx] is not None
        specs.append(
            ParamSpec(
                name=arg.arg,
                kind="kwonly",
                has_default=has_default,
                annotation_text=safe_unparse(getattr(arg, "annotation", None)),
            )
        )
    if args_node.kwarg is not None:
        specs.append(
            ParamSpec(
                name=args_node.kwarg.arg,
                kind="varkw",
                annotation_text=safe_unparse(getattr(args_node.kwarg, "annotation", None)),
            )
        )
    return tuple(specs)


def _rename_bound_qualnames(scope: BoundScope, new_qualname: str, filename: str) -> None:
    old_qualname = scope.qualname
    scope.qualname = new_qualname
    scope.span = replace(scope.span, filename=filename, qualname=new_qualname)
    for child in scope.children:
        if child.qualname.startswith(f"{old_qualname}."):
            suffix = child.qualname[len(old_qualname) :]
            _rename_bound_qualnames(child, f"{new_qualname}{suffix}", filename)


def lower_function_to_graph(
    func_node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda],
    *,
    qualname: Optional[str] = None,
    module_qualname: str = "<module>",
    module_tree: Optional[ast.Module] = None,
    filename: str = "<module>",
    flow_sensitive_ssa: bool = True,
    lazy_functions: bool = False,
) -> IRScopeGraph:
    """Lower a single function, async function, or lambda directly to ``IRScopeGraph``."""
    wrapper = (
        ast.Module(
            body=[
                (
                    func_node
                    if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else ast.Expr(value=func_node)
                )
            ],
            type_ignores=[],
        )
        if module_tree is None
        else module_tree
    )
    bound_root = bind_module_scopes(wrapper, qualname=module_qualname, filename=filename)
    bound = bound_root.node_map.get(id(func_node))
    if bound is None:
        wrapper = ast.Module(
            body=[
                (
                    func_node
                    if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else ast.Expr(value=func_node)
                )
            ],
            type_ignores=[],
        )
        bound_root = bind_module_scopes(wrapper, qualname=module_qualname, filename=filename)
        bound = bound_root.node_map[id(func_node)]
    if qualname is not None and bound.qualname != qualname:
        _rename_bound_qualnames(bound, qualname, filename)

    deferred: Dict[str, Callable[[], IRScopeGraph]] = {}
    lowerer = _ScopeLowerer(
        bound,
        filename=filename,
        node_map=bound_root.node_map,
        flow_sensitive_ssa=flow_sensitive_ssa,
        deferred_callbacks=deferred if lazy_functions else None,
    )
    param_specs = _standalone_param_specs(func_node.args)
    if isinstance(func_node, ast.Lambda):
        span = SourceSpan.from_node(func_node, filename=filename, qualname=bound.qualname)
        ret_val = lowerer._eval_expr(func_node.body)
        if lowerer._cur_blk.terminator is None:
            lowerer._terminate(Return(value=ret_val, span=span))
        graph = lowerer._finalize()
        func_meta = FuncMetadata(params=param_specs, is_lambda=True)
    else:
        graph = lowerer.lower_scope_body(func_node.body)
        func_meta = FuncMetadata(
            params=param_specs,
            return_annotation_text=safe_unparse(func_node.returns),
            decorator_labels=tuple(_short_ast_label(d) for d in func_node.decorator_list),
            is_async=bound.is_async,
            is_generator=bound.is_generator,
            is_lambda=bound.is_lambda,
            is_method=bound.is_method,
            is_staticmethod=bound.is_staticmethod,
            is_classmethod=bound.is_classmethod,
            is_property_getter=bound.is_property_getter,
            is_property_setter=bound.is_property_setter,
            is_property_deleter=bound.is_property_deleter,
            is_overload=bound.is_overload,
            is_stub_body=is_stub_body_stmts(func_node.body),
        )
    return replace(graph, func_meta=func_meta)


def lower_statements_to_graph(
    stmts: Sequence[ast.stmt],
    *,
    qualname: str,
    filename: str = "<dynamic>",
    kind: Literal["module", "function", "class"] = "module",
    parent_lexical: Optional[ScopeLexicalInfo] = None,
    token: str = "",
    flow_sensitive_ssa: bool = True,
) -> IRScopeGraph:
    """Lower dynamic statement sequences (e.g. ``eval``/``exec``) directly to ``IRScopeGraph``."""
    bound = bind_statements_scope(
        stmts,
        qualname=qualname,
        filename=filename,
        kind=kind,
        parent_lexical=parent_lexical,
    )
    return _ScopeLowerer(
        bound,
        filename=filename,
        node_map=bound.node_map,
        flow_sensitive_ssa=flow_sensitive_ssa,
        token=token,
    ).lower_scope_body(stmts)


def lower_code_string_to_graph(
    source: str,
    *,
    mode: Literal["exec", "eval"] = "exec",
    eval_target: Optional[str] = None,
    qualname: str = "<dynamic>",
    filename: str = "<dynamic>",
    kind: Literal["module", "function", "class"] = "function",
    parent_lexical: Optional[ScopeLexicalInfo] = None,
    token: str = "dyn_",
    flow_sensitive_ssa: bool = True,
) -> Optional[IRScopeGraph]:
    """Parse and lower dynamic ``eval``/``exec`` code strings into an ``IRScopeGraph``."""
    try:
        parsed = ast.parse(source, mode=mode)
    except SyntaxError:
        return None
    if mode == "eval":
        if eval_target is not None:
            body: Sequence[ast.stmt] = [
                ast.Assign(
                    targets=[ast.Name(id=eval_target, ctx=ast.Store())],
                    value=parsed.body,
                )
            ]
        else:
            body = [ast.Return(value=parsed.body)]
    else:
        body = parsed.body
    return lower_statements_to_graph(
        body,
        qualname=qualname,
        filename=filename,
        kind=kind,
        parent_lexical=parent_lexical,
        token=token,
        flow_sensitive_ssa=flow_sensitive_ssa,
    )
