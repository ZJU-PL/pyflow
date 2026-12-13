"""Exception-aware Braun SSA construction for k-CFA strong local and module-init updates."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    Goto,
    IRAnno,
    IRAssign,
    IRAwait,
    IRCall,
    IRCatchException,
    IRClass,
    IRCopy,
    IRDel,
    IRFunc,
    IRImport,
    IRLoadAttr,
    IRLoadSubscr,
    IRModule,
    IRPass,
    IRRaise,
    IRReturn,
    IRScope,
    IRStatement,
    IRStoreAttr,
    IRStoreSubscr,
    IRYield,
    JumpIfFalse,
    JumpIfTrue,
    Label,
)
from .variable import Variable, VariableFactory, VariableKind

__all__ = ["SSAScopePlan", "build_ssa_scope_plan", "may_raise_implicitly"]

UNDEF = -1
ENTRY_VER = 0

_NEVER_SSA_NAMES = frozenset(
    {
        "__class__",
        "$return",
        "$generator",
        "$coroutine",
        "$raised_exception",
        "$caught_exception",
        "None",
    }
)


def _is_eligible_name(name: Optional[str]) -> bool:
    if not name or name in _NEVER_SSA_NAMES:
        return False
    if "@" in name:
        return False
    if name.startswith(("$const", "$default")):
        return False
    return True


def may_raise_implicitly(stmt: IRStatement) -> bool:
    """Return whether ``stmt`` can raise without an explicit ``raise``."""
    if isinstance(
        stmt,
        (
            IRCall,
            IRImport,
            IRDel,
            IRLoadAttr,
            IRStoreAttr,
            IRLoadSubscr,
            IRStoreSubscr,
            JumpIfTrue,
            JumpIfFalse,
            IRYield,
            IRAwait,
            IRRaise,
            IRFunc,
            IRClass,
            IRCopy,
        ),
    ):
        return True
    if isinstance(stmt, IRAssign):
        return not isinstance(stmt.get_rval(), ast.Constant)
    return False


def _collect_ast_load_names(expr: Optional[ast.AST], out: Set[str]) -> None:
    if expr is None:
        return
    if isinstance(expr, ast.Name):
        out.add(expr.id)
        return
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            out.add(node.id)


def _statement_loads(stmt: IRStatement, scope: IRScope, *, include_exprs: bool = True) -> Set[str]:
    """Return all identifier names read by ``stmt`` during pointer translation."""
    loads: Set[str] = set()
    if isinstance(stmt, IRCopy):
        if stmt.get_rval().id != "@caught_except":
            loads.add(stmt.get_rval().id)
        if stmt.get_rval().id == "__class__" and isinstance(scope, IRFunc) and scope.args.args:
            loads.add(scope.args.args[0].arg)
    elif isinstance(stmt, IRAssign):
        rval = stmt.get_rval()
        if isinstance(rval, ast.Name):
            if rval.id != "@caught_except":
                loads.add(rval.id)
            if rval.id == "__class__" and isinstance(scope, IRFunc) and scope.args.args:
                loads.add(scope.args.args[0].arg)
        else:
            loads.update(stmt.get_loads())
    elif isinstance(stmt, IRLoadAttr):
        loads.add(stmt.get_obj().id)
    elif isinstance(stmt, IRStoreAttr):
        loads.add(stmt.get_obj().id)
        loads.add(stmt.get_rval().id)
    elif isinstance(stmt, IRLoadSubscr):
        loads.add(stmt.get_obj().id)
        subslice = stmt.get_slice()
        if isinstance(subslice, ast.Name):
            loads.add(subslice.id)
    elif isinstance(stmt, IRStoreSubscr):
        loads.add(stmt.get_obj().id)
        loads.add(stmt.get_rval().id)
        subslice = stmt.get_slice()
        if isinstance(subslice, ast.Name):
            loads.add(subslice.id)
    elif isinstance(stmt, IRCall):
        callee = stmt.get_func_name()
        if callee:
            loads.add(callee)
        for arg, _ in stmt.get_args():
            if not (arg.startswith("<Constant: ") and arg.endswith(">")):
                loads.add(arg)
        for _, kw_val in stmt.get_keywords():
            loads.add(kw_val)
    elif isinstance(stmt, IRReturn):
        rval = stmt.get_value()
        if rval:
            loads.add(rval)
            if rval == "__class__" and isinstance(scope, IRFunc) and scope.args.args:
                loads.add(scope.args.args[0].arg)
    elif isinstance(stmt, IRRaise):
        if isinstance(stmt.exc, ast.Name):
            loads.add(stmt.exc.id)
        elif isinstance(stmt.exc, ast.Call):
            if isinstance(stmt.exc.func, ast.Name):
                loads.add(stmt.exc.func.id)
            for arg in stmt.exc.args:
                if isinstance(arg, ast.Name):
                    loads.add(arg.id)
                elif isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
                    loads.add(arg.value.id)
            for kw in stmt.exc.keywords:
                if isinstance(kw.value, ast.Name):
                    loads.add(kw.value.id)
        if isinstance(stmt.cause, ast.Name):
            loads.add(stmt.cause.id)
    elif isinstance(stmt, IRDel):
        val = stmt.value
        if isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
            loads.add(val.value.id)
        elif isinstance(val, ast.Subscript):
            if isinstance(val.value, ast.Name):
                loads.add(val.value.id)
            if isinstance(val.slice, ast.Name):
                loads.add(val.slice.id)
    elif isinstance(stmt, IRYield):
        if isinstance(stmt.value, ast.Name):
            loads.add(stmt.value.id)
    elif isinstance(stmt, IRAwait):
        val = stmt.get_value()
        if isinstance(val, ast.Name):
            loads.add(val.id)
    elif isinstance(stmt, (JumpIfTrue, JumpIfFalse)):
        test = stmt.test
        while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test = test.operand
        if isinstance(test, ast.Name):
            loads.add(test.id)
        elif include_exprs:
            loads.update(stmt.get_loads())
    elif isinstance(stmt, IRFunc):
        for dec in getattr(stmt, "decorator_list", ()) or ():
            _collect_ast_load_names(dec, loads)
        args = getattr(stmt, "args", None)
        if args is not None:
            for default in getattr(args, "defaults", ()) or ():
                _collect_ast_load_names(default, loads)
            for default in getattr(args, "kw_defaults", ()) or ():
                _collect_ast_load_names(default, loads)
        for tp in getattr(getattr(stmt, "stmt", None), "type_params", ()) or ():
            _collect_ast_load_names(getattr(tp, "bound", None), loads)
            _collect_ast_load_names(getattr(tp, "default_value", None), loads)
    elif isinstance(stmt, IRClass):
        for base in stmt.get_bases():
            _collect_ast_load_names(base, loads)
        for kw in stmt.keywords:
            _collect_ast_load_names(kw.value, loads)
        for dec in stmt.decorator_list:
            _collect_ast_load_names(dec, loads)
    return loads


def _statement_stores(stmt: IRStatement, scope: IRScope, scope_manager) -> Set[str]:
    """Return variable names written by ``stmt`` within ``scope``."""
    if isinstance(stmt, (Label, IRPass, Goto, JumpIfTrue, JumpIfFalse, IRCatchException, IRAnno)):
        return set()
    if isinstance(stmt, (IRStoreAttr, IRStoreSubscr, IRDel, IRReturn, IRRaise)):
        return set()
    if isinstance(stmt, IRImport):
        if isinstance(stmt.stmt, ast.ImportFrom) and stmt.name == "*":
            enclosing = scope
            while enclosing is not None and not isinstance(enclosing, IRModule):
                enclosing = getattr(scope_manager, "father", {}).get(enclosing)
            if isinstance(enclosing, IRModule):
                mod_ir = scope_manager.get_module_graph().get_succ_module(enclosing, stmt)
                if mod_ir is not None:
                    exported: Set[str] = set()
                    for item in scope_manager.get_ir(mod_ir, "ir") or ():
                        if isinstance(item, (IRClass, IRFunc)):
                            exported.add(item.name)
                        else:
                            exported.update(item.get_stores())
                    return {
                        name
                        for name in exported
                        if name.isidentifier() and not name.startswith("_")
                    }
            return set()
        if stmt.asname is not None:
            return {stmt.asname}
        if stmt.name:
            return {stmt.name.split(".", 1)[0]}
        return set()
    if isinstance(stmt, IRFunc):
        return {stmt.name}
    if isinstance(stmt, IRClass):
        return {stmt.name}
    return set(stmt.get_stores())


def _collect_func_descendant_captures(root_func: IRFunc, scope_manager) -> Set[str]:
    """Collect variables captured or shared by any nested scope under ``root_func``."""
    captured: Set[str] = set()
    visited: Set[IRScope] = set()
    queue = deque(scope_manager.get_subscopes(root_func))
    while queue:
        sub = queue.popleft()
        if sub in visited:
            continue
        visited.add(sub)
        captured.update(sub.get_cell_vars())
        captured.update(sub.get_nonlocal_vars())
        if isinstance(sub, IRFunc):
            stmts = scope_manager.get_ir(sub, "ir") or ()
            loads: Set[str] = set()
            stores: Set[str] = set(sub.get_arg_names())
            for s in stmts:
                loads.update(_statement_loads(s, sub))
                stores.update(_statement_stores(s, sub, scope_manager))
            free = loads - stores - sub.get_global_vars() - sub.get_nonlocal_vars()
            captured.update(name for name in free if name and name.isidentifier())
            loads_fn = _statement_loads(sub, root_func)
            captured.update(name for name in loads_fn if name and name.isidentifier())
        elif isinstance(sub, IRClass):
            stmts = scope_manager.get_ir(sub, "ir") or ()
            loads = set()
            stores = set()
            for s in stmts:
                loads.update(_statement_loads(s, sub))
                stores.update(_statement_stores(s, sub, scope_manager))
            free = loads - stores - sub.get_global_vars() - sub.get_nonlocal_vars()
            captured.update(name for name in free if name and name.isidentifier())
            loads_fn = _statement_loads(sub, root_func)
            captured.update(name for name in loads_fn if name and name.isidentifier())
            loads_cls = _statement_loads(sub, root_func)
            captured.update(name for name in loads_cls if name and name.isidentifier())
        for child in scope_manager.get_subscopes(sub):
            if child not in visited:
                queue.append(child)
    return captured


_DYNAMIC_NAMESPACE_BUILTINS = frozenset({"exec", "eval", "locals", "globals", "vars"})


def _collect_module_subscope_globals(
    module: IRModule, scope_manager
) -> Tuple[Set[str], Set[str], bool]:
    """Return ``(mutated_globals, read_globals, has_dynamic_exec)`` under ``module``."""
    mutated: Set[str] = set()
    read_globals: Set[str] = set()
    has_dynamic_exec = False
    visited: Set[IRScope] = set()
    queue = deque((child, frozenset()) for child in scope_manager.get_subscopes(module))
    while queue:
        sub, enclosing_binders = queue.popleft()
        if sub in visited:
            continue
        visited.add(sub)
        sub_globals = set(sub.get_global_vars())
        mutated.update(sub_globals)
        read_globals.update(sub_globals)
        header_loads = _statement_loads(sub, module)
        read_globals.update(
            name
            for name in header_loads
            if name
            and name.isidentifier()
            and name not in enclosing_binders
            and name not in sub.get_nonlocal_vars()
        )
        stmts = scope_manager.get_ir(sub, "ir") or ()
        local_binders: Set[str] = set()
        if isinstance(sub, IRFunc):
            local_binders.update(sub.get_arg_names())
        loads: Set[str] = set()
        for s in stmts:
            s_loads = _statement_loads(s, sub)
            if (
                (isinstance(s, IRCall) and s.func_name in _DYNAMIC_NAMESPACE_BUILTINS)
                or (s_loads & _DYNAMIC_NAMESPACE_BUILTINS)
                or (isinstance(s, IRLoadAttr) and s.get_attr() in _DYNAMIC_NAMESPACE_BUILTINS)
            ):
                has_dynamic_exec = True
            loads.update(s_loads)
            local_binders.update(_statement_stores(s, sub, scope_manager))
        local_binders.difference_update(sub_globals)
        free = loads - local_binders - sub.get_nonlocal_vars()
        read_globals.update(name for name in free if name and name.isidentifier())
        next_enclosing = enclosing_binders | frozenset(local_binders)
        for child in scope_manager.get_subscopes(sub):
            if child not in visited:
                queue.append((child, next_enclosing))
    return mutated, read_globals, has_dynamic_exec


@dataclass
class _SSABlock:
    idx: int
    stmts: List[Tuple[int, IRStatement]] = field(default_factory=list)
    succs: List["_SSABlock"] = field(default_factory=list)
    preds: List["_SSABlock"] = field(default_factory=list)
    exc_handlers: Tuple[Label, ...] = ()
    finally_handlers: Tuple[Label, ...] = ()
    is_exit: bool = False
    is_return_exit: bool = False
    reachable: bool = False
    branch_true: Optional["_SSABlock"] = None
    branch_false: Optional["_SSABlock"] = None
    branch_stmt: Optional[IRStatement] = None

    def __hash__(self) -> int:
        return self.idx

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass
class _PhiRec:
    var: str
    block: _SSABlock
    target: int
    operands: List[int] = field(default_factory=list)
    users: Set["_PhiRec"] = field(default_factory=set)
    dead: bool = False

    def __hash__(self) -> int:
        return self.target

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass
class SSAScopePlan:
    """Computed SSA translation plan for a single function or module scope."""

    scope: IRScope
    is_module: bool
    eligible_vars: Dict[str, VariableKind]
    reachable_stmts: Tuple[Tuple[int, IRStatement], ...]
    stmt_reads: Dict[int, Dict[str, Variable]]
    stmt_writes: Dict[int, Dict[str, Variable]]
    phi_copies: Tuple[Tuple[Variable, Variable, Optional[IRStatement]], ...]
    module_publish_copies: Tuple[Tuple[Variable, Variable, Optional[IRStatement]], ...]
    live_variables: Dict[str, FrozenSet[Variable]]
    guard_copies: Tuple[
        Tuple[
            Variable,
            Variable,
            bool,
            Tuple[Variable, ...],
            bool,
            Tuple[Variable, ...],
            Optional[IRStatement],
        ],
        ...,
    ] = ()


def _build_exception_aware_cfg(
    statements: List[IRStatement], is_module: bool
) -> Tuple[List[_SSABlock], _SSABlock]:
    label_pos: Dict[Label, int] = {
        stmt: idx for idx, stmt in enumerate(statements) if isinstance(stmt, Label)
    }
    n = len(statements)
    exc_ranges: List[Tuple[int, int, Label]] = []
    finally_ranges: List[Tuple[int, int, Label]] = []
    for stmt in statements:
        if not isinstance(stmt, IRCatchException):
            continue
        start = label_pos.get(stmt.from_label)
        if start is None:
            continue
        if stmt.exception is None:
            end = label_pos.get(stmt.goto_label)
            if end is None:
                end = label_pos.get(stmt.to_label)
            if end is not None and end > start:
                finally_ranges.append((start, end, stmt.goto_label))
                exc_ranges.append((start, end, stmt.goto_label))
        else:
            end = label_pos.get(stmt.to_label)
            if end is not None and end > start:
                exc_ranges.append((start, end, stmt.goto_label))

    exc_at: List[Tuple[Label, ...]] = [() for _ in range(n)]
    fin_at: List[Tuple[Label, ...]] = [() for _ in range(n)]
    if exc_ranges or finally_ranges:
        for i in range(n):
            if exc_ranges:
                exc_at[i] = tuple(
                    dict.fromkeys(tgt for s_pos, e_pos, tgt in exc_ranges if s_pos <= i < e_pos)
                )
            if finally_ranges:
                fin_at[i] = tuple(
                    dict.fromkeys(tgt for s_pos, e_pos, tgt in finally_ranges if s_pos <= i < e_pos)
                )

    blocks: List[_SSABlock] = []
    label_to_block: Dict[Label, _SSABlock] = {}

    def new_block() -> _SSABlock:
        b = _SSABlock(idx=len(blocks))
        blocks.append(b)
        return b

    entry_blk = new_block()
    cur_blk = new_block()
    entry_blk.succs.append(cur_blk)
    cur_blk.preds.append(entry_blk)

    block_end_kind: Dict[int, str] = {}
    deferred_edges: List[Tuple[_SSABlock, Label]] = []
    deferred_branches: List[Tuple[_SSABlock, bool, Label, _SSABlock, IRStatement]] = []

    def link(src: _SSABlock, tgt: _SSABlock) -> None:
        if tgt not in src.succs:
            src.succs.append(tgt)
            tgt.preds.append(src)

    def start_next_block(fallthrough_from: Optional[_SSABlock]) -> _SSABlock:
        nxt = new_block()
        if fallthrough_from is not None:
            link(fallthrough_from, nxt)
        return nxt

    for i, stmt in enumerate(statements):
        if isinstance(stmt, Label):
            if cur_blk.stmts or cur_blk is entry_blk:
                no_fallthrough = block_end_kind.get(cur_blk.idx) in {
                    "goto",
                    "return",
                    "raise",
                    "catch",
                }
                cur_blk = start_next_block(None if no_fallthrough else cur_blk)
            label_to_block[stmt] = cur_blk
            cur_blk.stmts.append((i, stmt))
            continue

        handlers = exc_at[i]
        fin_handlers = fin_at[i]
        may_raise = handlers and may_raise_implicitly(stmt)
        is_ret_in_fin = isinstance(stmt, IRReturn) and bool(fin_handlers)

        if may_raise:
            # Split before executing a potentially-raising statement inside a try
            # region so the exception handler observes the exact pre-store state
            # alongside subsequent post-store exception points.
            pre_blk = cur_blk
            for hl in handlers:
                deferred_edges.append((pre_blk, hl))
            cur_blk = start_next_block(pre_blk)

        cur_blk.stmts.append((i, stmt))

        if isinstance(stmt, Goto):
            if stmt.label is not None:
                deferred_edges.append((cur_blk, stmt.label))
                tgt_pos = label_pos.get(stmt.label)
                for s_pos, e_pos, fin_label in finally_ranges:
                    if s_pos <= i < e_pos and (tgt_pos is None or not (s_pos <= tgt_pos < e_pos)):
                        deferred_edges.append((cur_blk, fin_label))
            block_end_kind[cur_blk.idx] = "goto"
            cur_blk = start_next_block(None)
        elif isinstance(stmt, (JumpIfTrue, JumpIfFalse)):
            branch_src = cur_blk
            if stmt.label is not None:
                deferred_edges.append((cur_blk, stmt.label))
            cur_blk = start_next_block(cur_blk)
            if stmt.label is not None:
                deferred_branches.append(
                    (branch_src, isinstance(stmt, JumpIfTrue), stmt.label, cur_blk, stmt)
                )
        elif isinstance(stmt, IRReturn):
            cur_blk.is_return_exit = True
            cur_blk.is_exit = True
            if is_ret_in_fin:
                for fl in fin_handlers:
                    deferred_edges.append((cur_blk, fl))
            block_end_kind[cur_blk.idx] = "return"
            cur_blk = start_next_block(None)
        elif isinstance(stmt, IRRaise):
            for hl in handlers:
                deferred_edges.append((cur_blk, hl))
            block_end_kind[cur_blk.idx] = "raise"
            cur_blk = start_next_block(None)
        elif isinstance(stmt, IRCatchException):
            block_end_kind[cur_blk.idx] = "catch"
            cur_blk = start_next_block(None)

    if block_end_kind.get(cur_blk.idx) not in {"goto", "return", "raise", "catch"}:
        cur_blk.is_exit = True

    for src_blk, tgt_label in deferred_edges:
        tgt_blk = label_to_block.get(tgt_label)
        if tgt_blk is not None:
            link(src_blk, tgt_blk)
    for src_blk, is_jump_true, tgt_label, fallthrough_blk, b_stmt in deferred_branches:
        tgt_blk = label_to_block.get(tgt_label)
        if tgt_blk is not None and tgt_blk is not fallthrough_blk:
            if is_jump_true:
                src_blk.branch_true = tgt_blk
                src_blk.branch_false = fallthrough_blk
            else:
                src_blk.branch_true = fallthrough_blk
                src_blk.branch_false = tgt_blk
            src_blk.branch_stmt = b_stmt

    # Compute reachability & Reverse Postorder from entry_blk.
    visited: Set[_SSABlock] = set()
    postorder: List[_SSABlock] = []

    def dfs(root: _SSABlock) -> None:
        stack: List[Tuple[_SSABlock, int]] = [(root, 0)]
        visited.add(root)
        while stack:
            blk, idx = stack[-1]
            if idx < len(blk.succs):
                stack[-1] = (blk, idx + 1)
                succ = blk.succs[idx]
                if succ not in visited:
                    visited.add(succ)
                    stack.append((succ, 0))
            else:
                stack.pop()
                postorder.append(blk)

    dfs(entry_blk)
    rpo_blocks = list(reversed(postorder))
    for blk in rpo_blocks:
        blk.reachable = True
        blk.preds = [p for p in blk.preds if p in visited]
        blk.succs = [s for s in blk.succs if s in visited]

    return rpo_blocks, entry_blk


def _extract_module_const_info(
    mod_scope: IRModule, scope_manager
) -> Tuple[FrozenSet[str], Dict[str, Tuple[str, ...]]]:
    mod_stmts = scope_manager.get_ir(mod_scope, "ir") or ()
    cache = getattr(scope_manager, "_module_const_cache", None)
    if cache is None:
        cache = {}
        try:
            scope_manager._module_const_cache = cache
        except Exception:
            cache = None
    cache_key = (mod_scope, len(mod_stmts))
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    mutated_globals, _, has_dynamic = _collect_module_subscope_globals(mod_scope, scope_manager)
    if has_dynamic:
        result: Tuple[FrozenSet[str], Dict[str, Tuple[str, ...]]] = (frozenset(), {})
        if cache is not None:
            cache[cache_key] = result
        return result
    assign_counts: Dict[str, int] = defaultdict(int)
    for st in mod_stmts:
        for s_name in _statement_stores(st, mod_scope, scope_manager):
            assign_counts[s_name] += 1
    none_consts: Set[str] = set()
    tuple_consts: Dict[str, Tuple[str, ...]] = {}
    for st in mod_stmts:
        if not isinstance(st, IRAssign):
            continue
        targets = st.get_lvals() if hasattr(st, "get_lvals") else getattr(st.stmt, "targets", ())
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        lhs = targets[0].id
        if assign_counts.get(lhs, 0) != 1 or lhs in mutated_globals:
            continue
        rval = st.get_rval()
        if isinstance(rval, ast.Constant) and rval.value is None:
            none_consts.add(lhs)
        elif (
            isinstance(rval, ast.Tuple)
            and rval.elts
            and all(isinstance(e, ast.Name) for e in rval.elts)
        ):
            elem_names = tuple(e.id for e in rval.elts)
            if not any(en in mutated_globals or assign_counts.get(en, 0) > 1 for en in elem_names):
                tuple_consts[lhs] = elem_names
    result = (frozenset(none_consts), tuple_consts)
    if cache is not None:
        cache[cache_key] = result
    return result


def build_ssa_scope_plan(
    scope: Union[IRFunc, IRModule],
    statements: List[IRStatement],
    scope_manager,
    variable_factory: VariableFactory,
    resolve_kind: Callable[[str], VariableKind],
) -> Optional[SSAScopePlan]:
    """Build an exception-aware SSA plan for ``scope``, or return ``None`` if ineligible."""
    if not statements or not isinstance(scope, (IRFunc, IRModule)):
        return None

    stmt_loads_cache: List[Set[str]] = []
    stmt_stores_cache: List[Set[str]] = []
    for stmt in statements:
        loads = _statement_loads(stmt, scope, include_exprs=True)
        if (
            (isinstance(stmt, IRCall) and stmt.func_name in _DYNAMIC_NAMESPACE_BUILTINS)
            or (loads & _DYNAMIC_NAMESPACE_BUILTINS)
            or (isinstance(stmt, IRLoadAttr) and stmt.get_attr() in _DYNAMIC_NAMESPACE_BUILTINS)
        ):
            return None
        stores = _statement_stores(stmt, scope, scope_manager)
        stmt_loads_cache.append(loads)
        stmt_stores_cache.append(stores)

    is_module = isinstance(scope, IRModule)
    candidate_names: Set[str] = set()
    for stores in stmt_stores_cache:
        candidate_names.update(stores)
    if isinstance(scope, IRFunc):
        candidate_names.update(scope.get_arg_names())
        excluded = (
            set(scope.get_global_vars())
            | set(scope.get_nonlocal_vars())
            | set(scope.get_cell_vars())
            | _collect_func_descendant_captures(scope, scope_manager)
        )
        allowed_kinds = (VariableKind.LOCAL, VariableKind.TEMPORARY)
        mutated_globals: Set[str] = set()
        globals_read_by_subscopes: Set[str] = set()
    else:
        mutated_globals, globals_read_by_subscopes, has_dynamic = _collect_module_subscope_globals(
            scope, scope_manager
        )
        if has_dynamic:
            return None
        excluded = mutated_globals
        allowed_kinds = (VariableKind.GLOBAL, VariableKind.TEMPORARY)

    eligible_vars: Dict[str, VariableKind] = {}
    for name in sorted(candidate_names):
        if not _is_eligible_name(name) or name in excluded:
            continue
        kind = resolve_kind(name)
        if kind in allowed_kinds:
            eligible_vars[name] = kind

    if not eligible_vars:
        return None

    rpo_blocks, entry_blk = _build_exception_aware_cfg(statements, is_module)
    if not rpo_blocks:
        return None

    raw_rpo_stmts_loads: Dict[int, Set[str]] = {}
    raw_rpo_stmts_stores: Dict[int, Set[str]] = {}
    def_blocks: Dict[str, Set[_SSABlock]] = defaultdict(set)
    def_stmts: Dict[str, int] = defaultdict(int)
    read_blocks: Dict[str, Set[_SSABlock]] = defaultdict(set)
    read_before_write: Set[str] = set()

    func_arg_names = scope.get_arg_names() if isinstance(scope, IRFunc) else set()
    for blk in rpo_blocks:
        defined_in_blk: Set[str] = set()
        for stmt_idx, stmt in blk.stmts:
            loads = stmt_loads_cache[stmt_idx]
            stores = stmt_stores_cache[stmt_idx]
            raw_rpo_stmts_loads[stmt_idx] = loads
            raw_rpo_stmts_stores[stmt_idx] = stores
            for name in loads:
                if name in eligible_vars:
                    read_blocks[name].add(blk)
                    if name not in defined_in_blk:
                        read_before_write.add(name)
            for name in stores:
                if name in eligible_vars:
                    def_blocks[name].add(blk)
                    def_stmts[name] += 1
                    defined_in_blk.add(name)

    for name in list(eligible_vars):
        if name in func_arg_names:
            continue
        if is_module and eligible_vars[name] is VariableKind.GLOBAL:
            continue
        d_blks = def_blocks.get(name)
        r_blks = read_blocks.get(name)
        if (
            d_blks is not None
            and len(d_blks) <= 1
            and def_stmts.get(name, 0) <= 1
            and name not in read_before_write
            and (not r_blks or r_blks <= d_blks)
        ):
            del eligible_vars[name]

    if not eligible_vars:
        return None

    entry_value_for: Dict[str, int] = {
        name: (ENTRY_VER if name in func_arg_names else UNDEF) for name in eligible_vars
    }

    current_def: Dict[str, Dict[_SSABlock, int]] = defaultdict(dict)
    incomplete_phis: Dict[_SSABlock, Dict[str, _PhiRec]] = defaultdict(dict)
    sealed_blocks: Set[_SSABlock] = set()
    next_version: Dict[str, int] = defaultdict(lambda: 1)
    phi_by_target: Dict[Tuple[str, int], _PhiRec] = {}
    all_phis: List[_PhiRec] = []
    alias_map: Dict[Tuple[str, int], int] = {}
    def_stmt_of: Dict[Tuple[str, int], IRStatement] = {}
    written_versions: Dict[str, Set[int]] = defaultdict(set)
    phi_written_versions: Dict[str, Set[int]] = defaultdict(set)

    def resolve_ver(var_name: str, ver: int) -> int:
        seen: Set[int] = set()
        cur = ver
        while (var_name, cur) in alias_map and cur not in seen:
            seen.add(cur)
            nxt = alias_map[(var_name, cur)]
            if nxt == cur:
                break
            cur = nxt
        if cur != ver and (var_name, ver) in alias_map:
            alias_map[(var_name, ver)] = cur
        return cur

    def new_ver(var_name: str) -> int:
        v = next_version[var_name]
        next_version[var_name] = v + 1
        return v

    def write_variable(var_name: str, blk: _SSABlock, ver: int) -> None:
        current_def[var_name][blk] = ver

    def try_remove_trivial_phi(phi: _PhiRec) -> int:
        """Collapse phis whose operands all resolve to one value.

        Implements the Braun et al. trivial-phi elimination pass with an
        explicit worklist so long CFG chains do not recurse.  A phi whose
        operands are all itself or a single other version is aliased to that
        version, and its users are reconsidered because they may become
        trivial in turn.
        """
        result = phi.target
        worklist: deque[_PhiRec] = deque([phi])
        queued: Set[_PhiRec] = {phi}
        while worklist:
            current = worklist.popleft()
            queued.discard(current)
            if current.dead:
                continue
            same: Optional[int] = None
            trivial = True
            for op in current.operands:
                resolved = resolve_ver(current.var, op)
                if resolved == current.target or resolved == UNDEF:
                    continue
                if op == same or resolved == same:
                    continue
                if same is None:
                    same = resolved
                elif resolved != same:
                    trivial = False
                    break
            if not trivial:
                continue
            if same is None:
                same = UNDEF
            current.dead = True
            alias_map[(current.var, current.target)] = same
            if current is phi:
                result = same
            target_phi = phi_by_target.get((current.var, same))
            for user in current.users:
                if user is current or user.dead:
                    continue
                if target_phi is not None and user is not target_phi:
                    target_phi.users.add(user)
            for user in tuple(current.users):
                if user is not current and not user.dead and user not in queued:
                    queued.add(user)
                    worklist.append(user)
        return resolve_ver(phi.var, result) if result > 0 else result

    def _finish_phi(var_name: str, phi: _PhiRec) -> int:
        operands: List[int] = []
        defs = current_def[var_name]
        for pred in phi.block.preds:
            op = resolve_ver(var_name, defs[pred])
            operands.append(op)
            op_phi = phi_by_target.get((var_name, op))
            if op_phi is not None and op_phi is not phi:
                op_phi.users.add(phi)
        phi.operands = operands
        res = try_remove_trivial_phi(phi)
        if defs.get(phi.block) == phi.target:
            defs[phi.block] = res
        return res

    def _run_var_stack(var_name: str, initial_frames: List[Tuple]) -> None:
        defs = current_def[var_name]
        stack: List[Tuple] = initial_frames
        while stack:
            frame = stack.pop()
            kind = frame[0]
            if kind == "chain_fill":
                _, chain, src_blk = frame
                val = resolve_ver(var_name, defs[src_blk])
                for step_blk in reversed(chain):
                    defs[step_blk] = val
                continue
            if kind == "finish_phi":
                _, phi = frame
                _finish_phi(var_name, phi)
                continue
            _, blk = frame
            if blk in defs:
                continue
            chain: List[_SSABlock] = []
            cur = blk
            visited_chain: Set[_SSABlock] = set()
            while True:
                if cur in defs:
                    val = defs[cur]
                    for step_blk in reversed(chain):
                        defs[step_blk] = val
                    break
                if cur not in sealed_blocks:
                    target = new_ver(var_name)
                    phi = _PhiRec(var=var_name, block=cur, target=target)
                    phi_by_target[(var_name, target)] = phi
                    all_phis.append(phi)
                    incomplete_phis[cur][var_name] = phi
                    defs[cur] = target
                    for step_blk in reversed(chain):
                        defs[step_blk] = target
                    break
                preds = cur.preds
                if not preds:
                    val = entry_value_for[var_name]
                    defs[cur] = val
                    for step_blk in reversed(chain):
                        defs[step_blk] = val
                    break
                if len(preds) == 1:
                    chain.append(cur)
                    visited_chain.add(cur)
                    nxt = preds[0]
                    if nxt in visited_chain:
                        val = entry_value_for[var_name]
                        for step_blk in reversed(chain):
                            defs[step_blk] = val
                        break
                    cur = nxt
                    continue
                target = new_ver(var_name)
                phi = _PhiRec(var=var_name, block=cur, target=target)
                phi_by_target[(var_name, target)] = phi
                all_phis.append(phi)
                defs[cur] = target
                if chain:
                    stack.append(("chain_fill", chain, cur))
                stack.append(("finish_phi", phi))
                for pred in reversed(preds):
                    if pred not in defs:
                        stack.append(("resolve", pred))
                break

    def read_variable(var_name: str, blk: _SSABlock) -> int:
        defs = current_def[var_name]
        ver = defs.get(blk)
        if ver is not None:
            return ver
        _run_var_stack(var_name, [("resolve", blk)])
        return defs[blk]

    def seal_block(blk: _SSABlock) -> None:
        if blk in sealed_blocks:
            return
        pending = incomplete_phis.pop(blk, None)
        sealed_blocks.add(blk)
        if pending:
            for var_name, phi in pending.items():
                defs = current_def[var_name]
                frames: List[Tuple] = [("finish_phi", phi)]
                for pred in reversed(phi.block.preds):
                    if pred not in defs:
                        frames.append(("resolve", pred))
                _run_var_stack(var_name, frames)

    assign_counts: Dict[str, int] = defaultdict(int)
    for st in statements:
        for s_name in _statement_stores(st, scope, scope_manager):
            assign_counts[s_name] += 1
    local_shadowed: Set[str] = set(assign_counts) | set(func_arg_names)
    if isinstance(scope, IRFunc):
        local_shadowed |= set(scope.get_nonlocal_vars())

    none_const_names: Set[str] = set()
    tuple_class_names: Dict[str, Tuple[str, ...]] = {}
    if not is_module and scope_manager is not None:
        parent = getattr(scope_manager, "father", {}).get(scope)
        while parent is not None and not isinstance(parent, IRModule):
            parent = getattr(scope_manager, "father", {}).get(parent)
        if isinstance(parent, IRModule):
            mod_nones, mod_tuples = _extract_module_const_info(parent, scope_manager)
            none_const_names.update(n for n in mod_nones if n not in local_shadowed)
            for t_name, elem_names in mod_tuples.items():
                if t_name in local_shadowed or any(en in local_shadowed for en in elem_names):
                    continue
                tuple_class_names[t_name] = elem_names

    for st in statements:
        if not isinstance(st, IRAssign):
            continue
        targets = st.get_lvals() if hasattr(st, "get_lvals") else getattr(st.stmt, "targets", ())
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        lhs = targets[0].id
        if assign_counts.get(lhs, 0) != 1:
            continue
        rval = st.get_rval()
        if isinstance(rval, ast.Constant) and rval.value is None:
            none_const_names.add(lhs)
        elif (
            isinstance(rval, ast.Tuple)
            and rval.elts
            and all(isinstance(e, ast.Name) for e in rval.elts)
        ):
            elem_names = tuple(e.id for e in rval.elts)
            if not any(assign_counts.get(en, 0) > 1 for en in elem_names):
                tuple_class_names[lhs] = elem_names

    def _is_none_expr(expr: ast.expr) -> bool:
        return (isinstance(expr, ast.Constant) and expr.value is None) or (
            isinstance(expr, ast.Name) and expr.id in none_const_names
        )

    def _merge_guard_maps(
        base_map: Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
        extra_map: Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
    ) -> Dict[
        Tuple[str, int],
        Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
    ]:
        merged = dict(base_map)
        for gk, (g_excl, g_types, g_call, g_neg) in extra_map.items():
            if gk in merged:
                p_excl, p_types, p_call, p_neg = merged[gk]
                merged_neg = p_neg + tuple(tv for tv in g_neg if tv not in p_neg)
                merged[gk] = (
                    p_excl or g_excl,
                    g_types if g_types else p_types,
                    p_call or g_call,
                    merged_neg,
                )
            else:
                merged[gk] = (g_excl, g_types, g_call, g_neg)
        return merged

    def _extract_edge_branch_guards(
        blk: _SSABlock,
    ) -> Tuple[
        Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
        Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
        Optional[str],
    ]:
        if (
            blk.branch_stmt is None
            or blk.branch_true is None
            or blk.branch_false is None
            or blk.branch_true is blk.branch_false
        ):
            return {}, {}, None
        test_expr = getattr(blk.branch_stmt, "test", None)
        if not isinstance(test_expr, ast.Name):
            return {}, {}, None
        cond_name = test_expr.id

        def _guard_entry(
            var_name: str,
            search_blk: _SSABlock,
            excl_none: bool,
            cls_names: Tuple[str, ...],
            req_callable: bool = False,
            stmt_idx: Optional[int] = None,
            neg_cls_names: Tuple[str, ...] = (),
        ) -> Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ]:
            if var_name not in eligible_vars:
                return {}
            reads_at_stmt = raw_stmt_reads.get(stmt_idx, {}) if stmt_idx is not None else {}
            raw_ver = (
                reads_at_stmt[var_name]
                if var_name in reads_at_stmt
                else read_variable(var_name, search_blk)
            )
            var_ver = resolve_ver(var_name, raw_ver)
            if var_ver == UNDEF:
                return {}

            def _resolve_cls_vers(names: Tuple[str, ...]) -> Optional[Tuple[Tuple[str, int], ...]]:
                vers: List[Tuple[str, int]] = []
                for cn in names:
                    if cn in eligible_vars:
                        raw_tv = (
                            reads_at_stmt[cn]
                            if cn in reads_at_stmt
                            else read_variable(cn, search_blk)
                        )
                        tv = resolve_ver(cn, raw_tv)
                        if tv == UNDEF:
                            return None
                        vers.append((cn, tv))
                    else:
                        vers.append((cn, ENTRY_VER))
                return tuple(vers)

            type_vers = _resolve_cls_vers(cls_names)
            neg_type_vers = _resolve_cls_vers(neg_cls_names)
            if type_vers is None or neg_type_vers is None:
                return {}
            return {(var_name, var_ver): (excl_none, type_vers, req_callable, neg_type_vers)}

        def _guards_from_var(
            var_sym: str,
            search_blk: _SSABlock,
            depth: int = 0,
            before_pos: Optional[int] = None,
        ) -> Tuple[
            Dict[
                Tuple[str, int],
                Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
            ],
            Dict[
                Tuple[str, int],
                Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
            ],
        ]:
            if depth > 4:
                return {}, {}
            def_stmt: Optional[IRStatement] = None
            def_idx: Optional[int] = None
            def_pos: Optional[int] = None
            if before_pos is not None:
                stmts_slice = search_blk.stmts[:before_pos]
            elif search_blk is blk:
                stmts_slice = search_blk.stmts[:-1]
            else:
                stmts_slice = search_blk.stmts
            for pos in range(len(stmts_slice) - 1, -1, -1):
                idx_s, cand = stmts_slice[pos]
                if var_sym in raw_rpo_stmts_stores.get(idx_s, ()):
                    def_stmt = cand
                    def_idx = idx_s
                    def_pos = pos
                    break

            if def_stmt is None:
                # Handle short-circuit ``and`` join blocks where one pred failed on var_sym.
                if (
                    search_blk is blk
                    and before_pos is None
                    and len(blk.preds) > 1
                    and all(p in processed_blocks for p in blk.preds)
                ):
                    non_false_preds = [
                        p for p in blk.preds if var_sym not in edge_false_vars.get((p, blk), ())
                    ]
                    if len(non_false_preds) == 1:
                        pred = non_false_preds[0]
                        pred_t, _ = _guards_from_var(var_sym, pred, depth + 1)
                        # Only keep predicates from block_guards[pred] (plus pred edge)
                        # since blk's active_guards already dropped them at merge.
                        inherited = dict(block_guards.get(pred, {}))
                        if (pred, blk) in edge_guards:
                            inherited = _merge_guard_maps(inherited, edge_guards[(pred, blk)])
                        return _merge_guard_maps(inherited, pred_t), {}
                branch_idx = (
                    search_blk.stmts[-1][0]
                    if search_blk is blk and before_pos is None and search_blk.stmts
                    else None
                )
                return _guard_entry(var_sym, search_blk, True, (), stmt_idx=branch_idx), {}

            if isinstance(def_stmt, IRCopy):
                src_expr = def_stmt.get_rval() if hasattr(def_stmt, "get_rval") else None
                if isinstance(src_expr, ast.Name):
                    return _guards_from_var(src_expr.id, search_blk, depth + 1, before_pos=def_pos)
                return {}, {}

            if isinstance(def_stmt, IRAssign):
                rval = def_stmt.get_rval()
                if (
                    isinstance(rval, ast.Compare)
                    and len(rval.ops) == 1
                    and len(rval.comparators) == 1
                ):
                    op = rval.ops[0]
                    left, right = rval.left, rval.comparators[0]
                    target_name: Optional[str] = None
                    if isinstance(left, ast.Name) and _is_none_expr(right):
                        target_name = left.id
                    elif isinstance(right, ast.Name) and _is_none_expr(left):
                        target_name = right.id
                    if target_name is not None:
                        if isinstance(op, ast.IsNot):
                            return (
                                _guard_entry(target_name, search_blk, True, (), stmt_idx=def_idx),
                                {},
                            )
                        if isinstance(op, ast.Is):
                            return (
                                {},
                                _guard_entry(target_name, search_blk, True, (), stmt_idx=def_idx),
                            )
                elif isinstance(rval, ast.UnaryOp) and isinstance(rval.op, ast.Not):
                    if isinstance(rval.operand, ast.Name):
                        sub_t, sub_f = _guards_from_var(
                            rval.operand.id, search_blk, depth + 1, before_pos=def_pos
                        )
                        return sub_f, sub_t
            elif (
                isinstance(def_stmt, IRCall)
                and def_stmt.get_func_name() == "isinstance"
                and "isinstance" not in eligible_vars
            ):
                call_args = def_stmt.get_args()
                if len(call_args) == 2 and not call_args[0][1] and not call_args[1][1]:
                    var_name, cls_arg = call_args[0][0], call_args[1][0]
                    if not (var_name.startswith("<Constant: ") and var_name.endswith(">")):
                        if cls_arg in tuple_class_names:
                            cls_tuple = tuple_class_names[cls_arg]
                            return (
                                _guard_entry(
                                    var_name,
                                    search_blk,
                                    False,
                                    cls_tuple,
                                    stmt_idx=def_idx,
                                ),
                                _guard_entry(
                                    var_name,
                                    search_blk,
                                    False,
                                    (),
                                    stmt_idx=def_idx,
                                    neg_cls_names=cls_tuple,
                                ),
                            )
                        if cls_arg.isidentifier() and cls_arg not in none_const_names:
                            return (
                                _guard_entry(
                                    var_name,
                                    search_blk,
                                    False,
                                    (cls_arg,),
                                    stmt_idx=def_idx,
                                ),
                                _guard_entry(
                                    var_name,
                                    search_blk,
                                    False,
                                    (),
                                    stmt_idx=def_idx,
                                    neg_cls_names=(cls_arg,),
                                ),
                            )
            elif (
                isinstance(def_stmt, IRCall)
                and def_stmt.get_func_name() == "callable"
                and "callable" not in eligible_vars
            ):
                call_args = def_stmt.get_args()
                if len(call_args) == 1 and not call_args[0][1]:
                    var_name = call_args[0][0]
                    if not (var_name.startswith("<Constant: ") and var_name.endswith(">")):
                        return (
                            _guard_entry(
                                var_name,
                                search_blk,
                                True,
                                (),
                                req_callable=True,
                                stmt_idx=def_idx,
                            ),
                            {},
                        )
            return {}, {}

        t_map, f_map = _guards_from_var(cond_name, blk)
        return t_map, f_map, cond_name

    processed_blocks: Set[_SSABlock] = set()
    raw_stmt_reads: Dict[int, Dict[str, int]] = {}
    raw_stmt_writes: Dict[int, Dict[str, int]] = {}
    raw_guard_reads: Dict[
        Tuple[int, str],
        Tuple[
            int,
            bool,
            Tuple[Tuple[str, int], ...],
            bool,
            Tuple[Tuple[str, int], ...],
            Optional[IRStatement],
        ],
    ] = {}
    raw_module_escapes: List[Tuple[str, int, IRStatement]] = []
    block_guards: Dict[
        _SSABlock,
        Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
    ] = {}
    edge_guards: Dict[
        Tuple[_SSABlock, _SSABlock],
        Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ],
    ] = {}
    edge_false_vars: Dict[Tuple[_SSABlock, _SSABlock], Set[str]] = defaultdict(set)

    def _irfunc_reads_scope_on_def(func_stmt: IRFunc) -> bool:
        if func_stmt.decorator_list:
            return True
        args = getattr(func_stmt, "args", None)
        if args is not None and (
            any(d is not None for d in getattr(args, "defaults", ()) or ())
            or any(d is not None for d in getattr(args, "kw_defaults", ()) or ())
        ):
            return True
        if getattr(getattr(func_stmt, "stmt", None), "type_params", ()):
            return True
        return False

    for blk in rpo_blocks:
        if all(p in processed_blocks for p in blk.preds):
            seal_block(blk)
        active_guards: Dict[
            Tuple[str, int],
            Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
        ] = {}
        if blk.preds and all(p in processed_blocks for p in blk.preds):
            incoming_maps: List[
                Dict[
                    Tuple[str, int],
                    Tuple[bool, Tuple[Tuple[str, int], ...], bool, Tuple[Tuple[str, int], ...]],
                ]
            ] = []
            for p in blk.preds:
                merged = _merge_guard_maps(block_guards.get(p, {}), edge_guards.get((p, blk), {}))
                incoming_maps.append(merged)
            if len(incoming_maps) == 1:
                active_guards = incoming_maps[0]
            elif incoming_maps:
                common_keys = set(incoming_maps[0]).intersection(*incoming_maps[1:])
                for gk in common_keys:
                    c_excl = all(m[gk][0] for m in incoming_maps)
                    first_types = incoming_maps[0][gk][1]
                    c_types = (
                        first_types
                        if all(m[gk][1] == first_types for m in incoming_maps[1:])
                        else ()
                    )
                    c_call = all(m[gk][2] for m in incoming_maps)
                    c_neg = tuple(
                        tv
                        for tv in incoming_maps[0][gk][3]
                        if all(tv in m[gk][3] for m in incoming_maps[1:])
                    )
                    if c_excl or c_types or c_call or c_neg:
                        active_guards[gk] = (c_excl, c_types, c_call, c_neg)
        block_guards[blk] = active_guards

        for stmt_idx, stmt in blk.stmts:
            reads_here: Dict[str, int] = {}
            for load_name in raw_rpo_stmts_loads[stmt_idx]:
                if load_name in eligible_vars:
                    read_ver = read_variable(load_name, blk)
                    reads_here[load_name] = read_ver
                    r_ver = resolve_ver(load_name, read_ver)
                    g_fact = active_guards.get((load_name, r_ver))
                    if g_fact is not None:
                        raw_guard_reads[(stmt_idx, load_name)] = (
                            read_ver,
                            g_fact[0],
                            g_fact[1],
                            g_fact[2],
                            g_fact[3],
                            stmt,
                        )
            if reads_here:
                raw_stmt_reads[stmt_idx] = reads_here

            if is_module:
                if isinstance(stmt, IRImport):
                    for g_name, g_kind in eligible_vars.items():
                        if g_kind is VariableKind.GLOBAL:
                            g_ver = read_variable(g_name, blk)
                            raw_module_escapes.append((g_name, g_ver, stmt))
                elif (
                    isinstance(
                        stmt,
                        (
                            IRCall,
                            IRClass,
                            IRLoadAttr,
                            IRStoreAttr,
                            IRLoadSubscr,
                            IRStoreSubscr,
                            JumpIfTrue,
                            JumpIfFalse,
                            IRYield,
                            IRAwait,
                            IRRaise,
                            IRDel,
                        ),
                    )
                    or (isinstance(stmt, IRFunc) and _irfunc_reads_scope_on_def(stmt))
                    or (
                        isinstance(stmt, IRAssign)
                        and isinstance(
                            stmt.get_rval(),
                            (
                                ast.Attribute,
                                ast.Subscript,
                                ast.BinOp,
                                ast.UnaryOp,
                                ast.Compare,
                                ast.JoinedStr,
                            ),
                        )
                    )
                ):
                    for g_name in globals_read_by_subscopes:
                        if eligible_vars.get(g_name) is VariableKind.GLOBAL:
                            g_ver = read_variable(g_name, blk)
                            raw_module_escapes.append((g_name, g_ver, stmt))

            stores = raw_rpo_stmts_stores[stmt_idx]
            writes_here: Dict[str, int] = {}
            for store_name in sorted(stores):
                if store_name in eligible_vars:
                    v = new_ver(store_name)
                    write_variable(store_name, blk, v)
                    writes_here[store_name] = v
                    def_stmt_of[(store_name, v)] = stmt
                    written_versions[store_name].add(v)
            if writes_here:
                raw_stmt_writes[stmt_idx] = writes_here

        if blk.branch_true is not None and blk.branch_false is not None:
            t_guard, f_guard, cond_sym = _extract_edge_branch_guards(blk)
            if t_guard:
                edge_guards[(blk, blk.branch_true)] = t_guard
            if f_guard:
                edge_guards[(blk, blk.branch_false)] = f_guard
            if cond_sym is not None:
                edge_false_vars[(blk, blk.branch_false)].add(cond_sym)
        processed_blocks.add(blk)

    for blk in rpo_blocks:
        if blk not in sealed_blocks:
            seal_block(blk)

    # Record live versions at module exit blocks for globals only.
    raw_exit_versions: Dict[str, Set[int]] = defaultdict(set)
    if is_module:
        exit_global_vars = tuple(
            var_name for var_name, kind in eligible_vars.items() if kind is VariableKind.GLOBAL
        )
        for blk in rpo_blocks:
            if not blk.is_exit:
                continue
            for var_name in exit_global_vars:
                raw_exit_versions[var_name].add(read_variable(var_name, blk))

    # Build final non-dead Phis, resolving all aliases.
    live_phis: List[_PhiRec] = []
    block_site: Dict[_SSABlock, Optional[IRStatement]] = {}
    for blk in rpo_blocks:
        site = next((s for _, s in blk.stmts if not isinstance(s, (Label, IRPass))), None)
        block_site[blk] = site

    for phi in all_phis:
        if phi.dead:
            continue
        var_name = phi.var
        target = resolve_ver(var_name, phi.target)
        if target != phi.target or target == UNDEF:
            continue
        live_phis.append(phi)
        phi_written_versions[var_name].add(target)

    # Decide which variables collapse cleanly back to single unversioned binding.
    # For each variable, compute every version observed anywhere in resolved uses/defs.
    observed_versions: Dict[str, Set[int]] = defaultdict(set)
    for stmt_idx, reads in raw_stmt_reads.items():
        for name, ver in reads.items():
            observed_versions[name].add(resolve_ver(name, ver))
    for stmt_idx, writes in raw_stmt_writes.items():
        for name, ver in writes.items():
            observed_versions[name].add(resolve_ver(name, ver))
    for phi in live_phis:
        observed_versions[phi.var].add(phi.target)
        for op in phi.operands:
            observed_versions[phi.var].add(resolve_ver(phi.var, op))
    for name, vers in raw_exit_versions.items():
        for ver in vers:
            observed_versions[name].add(resolve_ver(name, ver))
    for name, ver, _ in raw_module_escapes:
        observed_versions[name].add(resolve_ver(name, ver))

    collapse_to_unversioned: Dict[str, bool] = {}
    for name in eligible_vars:
        if name in func_arg_names:
            collapse_to_unversioned[name] = not written_versions.get(name)
            continue
        obs = observed_versions.get(name, set())
        real_obs = {v for v in obs if v > 0}
        has_undef = UNDEF in obs or ENTRY_VER in obs
        collapse_to_unversioned[name] = (
            not has_undef and not phi_written_versions.get(name) and len(real_obs) <= 1
        )

    def make_ssa_var(var_name: str, resolved_ver: int) -> Variable:
        kind = eligible_vars[var_name]
        if resolved_ver in (UNDEF, ENTRY_VER):
            return variable_factory.make_variable(var_name, kind, ssa_version=None)
        if collapse_to_unversioned.get(var_name):
            return variable_factory.make_variable(var_name, kind, ssa_version=None)
        return variable_factory.make_variable(var_name, kind, ssa_version=resolved_ver)

    stmt_reads: Dict[int, Dict[str, Variable]] = {}
    for stmt_idx, reads in raw_stmt_reads.items():
        stmt_reads[stmt_idx] = {
            name: make_ssa_var(name, resolve_ver(name, ver)) for name, ver in reads.items()
        }

    guard_copies_list: List[
        Tuple[
            Variable,
            Variable,
            bool,
            Tuple[Variable, ...],
            bool,
            Tuple[Variable, ...],
            Optional[IRStatement],
        ]
    ] = []
    guard_var_cache: Dict[
        Tuple[Variable, bool, Tuple[Variable, ...], bool, Tuple[Variable, ...]], Variable
    ] = {}

    def _resolve_guard_type_vars(
        type_vers: Tuple[Tuple[str, int], ...],
    ) -> Tuple[Tuple[Variable, ...], bool]:
        resolved: List[Variable] = []
        for t_name, t_ver in type_vers:
            if t_name in eligible_vars:
                rtv = resolve_ver(t_name, t_ver)
                if rtv == UNDEF:
                    return (), False
                resolved.append(make_ssa_var(t_name, rtv))
            else:
                resolved.append(variable_factory.make_variable(t_name, resolve_kind(t_name)))
        return tuple(resolved), True

    for (stmt_idx, name), (
        raw_ver,
        excl_none,
        type_vers,
        req_callable,
        neg_type_vers,
        site,
    ) in raw_guard_reads.items():
        ver = resolve_ver(name, raw_ver)
        if ver == UNDEF:
            continue
        src_var = make_ssa_var(name, ver)
        type_tuple, valid_types = _resolve_guard_type_vars(type_vers)
        if not valid_types:
            type_tuple = ()
        excl_type_tuple, valid_excl = _resolve_guard_type_vars(neg_type_vers)
        if not valid_excl:
            excl_type_tuple = ()
        if not excl_none and not type_tuple and not req_callable and not excl_type_tuple:
            continue
        cache_key = (src_var, excl_none, type_tuple, req_callable, excl_type_tuple)
        tgt_var = guard_var_cache.get(cache_key)
        if tgt_var is None:
            tgt_var = variable_factory.make_variable(
                f"$guard@{name}@{len(guard_var_cache)}",
                eligible_vars[name],
                ssa_version=None,
            )
            guard_var_cache[cache_key] = tgt_var
            guard_copies_list.append(
                (src_var, tgt_var, excl_none, type_tuple, req_callable, excl_type_tuple, site)
            )
        if stmt_idx in stmt_reads and name in stmt_reads[stmt_idx]:
            stmt_reads[stmt_idx][name] = tgt_var

    stmt_writes: Dict[int, Dict[str, Variable]] = {}
    for stmt_idx, writes in raw_stmt_writes.items():
        stmt_writes[stmt_idx] = {
            name: make_ssa_var(name, resolve_ver(name, ver)) for name, ver in writes.items()
        }

    phi_copies_list: List[Tuple[Variable, Variable, Optional[IRStatement]]] = []
    seen_phi_edges: Set[Tuple[Variable, Variable]] = set()
    phi_def_site: Dict[Tuple[str, int], Optional[IRStatement]] = {}
    for phi in live_phis:
        var_name = phi.var
        if collapse_to_unversioned.get(var_name):
            continue
        tgt_var = make_ssa_var(var_name, phi.target)
        site = block_site.get(phi.block)
        first_real_site = site
        for raw_op in phi.operands:
            op = resolve_ver(var_name, raw_op)
            if op == UNDEF or op == phi.target:
                continue
            src_var = make_ssa_var(var_name, op)
            if first_real_site is None:
                first_real_site = def_stmt_of.get((var_name, op)) or phi_def_site.get(
                    (var_name, op)
                )
            edge_key = (src_var, tgt_var)
            if src_var != tgt_var and edge_key not in seen_phi_edges:
                seen_phi_edges.add(edge_key)
                phi_copies_list.append(
                    (
                        src_var,
                        tgt_var,
                        def_stmt_of.get((var_name, op)) or site,
                    )
                )
        if first_real_site is not None:
            phi_def_site[(var_name, phi.target)] = first_real_site

    module_publish_list: List[Tuple[Variable, Variable, Optional[IRStatement]]] = []
    seen_pub_edges: Set[Tuple[Variable, Variable]] = set()
    live_variables: Dict[str, FrozenSet[Variable]] = {}

    if is_module:
        for name, kind in eligible_vars.items():
            if collapse_to_unversioned.get(name):
                continue
            canon = variable_factory.make_variable(name, kind, ssa_version=None)
            live_variables[name] = frozenset((canon,))
            for raw_ver in raw_exit_versions.get(name, ()):
                ver = resolve_ver(name, raw_ver)
                if ver <= 0:
                    continue
                src_var = make_ssa_var(name, ver)
                if src_var != canon and (src_var, canon) not in seen_pub_edges:
                    seen_pub_edges.add((src_var, canon))
                    site = def_stmt_of.get((name, ver)) or phi_def_site.get((name, ver))
                    module_publish_list.append((src_var, canon, site))
        for g_name, g_ver_raw, esc_stmt in raw_module_escapes:
            if collapse_to_unversioned.get(g_name):
                continue
            ver = resolve_ver(g_name, g_ver_raw)
            if ver <= 0:
                continue
            canon = variable_factory.make_variable(g_name, eligible_vars[g_name], ssa_version=None)
            src_var = make_ssa_var(g_name, ver)
            if src_var != canon and (src_var, canon) not in seen_pub_edges:
                seen_pub_edges.add((src_var, canon))
                site = def_stmt_of.get((g_name, ver)) or phi_def_site.get((g_name, ver)) or esc_stmt
                module_publish_list.append((src_var, canon, site))
    else:
        for name in eligible_vars:
            if collapse_to_unversioned.get(name):
                continue
            live_set: Set[Variable] = set()
            for raw_ver in raw_exit_versions.get(name, ()):
                ver = resolve_ver(name, raw_ver)
                if ver == UNDEF:
                    continue
                live_set.add(make_ssa_var(name, ver))
            if live_set:
                live_variables[name] = frozenset(live_set)

    seen_stmt_indices: Set[int] = set()
    reachable_stmts: List[Tuple[int, IRStatement]] = []
    for blk in rpo_blocks:
        for idx, stmt in blk.stmts:
            if idx not in seen_stmt_indices:
                seen_stmt_indices.add(idx)
                reachable_stmts.append((idx, stmt))

    return SSAScopePlan(
        scope=scope,
        is_module=is_module,
        eligible_vars=eligible_vars,
        reachable_stmts=tuple(reachable_stmts),
        stmt_reads=stmt_reads,
        stmt_writes=stmt_writes,
        phi_copies=tuple(phi_copies_list),
        module_publish_copies=tuple(module_publish_list),
        live_variables=live_variables,
        guard_copies=tuple(guard_copies_list),
    )
