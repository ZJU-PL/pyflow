"""Structural verifier for canonical lowered PyFlow k-CFA IR."""

from __future__ import annotations

import ast
from typing import Iterable, List, Optional, Union

from pyflow.analysis.alias.kcfa.ir.canonical import (
    BlockId,
    IRScopeGraph,
    verify_scope_graph,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    AbstractIRAssign,
    IRAnno,
    IRAssign,
    IRAwait,
    IRCall,
    IRClass,
    IRCopy,
    IRDel,
    IRFunc,
    IRLoadAttr,
    IRLoadSubscr,
    IRModule,
    IRRaise,
    IRReturn,
    IRScope,
    IRStatement,
    IRStoreAttr,
    IRStoreSubscr,
    IRYield,
    JumpIfFalse,
    JumpIfTrue,
)

__all__ = ["assert_canonical_ir", "verify_canonical_ir"]


def _is_atom_expr(node: Optional[ast.AST]) -> bool:
    return isinstance(node, ast.Name)


def _is_atom_or_none(node: Optional[ast.AST]) -> bool:
    return node is None or isinstance(node, ast.Name)


def _is_slice_or_atom(node: Optional[ast.AST]) -> bool:
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Slice):
        return (
            _is_atom_or_none(node.lower)
            and _is_atom_or_none(node.upper)
            and _is_atom_or_none(node.step)
        )
    return False


def _is_list_elt_atom(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return True
    return isinstance(node, ast.Starred) and isinstance(node.value, ast.Name)


def _is_flat_formatted_value(node: ast.AST) -> bool:
    if not isinstance(node, ast.FormattedValue):
        return False
    if not _is_atom_expr(node.value):
        return False
    spec = node.format_spec
    if spec is None:
        return True
    if isinstance(spec, ast.Name):
        return True
    if isinstance(spec, ast.JoinedStr):
        return all(_is_flat_formatted_value(v) for v in spec.values)
    return False


def _is_flat_assign_rhs(rval: Optional[ast.AST]) -> bool:
    if rval is None:
        return True
    if isinstance(rval, (ast.Name, ast.Constant)):
        return True
    if isinstance(rval, ast.Lambda):
        return isinstance(rval.body, ast.Name)
    if isinstance(rval, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_list_elt_atom(elt) for elt in rval.elts)
    if isinstance(rval, ast.Dict):
        return all(_is_atom_or_none(k) and _is_atom_expr(v) for k, v in zip(rval.keys, rval.values))
    if isinstance(rval, ast.Slice):
        return _is_slice_or_atom(rval)
    if isinstance(rval, ast.BinOp):
        return _is_atom_expr(rval.left) and _is_atom_expr(rval.right)
    if isinstance(rval, ast.UnaryOp):
        return _is_atom_expr(rval.operand)
    if isinstance(rval, ast.BoolOp):
        return all(_is_atom_expr(val) for val in rval.values)
    if isinstance(rval, ast.Compare):
        return _is_atom_expr(rval.left) and all(_is_atom_expr(c) for c in rval.comparators)
    if isinstance(rval, ast.JoinedStr):
        return all(
            isinstance(v, (ast.Name, ast.Constant)) or _is_flat_formatted_value(v)
            for v in rval.values
        )
    if isinstance(rval, ast.FormattedValue):
        return _is_flat_formatted_value(rval)
    return False


def _is_flat_jump_test(test: Optional[ast.AST]) -> bool:
    while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test = test.operand
    if isinstance(test, (ast.Name, ast.Constant)):
        return True
    if isinstance(test, ast.Compare):
        return _is_atom_expr(test.left) and all(_is_atom_expr(c) for c in test.comparators)
    if isinstance(test, ast.BinOp):
        return _is_atom_expr(test.left) and _is_atom_expr(test.right)
    return False


def _verify_stmt(stmt: IRStatement, scope_label: str, violations: List[str]) -> None:
    if isinstance(stmt, IRCopy):
        if not isinstance(stmt.get_lval(), ast.Name) or not isinstance(stmt.get_rval(), ast.Name):
            violations.append(f"{scope_label}: non-atomic IRCopy {stmt}")
    elif isinstance(stmt, IRLoadAttr):
        if not isinstance(stmt.get_lval(), ast.Name) or not isinstance(stmt.get_obj(), ast.Name):
            violations.append(f"{scope_label}: non-atomic IRLoadAttr {stmt}")
    elif isinstance(stmt, IRStoreAttr):
        if not isinstance(stmt.get_obj(), ast.Name) or not isinstance(stmt.get_rval(), ast.Name):
            violations.append(f"{scope_label}: non-atomic IRStoreAttr {stmt}")
    elif isinstance(stmt, IRLoadSubscr):
        if (
            not isinstance(stmt.get_lval(), ast.Name)
            or not isinstance(stmt.get_obj(), ast.Name)
            or not _is_slice_or_atom(stmt.get_slice())
        ):
            violations.append(f"{scope_label}: non-atomic IRLoadSubscr {stmt}")
    elif isinstance(stmt, IRStoreSubscr):
        if (
            not isinstance(stmt.get_obj(), ast.Name)
            or not isinstance(stmt.get_rval(), ast.Name)
            or not _is_slice_or_atom(stmt.get_slice())
        ):
            violations.append(f"{scope_label}: non-atomic IRStoreSubscr {stmt}")
    elif isinstance(stmt, IRAssign):
        if not isinstance(stmt.get_lval(), ast.Name) or not _is_flat_assign_rhs(stmt.get_rval()):
            violations.append(
                f"{scope_label}: non-canonical IRAssign {stmt.get_lval()} = {ast.dump(stmt.get_rval())}"
            )
    elif isinstance(stmt, IRCall):
        ast_node = stmt.get_ast()
        if isinstance(ast_node, ast.Assign):
            if len(ast_node.targets) != 1 or not isinstance(ast_node.targets[0], ast.Name):
                violations.append(f"{scope_label}: non-atomic IRCall target {stmt}")
            call_node = ast_node.value
        elif isinstance(ast_node, ast.Expr):
            call_node = ast_node.value
        else:
            call_node = None
        if not isinstance(call_node, ast.Call):
            violations.append(f"{scope_label}: malformed IRCall AST {stmt}")
        else:
            if not isinstance(call_node.func, ast.Name):
                violations.append(
                    f"{scope_label}: non-atomic callee in IRCall {ast.dump(call_node.func)}"
                )
            for arg in call_node.args:
                if not (_is_list_elt_atom(arg) or isinstance(arg, ast.Constant)):
                    violations.append(
                        f"{scope_label}: non-atomic call arg {ast.dump(arg)} in {stmt}"
                    )
            for kw in call_node.keywords:
                if not (_is_atom_expr(kw.value) or isinstance(kw.value, ast.Constant)):
                    violations.append(
                        f"{scope_label}: non-atomic call kwarg {ast.dump(kw.value)} in {stmt}"
                    )
    elif isinstance(stmt, IRReturn):
        val = stmt.stmt.value if hasattr(stmt, "stmt") else None
        if not _is_atom_or_none(val):
            violations.append(f"{scope_label}: non-atomic IRReturn {ast.dump(val)}")
    elif isinstance(stmt, IRAwait):
        if not _is_atom_or_none(stmt.get_target()) or not _is_atom_expr(stmt.get_value()):
            violations.append(f"{scope_label}: non-atomic IRAwait {stmt}")
    elif isinstance(stmt, IRYield):
        if not _is_atom_or_none(stmt.target) or not _is_atom_or_none(stmt.value):
            violations.append(f"{scope_label}: non-atomic IRYield {stmt}")
    elif isinstance(stmt, IRRaise):
        if not _is_atom_or_none(stmt.exc) or not _is_atom_or_none(stmt.cause):
            violations.append(f"{scope_label}: non-atomic IRRaise {stmt}")
    elif isinstance(stmt, IRDel):
        val = stmt.value
        ok = (
            isinstance(val, ast.Name)
            or (isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name))
            or (
                isinstance(val, ast.Subscript)
                and isinstance(val.value, ast.Name)
                and isinstance(val.slice, ast.Name)
            )
        )
        if not ok:
            violations.append(f"{scope_label}: non-atomic IRDel {ast.dump(val)}")
    elif isinstance(stmt, (JumpIfTrue, JumpIfFalse)):
        if not _is_flat_jump_test(stmt.test):
            violations.append(f"{scope_label}: non-canonical branch test {ast.dump(stmt.test)}")
    elif isinstance(stmt, IRAnno):
        node = stmt.stmt
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            violations.append(f"{scope_label}: IRAnno retains unlowered value {ast.dump(node)}")


def _check_dominance_and_ssa(graph: IRScopeGraph) -> List[str]:
    """Verify SSA dominance: all blocks are reachable and defs dominate uses (excluding Phi)."""
    violations: List[str] = []
    label = graph.qualname
    bmap = graph.block_map()
    all_ids = set(bmap)
    preds = graph.predecessors()

    # Compute dominators via standard iterative dataflow on reachable blocks.
    doms: dict[BlockId, set[BlockId]] = {graph.entry_block: {graph.entry_block}}
    for bid in all_ids:
        if bid != graph.entry_block:
            doms[bid] = set(all_ids)
    changed = True
    while changed:
        changed = False
        for bid in sorted(all_ids):
            if bid == graph.entry_block:
                continue
            p_ids = [p for p in preds.get(bid, ()) if p in doms]
            if not p_ids:
                new_dom = {bid}
            else:
                new_dom = set.intersection(*(doms[p] for p in p_ids)) | {bid}
            if new_dom != doms[bid]:
                doms[bid] = new_dom
                changed = True

    from dataclasses import fields
    from pyflow.analysis.alias.kcfa.ir.canonical import Annotate, Phi, Reg, StorageKind

    def_block: dict[tuple[str, int], BlockId] = {}
    for blk in graph.blocks:
        for ins in blk.instrs:
            tgt = None if isinstance(ins, Annotate) else getattr(ins, "target", None)
            if (
                isinstance(tgt, Reg)
                and tgt.storage is StorageKind.LOCAL_SSA
                and tgt.version is not None
            ):
                if tgt.version > 0:
                    def_block[(tgt.name, tgt.version)] = blk.block_id

    for blk in graph.blocks:
        blk_doms = doms.get(blk.block_id, set())
        seen_in_block: set[tuple[str, int]] = set()
        for ins in blk.instrs:
            if not isinstance(ins, Phi):
                for f in fields(ins):
                    if f.name == "target" and not isinstance(ins, Annotate):
                        continue
                    val = getattr(ins, f.name)
                    stack = [val]
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, Reg):
                            if (
                                cur.storage is StorageKind.LOCAL_SSA
                                and cur.version is not None
                                and cur.version > 0
                            ):
                                dblk = def_block.get((cur.name, cur.version))
                                if dblk is None:
                                    violations.append(
                                        f"{label}: B{blk.block_id} uses undefined SSA reg {cur}"
                                    )
                                elif dblk != blk.block_id and dblk not in blk_doms:
                                    violations.append(
                                        f"{label}: def B{dblk} of {cur} does not dominate use in B{blk.block_id}"
                                    )
                                elif (
                                    dblk == blk.block_id
                                    and (cur.name, cur.version) not in seen_in_block
                                ):
                                    violations.append(
                                        f"{label}: B{blk.block_id} uses {cur} before definition"
                                    )
                        elif isinstance(cur, tuple):
                            stack.extend(cur)
            tgt = None if isinstance(ins, Annotate) else getattr(ins, "target", None)
            if (
                isinstance(tgt, Reg)
                and tgt.storage is StorageKind.LOCAL_SSA
                and tgt.version is not None
            ):
                if tgt.version > 0:
                    seen_in_block.add((tgt.name, tgt.version))
    return violations


def verify_canonical_ir(
    statements: Union[IRScopeGraph, Iterable[IRStatement]],
    *,
    scope_manager=None,
    scope_label: str = "<module>",
    recursive: bool = True,
) -> List[str]:
    """Return structural violations for canonical IRScopeGraphs or lowered IR statements."""
    if isinstance(statements, IRScopeGraph):
        violations = list(verify_scope_graph(statements, recursive=recursive))
        stack = [statements]
        while stack:
            cur = stack.pop()
            violations.extend(_check_dominance_and_ssa(cur))
            if recursive:
                stack.extend(cur.subscopes)
        return violations

    violations = []
    for stmt in statements:
        if isinstance(stmt, (IRModule, IRFunc, IRClass)):
            if recursive and scope_manager is not None:
                sub_ir = scope_manager.get_ir(stmt, "ir") or ()
                sub_label = getattr(stmt, "get_qualname", lambda: repr(stmt))()
                violations.extend(
                    verify_canonical_ir(
                        sub_ir,
                        scope_manager=scope_manager,
                        scope_label=sub_label,
                        recursive=True,
                    )
                )
            continue
        _verify_stmt(stmt, scope_label, violations)
    return violations


def assert_canonical_ir(
    statements: Union[IRScopeGraph, Iterable[IRStatement]],
    *,
    scope_manager=None,
    scope_label: str = "<module>",
    recursive: bool = True,
) -> None:
    """Assert that lowered IR satisfies canonical IRScopeGraph or three-address invariants."""
    violations = verify_canonical_ir(
        statements,
        scope_manager=scope_manager,
        scope_label=scope_label,
        recursive=recursive,
    )
    if violations:
        raise AssertionError("Canonical IR verification failed:\n" + "\n".join(violations[:10]))
