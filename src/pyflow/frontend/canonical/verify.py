"""Structural verifier for canonical lowered PyFlow k-CFA IR."""

from __future__ import annotations

from dataclasses import fields
from typing import List

from pyflow.ir.canonical import (
    Annotate,
    BlockId,
    IRScopeGraph,
    Phi,
    Reg,
    StorageKind,
    verify_scope_graph,
)

__all__ = ["assert_canonical_ir", "verify_canonical_ir"]


def _check_dominance_and_ssa(graph: IRScopeGraph) -> List[str]:
    """Verify SSA dominance: all blocks are reachable and defs dominate uses (excluding Phi)."""
    if graph.deferred:
        return []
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
    graph: IRScopeGraph,
    *,
    scope_manager=None,
    scope_label: str = "<module>",
    recursive: bool = True,
) -> List[str]:
    """Return structural and SSA dominance violations for canonical ``IRScopeGraph``."""
    del scope_manager, scope_label
    if not isinstance(graph, IRScopeGraph):
        raise TypeError(f"Expected IRScopeGraph, got {type(graph).__name__}")
    violations = list(verify_scope_graph(graph, recursive=recursive))
    stack = [graph]
    while stack:
        cur = stack.pop()
        violations.extend(_check_dominance_and_ssa(cur))
        if recursive:
            stack.extend(cur.subscopes)
    return violations


def assert_canonical_ir(
    graph: IRScopeGraph,
    *,
    scope_manager=None,
    scope_label: str = "<module>",
    recursive: bool = True,
) -> None:
    """Assert that lowered ``IRScopeGraph`` satisfies canonical invariants."""
    violations = verify_canonical_ir(
        graph,
        scope_manager=scope_manager,
        scope_label=scope_label,
        recursive=recursive,
    )
    if violations:
        raise AssertionError("Canonical IR verification failed:\n" + "\n".join(violations[:10]))
