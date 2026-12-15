"""Lightweight call graph analysis lowered from canonical ``IRScopeGraph``."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Set, Tuple

from pyflow.frontend.canonical.lower import lower_module_to_graph
from pyflow.frontend.resolution import ProjectContext, infer_regular_package_root
from pyflow.frontend.source import read_python_source
from pyflow.ir.canonical import (
    Call,
    Copy,
    GuardNarrow,
    IRScopeGraph,
    LoadAttr,
    MakeClass,
    MakeFunc,
    Operand,
    Phi,
    Reg,
    StorageKind,
)
from pyflow.language.modules.workspace import parse_source_cached

from .callgraph import CallGraph

_TargetTag = Tuple[str, str]  # ("func", qual) | ("class", qual) | ("attr", name)


def extract_call_graph(source_code: str, module_name: str = "main") -> CallGraph:
    """Extract a lexical/canonical-IR call graph from ``source_code``."""
    graph = CallGraph()
    graph.add_node(module_name)

    try:
        tree = parse_source_cached(source_code, filename=f"<{module_name}>")
        module_graph = lower_module_to_graph(
            tree,
            qualname=module_name,
            name=module_name,
            filename=f"<{module_name}>",
            flow_sensitive_ssa=False,
            lazy_functions=False,
        )
    except (SyntaxError, ValueError, TypeError):
        return graph

    scopes = list(module_graph.iter_all_scopes())
    parent_of: Dict[str, str] = {}
    methods_by_name: Dict[str, Set[str]] = defaultdict(set)
    class_inits: Dict[str, str] = {}
    scope_by_qual: Dict[str, IRScopeGraph] = {}

    for scope in scopes:
        scope_by_qual[scope.qualname] = scope
        if scope.lexical.kind == "function":
            graph.add_node(scope.qualname)
        for sub in scope.subscopes:
            parent_of[sub.qualname] = scope.qualname
            if sub.lexical.kind == "function" and scope.lexical.kind == "class":
                methods_by_name[sub.name].add(sub.qualname)
                if sub.name == "__init__":
                    class_inits[scope.qualname] = sub.qualname

    reg_bindings: Dict[Tuple[str, Reg], Set[_TargetTag]] = defaultdict(set)
    slot_bindings: Dict[Tuple[str, str], Set[_TargetTag]] = defaultdict(set)

    def _lookup_operand(scope_qual: str, operand: Operand) -> Set[_TargetTag]:
        if not isinstance(operand, Reg):
            return set()
        direct = reg_bindings.get((scope_qual, operand))
        if direct:
            return direct
        if operand.storage is StorageKind.TEMPORARY:
            return set()
        if operand.storage is StorageKind.GLOBAL_SLOT:
            return slot_bindings.get((module_name, operand.name), set())
        cur: str | None = scope_qual
        while cur is not None:
            found = slot_bindings.get((cur, operand.name))
            if found:
                return found
            cur = parent_of.get(cur)
        return set()

    def _bind_reg(scope_qual: str, reg: Reg, targets: Set[_TargetTag]) -> bool:
        if not targets:
            return False
        changed = False
        reg_set = reg_bindings[(scope_qual, reg)]
        if not targets <= reg_set:
            reg_set.update(targets)
            changed = True
        if reg.storage is not StorageKind.TEMPORARY:
            slot_scope = module_name if reg.storage is StorageKind.GLOBAL_SLOT else scope_qual
            slot_set = slot_bindings[(slot_scope, reg.name)]
            if not targets <= slot_set:
                slot_set.update(targets)
                changed = True
        return changed

    changed = True
    while changed:
        changed = False
        for scope in scopes:
            sq = scope.qualname
            for blk in scope.blocks:
                for ins in blk.instrs:
                    if isinstance(ins, MakeFunc):
                        changed |= _bind_reg(sq, ins.target, {("func", ins.scope_qualname)})
                    elif isinstance(ins, MakeClass):
                        changed |= _bind_reg(sq, ins.target, {("class", ins.scope_qualname)})
                    elif isinstance(ins, (Copy, GuardNarrow)):
                        changed |= _bind_reg(sq, ins.target, _lookup_operand(sq, ins.src))
                    elif isinstance(ins, Phi):
                        joined: Set[_TargetTag] = set()
                        for _bid, op in ins.incoming:
                            joined.update(_lookup_operand(sq, op))
                        changed |= _bind_reg(sq, ins.target, joined)
                    elif isinstance(ins, LoadAttr):
                        changed |= _bind_reg(sq, ins.target, {("attr", ins.attr)})

    def _caller_node(scope: IRScopeGraph) -> str:
        cur: IRScopeGraph | None = scope
        while cur is not None and cur.lexical.kind == "class":
            p_qual = parent_of.get(cur.qualname)
            cur = scope_by_qual.get(p_qual) if p_qual is not None else None
        return cur.qualname if cur is not None else module_name

    for scope in scopes:
        caller = _caller_node(scope)
        sq = scope.qualname
        for blk in scope.blocks:
            for ins in blk.instrs:
                if not isinstance(ins, Call) or ins.is_synthetic:
                    continue
                for tag_kind, tag_val in _lookup_operand(sq, ins.callee):
                    if tag_kind == "func":
                        graph.add_edge(caller, tag_val)
                    elif tag_kind == "class":
                        init_qual = class_inits.get(tag_val)
                        if init_qual is not None:
                            graph.add_edge(caller, init_qual)
                    elif tag_kind == "attr":
                        for method_qual in methods_by_name.get(tag_val, ()):
                            graph.add_edge(caller, method_qual)

    return graph


def analyze_file(filepath: str, *, format: str = "text") -> str:
    """Analyze a Python file and render text or a JSON adjacency map."""
    try:
        path = Path(filepath).resolve()
        source = read_python_source(path)
        root = infer_regular_package_root(path)
        graph = extract_call_graph(
            source,
            module_name=ProjectContext(root).module_name_from_path(path),
        )
        from .formats import generate_adjacency_json, generate_text_output

        if format == "json":
            return generate_adjacency_json(graph)
        return generate_text_output(graph, None)
    except Exception as exc:
        return f"Error analyzing {filepath}: {exc}"
