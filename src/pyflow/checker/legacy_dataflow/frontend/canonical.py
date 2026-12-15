"""Canonical basic-block CFG construction and module lowering for Python dataflow analyses."""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from typing import Iterable, Mapping

from pyflow.frontend.canonical import lower_function_to_graph, lower_module_to_graph
from pyflow.ir.canonical import (
    BasicBlock,
    Branch,
    Exit,
    IRScopeGraph,
    ImportModule,
    Jump,
    Raise,
    Return,
)
from pyflow.language.modules.module_graph import resolve_relative_module
from pyflow.language.modules.project_resolution import infer_module_identity
from pyflow.language.source_compat import parse_python_source

from ..solver import CFGEdge, ControlFlowGraph, EdgeKind

__all__ = [
    "CanonicalCFGBuilder",
    "CanonicalProcedureGraph",
    "canonical_declared_entries",
    "canonical_import_aliases",
    "collect_canonical_sources",
    "find_scope_graph",
    "lower_source_to_module_graph",
    "relative_scope_qualname",
]


@dataclass(frozen=True)
class CanonicalProcedureGraph:
    """Canonical ``IRScopeGraph`` adapted onto the dataflow solver's CFG interface."""

    procedure: str
    ir_graph: IRScopeGraph
    graph: ControlFlowGraph[BasicBlock]
    normal_exit: BasicBlock
    blocks_by_id: Mapping[int, BasicBlock]


class CanonicalCFGBuilder:
    """Build a canonical :class:`ControlFlowGraph` from a canonical IR scope or syntax tree."""

    def __init__(self, procedure: str) -> None:
        self.procedure = procedure

    def build_from_graph(self, ir_graph: IRScopeGraph) -> CanonicalProcedureGraph:
        bmap = ir_graph.block_map()
        normal_exit = BasicBlock(
            block_id=-1,
            instrs=(),
            terminator=Exit(span=ir_graph.span),
            label="exit",
        )
        nodes = frozenset((*ir_graph.blocks, normal_exit))
        edges: list[CFGEdge[BasicBlock]] = []

        for blk in ir_graph.blocks:
            term = blk.terminator
            if isinstance(term, Jump):
                target = bmap.get(term.target)
                if target is not None:
                    edges.append(CFGEdge(blk, target, EdgeKind.NORMAL))
            elif isinstance(term, Branch):
                t_blk = bmap.get(term.true_target)
                f_blk = bmap.get(term.false_target)
                if t_blk is not None:
                    edges.append(CFGEdge(blk, t_blk, EdgeKind.TRUE))
                if f_blk is not None:
                    edges.append(CFGEdge(blk, f_blk, EdgeKind.FALSE))
            elif isinstance(term, (Return, Exit)):
                edges.append(CFGEdge(blk, normal_exit, EdgeKind.NORMAL))
            elif isinstance(term, Raise):
                pass

        for exc_edge in ir_graph.exception_edges:
            handler = bmap.get(exc_edge.handler_block)
            if handler is None:
                continue
            for pred_id in sorted(exc_edge.protected_blocks):
                pred = bmap.get(pred_id)
                if pred is not None:
                    edges.append(CFGEdge(pred, handler, EdgeKind.EXCEPTION))

        entry = bmap[ir_graph.entry_block]
        cfg = ControlFlowGraph(
            entry=entry,
            nodes=nodes,
            edges=tuple(dict.fromkeys(edges)),
        )
        return CanonicalProcedureGraph(
            procedure=self.procedure,
            ir_graph=ir_graph,
            graph=cfg,
            normal_exit=normal_exit,
            blocks_by_id=bmap,
        )

    def build(
        self,
        function: IRScopeGraph | ast.FunctionDef | ast.AsyncFunctionDef | ast.Module,
        *,
        filename: str = "<unknown>",
        module_tree: ast.Module | None = None,
    ) -> CanonicalProcedureGraph:
        if isinstance(function, IRScopeGraph):
            return self.build_from_graph(function)
        if isinstance(function, ast.Module):
            ir_graph = lower_module_to_graph(
                function,
                qualname=self.procedure,
                name=self.procedure,
                filename=filename,
                flow_sensitive_ssa=False,
            )
        else:
            ir_graph = lower_function_to_graph(
                function,
                qualname=self.procedure,
                module_tree=module_tree,
                filename=filename,
                flow_sensitive_ssa=False,
            )
        return self.build_from_graph(ir_graph)


def lower_source_to_module_graph(
    source: str,
    *,
    filename: str = "<unknown>",
    qualname: str = "<module>",
    dedent: bool = False,
) -> IRScopeGraph:
    """Parse ``source`` once and lower it to a flow-insensitive canonical ``IRScopeGraph``."""
    text = textwrap.dedent(source) if dedent else source
    tree = parse_python_source(text, filename)
    return lower_module_to_graph(
        tree,
        qualname=qualname,
        name=qualname,
        filename=filename,
        flow_sensitive_ssa=False,
    )


def relative_scope_qualname(qualname: str, root_qualname: str = "<module>") -> str:
    prefix = f"{root_qualname}."
    if qualname.startswith(prefix):
        return qualname[len(prefix) :]
    return qualname


def find_scope_graph(module_graph: IRScopeGraph, name: str) -> IRScopeGraph | None:
    """Locate a function ``IRScopeGraph`` by relative qualified name or leaf name."""
    candidates = [
        scope
        for scope in module_graph.iter_all_scopes()
        if scope.lexical.kind == "function"
        and not (scope.func_meta is not None and scope.func_meta.is_lambda)
    ]
    for scope in candidates:
        if relative_scope_qualname(scope.qualname, module_graph.qualname) == name:
            return scope
    leaf_name = name.rsplit(".", 1)[-1]
    for scope in candidates:
        if scope.name == leaf_name:
            return scope
    return None


def canonical_declared_entries(module_graph: IRScopeGraph) -> set[IRScopeGraph]:
    """Return top-level public functions and public class methods for interface entry points."""
    declared: set[IRScopeGraph] = set()
    for sub in module_graph.subscopes:
        if sub.lexical.kind == "function":
            if sub.func_meta is not None and sub.func_meta.is_lambda:
                continue
            if sub.name != "main":
                declared.add(sub)
        elif sub.lexical.kind == "class":
            for member in sub.subscopes:
                if member.lexical.kind != "function":
                    continue
                if member.func_meta is not None and member.func_meta.is_lambda:
                    continue
                if not member.name.startswith("_") or member.name == "__init__":
                    declared.add(member)
    return declared


def canonical_import_aliases(
    ir_graph: IRScopeGraph,
    *,
    filename: str | None = None,
    dotted_unaliased_imports: bool = False,
    skip_star: bool = True,
    descend_into_scopes: bool = True,
) -> dict[str, str]:
    """Extract ``local_name -> imported_symbol`` mappings from canonical ``ImportModule`` IR."""
    file_str = filename or (getattr(ir_graph, "filename", "") or "")
    inferred_module, inferred_package = (
        infer_module_identity(file_str)
        if file_str and not (file_str.startswith("<") and file_str.endswith(">"))
        else ("", False)
    )
    aliases: dict[str, str] = {}
    scopes: Iterable[IRScopeGraph] = (
        ir_graph.iter_all_scopes() if descend_into_scopes else (ir_graph,)
    )
    for scope in scopes:
        for block in scope.blocks:
            for instr in block.instrs:
                if not isinstance(instr, ImportModule):
                    continue
                if instr.module is None and instr.level == 0:
                    for imported_name, asname in instr.names:
                        if dotted_unaliased_imports:
                            local = asname or imported_name
                            aliases[local] = imported_name
                        else:
                            local = asname or imported_name.split(".", 1)[0]
                            aliases[local] = imported_name if asname else local
                    continue

                level = int(instr.level or 0)
                if level > 0 and inferred_module:
                    target_module = resolve_relative_module(
                        inferred_module,
                        instr.module,
                        level,
                        is_package=inferred_package,
                    )
                else:
                    target_module = instr.module or ""
                if not target_module and level <= 0:
                    continue
                for imported_name, asname in instr.names:
                    if skip_star and (instr.is_star or imported_name == "*"):
                        continue
                    local = asname or imported_name
                    aliases[local] = (
                        f"{target_module}.{imported_name}" if target_module else imported_name
                    )
    return aliases


def collect_canonical_sources(
    all_source_code: Mapping[str, str],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, dict[str, str]],
    dict[str, IRScopeGraph],
    tuple[str, ...],
]:
    """Lower source files once to canonical ``IRScopeGraph``s plus source/import indices."""
    name_to_source: dict[str, str] = {}
    func_to_file: dict[str, str] = {}
    file_imports: dict[str, dict[str, str]] = {}
    ir_graphs: dict[str, IRScopeGraph] = {}
    declared_scopes: set[IRScopeGraph] = set()
    declared_identities: list[str] = []
    definitions: dict[str, list[tuple[str, str, IRScopeGraph]]] = {}

    for filename, src in all_source_code.items():
        file_imports[filename] = {}
        module_name = f"{filename}::<module>"
        name_to_source[module_name] = src
        func_to_file[module_name] = filename
        try:
            module_graph = lower_source_to_module_graph(src, filename=filename)
        except (SyntaxError, RecursionError):
            continue

        ir_graphs[module_name] = module_graph
        declared_scopes.update(canonical_declared_entries(module_graph))
        file_imports[filename] = canonical_import_aliases(
            module_graph,
            filename=filename,
            dotted_unaliased_imports=True,
            skip_star=False,
            descend_into_scopes=True,
        )

        lines = src.splitlines(keepends=True)

        def collect_scopes(parent: IRScopeGraph) -> None:
            for child in parent.subscopes:
                if child.lexical.kind == "function":
                    if child.func_meta is not None and child.func_meta.is_lambda:
                        collect_scopes(child)
                        continue
                    rel_qual = relative_scope_qualname(child.qualname, module_graph.qualname)
                    start_line = child.span.lineno
                    end_line = child.span.end_lineno or start_line
                    col_offset = child.span.col_offset
                    if start_line > 0 and end_line >= start_line:
                        prefix = "\n" * (start_line - 1)
                        if col_offset:
                            prefix = "\n" * max(start_line - 2, 0) + "if True:\n"
                        func_src = prefix + "".join(lines[start_line - 1 : end_line])
                    else:
                        func_src = src
                    definitions.setdefault(rel_qual, []).append((filename, func_src, child))
                    collect_scopes(child)
                elif child.lexical.kind == "class":
                    collect_scopes(child)

        collect_scopes(module_graph)

    for name, definitions_for_name in definitions.items():
        for filename, source, scope in definitions_for_name:
            identity = f"{filename}::{name}" if len(definitions_for_name) > 1 else name
            name_to_source[identity] = source
            func_to_file[identity] = filename
            ir_graphs[identity] = scope
            if scope in declared_scopes:
                declared_identities.append(identity)

    return name_to_source, func_to_file, file_imports, ir_graphs, tuple(declared_identities)
