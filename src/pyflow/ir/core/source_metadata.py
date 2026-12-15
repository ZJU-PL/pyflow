"""Parsed-once per-module source metadata shared across PyFlow analyses.

Analyses built on the compiler/CFG/PDG stack (such as IFDS taint, IFDS finding
reporting, and CPG call-graph resolution) historically re-opened and re-parsed
``.py`` files on disk to recover lexical imports, scope spans, class bases, and
factory receiver bindings. Extracting that metadata once when the frontend
parses each module — and sharing one cached fallback loader when tests build
IR directly without :class:`~pyflow.frontend.extractor.Extractor` — avoids
redundant disk reads, duplicate AST walks, and inconsistent import handling.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True, slots=True)
class SourceScope:
    """Line span and enclosing qualified name of a source function definition."""

    start_line: int
    end_line: int
    qualname: str


@dataclass(frozen=True, slots=True)
class SourceModuleMetadata:
    """Immutable metadata extracted from a single parsed Python module AST."""

    filename: str
    module_imports: Mapping[str, str]
    scope_imports: Mapping[int, Mapping[str, str]]
    imported_modules: frozenset[str]
    imported_names: frozenset[str]
    class_bases: Mapping[str, tuple[str, ...]]
    scope_ranges: tuple[SourceScope, ...]
    factory_return_types: Mapping[str, str]
    module_receiver_bindings: Mapping[str, str]
    scope_receiver_bindings: Mapping[int, Mapping[str, str]]

    def receiver_bindings_for_line(
        self,
        start_line: int | None,
        *,
        qualname: str | None = None,
    ) -> dict[str, str]:
        """Return receiver bindings for the function at ``start_line`` or the module."""
        if qualname != "<module>" and start_line is not None:
            scoped = self.scope_receiver_bindings.get(start_line)
            if scoped is not None:
                return dict(scoped)
        return dict(self.module_receiver_bindings)

    def enclosing_scope(self, line: int) -> str | None:
        """Return the narrowest enclosing function qualname containing ``line``."""
        candidates = [
            (scope.end_line - scope.start_line, scope.qualname)
            for scope in self.scope_ranges
            if scope.start_line <= line <= scope.end_line
        ]
        return min(candidates)[1] if candidates else None


def source_metadata_keys(filename: str | os.PathLike[str] | None) -> tuple[str, ...]:
    """Return canonical path lookup keys for ``filename`` without duplicates."""
    if not filename:
        return ()
    raw = os.fspath(filename)
    if not raw:
        return ()
    if raw.startswith("<") and raw.endswith(">"):
        return (raw,)
    keys: list[str] = [raw]
    normalized = os.path.normpath(raw)
    if normalized not in keys:
        keys.append(normalized)
    try:
        resolved = os.path.realpath(raw)
    except OSError:
        resolved = ""
    if resolved and resolved not in keys:
        keys.append(resolved)
    return tuple(keys)


def _class_base_name(base: ast.AST) -> str:
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return ""


def _record_import_statement(
    node: ast.AST,
    *,
    resolved_module: str,
    resolved_package: bool,
    aliases: dict[str, str],
    imported_modules: set[str] | None = None,
    imported_names: set[str] | None = None,
) -> None:
    from pyflow.language.modules.module_graph import resolve_relative_module

    if isinstance(node, ast.Import):
        for alias in node.names:
            head = alias.asname or alias.name.split(".", 1)[0]
            aliases[head] = alias.name if alias.asname else head
            if imported_modules is not None:
                imported_modules.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
        level = int(node.level or 0)
        if level > 0 and resolved_module:
            target_module = resolve_relative_module(
                resolved_module, node.module, level, is_package=resolved_package
            )
        else:
            target_module = node.module or ""
        if imported_modules is not None:
            if node.module:
                imported_modules.add(node.module)
            if target_module:
                imported_modules.add(target_module)
        if not target_module and level <= 0:
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            aliases[local] = f"{target_module}.{alias.name}" if target_module else alias.name
            if imported_names is not None:
                imported_names.add(local)
            if imported_modules is not None and level > 0 and not node.module:
                imported_modules.add(local)


def extract_module_source_metadata(
    tree: ast.AST,
    filename: str | os.PathLike[str] | None = None,
    *,
    module_name: str | None = None,
    is_package: bool | None = None,
) -> SourceModuleMetadata:
    """Extract imports, scopes, class bases, and factory receiver bindings in one pass."""
    from pyflow.analysis.taint_policy.call_types import (
        ast_factory_return_types,
        ast_receiver_bindings,
    )
    from pyflow.language.modules.project_resolution import infer_module_identity

    file_str = os.fspath(filename) if filename is not None else ""
    inferred_module, inferred_package = infer_module_identity(file_str) if file_str else ("", False)
    resolved_module = inferred_module if module_name is None else module_name
    resolved_package = inferred_package if is_package is None else is_package

    module_imports: dict[str, str] = {}
    imported_modules: set[str] = set()
    imported_names: set[str] = set()
    class_bases: dict[str, tuple[str, ...]] = {}
    scope_ranges: list[SourceScope] = []
    func_nodes_by_line: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    local_imports_by_line: dict[int, dict[str, str]] = {}

    def visit(
        node: ast.AST,
        parents: tuple[str, ...],
        enclosing_func_line: int | None,
        in_class_or_lambda: bool,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_parents = (*parents, node.name)
            end_line = node.end_lineno if node.end_lineno is not None else node.lineno
            scope_ranges.append(SourceScope(node.lineno, end_line, ".".join(next_parents)))
            func_nodes_by_line.setdefault(node.lineno, node)
            for child in ast.iter_child_nodes(node):
                visit(child, next_parents, node.lineno, False)
            return

        if isinstance(node, ast.ClassDef):
            next_parents = (*parents, node.name)
            class_bases[node.name] = tuple(_class_base_name(base) for base in node.bases)
            for child in ast.iter_child_nodes(node):
                visit(child, next_parents, None, True)
            return

        if isinstance(node, ast.Lambda):
            for child in ast.iter_child_nodes(node):
                visit(child, parents, None, True)
            return

        if isinstance(node, (ast.Import, ast.ImportFrom)) and not in_class_or_lambda:
            if enclosing_func_line is None:
                _record_import_statement(
                    node,
                    resolved_module=resolved_module,
                    resolved_package=resolved_package,
                    aliases=module_imports,
                    imported_modules=imported_modules,
                    imported_names=imported_names,
                )
            else:
                local_aliases = local_imports_by_line.setdefault(enclosing_func_line, {})
                _record_import_statement(
                    node,
                    resolved_module=resolved_module,
                    resolved_package=resolved_package,
                    aliases=local_aliases,
                )

        for child in ast.iter_child_nodes(node):
            visit(child, parents, enclosing_func_line, in_class_or_lambda)

    visit(tree, (), None, False)

    factory_returns = (
        ast_factory_return_types(tree, module_imports) if isinstance(tree, ast.Module) else {}
    )
    module_bindings = ast_receiver_bindings(tree, dict(module_imports), factory_returns)
    scope_imports: dict[int, dict[str, str]] = {}
    scope_bindings: dict[int, dict[str, str]] = {}
    for lineno, func_node in func_nodes_by_line.items():
        merged_imports = dict(module_imports)
        local_aliases = local_imports_by_line.get(lineno)
        if local_aliases:
            merged_imports.update(local_aliases)
        scope_imports[lineno] = merged_imports
        scope_bindings[lineno] = ast_receiver_bindings(func_node, merged_imports, factory_returns)

    return SourceModuleMetadata(
        filename=file_str,
        module_imports=module_imports,
        scope_imports=scope_imports,
        imported_modules=frozenset(imported_modules),
        imported_names=frozenset(imported_names),
        class_bases=class_bases,
        scope_ranges=tuple(scope_ranges),
        factory_return_types=factory_returns,
        module_receiver_bindings=module_bindings,
        scope_receiver_bindings=scope_bindings,
    )


@lru_cache(maxsize=256)
def _load_cached_source_metadata(path: str, modified_ns: int) -> SourceModuleMetadata:
    del modified_ns
    from pyflow.language.source_compat import parse_python_source, read_python_source

    tree = parse_python_source(read_python_source(path), filename=path)
    return extract_module_source_metadata(tree, filename=path)


def load_source_metadata(
    filename: str | os.PathLike[str] | None,
) -> SourceModuleMetadata | None:
    """Load and parse ``filename`` via the shared cache when not already in an IRCatalog."""
    if not filename:
        return None
    path_str = os.fspath(filename)
    if not path_str or (path_str.startswith("<") and path_str.endswith(">")):
        return None
    try:
        modified_ns = Path(path_str).stat().st_mtime_ns
        return _load_cached_source_metadata(path_str, modified_ns)
    except (OSError, ValueError, SyntaxError, UnicodeError):
        return None


__all__ = [
    "SourceModuleMetadata",
    "SourceScope",
    "extract_module_source_metadata",
    "load_source_metadata",
    "source_metadata_keys",
]
