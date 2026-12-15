"""Canonical-IR per-module source metadata shared across PyFlow analyses.

Analyses built on the compiler/CFG/PDG stack (such as IFDS taint, IFDS finding
reporting, and CPG call-graph resolution) recover lexical imports, scope spans,
class bases, and factory receiver bindings from canonical ``IRScopeGraph``
structures without re-parsing source files or walking CPython ASTs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from pyflow.ir.canonical import IRScopeGraph, ImportModule


@dataclass(frozen=True, slots=True)
class SourceScope:
    """Line span and enclosing qualified name of a source function definition."""

    start_line: int
    end_line: int
    qualname: str


@dataclass(frozen=True, slots=True)
class SourceModuleMetadata:
    """Immutable metadata extracted from a single parsed Python module."""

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


def _class_base_name(raw_base_text: str) -> str:
    if raw_base_text and all(part.isidentifier() for part in raw_base_text.split(".")):
        return raw_base_text.rsplit(".", 1)[-1]
    return ""


def _record_import_instr(
    instr: "ImportModule",
    *,
    resolved_module: str,
    resolved_package: bool,
    aliases: dict[str, str],
    imported_modules: set[str] | None = None,
    imported_names: set[str] | None = None,
) -> None:
    from pyflow.language.modules.module_graph import resolve_relative_module

    if instr.module is None and instr.level == 0:
        for name, asname in instr.names:
            head = asname or name.split(".", 1)[0]
            aliases[head] = name if asname else head
            if imported_modules is not None:
                imported_modules.add(asname or name.split(".")[0])
        return

    level = int(instr.level or 0)
    if level > 0 and resolved_module:
        target_module = resolve_relative_module(
            resolved_module, instr.module, level, is_package=resolved_package
        )
    else:
        target_module = instr.module or ""
    if imported_modules is not None:
        if instr.module:
            imported_modules.add(instr.module)
        if target_module:
            imported_modules.add(target_module)
    if not target_module and level <= 0:
        return
    for name, asname in instr.names:
        if instr.is_star or name == "*":
            continue
        local = asname or name
        aliases[local] = f"{target_module}.{name}" if target_module else name
        if imported_names is not None:
            imported_names.add(local)
        if imported_modules is not None and level > 0 and not instr.module:
            imported_modules.add(local)


def _scope_imports(
    scope: "IRScopeGraph",
    *,
    resolved_module: str,
    resolved_package: bool,
    imported_modules: set[str] | None = None,
    imported_names: set[str] | None = None,
) -> dict[str, str]:
    from pyflow.ir.canonical import ImportModule

    aliases: dict[str, str] = {}
    for block in scope.blocks:
        for instr in block.instrs:
            if isinstance(instr, ImportModule):
                _record_import_instr(
                    instr,
                    resolved_module=resolved_module,
                    resolved_package=resolved_package,
                    aliases=aliases,
                    imported_modules=imported_modules,
                    imported_names=imported_names,
                )
    return aliases


def _relative_qualname(scope_qualname: str, root_qualname: str) -> str:
    prefix = f"{root_qualname}."
    if scope_qualname.startswith(prefix):
        return scope_qualname[len(prefix) :]
    return scope_qualname


def extract_canonical_source_metadata(
    module_graph: "IRScopeGraph",
    filename: str | os.PathLike[str] | None = None,
    *,
    module_name: str | None = None,
    is_package: bool | None = None,
) -> SourceModuleMetadata:
    """Extract imports, scopes, class bases, and receiver bindings from an ``IRScopeGraph``."""
    from pyflow.analysis.taint_policy.call_types import (
        canonical_factory_return_types,
        canonical_receiver_bindings,
    )
    from pyflow.language.modules.project_resolution import infer_module_identity

    file_str = (
        os.fspath(filename)
        if filename is not None
        else (getattr(module_graph, "filename", "") or "")
    )
    inferred_module, inferred_package = (
        infer_module_identity(file_str)
        if file_str and not file_str.startswith("<")
        else ("", False)
    )
    resolved_module = inferred_module if module_name is None else module_name
    resolved_package = inferred_package if is_package is None else is_package

    imported_modules: set[str] = set()
    imported_names: set[str] = set()
    class_bases: dict[str, tuple[str, ...]] = {}
    scope_ranges: list[SourceScope] = []
    func_scopes_by_line: dict[int, "IRScopeGraph"] = {}

    if module_graph.lexical.kind == "module":
        module_imports = _scope_imports(
            module_graph,
            resolved_module=resolved_module,
            resolved_package=resolved_package,
            imported_modules=imported_modules,
            imported_names=imported_names,
        )
    else:
        module_imports = {}
        if module_graph.lexical.kind == "function":
            lineno = module_graph.span.lineno
            end_line = module_graph.span.end_lineno or lineno
            scope_ranges.append(
                SourceScope(lineno, end_line, _relative_qualname(module_graph.qualname, "<module>"))
            )
            func_scopes_by_line.setdefault(lineno, module_graph)

    def visit_children(parent: "IRScopeGraph") -> None:
        for child in parent.subscopes:
            if child.lexical.kind == "class":
                if child.class_meta is not None:
                    class_bases[child.name] = tuple(
                        _class_base_name(raw) for raw in child.class_meta.raw_base_texts
                    )
                visit_children(child)
                continue
            if child.lexical.kind == "function":
                if child.func_meta is not None and child.func_meta.is_lambda:
                    visit_children(child)
                    continue
                lineno = child.span.lineno
                end_line = child.span.end_lineno or lineno
                rel_qual = _relative_qualname(child.qualname, module_graph.qualname)
                scope_ranges.append(SourceScope(lineno, end_line, rel_qual))
                func_scopes_by_line.setdefault(lineno, child)
                visit_children(child)
                continue
            visit_children(child)

    visit_children(module_graph)

    factory_returns = (
        canonical_factory_return_types(module_graph, module_imports)
        if module_graph.lexical.kind == "module"
        else {}
    )
    module_bindings = canonical_receiver_bindings(
        module_graph, dict(module_imports), factory_returns
    )
    scope_imports: dict[int, dict[str, str]] = {}
    scope_bindings: dict[int, dict[str, str]] = {}
    for lineno, func_scope in func_scopes_by_line.items():
        merged_imports = dict(module_imports)
        merged_imports.update(
            _scope_imports(
                func_scope,
                resolved_module=resolved_module,
                resolved_package=resolved_package,
            )
        )
        scope_imports[lineno] = merged_imports
        scope_bindings[lineno] = canonical_receiver_bindings(
            func_scope, merged_imports, factory_returns
        )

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


__all__ = [
    "SourceModuleMetadata",
    "SourceScope",
    "extract_canonical_source_metadata",
    "source_metadata_keys",
]
