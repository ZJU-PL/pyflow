"""Frontend AST-to-canonical lowering helpers for per-module source metadata."""

from __future__ import annotations

import ast
import os
from functools import lru_cache
from pathlib import Path
from typing import Union

from pyflow.ir.canonical import IRScopeGraph
from pyflow.ir.core.source_metadata import (
    SourceModuleMetadata,
    SourceScope,
    extract_canonical_source_metadata,
    source_metadata_keys,
)


def extract_module_source_metadata(
    tree: Union[ast.AST, IRScopeGraph],
    filename: str | os.PathLike[str] | None = None,
    *,
    module_name: str | None = None,
    is_package: bool | None = None,
) -> SourceModuleMetadata:
    """Extract imports, scopes, class bases, and factory receiver bindings via canonical IR."""
    from pyflow.frontend.canonical import lower_function_to_graph, lower_module_to_graph

    file_str = os.fspath(filename) if filename is not None else ""
    if isinstance(tree, IRScopeGraph):
        return extract_canonical_source_metadata(
            tree,
            filename=filename,
            module_name=module_name,
            is_package=is_package,
        )
    graph_file = file_str or "<module>"
    if isinstance(tree, ast.Module):
        module_graph = lower_module_to_graph(
            tree,
            qualname="<module>",
            name="<module>",
            filename=graph_file,
            flow_sensitive_ssa=False,
        )
        return extract_canonical_source_metadata(
            module_graph,
            filename=file_str,
            module_name=module_name,
            is_package=is_package,
        )
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
        func_graph = lower_function_to_graph(
            tree,
            qualname=tree.name,
            filename=graph_file,
            flow_sensitive_ssa=False,
        )
        return extract_canonical_source_metadata(
            func_graph,
            filename=file_str,
            module_name=module_name,
            is_package=is_package,
        )
    raise TypeError(
        f"Unsupported syntax node for source metadata extraction: {type(tree).__name__}"
    )


@lru_cache(maxsize=256)
def _load_cached_source_metadata(path: str, modified_ns: int) -> SourceModuleMetadata:
    del modified_ns
    from pyflow.frontend.source import read_python_source
    from pyflow.language.source_compat import parse_python_source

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
    "extract_canonical_source_metadata",
    "extract_module_source_metadata",
    "load_source_metadata",
    "source_metadata_keys",
]
