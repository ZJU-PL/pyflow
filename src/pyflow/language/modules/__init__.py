"""Module handling and utilities for PyFlow.

This package provides utilities for working with Python modules, including:
- Workspace & SourceStore: Shared file discovery, encoding-aware source loading,
  bounded read-only AST caching, and monorepo import-root discovery
- ModuleGraph & ModuleExportTable: IR-independent static import graph, Tarjan
  SCC ordering, relative import / re-export resolution, and Merkle dependency hashes
- ProjectContext & StubResolver: Module and ``.pyi`` stub resolution
- Module definitions, AST transformations, scope graphs, and helpers
"""

from .imports import dotted_name_from_expr, qualify_dotted_name
from .module_graph import (
    ExportBinding,
    ImportEdge,
    ModuleExportTable,
    ModuleGraph,
    extract_module_export_table,
    resolve_relative_module,
)
from .project_resolution import (
    ModuleSyntaxSummary,
    ProjectContext,
    SetupPySyntax,
    collect_bound_variable_names,
    collect_import_aliases,
    collect_setup_py_syntax,
    discover_monorepo_library_paths,
    entry_has_relative_imports,
    has_executable_module_body,
    imported_top_level_names,
    infer_ancestor_library_paths,
    infer_module_identity,
    infer_regular_package_root,
    inspect_module_syntax,
    is_within_path,
    resolve_project_roots,
)
from .type_stubs import (
    StubResolver,
    bundled_kcfa_stdlib_root,
    default_typeshed_roots,
    is_bundled_stub_path,
    is_stdlib_module_name,
    is_stdlib_path,
    stdlib_roots,
)
from .workspace import (
    DEFAULT_IGNORED_DIRS,
    SourceRecord,
    SourceStore,
    Workspace,
    discover_source_roots,
    iter_importable_modules,
    parse_expr_cached,
    parse_source_cached,
    read_python_source,
)

__all__ = [
    "DEFAULT_IGNORED_DIRS",
    "ExportBinding",
    "ImportEdge",
    "ModuleExportTable",
    "ModuleGraph",
    "ModuleSyntaxSummary",
    "ProjectContext",
    "SetupPySyntax",
    "SourceRecord",
    "SourceStore",
    "StubResolver",
    "Workspace",
    "bundled_kcfa_stdlib_root",
    "collect_bound_variable_names",
    "collect_import_aliases",
    "collect_setup_py_syntax",
    "default_typeshed_roots",
    "discover_monorepo_library_paths",
    "discover_source_roots",
    "dotted_name_from_expr",
    "entry_has_relative_imports",
    "extract_module_export_table",
    "has_executable_module_body",
    "imported_top_level_names",
    "infer_ancestor_library_paths",
    "infer_module_identity",
    "infer_regular_package_root",
    "inspect_module_syntax",
    "iter_importable_modules",
    "is_bundled_stub_path",
    "is_stdlib_module_name",
    "is_stdlib_path",
    "is_within_path",
    "parse_expr_cached",
    "parse_source_cached",
    "qualify_dotted_name",
    "read_python_source",
    "resolve_project_roots",
    "resolve_relative_module",
    "stdlib_roots",
]
