"""Module handling and utilities for PyFlow.

This package provides utilities for working with Python modules, including:
- Workspace & SourceStore: Shared file discovery, encoding-aware source loading,
  bounded read-only AST caching, and monorepo import-root discovery
- ModuleGraph & ModuleExportTable: IR-independent static import graph, Tarjan
  SCC ordering, relative import / re-export resolution, and Merkle dependency hashes
- ProjectContext & StubResolver: Module and ``.pyi`` stub resolution
- Module definitions, AST transformations, scope graphs, and helpers
"""

from .module_graph import (
    ExportBinding,
    ImportEdge,
    ModuleExportTable,
    ModuleGraph,
    extract_module_export_table,
    resolve_relative_module,
)
from .project_resolution import (
    ProjectContext,
    collect_import_aliases,
    discover_monorepo_library_paths,
    entry_has_relative_imports,
    imported_top_level_names,
    infer_ancestor_library_paths,
    infer_module_identity,
    infer_regular_package_root,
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
    parse_source_cached,
    read_python_source,
)

__all__ = [
    "DEFAULT_IGNORED_DIRS",
    "ExportBinding",
    "ImportEdge",
    "ModuleExportTable",
    "ModuleGraph",
    "ProjectContext",
    "SourceRecord",
    "SourceStore",
    "StubResolver",
    "Workspace",
    "bundled_kcfa_stdlib_root",
    "collect_import_aliases",
    "default_typeshed_roots",
    "discover_monorepo_library_paths",
    "discover_source_roots",
    "entry_has_relative_imports",
    "extract_module_export_table",
    "imported_top_level_names",
    "infer_ancestor_library_paths",
    "infer_module_identity",
    "infer_regular_package_root",
    "is_bundled_stub_path",
    "is_stdlib_module_name",
    "is_stdlib_path",
    "is_within_path",
    "parse_source_cached",
    "read_python_source",
    "resolve_project_roots",
    "resolve_relative_module",
    "stdlib_roots",
]
