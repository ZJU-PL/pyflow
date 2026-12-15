"""Dependency, project-root, and class-hierarchy resolution components."""

from pyflow.language.modules.module_graph import resolve_relative_module
from pyflow.language.modules.project_resolution import (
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
from pyflow.language.modules.type_stubs import (
    StubResolver,
    bundled_kcfa_stdlib_root,
    default_typeshed_roots,
    is_bundled_stub_path,
    is_stdlib_module_name,
    is_stdlib_path,
    stdlib_roots,
)

__all__ = [
    "ProjectContext",
    "StubResolver",
    "bundled_kcfa_stdlib_root",
    "collect_import_aliases",
    "default_typeshed_roots",
    "discover_monorepo_library_paths",
    "entry_has_relative_imports",
    "imported_top_level_names",
    "infer_ancestor_library_paths",
    "infer_module_identity",
    "infer_regular_package_root",
    "is_bundled_stub_path",
    "is_stdlib_module_name",
    "is_stdlib_path",
    "is_within_path",
    "resolve_project_roots",
    "resolve_relative_module",
    "stdlib_roots",
]
