"""Dependency, project-root, and class-hierarchy resolution components."""

from pyflow.language.modules.imports import dotted_name_from_expr, qualify_dotted_name
from pyflow.language.modules.module_graph import resolve_relative_module
from pyflow.language.modules.project_resolution import (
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
from pyflow.language.modules.workspace import iter_importable_modules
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
    "ModuleSyntaxSummary",
    "ProjectContext",
    "SetupPySyntax",
    "StubResolver",
    "bundled_kcfa_stdlib_root",
    "collect_bound_variable_names",
    "collect_import_aliases",
    "collect_setup_py_syntax",
    "default_typeshed_roots",
    "discover_monorepo_library_paths",
    "dotted_name_from_expr",
    "entry_has_relative_imports",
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
    "qualify_dotted_name",
    "resolve_project_roots",
    "resolve_relative_module",
    "stdlib_roots",
]
