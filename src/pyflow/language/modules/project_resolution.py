"""Project-aware Python import and module resolution.

This module is intentionally modeled after Jedi's project/import resolution
layer, but exposes a small side-effect-free API suitable for PyFlow analyses.
It handles the filesystem parts of Python import semantics: project sys.path
construction, relative import anchoring, package ``__init__`` files, implicit
namespace packages, in-memory source maps, and dotted-name/path conversion.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from importlib.machinery import all_suffixes
from itertools import chain
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from .imports import iter_import_nodes_in_scope

_UNSET_DIR_CACHE = object()

_CONTAINS_POTENTIAL_PROJECT = (
    "setup.py",
    ".git",
    ".hg",
    "requirements.txt",
    "MANIFEST.in",
    "pyproject.toml",
)

_IMPORT_ROOT_MARKERS = (
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "tox.ini",
    "requirements.txt",
    ".git",
)


def module_name_for_root(path: Path, root: Path) -> str:
    """Return the dotted module name for *path* relative to *root*."""
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or root.name


_SOURCE_ROOT_NAMES: frozenset[str] = frozenset({"src", "lib", "libs", "python"})
_PROJECT_MARKER_FILES: tuple[str, ...] = ("pyproject.toml", "setup.py", "setup.cfg")
_NON_LIBRARY_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        "build",
        "dist",
        "site-packages",
        "dist-packages",
        "tests",
        "test",
        "testing",
        "docs",
        "doc",
        "examples",
        "example",
        "benchmarks",
        "benchmark",
        "notebooks",
        "third_party",
        "vendor",
        "fixtures",
        "ci",
        "deploy",
        "docker",
        "scripts",
        "tools",
        "changelogs",
        "licenses",
        "rootfs",
    }
)


def is_within_path(
    path: str | os.PathLike[str],
    root: str | os.PathLike[str],
    *,
    real_root: Optional[str] = None,
) -> bool:
    """Return True when *path* is equal to or nested inside *root*."""
    resolved_root = real_root if real_root is not None else os.path.realpath(os.fspath(root))
    resolved_path = os.path.realpath(os.fspath(path))
    if resolved_path == resolved_root:
        return True
    prefix = resolved_root if resolved_root.endswith(os.sep) else resolved_root + os.sep
    return resolved_path.startswith(prefix)


def infer_regular_package_root(entry: str | os.PathLike[str]) -> Path:
    """Walk out of contiguous regular packages containing ``entry``."""
    entry_path = Path(entry)
    root = entry_path if entry_path.is_dir() else entry_path.parent
    while root.name.isidentifier() and (root / "__init__.py").is_file() and root.parent != root:
        root = root.parent
    return root


def infer_module_identity(file_path: str | os.PathLike[str]) -> Tuple[str, bool]:
    """Infer ``(module_name, is_package)`` for ``file_path`` from enclosing regular packages."""
    path = Path(file_path)
    is_package = path.name == "__init__.py"
    root = infer_regular_package_root(path)
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    parts = list(rel.parent.parts) if is_package else [*rel.parent.parts, rel.stem]
    return (".".join(parts), is_package)


def _iter_scope_ast_nodes(root: ast.AST):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        if node is not root and isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def collect_import_aliases(
    tree: ast.AST,
    filename: str | os.PathLike[str] | None = None,
    *,
    dotted_unaliased_imports: bool = False,
    skip_star: bool = True,
    module_name: str | None = None,
    is_package: bool | None = None,
    descend_into_scopes: bool = True,
) -> dict[str, str]:
    """Extract ``local_name -> imported_symbol`` mappings including relative imports."""
    from .module_graph import resolve_relative_module

    inferred_module, inferred_package = (
        infer_module_identity(filename) if filename is not None else ("", False)
    )
    resolved_module = inferred_module if module_name is None else module_name
    resolved_package = inferred_package if is_package is None else is_package
    aliases: dict[str, str] = {}
    nodes = ast.walk(tree) if descend_into_scopes else _iter_scope_ast_nodes(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for imported in node.names:
                if dotted_unaliased_imports:
                    local = imported.asname or imported.name
                    aliases[local] = imported.name
                else:
                    local = imported.asname or imported.name.split(".", 1)[0]
                    aliases[local] = imported.name if imported.asname else local
        elif isinstance(node, ast.ImportFrom):
            level = int(node.level or 0)
            if level > 0 and resolved_module:
                target_module = resolve_relative_module(
                    resolved_module, node.module, level, is_package=resolved_package
                )
            else:
                target_module = node.module or ""
            if not target_module and level <= 0:
                continue
            for imported in node.names:
                if skip_star and imported.name == "*":
                    continue
                local = imported.asname or imported.name
                aliases[local] = (
                    f"{target_module}.{imported.name}" if target_module else imported.name
                )
    return aliases


@dataclass(frozen=True)
class ModuleSyntaxSummary:
    """Single-pass static import and call summary extracted from parsed source."""

    imported_top_levels: frozenset[str] = frozenset()
    dynamic_imported_top_levels: frozenset[str] = frozenset()
    has_relative_imports: bool = False
    has_star_imports: bool = False
    has_main_guard: bool = False
    has_executable_body: bool = True
    has_calls: bool = False
    call_targets: frozenset[str] = frozenset()
    parsed: bool = True


@dataclass(frozen=True)
class SetupPySyntax:
    """Static assignment, function, and ``setup(...)`` call index for ``setup.py``."""

    latest_assignments: Dict[str, ast.AST]
    all_assignments: Dict[str, list[ast.AST]]
    functions: Dict[str, ast.AST]
    setup_calls: Tuple[ast.Call, ...]


def _is_main_guard_if(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    condition = node.test
    if len(condition.ops) != 1 or not isinstance(condition.ops[0], ast.Eq):
        return False
    left, right = condition.left, condition.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def _tree_has_executable_body(tree: ast.Module) -> bool:
    if not tree.body:
        return False
    if (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        return False
    return True


def inspect_module_syntax(
    source: str,
    entry: str | os.PathLike[str] | None = None,
    *,
    raise_on_error: bool = False,
) -> ModuleSyntaxSummary:
    """Summarize imports and call expressions in ``source`` using the shared AST cache."""
    from .workspace import parse_source_cached

    filename = str(entry) if entry is not None else "<string>"
    try:
        tree = parse_source_cached(source, filename=filename)
    except (SyntaxError, UnicodeError, ValueError):
        if raise_on_error:
            raise
        return ModuleSyntaxSummary(parsed=False)

    imported: set[str] = set()
    dynamic_imported: set[str] = set()
    has_relative_imports = False
    has_star_imports = False
    has_calls = False
    call_targets: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                has_star_imports = True
            level = int(node.level or 0)
            if level > 0:
                has_relative_imports = True
            elif node.module:
                imported.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            has_calls = True
            func = node.func
            func_name = ""
            if isinstance(func, ast.Name):
                func_name = func.id
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                func_name = f"{func.value.id}.{func.attr}"
            if func_name in ("importlib.import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    target = arg.value.split(".", 1)[0]
                    if target:
                        dynamic_imported.add(target)
            try:
                call_targets.add(ast.unparse(func))
            except Exception:
                pass

    return ModuleSyntaxSummary(
        imported_top_levels=frozenset(imported),
        dynamic_imported_top_levels=frozenset(dynamic_imported),
        has_relative_imports=has_relative_imports,
        has_star_imports=has_star_imports,
        has_main_guard=any(_is_main_guard_if(stmt) for stmt in tree.body),
        has_executable_body=_tree_has_executable_body(tree),
        has_calls=has_calls,
        call_targets=frozenset(call_targets),
        parsed=True,
    )


def has_executable_module_body(
    source: str,
    entry: str | os.PathLike[str] | None = None,
) -> bool:
    """Return True when ``source`` is non-empty and not a docstring-only module."""
    if not source.strip():
        return False
    summary = inspect_module_syntax(source, entry)
    if not summary.parsed:
        return True
    return summary.has_executable_body


def collect_bound_variable_names(
    source: str,
    entry: str | os.PathLike[str] | None = None,
) -> Set[str]:
    """Collect bound and referenced identifier names from ``source`` via the shared AST cache."""
    from .workspace import parse_source_cached

    filename = str(entry) if entry is not None else "<string>"
    tree = parse_source_cached(source, filename=filename)
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            # ``import a.b`` binds ``a``; ``import a.b as c`` binds ``c``.
            names.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
    return names


def collect_setup_py_syntax(tree: ast.AST) -> SetupPySyntax:
    """Collect simple variable assignments, function defs, and ``setup(...)`` calls."""
    from .imports import base_name_from_expr

    latest: Dict[str, ast.AST] = {}
    all_assigned: Dict[str, list[ast.AST]] = {}
    functions: Dict[str, ast.AST] = {}
    setup_calls: list[ast.Call] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    latest[target.id] = node.value
                    all_assigned.setdefault(target.id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            latest[node.target.id] = node.value
            all_assigned.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
        elif isinstance(node, ast.Call):
            callee = base_name_from_expr(node.func)
            if callee and callee.split(".")[-1] == "setup":
                setup_calls.append(node)

    return SetupPySyntax(
        latest_assignments=latest,
        all_assignments=all_assigned,
        functions=functions,
        setup_calls=tuple(setup_calls),
    )


def imported_top_level_names(
    source: str,
    entry: str | os.PathLike[str] | None = None,
    *,
    include_dynamic: bool = False,
    raise_on_error: bool = False,
) -> Set[str]:
    """Return top-level module names referenced by absolute imports in ``source``."""
    summary = inspect_module_syntax(source, entry, raise_on_error=raise_on_error)
    if not summary.parsed:
        return set()
    if include_dynamic:
        return set(summary.imported_top_levels | summary.dynamic_imported_top_levels)
    return set(summary.imported_top_levels)


def entry_has_relative_imports(
    source: str,
    entry: str | os.PathLike[str] | None = None,
) -> bool:
    """Return True when ``source`` contains package-relative imports."""
    return inspect_module_syntax(source, entry).has_relative_imports


def discover_monorepo_library_paths(base_project: Path, *, max_depth: int = 4) -> Tuple[Path, ...]:
    """Discover Python package roots inside ``base_project`` without parsing files.

    Supports ``src/``, ``lib/``, ``libs/``, ``python/``, and monorepo layouts
    while skipping test, doc, example, and virtualenv directories.
    """
    package_roots: List[Path] = []
    queue: List[Tuple[Path, int]] = [(base_project, 0)]
    while queue:
        current, depth = queue.pop(0)
        try:
            dir_entries = sorted(os.scandir(current), key=lambda item: item.name)
        except OSError:
            continue
        has_pkg_child = False
        has_py_child = False
        subdirs: List[Path] = []
        for item in dir_entries:
            name = item.name
            if (
                name.startswith(".")
                or name.lower() in _NON_LIBRARY_DIRS
                or name.endswith(".egg-info")
            ):
                continue
            try:
                is_dir = item.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if not is_dir:
                if name.endswith(".py"):
                    has_py_child = True
                continue
            child = Path(item.path)
            if child.name.isidentifier() and (child / "__init__.py").is_file():
                has_pkg_child = True
                continue
            if depth < max_depth:
                subdirs.append(child)
        if has_pkg_child or (
            current != base_project
            and current.name.lower() in _SOURCE_ROOT_NAMES
            and (has_py_child or bool(subdirs))
        ):
            package_roots.append(current)
        for child in subdirs:
            queue.append((child, depth + 1))

    def _sort_key(root: Path) -> Tuple[int, int, str]:
        if root.name.lower() in _SOURCE_ROOT_NAMES:
            tier = 0
        elif root != base_project:
            tier = 1
        else:
            tier = 2
        return (tier, len(root.parts), str(root))

    ordered = sorted(set(package_roots), key=_sort_key)
    if base_project not in ordered:
        ordered.append(base_project)
    return tuple(ordered)


def infer_ancestor_library_paths(
    entry: Path,
    inferred_root: Path,
    entry_source: Optional[str] = None,
) -> Tuple[Path, ...]:
    """Discover enclosing source-root, project-marker, and PEP 420 roots when ``project_path`` is omitted."""
    temp_root = Path(tempfile.gettempdir()).resolve()
    home_dir = Path.home().resolve()
    imported_roots = imported_top_level_names(entry_source, entry) if entry_source else set()
    discovered: List[Path] = []
    seen: Set[Path] = set()
    scanned_marker_root = False

    def _add(candidate: Path) -> None:
        resolved = candidate.resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            discovered.append(resolved)

    current = (entry if entry.is_dir() else entry.parent).resolve()
    inferred_resolved = inferred_root.resolve()
    above_inferred = False
    steps_above_inferred = 0
    for _ in range(10):
        if (
            current == current.parent
            or current == home_dir
            or current == temp_root
            or current in temp_root.parents
            or current.name.startswith("pytest-")
            or (current.parent != current and current.parent.name.startswith("pytest-of-"))
        ):
            break
        if current.name.lower() in _SOURCE_ROOT_NAMES:
            _add(current)
        has_marker = any((current / marker).is_file() for marker in _PROJECT_MARKER_FILES)
        has_git = (current / ".git").exists()
        if has_marker or has_git:
            _add(current)
            for sub in ("src", "lib", "libs", "python"):
                if (current / sub).is_dir():
                    _add(current / sub)
            if not scanned_marker_root:
                scanned_marker_root = True
                for lib_dir in discover_monorepo_library_paths(current):
                    _add(lib_dir)
            if has_git:
                break
        if above_inferred and steps_above_inferred <= 4 and imported_roots:
            for top_name in imported_roots:
                if (current / f"{top_name}.py").is_file() or (current / top_name).is_dir():
                    _add(current)
                    break
        if current == inferred_resolved:
            above_inferred = True
        elif above_inferred:
            steps_above_inferred += 1
        current = current.parent
    return tuple(discovered)


def resolve_project_roots(
    entry_file: str | os.PathLike[str],
    entry_source: Optional[str] = None,
    *,
    project_path: str | os.PathLike[str] | None = None,
    library_paths: Sequence[str | os.PathLike[str]] = (),
) -> Tuple[Path, Tuple[Path, ...]]:
    """Determine the entry import root and ordered search library paths."""
    entry = Path(entry_file).resolve()
    if entry_source is None and entry.is_file():
        try:
            from pyflow.frontend.source import read_python_source

            entry_source = read_python_source(entry)
        except (OSError, UnicodeError, ValueError):
            entry_source = ""
    source_text = entry_source or ""
    inferred_root = infer_regular_package_root(entry)
    user_libs = [Path(path).resolve() for path in library_paths]

    if project_path is None:
        resolved_home = inferred_root
        inferred_libs = infer_ancestor_library_paths(entry, inferred_root, source_text)
        candidates: List[Path] = [*user_libs, *inferred_libs]
    else:
        base_project = Path(project_path).resolve()
        while (base_project / "__init__.py").is_file() and base_project.parent != base_project:
            base_project = base_project.parent

        if inferred_root == base_project:
            resolved_home = base_project
        elif entry.is_file() and inferred_root.is_relative_to(base_project):
            in_regular_pkg = (entry.parent / "__init__.py").is_file()
            in_source_root = inferred_root.name.lower() in _SOURCE_ROOT_NAMES
            if (
                in_regular_pkg
                or in_source_root
                or not entry_has_relative_imports(source_text, entry)
            ):
                resolved_home = inferred_root
            else:
                resolved_home = base_project
        else:
            resolved_home = inferred_root

        discovered = discover_monorepo_library_paths(base_project)
        candidates = [*user_libs, *discovered, base_project, inferred_root]

    seen: Set[Path] = {resolved_home}
    deduped_libs: List[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            deduped_libs.append(path)
    return resolved_home, tuple(deduped_libs)


def default_import_root(path: Path) -> Path:
    """Best-effort import root for a file or an ``__init__.py`` probe.

    Regular packages are delimited by ``__init__.py``.  For PEP 420 namespace
    packages (no ``__init__.py``), preserve qualified module names by using an
    enclosing package or falling back to the nearest project marker.
    """
    entry = path if path.is_dir() else path.parent
    root = entry
    while (root / "__init__.py").is_file():
        root = root.parent
    if root != entry:
        return root

    candidate = entry.parent
    while candidate != candidate.parent:
        if (candidate / "__init__.py").is_file():
            return candidate.parent
        if any((candidate / marker).exists() for marker in _IMPORT_ROOT_MARKERS):
            source_root = candidate / "src"
            if entry.is_relative_to(source_root) and not (source_root / "__init__.py").is_file():
                return source_root
            return candidate
        candidate = candidate.parent
    return entry


class _VersionedSourceDict(dict):
    """Dictionary that tracks structural mutations in O(1) for source-map caching."""

    __slots__ = ("_version",)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._version = 0

    def _bump(self) -> None:
        self._version += 1

    def __setitem__(self, key, value) -> None:
        is_new = key not in self
        super().__setitem__(key, value)
        if is_new:
            self._bump()

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        self._bump()

    def pop(self, *args):
        existed = bool(args) and args[0] in self
        result = super().pop(*args)
        if existed:
            self._bump()
        return result

    def popitem(self):
        result = super().popitem()
        self._bump()
        return result

    def clear(self) -> None:
        if self:
            super().clear()
            self._bump()

    def update(self, *args, **kwargs) -> None:
        before_len = len(self)
        super().update(*args, **kwargs)
        if len(self) != before_len or args or kwargs:
            self._bump()

    def setdefault(self, key, default=None):
        is_new = key not in self
        result = super().setdefault(key, default)
        if is_new:
            self._bump()
        return result

    def __ior__(self, other):
        result = super().__ior__(other)
        self._bump()
        return result


@dataclass(frozen=True)
class ModuleResolution:
    """Resolved module location and package metadata."""

    module_name: str
    path: Optional[str]
    is_package: bool = False
    is_namespace: bool = False
    namespace_paths: tuple[str, ...] = ()
    is_in_memory: bool = False


@dataclass(frozen=True)
class ModuleIdentityResolver:
    """Derive module names relative to the nearest configured workspace root."""

    workspace_roots: tuple[Path, ...]

    def __init__(self, workspace_roots: Iterable[str | os.PathLike[str]]):
        object.__setattr__(
            self,
            "workspace_roots",
            tuple(Path(root).absolute() for root in workspace_roots),
        )

    def module_name_from_path(self, file_path: str | os.PathLike[str]) -> Optional[str]:
        path = Path(file_path).absolute()
        containing_roots: list[Path] = []
        for root in self.workspace_roots:
            try:
                path.relative_to(root)
            except ValueError:
                continue
            containing_roots.append(root)
        if not containing_roots:
            return None
        root = max(containing_roots, key=lambda item: len(item.parts))
        relative = path.relative_to(root).with_suffix("")
        parts = list(relative.parts)
        if len(parts) > 1 and parts[0] == "src" and not (root / "src" / "__init__.py").is_file():
            parts.pop(0)
        if parts and parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts) or path.stem


def _remove_duplicates_from_path(paths: Iterable[str]) -> List[str]:
    used: Set[str] = set()
    out: List[str] = []
    for path in paths:
        if path in used:
            continue
        used.add(path)
        out.append(path)
    return out


def _is_potential_project(path: Path) -> bool:
    for name in _CONTAINS_POTENTIAL_PROJECT:
        try:
            if path.joinpath(name).exists():
                return True
        except OSError:
            continue
    return False


def infer_project_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Infer a project root similarly to Jedi's default project discovery."""

    if path is None:
        check = Path.cwd().absolute()
    else:
        check = Path(path).absolute()

    probable_path: Optional[Path] = None
    first_no_init_file: Optional[Path] = None

    for directory in chain([check], check.parents):
        if first_no_init_file is None:
            try:
                if directory.joinpath("__init__.py").exists():
                    continue
                if not directory.is_file():
                    first_no_init_file = directory
            except OSError:
                pass

        if probable_path is None and _is_potential_project(directory):
            probable_path = directory

    if probable_path is not None:
        return probable_path
    if first_no_init_file is not None:
        return first_no_init_file
    return check if check.is_dir() else check.parent


def remove_python_path_suffix(path: Path) -> Path:
    """Remove importable Python/extension suffixes and ``.pyi`` from a path."""

    for suffix in all_suffixes() + [".pyi"]:
        if path.suffix == suffix:
            return path.with_name(path.stem)
    return path


def _prepare_module_realpath(
    module_path: str | os.PathLike[str],
    realpath_fn=os.path.realpath,
) -> tuple[Optional[str], bool]:
    path = remove_python_path_suffix(Path(module_path).absolute())
    if path.name.startswith("."):
        return None, False

    is_package = path.name == "__init__"
    if is_package:
        path = path.parent

    return realpath_fn(str(path)), is_package


def _transform_realpath_to_dotted(
    resolved_roots: Sequence[str],
    path_str: Optional[str],
    is_package: bool,
) -> tuple[Optional[tuple[str, ...]], bool]:
    if not path_str:
        return None, False

    candidates: List[tuple[str, ...]] = []
    sep = os.sep
    for root_str in resolved_roots:
        if path_str == root_str:
            continue
        # Fast prefix test avoids os.path.commonpath / os.path.relpath overhead
        # on the vast majority of non-matching sys.path roots.
        if root_str.endswith(sep):
            prefix = root_str
        else:
            prefix = root_str + sep
        if not path_str.startswith(prefix):
            continue
        rest = path_str[len(prefix) :]
        if not rest or rest == ".":
            continue
        parts = rest.split(sep)
        if not all(parts):
            continue
        candidates.append(tuple(re.sub(r"-stubs$", "", part) for part in parts))

    if not candidates:
        return None, False
    return min(candidates, key=len), is_package


def transform_path_to_dotted(
    sys_path: Sequence[str], module_path: str | os.PathLike[str]
) -> tuple[Optional[tuple[str, ...]], bool]:
    """Return the shortest dotted import path for a module path.

    Returns ``(None, False)`` when the path is not importable from ``sys_path``.
    The boolean indicates whether the path refers to a package ``__init__``.
    """

    path_str, is_package = _prepare_module_realpath(module_path)
    if not path_str:
        return None, False
    resolved_roots = [
        os.path.realpath(str(Path(root or os.curdir).absolute())) for root in sys_path
    ]
    return _transform_realpath_to_dotted(resolved_roots, path_str, is_package)


def _abs_path(base_file: Optional[str], str_path: str) -> Optional[str]:
    path = Path(str_path)
    if path.is_absolute():
        return str(path)
    if base_file is None or base_file.startswith("<"):
        return None
    return str(Path(base_file).parent.joinpath(path).resolve(strict=False))


def _literal_string_values(node: ast.AST) -> Iterator[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for item in node.elts:
            yield from _literal_string_values(item)


def check_sys_path_modifications(source: str, file_path: Optional[str]) -> List[str]:
    """Detect simple module-level ``sys.path`` additions in source code.

    This follows Jedi's tolerant approach, but remains AST/literal based so it
    never executes analyzed code.
    """
    if "sys" not in source or "path" not in source:
        return []

    from pyflow.language.modules.workspace import parse_source_cached

    try:
        tree = parse_source_cached(source, filename=file_path or "<string>")
    except SyntaxError:
        return []

    paths: List[str] = []
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
            value = node.value
        else:
            targets = []
            value = None

        for target in targets:
            base = target.value if isinstance(target, ast.Subscript) else target
            if (
                isinstance(base, ast.Attribute)
                and base.attr == "path"
                and isinstance(base.value, ast.Name)
                and base.value.id == "sys"
                and value is not None
            ):
                for path in _literal_string_values(value):
                    abs_path = _abs_path(file_path, path)
                    if abs_path is not None:
                        paths.append(abs_path)

        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in {"append", "insert"}
            and isinstance(node.value.func.value, ast.Attribute)
            and node.value.func.value.attr == "path"
            and isinstance(node.value.func.value.value, ast.Name)
            and node.value.func.value.value.id == "sys"
        ):
            args = list(node.value.args)
            if node.value.func.attr == "insert" and len(args) >= 2:
                args = args[1:]
            if args:
                for path in _literal_string_values(args[0]):
                    abs_path = _abs_path(file_path, path)
                    if abs_path is not None:
                        paths.append(abs_path)

    return _remove_duplicates_from_path(paths)


class ProjectContext:
    """Project and import-path context for side-effect-free analysis."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        sys_path: Optional[Sequence[str]] = None,
        added_sys_path: Sequence[str] = (),
        smart_sys_path: bool = True,
        source_files: Optional[Mapping[str, str]] = None,
        workspace_roots: Sequence[str | os.PathLike[str]] = (),
        module_name_overrides: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.path = Path(path).absolute() if path is not None else infer_project_path()
        self._sys_path = list(map(str, sys_path)) if sys_path is not None else None
        self.added_sys_path = [str(p) for p in added_sys_path]
        self.smart_sys_path = smart_sys_path
        self.source_files: Dict[str, str] = _VersionedSourceDict(source_files or {})
        self.module_identity = ModuleIdentityResolver(workspace_roots)
        self.module_name_overrides = {
            os.path.realpath(filename): name
            for filename, name in (module_name_overrides or {}).items()
        }
        self._source_map_cache: Optional[Dict[str, str]] = None
        self._source_map_prefixes: frozenset[str] = frozenset()
        self._source_map_cache_keys: Optional[frozenset[str]] = None
        self._source_map_cache_version: Optional[int] = None
        self._source_map_cache_identity: Optional[int] = None
        self._find_module_cache: Dict[tuple[object, ...], Optional[ModuleResolution]] = {}
        self._find_module_cache_order: List[tuple[object, ...]] = []
        self._max_find_module_cache = 32768
        self._realpath_cache: Dict[str, str] = {}
        self._dir_entries_cache: Dict[str, tuple[int, frozenset[str]]] = {}
        self._resolved_roots_cache: Dict[tuple[str, ...], tuple[str, ...]] = {}
        self._sys_path_mod_cache: Dict[tuple[str, int, int], tuple[str, ...]] = {}
        self._sys_path_cache: Dict[tuple[object, ...], tuple[str, ...]] = {}

    def _dir_has_entry(self, directory: str, name: str) -> bool:
        """Exact-case directory membership check with mtime-validated caching."""
        try:
            mtime_ns = os.stat(directory).st_mtime_ns
        except OSError:
            self._dir_entries_cache.pop(directory, None)
            return False
        cached = self._dir_entries_cache.get(directory)
        if cached is not None and cached[0] == mtime_ns:
            return name in cached[1]
        try:
            entries = frozenset(os.listdir(directory))
        except OSError:
            self._dir_entries_cache.pop(directory, None)
            return False
        if len(self._dir_entries_cache) >= 8192:
            self._dir_entries_cache.clear()
        self._dir_entries_cache[directory] = (mtime_ns, entries)
        return name in entries

    def _dir_entries(self, directory: str) -> Optional[frozenset[str]]:
        """Legacy helper returning directory entry set when readable."""
        try:
            mtime_ns = os.stat(directory).st_mtime_ns
        except OSError:
            self._dir_entries_cache.pop(directory, None)
            return None
        cached = self._dir_entries_cache.get(directory)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
        try:
            entries = frozenset(os.listdir(directory))
        except OSError:
            self._dir_entries_cache.pop(directory, None)
            return None
        if len(self._dir_entries_cache) >= 8192:
            self._dir_entries_cache.clear()
        self._dir_entries_cache[directory] = (mtime_ns, entries)
        return entries

    def _realpath(self, path_str: str) -> str:
        cached = self._realpath_cache.get(path_str)
        if cached is not None:
            return cached
        resolved = os.path.realpath(path_str)
        if len(self._realpath_cache) >= 16384:
            self._realpath_cache.clear()
        self._realpath_cache[path_str] = resolved
        return resolved

    def _resolve_roots(self, roots: Sequence[str]) -> tuple[str, ...]:
        key = tuple(roots)
        cached = self._resolved_roots_cache.get(key)
        if cached is not None:
            return cached
        resolved = tuple(self._realpath(str(Path(root or os.curdir).absolute())) for root in roots)
        if len(self._resolved_roots_cache) >= 64:
            self._resolved_roots_cache.clear()
        self._resolved_roots_cache[key] = resolved
        return resolved

    def with_source_files(self, source_files: Mapping[str, str]) -> "ProjectContext":
        self.source_files.update(source_files)
        self._sys_path_cache.clear()
        return self

    def get_base_sys_path(self) -> List[str]:
        paths = list(sys.path) if self._sys_path is None else list(self._sys_path)
        return [p for p in paths if p != ""]

    def get_sys_path(
        self,
        *,
        script_path: str | os.PathLike[str] | None = None,
        add_parent_paths: bool = True,
        add_init_paths: bool = False,
        source: Optional[str] = None,
    ) -> List[str]:
        """Build an analysis sys.path with Jedi-style project additions."""
        base = self.get_base_sys_path()
        script_key = str(script_path) if script_path is not None else None
        resolved_source = (
            source
            if source is not None
            else (self.source_files.get(script_key) if script_key is not None else None)
        )
        source_sig = (
            (len(resolved_source), hash(resolved_source)) if resolved_source is not None else None
        )
        cache_key = (
            script_key,
            add_parent_paths,
            add_init_paths,
            source_sig,
            self.smart_sys_path,
            tuple(base),
            tuple(self.added_sys_path),
        )
        cached = self._sys_path_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        prefixed: List[str] = []
        suffixed: List[str] = list(self.added_sys_path)

        if self.smart_sys_path:
            root_str = str(self.path)
            prefixed.append(root_str)
            src_str = os.path.join(root_str, "src")
            if (
                self._dir_has_entry(root_str, "src")
                and os.path.isdir(src_str)
                and not self._dir_has_entry(src_str, "__init__.py")
            ):
                prefixed.append(src_str)

            if script_path is not None:
                script_abs = os.path.abspath(str(script_path))
                if add_parent_paths:
                    traversed: List[str] = []
                    root_abs = os.path.abspath(root_str)
                    root_prefix = root_abs if root_abs.endswith(os.sep) else root_abs + os.sep
                    cur_dir = os.path.dirname(script_abs)
                    while cur_dir and cur_dir != root_abs and cur_dir.startswith(root_prefix):
                        if add_init_paths or not self._dir_has_entry(cur_dir, "__init__.py"):
                            traversed.append(cur_dir)
                        parent_dir = os.path.dirname(cur_dir)
                        if parent_dir == cur_dir:
                            break
                        cur_dir = parent_dir
                    suffixed += list(reversed(traversed))

                if resolved_source is not None:
                    mod_key = (script_abs, source_sig[0], source_sig[1])
                    cached_mods = self._sys_path_mod_cache.get(mod_key)
                    if cached_mods is None:
                        cached_mods = tuple(
                            check_sys_path_modifications(resolved_source, script_abs)
                        )
                        if len(self._sys_path_mod_cache) >= 2048:
                            self._sys_path_mod_cache.clear()
                        self._sys_path_mod_cache[mod_key] = cached_mods
                    if cached_mods:
                        suffixed.extend(cached_mods)

        result = _remove_duplicates_from_path(prefixed + base + suffixed)
        if len(self._sys_path_cache) >= 2048:
            self._sys_path_cache.clear()
        self._sys_path_cache[cache_key] = tuple(result)
        return result

    def _project_root_entries(self) -> List[str]:
        roots = [str(self.path)]
        if self.smart_sys_path:
            src_dir = self.path.joinpath("src")
            if src_dir.is_dir() and not src_dir.joinpath("__init__.py").is_file():
                roots.append(str(src_dir))
        roots.extend(self.added_sys_path)
        return roots

    def module_name_from_path(
        self, file_path: str | os.PathLike[str], *, allow_absolute_fallback: bool = True
    ) -> str:
        """Infer an import-qualified module name for a path."""

        file_str = str(file_path)
        if file_str == "<string>" or file_str.startswith("<"):
            return "__pyflow_module__"

        if self.module_name_overrides:
            override = self.module_name_overrides.get(self._realpath(file_str))
            if override is not None:
                return override

        workspace_module = self.module_identity.module_name_from_path(file_str)
        if workspace_module is not None:
            return workspace_module

        path = Path(file_str)
        abs_path = path if path.is_absolute() else path.absolute()

        path_real, is_package = _prepare_module_realpath(abs_path, self._realpath)
        project_roots = self._resolve_roots(self._project_root_entries())
        dotted, _ = _transform_realpath_to_dotted(project_roots, path_real, is_package)
        if dotted is None:
            base_roots = self._resolve_roots(self.get_base_sys_path())
            dotted, _ = _transform_realpath_to_dotted(base_roots, path_real, is_package)
        if dotted:
            parts = list(dotted)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                return ".".join(parts)

        if not allow_absolute_fallback:
            return "main"

        stem = path.stem if path.suffix == ".py" else path.name
        return stem or "__pyflow_module__"

    def resolve_import_name(
        self,
        current_module: str,
        imported_module: Optional[str],
        level: int,
        *,
        current_path: str | os.PathLike[str] | None = None,
    ) -> Optional[str]:
        """Resolve an ``ImportFrom`` module name using PEP 328-style ascents."""

        if level <= 0:
            return imported_module

        effective_module = current_module
        if effective_module == "main" and current_path is not None:
            effective_module = self.module_name_from_path(current_path)

        package_parts = [p for p in effective_module.split(".") if p]
        is_package_module = False
        if package_parts and package_parts[-1] == "__init__":
            package_parts = package_parts[:-1]
            is_package_module = True
        elif current_path is not None:
            is_package_module = Path(current_path).stem == "__init__"
        elif "." not in effective_module and effective_module != "main":
            is_package_module = True

        if package_parts and not is_package_module:
            package_parts = package_parts[:-1]

        ascents = level - 1
        if ascents >= len(package_parts):
            return None

        prefix = ".".join(package_parts[: len(package_parts) - ascents])
        if imported_module:
            return f"{prefix}.{imported_module}" if prefix else imported_module
        return prefix or imported_module

    def _source_map(self) -> Dict[str, str]:
        # The map depends only on the set of source file paths and the (stable)
        # search roots, so it is rebuilt only when new files are registered
        # instead of on every module lookup.  Use O(1) version checking when
        # ``source_files`` is the internal versioned dict so large projects do
        # not allocate and compare an O(F) frozenset on every ``find_module()``.
        source_files = self.source_files
        if isinstance(source_files, _VersionedSourceDict):
            version = (
                source_files._version,
                len(self.module_name_overrides),
                len(self.added_sys_path),
                str(self.path),
            )
            source_id = id(source_files)
            if (
                self._source_map_cache is not None
                and self._source_map_cache_version == version
                and self._source_map_cache_identity == source_id
            ):
                return self._source_map_cache
            current_keys: Optional[frozenset[str]] = None
        else:
            version = None
            source_id = id(source_files)
            current_keys = frozenset(source_files.keys())
            if self._source_map_cache is not None and self._source_map_cache_keys == current_keys:
                return self._source_map_cache
        mapping: Dict[str, str] = {}
        aliases: Dict[str, str] = {}
        ambiguous_aliases: Set[str] = set()
        resolved_roots = self._resolve_roots(
            self._project_root_entries() + self.get_base_sys_path()
        )
        for filename in source_files:
            name = self.module_name_from_path(filename)
            mapping[name] = filename
            if name.endswith(".__init__"):
                mapping[name[: -len(".__init__")]] = filename
            path_real, is_package = _prepare_module_realpath(filename, self._realpath)
            dotted, is_package = _transform_realpath_to_dotted(
                resolved_roots, path_real, is_package
            )
            if dotted:
                candidate = ".".join(
                    dotted[:-1] if is_package and dotted[-1] == "__init__" else dotted
                )
                if candidate:
                    if candidate in aliases and aliases[candidate] != filename:
                        ambiguous_aliases.add(candidate)
                    else:
                        aliases[candidate] = filename
        for alias, filename in aliases.items():
            if alias not in ambiguous_aliases:
                mapping.setdefault(alias, filename)
        prefixes: Set[str] = set()
        for key in mapping:
            parts = key.split(".")
            for end in range(1, len(parts)):
                prefixes.add(".".join(parts[:end]))
        self._source_map_cache = mapping
        self._source_map_prefixes = frozenset(prefixes)
        self._source_map_cache_keys = current_keys
        self._source_map_cache_version = version
        self._source_map_cache_identity = source_id
        return mapping

    def find_module(
        self,
        module_name: str,
        *,
        script_path: str | os.PathLike[str] | None = None,
        source: Optional[str] = None,
        extra_sys_path: Sequence[str] = (),
    ) -> Optional[ModuleResolution]:
        """Resolve a dotted module to a Python source file or namespace package."""

        if not module_name:
            return None

        source_map = self._source_map()
        if module_name in source_map:
            path = source_map[module_name]
            return ModuleResolution(
                module_name=module_name,
                path=path,
                is_package=os.path.basename(path) in {"__init__.py", "__init__.pyi"},
                is_in_memory=True,
            )

        parts = module_name.split(".")
        search_path = self.get_sys_path(script_path=script_path, source=source)
        if extra_sys_path:
            search_path = _remove_duplicates_from_path(list(extra_sys_path) + search_path)

        # Filesystem probing stats many candidate paths; cache both positive
        # and negative lookups keyed by the effective search path tuple so
        # sibling files share probes and missing imports are not re-statted.
        # The in-memory source map is always consulted first above.
        cache_key: tuple[object, ...] = (module_name, tuple(search_path))
        if cache_key in self._find_module_cache:
            return self._find_module_cache[cache_key]

        result: Optional[ModuleResolution] = None
        namespace_paths: List[str] = []
        for root in search_path:
            if not root:
                root = os.curdir
            parent = root
            blocked = False
            for part in parts[:-1]:
                package_dir = os.path.join(parent, part)
                if not self._dir_has_entry(parent, part):
                    blocked = True
                    break
                has_package_init = any(
                    self._dir_has_entry(package_dir, filename)
                    and os.path.isfile(os.path.join(package_dir, filename))
                    for filename in ("__init__.py", "__init__.pyi")
                )
                has_module_file = any(
                    self._dir_has_entry(parent, f"{part}{suffix}")
                    and os.path.isfile(f"{package_dir}{suffix}")
                    for suffix in (".py", ".pyi")
                )
                if has_package_init or (os.path.isdir(package_dir) and not has_module_file):
                    parent = package_dir
                    continue
                blocked = True
                break
            if blocked:
                continue

            leaf = parts[-1]
            base = os.path.join(parent, leaf)
            has_leaf_dir = self._dir_has_entry(parent, leaf)
            init_file = (
                next(
                    (
                        os.path.join(base, filename)
                        for filename in ("__init__.py", "__init__.pyi")
                        if self._dir_has_entry(base, filename)
                        and os.path.isfile(os.path.join(base, filename))
                    ),
                    None,
                )
                if has_leaf_dir
                else None
            )
            if init_file is not None:
                result = ModuleResolution(
                    module_name,
                    os.path.abspath(init_file),
                    is_package=True,
                    namespace_paths=(os.path.abspath(base),),
                )
                break

            module_file = next(
                (
                    f"{base}{suffix}"
                    for suffix in (".py", ".pyi")
                    if self._dir_has_entry(parent, f"{leaf}{suffix}")
                    and os.path.isfile(f"{base}{suffix}")
                ),
                None,
            )
            if module_file is not None:
                result = ModuleResolution(module_name, os.path.abspath(module_file))
                break

            if has_leaf_dir and os.path.isdir(base):
                namespace_paths.append(os.path.abspath(base))
        else:
            if namespace_paths:
                result = ModuleResolution(
                    module_name,
                    None,
                    is_package=True,
                    is_namespace=True,
                    namespace_paths=tuple(_remove_duplicates_from_path(namespace_paths)),
                )

        if result is not None:
            self._find_module_cache[cache_key] = result
            self._find_module_cache_order.append(cache_key)
            if len(self._find_module_cache_order) > self._max_find_module_cache:
                for stale_key in self._find_module_cache_order[: -self._max_find_module_cache]:
                    self._find_module_cache.pop(stale_key, None)
                self._find_module_cache_order = self._find_module_cache_order[
                    -self._max_find_module_cache :
                ]
        return result

    def iter_imported_modules(
        self,
        tree: ast.AST,
        *,
        current_module: str,
        current_path: str | os.PathLike[str] | None = None,
    ) -> Iterator[str]:
        """Yield import-reachable modules from module-scope imports."""

        yielded: Set[str] = set()

        def emit(name: Optional[str]) -> Iterator[str]:
            if name and name not in yielded:
                yielded.add(name)
                yield name

        for node in iter_import_nodes_in_scope(getattr(tree, "body", ()) or ()):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield from emit(alias.name)
            elif isinstance(node, ast.ImportFrom):
                resolved = self.resolve_import_name(
                    current_module,
                    node.module or "",
                    node.level,
                    current_path=current_path,
                )
                yield from emit(resolved)
                if resolved:
                    resolved_mod = self.find_module(resolved, script_path=current_path)
                    if (resolved_mod is not None and resolved_mod.is_package) or (
                        resolved_mod is None and resolved in self._source_map_prefixes
                    ):
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            candidate = f"{resolved}.{alias.name}"
                            if self.find_module(candidate, script_path=current_path):
                                yield from emit(candidate)
