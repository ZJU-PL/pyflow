"""Consistent path exclusions for CLI source discovery."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from time import monotonic
from typing import Iterable

SECURITY_DEFAULT_EXCLUDES = (
    ".*",
    "__pycache__",
    "venv",
    "env",
    "node_modules",
    "build",
    "dist",
    "test",
    "tests",
)


def exclusion_patterns(values: str | Iterable[str] | None) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    return tuple(
        part.strip().rstrip("/")
        for value in values or ()
        for part in value.split(",")
        if part.strip().rstrip("/")
    )


def path_is_excluded(path: str | Path, patterns: Iterable[str], root: str | Path) -> bool:
    """Match basenames, directory components, globs, and rooted paths."""
    absolute = Path(path).absolute()
    try:
        relative = absolute.relative_to(Path(root).absolute()).as_posix()
    except ValueError:
        relative = Path(path).as_posix()
    for pattern in patterns:
        normalized = pattern.removeprefix("./").rstrip("/")
        if Path(normalized).is_absolute():
            target = Path(normalized).as_posix()
            if fnmatch.fnmatch(absolute.as_posix(), target) or absolute.as_posix().startswith(
                target + "/"
            ):
                return True
        elif "/" not in normalized:
            if any(fnmatch.fnmatch(part, normalized) for part in Path(relative).parts):
                return True
        elif fnmatch.fnmatch(relative, normalized) or relative.startswith(normalized + "/"):
            return True
    return False


def discover_python_files(
    root: Path,
    *,
    recursive: bool,
    include: Iterable[str] = ("*.py",),
    suffixes: Iterable[str] = (".py",),
    exclude: Iterable[str] = (),
    follow_symlinks: bool = False,
    skip_symlinks: bool = False,
    deadline: float | None = None,
) -> list[Path]:
    import os

    include_patterns = tuple(include)
    suffix_patterns = tuple(suffixes)
    exclude_patterns = tuple(exclude)

    def _matches_include(name: str) -> bool:
        if suffix_patterns and not any(name.endswith(suffix) for suffix in suffix_patterns):
            return False
        if suffix_patterns == (".py",) and include_patterns == ("*.py",):
            return True
        return any(fnmatch.fnmatch(name, pattern) for pattern in include_patterns)

    if skip_symlinks and root.is_symlink():
        return []
    if root.is_file():
        return (
            [root]
            if _matches_include(root.name)
            and not path_is_excluded(root, exclude_patterns, root.parent)
            else []
        )
    if not root.is_dir():
        return []

    files = []
    # Only real ancestor cycles are pruned.  Two symlink aliases of the same
    # directory are both indexed because either may be a valid import path.
    ancestor_reals: dict[str, frozenset[str]] = {}
    for current, directories, names in os.walk(root, followlinks=follow_symlinks):
        if deadline is not None and monotonic() >= deadline:
            break
        if follow_symlinks:
            parent = os.path.dirname(current)
            chain = ancestor_reals.get(parent, frozenset())
            real = os.path.realpath(current)
            if real in chain:
                directories[:] = []
                continue
            ancestor_reals[current] = chain | {real}
        directories[:] = (
            sorted(
                name
                for name in directories
                if not (skip_symlinks and os.path.islink(os.path.join(current, name)))
                and not path_is_excluded(Path(current, name), exclude_patterns, root)
            )
            if recursive
            else []
        )
        for name in sorted(names):
            if deadline is not None and monotonic() >= deadline:
                return files
            if (
                _matches_include(name)
                and not (skip_symlinks and os.path.islink(os.path.join(current, name)))
                and not path_is_excluded(Path(current, name), exclude_patterns, root)
            ):
                files.append(Path(current, name))
    return files
