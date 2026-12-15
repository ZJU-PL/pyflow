"""Represent module namespaces and resolve imports to source or stub files."""

import ast
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pyflow.frontend.resolution import (
    bundled_kcfa_stdlib_root,
    is_bundled_stub_path as _shared_is_bundled_stub_path,
)
from pyflow.analysis.alias.kcfa.utils.common import (
    builtin_module_names,
    is_src_file,
)


def get_root(path: str, names: List[str]) -> str:
    """Remove a module namespace suffix from ``path`` to recover its root."""
    prev_num = len(names)
    path_obj = Path(path)
    if path_obj.name == "__init__.py":
        module_path = path_obj.parent
    elif path_obj.suffix == ".py":
        module_path = path_obj.with_suffix("")
    else:
        module_path = path_obj
    parts = module_path.parts
    root_parts = parts[:-prev_num] if prev_num <= len(parts) else parts
    if not root_parts:
        return path_obj.anchor if path_obj.is_absolute() else ""
    return str(Path(*root_parts))


class Namespace:
    """Interned dotted module name represented as path-like components."""

    names: List[str]
    empty_ns = None

    ns_dict: Dict[str, "Namespace"] = {}

    def __init__(self, names):
        assert len(names) > 0, "Cannot  construct empty namespace"
        self.names = names
        self.ns_dict[".".join(names)] = self

    def __str__(self):
        return ".".join(self.names)

    @classmethod
    def build(cls, names: List[str]) -> "Namespace":
        name_str = ".".join(names)
        if name_str in cls.ns_dict:
            return cls.ns_dict[name_str]
        else:
            return cls(names)

    @classmethod
    def from_str(cls, name_str: str) -> "Namespace":
        return cls.build(name_str.split("."))

    @classmethod
    def from_path(cls, filename: str) -> "Namespace":
        path_obj = Path(filename)
        if path_obj.name == "__init__.py":
            module_path = path_obj.parent
        elif path_obj.suffix == ".py":
            module_path = path_obj.with_suffix("")
        else:
            module_path = path_obj
        parts = [p for p in module_path.parts if p and p != "."]
        if parts and parts[0] == os.sep:
            parts = parts[1:]
        if not parts:
            if path_obj.stem:
                parts = [path_obj.stem]
            else:
                parts = ["__main__"]
        return cls.build(parts)

    def to_str(self):
        return ".".join(self.names)

    def __str__(self):
        return self.to_str()

    def __repr__(self) -> str:
        return self.to_str()

    def to_filepath(self, rootpath: Optional[str] = None) -> str:
        path = f'{"/".join(self.names)}.py'
        if rootpath is not None:
            path = os.path.join(rootpath, path)
        return path

    def to_dirpath(self, rootpath: Optional[str] = None) -> str:
        path = f'{"/".join(self.names)}/__init__.py'
        if rootpath is not None:
            path = os.path.join(rootpath, path)
        return path

    def base(self):
        return self.names[0]

    def relative_ns(self, names: List[str], level: int) -> "Namespace":
        if level < 0 or len(self.names) < level:
            raise ValueError(f"relative import level {level} is outside package {self.to_str()!r}")

        # ``from . import name`` has an empty module part.  The package is
        # still determined by ``level``, so step out of the importing module.
        if len(names) == 1 and names[0] == "":
            if level <= 0:
                return self
            if len(self.names) <= level:
                raise ValueError(
                    f"relative import level {level} is outside package {self.to_str()!r}"
                )
            return self.build(self.names[:-level])

        if level > 0:
            return self.build(self.names[:-level] + names)
        else:
            return self.build(self.names + names)

    def next_ns(self, names: List[str]) -> "Namespace":
        return self.build(self.names + names)

    def subns(self, name):
        assert len(name) > 0
        return Namespace(self.names + [name])

    def prev_ns(self) -> "Namespace":
        assert len(self.names) > 0
        return Namespace(self.names[:-1])

    def get_name(self) -> str:
        assert len(self.names) > 0
        return self.names[-1]


class NamespaceManager:
    """Resolve absolute and relative imports across project and stub paths.

    Results are cached in namespace-to-path and dotted-name indexes. Standard
    library models can be preferred or used only when real modules are absent.
    """

    homepath: str
    paths: List[str]
    names2path: Dict[str, str]
    ns2path: Dict[Namespace, str]
    resolved_paths: Dict[str, Optional[str]]
    mock_root: Path
    framework_stub_roots: Tuple[Path, ...]
    mock_libs: bool
    prefer_mock_libs: bool

    def build(
        self,
        homepath: str,
        paths: Optional[List[str]],
        mock_libs: bool = True,
        prefer_mock_libs: bool = False,
        framework_stub_roots: Optional[Sequence[str | Path]] = None,
    ):
        """Initialize search roots, caches, and standard-library/framework stub policy."""
        self.homepath = homepath
        self.paths = [homepath] + (paths or [])
        self.names2path = {}
        self.ns2path = {}
        self.resolved_paths = {}
        self.mock_libs = mock_libs
        self.prefer_mock_libs = prefer_mock_libs
        self.mock_root = bundled_kcfa_stdlib_root()
        default_frameworks_root = self.mock_root.parent / "frameworks"
        configured_roots = [Path(root) for root in (framework_stub_roots or ())]
        if default_frameworks_root not in configured_roots:
            configured_roots.append(default_frameworks_root)
        self.framework_stub_roots = tuple(configured_roots)

    # path to namespace
    def get_module(self, filepath: str) -> Namespace:
        full_path = filepath
        if not os.path.isabs(filepath):
            for path in self.paths:
                cur_path = os.path.join(path, filepath)
                if (is_src_file(cur_path) and os.path.isfile(cur_path)) or os.path.isdir(cur_path):
                    full_path = cur_path
                    break
        ns = Namespace.from_str(full_path)
        return ns

    def get_ns2path(self, ns: Namespace) -> str:
        return self.names2path[ns.to_str()]

    def set_entry_module(self, module_path: str, root_path: str) -> Namespace:
        """Register and return the namespace of the analysis entry module."""
        norm_root = os.path.normpath(root_path)
        norm_mod = os.path.normpath(module_path)
        prefix = norm_root if norm_root.endswith(os.sep) else norm_root + os.sep
        if norm_mod.startswith(prefix):
            rel_module_path = norm_mod[len(prefix) :]
        else:
            rel_module_path = module_path
        ns = Namespace.from_path(rel_module_path)
        self.ns2path[ns] = module_path
        self.names2path[ns.to_str()] = module_path
        return ns

    def _cache_ns_path(self, ns: Namespace, path: str) -> str:
        self.ns2path[ns] = path
        self.names2path[ns.to_str()] = path
        self.resolved_paths[ns.to_str()] = path
        return path

    @staticmethod
    def _has_exact_case_path(rootpath: str, parts: Sequence[str]) -> bool:
        """Verify relative path components match on-disk casing (avoids macOS/Windows collisions)."""
        current = rootpath
        try:
            for part in parts:
                if part not in os.listdir(current):
                    return False
                current = os.path.join(current, part)
        except OSError:
            return False
        return True

    @staticmethod
    def _is_pep420_package_dir(rootpath: str, parts: Sequence[str]) -> bool:
        """Return whether ``rootpath/parts`` is a PEP 420 namespace package directory."""
        if not parts:
            return False
        dir_path = os.path.join(rootpath, *parts)
        if not os.path.isdir(dir_path) or not NamespaceManager._has_exact_case_path(
            rootpath, parts
        ):
            return False
        try:
            for entry in os.listdir(dir_path):
                if entry.startswith(".") or entry == "__pycache__":
                    continue
                full = os.path.join(dir_path, entry)
                if entry.endswith(".py") or os.path.isdir(full):
                    return True
        except OSError:
            return False
        return False

    def find_ns_in_path(self, paths: List[str], ns: Namespace) -> Optional[str]:
        file_parts = [*ns.names[:-1], f"{ns.names[-1]}.py"]
        dir_parts = [*ns.names, "__init__.py"]
        for path in paths:
            file_path = ns.to_filepath(rootpath=path)
            if os.path.isfile(file_path) and self._has_exact_case_path(path, file_parts):
                return self._cache_ns_path(ns, file_path)
            dir_path = ns.to_dirpath(rootpath=path)
            if os.path.isfile(dir_path) and self._has_exact_case_path(path, dir_parts):
                return self._cache_ns_path(ns, dir_path)
        for path in paths:
            if self._is_pep420_package_dir(path, ns.names):
                return self._cache_ns_path(ns, os.path.join(path, *ns.names))
        # A builtin parent does not make all of its attributes submodules.
        # Otherwise "from itertools import repeat" resolves a nonexistent
        # itertools.repeat module instead of the function in the bundled stub.
        if ns.to_str() in builtin_module_names():
            return self._cache_ns_path(ns, f"__builtin__.{ns.to_str()}")
        return None

    @classmethod
    def _find_stub_in_root(cls, stub_root: Path, ns: Namespace) -> Optional[str]:
        if not stub_root.exists():
            return None
        root_str = str(stub_root)
        file_path = ns.to_filepath(rootpath=root_str)
        if os.path.isfile(file_path) and cls._has_exact_case_path(
            root_str, [*ns.names[:-1], f"{ns.names[-1]}.py"]
        ):
            return file_path
        dir_path = ns.to_dirpath(rootpath=root_str)
        if os.path.isfile(dir_path) and cls._has_exact_case_path(
            root_str, [*ns.names, "__init__.py"]
        ):
            return dir_path
        return None

    def _find_mock_path(self, ns: Namespace) -> Optional[str]:
        if not self.mock_libs:
            return None
        if not self.mock_root.exists():
            return None
        if ns.to_str() == "os.path":
            return str(self.mock_root / "posixpath.py")
        return self._find_stub_in_root(self.mock_root, ns)

    def _find_framework_stub_path(self, ns: Namespace) -> Optional[str]:
        if not self.mock_libs:
            return None
        for stub_root in self.framework_stub_roots:
            matched = self._find_stub_in_root(stub_root, ns)
            if matched is not None:
                return matched
        return None

    def _resolve_import_path(self, ns: Namespace) -> Optional[str]:
        name = ns.to_str()
        if name in self.resolved_paths:
            return self.resolved_paths[name]

        if not self.mock_libs:
            result = self.find_ns_in_path(self.paths, ns)
        elif self.prefer_mock_libs:
            mock_path = self._find_mock_path(ns)
            if mock_path is not None:
                result = self._cache_ns_path(ns, mock_path)
            else:
                result = self.find_ns_in_path(self.paths, ns)
        else:
            result = self.find_ns_in_path(self.paths, ns)
            if result is None or (isinstance(result, str) and result.startswith("__builtin__.")):
                mock_path = self._find_mock_path(ns)
                if mock_path is not None:
                    result = self._cache_ns_path(ns, mock_path)

        # Third-party framework stubs only act as fallbacks when neither the
        # analyzed project/library paths nor stdlib stubs provide the module.
        if result is None and self.mock_libs:
            fw_path = self._find_framework_stub_path(ns)
            if fw_path is not None:
                result = self._cache_ns_path(ns, fw_path)

        # Negative results are stable because a manager's search roots and
        # stub policy do not change during a pipeline run.
        self.resolved_paths[name] = result
        return result

    def resolve_import(self, name: str) -> Optional[Tuple[Namespace, str]]:
        """
        Resolve import from name to namespace and path.

        Args:
            name: Name of the module to import

        Returns:
            Tuple[Namespace, str]: Namespace and path of the imported module
        """
        ns = Namespace.from_str(name)
        path = self._resolve_import_path(ns)
        if path is not None:
            return ns, path
        return None

    def resolve_importfrom(self, module: str, name: str) -> Optional[Tuple[Namespace, str]]:
        """
        Resolve import from module.name to name.

        Args:
            module: Module name
            name: Name of the item to import

        Returns:
            Tuple[Namespace, str]: Namespace and path of the imported module
        """
        mod_ns = Namespace.from_str(module)
        succ_mod_ns = mod_ns.next_ns([name])
        succ_mod_path = self._resolve_import_path(succ_mod_ns)
        mod_path = self._resolve_import_path(mod_ns)
        if succ_mod_path is not None:
            return succ_mod_ns, succ_mod_path
        elif mod_path is not None:
            return mod_ns, mod_path
        return None

    def resolve_rel_importfrom(
        self, cur_ns: Namespace, module: str, name: str, level: int
    ) -> Optional[Tuple[Namespace, str]]:
        """
        Resolve relative import from cur_ns to module.name with level.

        Args:
            cur_ns: Current namespace
            module: Module name
            name: Name of the item to import
            level: Level of the relative import

        Returns:
            Tuple[Namespace, str]: Namespace and path of the imported module
        """
        cur_path = self.ns2path[cur_ns]
        is_root_init = cur_ns.names == ["__init__"] and (
            cur_path.endswith("__init__.py") or os.path.isdir(cur_path)
        )
        if is_root_init:
            if level > 1:
                raise ValueError(
                    f"relative import level {level} is outside package {cur_ns.to_str()!r}"
                )
            mod_parts = [part for part in module.split(".") if part]
            rel_ns = Namespace.build(mod_parts) if mod_parts else None
            root_path = os.path.dirname(cur_path) if cur_path.endswith("__init__.py") else cur_path
            if rel_ns is None:
                if name:
                    succ_rel_ns = Namespace.build([name])
                    succ_file = succ_rel_ns.to_filepath(root_path)
                    if os.path.isfile(succ_file) and self._has_exact_case_path(
                        root_path, [f"{name}.py"]
                    ):
                        return succ_rel_ns, self._cache_ns_path(succ_rel_ns, succ_file)
                    succ_init = succ_rel_ns.to_dirpath(root_path)
                    if os.path.isfile(succ_init) and self._has_exact_case_path(
                        root_path, [name, "__init__.py"]
                    ):
                        return succ_rel_ns, self._cache_ns_path(succ_rel_ns, succ_init)
                    if self._is_pep420_package_dir(root_path, [name]):
                        return succ_rel_ns, self._cache_ns_path(
                            succ_rel_ns, os.path.join(root_path, name)
                        )
                return None
        else:
            if cur_path.endswith("__init__.py") or os.path.isdir(cur_path):
                level -= 1
            rel_ns = cur_ns.relative_ns(module.split("."), level)
            root_path = get_root(cur_path, cur_ns.names)
        rel_ns_file = rel_ns.to_filepath(root_path)
        if os.path.isfile(rel_ns_file) and self._has_exact_case_path(
            root_path, [*rel_ns.names[:-1], f"{rel_ns.names[-1]}.py"]
        ):
            return rel_ns, self._cache_ns_path(rel_ns, rel_ns_file)

        rel_ns_dir_init = rel_ns.to_dirpath(root_path)
        rel_ns_dir = os.path.dirname(rel_ns_dir_init)
        has_rel_init = os.path.isfile(rel_ns_dir_init) and self._has_exact_case_path(
            root_path, [*rel_ns.names, "__init__.py"]
        )
        has_rel_pep420 = self._is_pep420_package_dir(root_path, rel_ns.names)
        if has_rel_init or (name and (has_rel_pep420 or os.path.isdir(rel_ns_dir))):
            succ_rel_ns = rel_ns.next_ns([name])
            succ_file = succ_rel_ns.to_filepath(root_path)
            if os.path.isfile(succ_file) and self._has_exact_case_path(
                root_path, [*succ_rel_ns.names[:-1], f"{succ_rel_ns.names[-1]}.py"]
            ):
                return succ_rel_ns, self._cache_ns_path(succ_rel_ns, succ_file)

            succ_init = succ_rel_ns.to_dirpath(root_path)
            if os.path.isfile(succ_init) and self._has_exact_case_path(
                root_path, [*succ_rel_ns.names, "__init__.py"]
            ):
                return succ_rel_ns, self._cache_ns_path(succ_rel_ns, succ_init)

            if self._is_pep420_package_dir(root_path, succ_rel_ns.names):
                return succ_rel_ns, self._cache_ns_path(
                    succ_rel_ns, os.path.join(root_path, *succ_rel_ns.names)
                )

            if has_rel_init:
                return rel_ns, self._cache_ns_path(rel_ns, rel_ns_dir_init)
            if has_rel_pep420:
                return rel_ns, self._cache_ns_path(rel_ns, os.path.join(root_path, *rel_ns.names))

        return None

    def get_import(self, cur_ns: Namespace, ir: Any) -> Optional[Tuple[Namespace, str]]:
        """
        Get namespace and path of the imported module from cur_ns and ir.

        Args:
            cur_ns: Current namespace
            ir: Import statement (``ImportModule`` or legacy ``IRImport``)

        Returns:
            Tuple[Namespace, str]: Namespace and path of the imported module
        """
        stmt = getattr(ir, "stmt", None)
        is_plain_import = (
            isinstance(stmt, ast.Import)
            if stmt is not None
            else (getattr(ir, "module", None) is None and int(getattr(ir, "level", 0) or 0) == 0)
        )
        if is_plain_import:
            return self.resolve_import(ir.name)
        is_from_import = isinstance(stmt, ast.ImportFrom) or stmt is None
        if is_from_import:
            mod_name = getattr(ir, "module", None) or ""
            level = int(getattr(ir, "level", 0) or 0)
            if level == 0:
                return self.resolve_importfrom(mod_name, ir.name)
            try:
                return self.resolve_rel_importfrom(cur_ns, mod_name, ir.name, level)
            except ValueError:
                # Relative import climbs above the import root; leave the
                # module unresolved so the pipeline can report it.
                return None
        return None

    def is_bundled_stub_path(self, filepath: str) -> bool:
        """Return True when ``filepath`` belongs to bundled stdlib or framework stubs."""
        roots: List[Path] = []
        if hasattr(self, "mock_root") and self.mock_root is not None:
            roots.append(self.mock_root)
        roots.extend(getattr(self, "framework_stub_roots", ()) or ())
        return _shared_is_bundled_stub_path(filepath, stub_roots=roots)
