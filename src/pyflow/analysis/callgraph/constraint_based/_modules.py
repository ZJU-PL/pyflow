"""Module discovery, import resolution, and import binding."""

from __future__ import annotations

import os
import time
import tokenize
from collections import defaultdict, deque
from typing import Dict, Iterable, Mapping, Optional, Set, Tuple

from pyflow.frontend.canonical import CanonicalLoweringSession, prepare_module_lowering
from pyflow.frontend.resolution import (
    is_stdlib_module_name,
    is_stdlib_path,
    is_within_path,
)
from pyflow.ir.canonical import ImportModule
from pyflow.language.modules.workspace import (
    discover_source_roots as _shared_discover_source_roots,
    parse_source_cached,
)

from .model import (
    AbstractValue,
    CLASS_KIND,
    MODULE_KIND,
    ModuleInfo,
    make_class,
    make_func,
    make_module,
)


def _strip_subscript_suffix(expr_text: str) -> str:
    """Strip a single trailing balanced subscript suffix (e.g. ``Base[int]`` -> ``Base``)."""
    text = expr_text.strip()
    if not text.endswith("]"):
        return text
    depth = 0
    for idx in range(len(text) - 1, -1, -1):
        ch = text[idx]
        if ch == "]":
            depth += 1
        elif ch == "[":
            depth -= 1
            if depth == 0:
                return text[:idx].strip()
    return text


class _ModuleAnalysisMixin:
    """Load modules and model import bindings."""

    def _parse_module_source(self, source: str, path: Optional[str]):
        """Reuse the parsed tree inspected for import-root discovery during loading."""
        key = os.path.realpath(path) if path else "<string>"
        if key not in self._source_trees:
            try:
                self._source_trees[key] = parse_source_cached(source, filename=key)
            except SyntaxError as exc:
                # Do not retain discovery/loading frames in cached tracebacks.
                self._source_trees[key] = type(exc)(*exc.args)
        tree = self._source_trees[key]
        if isinstance(tree, SyntaxError):
            raise type(tree)(*tree.args)
        return tree

    def _build_module_info(
        self,
        module_name: str,
        source: str,
        path: Optional[str],
    ) -> ModuleInfo:
        """Lower a module into a lazy canonical IR session and record import targets."""
        tree = self._parse_module_source(source, path)
        session: CanonicalLoweringSession = prepare_module_lowering(
            tree,
            qualname=module_name,
            name=module_name.rsplit(".", 1)[-1],
            filename=path or "<module>",
            flow_sensitive_ssa=True,
            lazy_functions=True,
        )
        imported_targets: list[str] = []
        seen: Set[str] = set()
        for imported in self.project_context.iter_imported_modules(
            tree,
            current_module=module_name,
            current_path=path,
        ):
            parts = imported.split(".")
            for end in range(1, len(parts) + 1):
                candidate = ".".join(parts[:end])
                if candidate not in seen:
                    seen.add(candidate)
                    imported_targets.append(candidate)
        return ModuleInfo(
            name=module_name,
            session=session,
            graph=session.module_graph,
            path=path,
            imported_modules=tuple(imported_targets),
        )

    def _discover_source_roots(self, import_root: str) -> tuple[str, ...]:
        """Infer shared search/identity roots from project-local import evidence."""
        return _shared_discover_source_roots(
            import_root,
            self.additional_sources,
            entry_path=self.entry_path,
            entry_source=self.source_code if self.entry_path else None,
            parse_fn=self._parse_module_source,
        )

    def _distinct_source_module_names(self, import_root: str) -> Dict[str, str]:
        """Keep colliding companion namespaces (e.g. scripts/) project-qualified.

        Two components can each have scripts/check_imports.py. Adding both
        components as import roots must not silently discard one of those files.
        """
        paths = {os.path.realpath(path) for path in self.additional_sources}
        if self.entry_path:
            paths.add(os.path.realpath(self.entry_path))
        names = {path: self.project_context.module_name_from_path(path) for path in sorted(paths)}
        by_name = defaultdict(list)
        for path, name in names.items():
            by_name[name].append(path)
        conflicting_heads = {
            name.split(".")[0] for name, files in by_name.items() if len(files) > 1
        }
        overrides = {}
        for path, name in names.items():
            if name.split(".")[0] not in conflicting_heads or not is_within_path(path, import_root):
                continue
            parts = os.path.relpath(path, os.path.realpath(import_root)).split(os.sep)
            parts[-1] = os.path.splitext(parts[-1])[0]
            if parts[-1] == "__init__":
                parts.pop()
            overrides[path] = ".".join(parts)
        return overrides

    def _load_modules(self) -> None:
        """
        BFS-load import-reachable modules rooted at the entry module.

        Parsing/IO failures are treated conservatively by skipping the module
        (analysis continues with whatever symbols were available).
        """
        entry_name = self.entry_module_name
        self.modules[entry_name] = self._build_module_info(
            entry_name, self.source_code, self.entry_path
        )

        if not self.entry_path:
            return

        real_project_root = os.path.realpath(self.project_root)
        entry_path = os.path.realpath(self.entry_path)
        modules_by_path = {entry_path: entry_name}
        modules_by_inode: Dict[tuple[int, int], str] = {}
        try:
            st = os.stat(entry_path)
            modules_by_inode[(st.st_dev, st.st_ino)] = entry_name
        except OSError:
            pass
        for source_path, source in sorted(self.additional_sources.items()):
            normalized_path = os.path.realpath(source_path)
            if normalized_path in modules_by_path:
                continue
            file_inode: Optional[tuple[int, int]] = None
            try:
                st = os.stat(normalized_path)
                file_inode = (st.st_dev, st.st_ino)
            except OSError:
                pass
            if file_inode is not None and file_inode in modules_by_inode:
                continue
            module_name = self.project_context.module_name_from_path(normalized_path)
            if module_name in self.modules:
                continue
            try:
                module_info = self._build_module_info(module_name, source, normalized_path)
            except SyntaxError as exc:
                self.diagnostics.append(f"Skipped {normalized_path}: {exc}")
                continue
            self.modules[module_name] = module_info
            modules_by_path[normalized_path] = module_name
            if file_inode is not None:
                modules_by_inode[file_inode] = module_name

        if not self.options.follow_imports:
            return

        queue: deque[str] = deque(self.modules)
        initial_modules = set(self.modules)
        visited: Set[str] = set()
        load_deadline = getattr(self, "_load_deadline", None)
        entry_direct_imports = getattr(self, "_entry_direct_import_modules", None)
        if entry_direct_imports is None:
            entry_direct_imports = set()
            self._entry_direct_import_modules = entry_direct_imports
        stub_path_cache: Dict[tuple[str, Optional[str]], Optional[str]] = {}
        find_res_cache: Dict[tuple[str, Optional[str]], object] = {}

        while queue:
            module_name = queue.popleft()
            if module_name in visited:
                continue
            visited.add(module_name)
            if (
                load_deadline is not None
                and module_name not in initial_modules
                and time.monotonic() >= load_deadline
            ):
                self.diagnostics.append(
                    "Stopped transitive module loading at time budget "
                    f"({len(self.modules)} modules)"
                )
                break

            module_info = self.modules.get(module_name)
            if not module_info:
                continue

            is_entry_module = module_name == self.entry_module_name
            script_dir = os.path.dirname(module_info.path) if module_info.path else None
            for imported in self._iter_imported_modules(module_info):
                if (
                    load_deadline is not None
                    and module_name not in initial_modules
                    and time.monotonic() >= load_deadline
                ):
                    self.diagnostics.append(
                        "Stopped transitive module loading at time budget "
                        f"({len(self.modules)} modules)"
                    )
                    return
                if imported in self.modules or imported in self.module_aliases:
                    if is_entry_module:
                        resolved_target = self.module_aliases.get(imported, imported)
                        entry_direct_imports.add(resolved_target)
                    continue
                if is_entry_module:
                    entry_direct_imports.add(imported)
                res_key = (imported, script_dir)
                if res_key not in find_res_cache:
                    find_res_cache[res_key] = self.project_context.find_module(
                        imported,
                        script_path=module_info.path,
                    )
                resolution = find_res_cache[res_key]
                resolved_source_path = (
                    str(resolution.path)
                    if resolution is not None and resolution.path is not None
                    else None
                )
                is_project_local = resolved_source_path is not None and is_within_path(
                    resolved_source_path, self.project_root, real_root=real_project_root
                )
                if self.options.skip_stdlib_modules and not is_project_local:
                    if is_stdlib_module_name(imported):
                        continue
                    if resolved_source_path is not None and is_stdlib_path(resolved_source_path):
                        continue
                if resolved_source_path is None:
                    stub_key = (imported, script_dir)
                    if stub_key not in stub_path_cache:
                        stub_path_cache[stub_key] = self.stub_resolver.resolve_path(
                            imported,
                            script_path=module_info.path,
                        )
                    imported_path = stub_path_cache[stub_key]
                    if imported_path is None:
                        continue
                else:
                    imported_path = resolved_source_path
                    if not imported_path.endswith(".pyi"):
                        if not (self.options.skip_external_modules and not is_project_local):
                            stub_key = (imported, script_dir)
                            if stub_key not in stub_path_cache:
                                stub_path_cache[stub_key] = self.stub_resolver.resolve_path(
                                    imported,
                                    script_path=module_info.path,
                                )
                            stub_path = stub_path_cache[stub_key]
                            if stub_path is not None:
                                imported_path = stub_path
                if (
                    self.options.skip_stdlib_modules
                    and not is_project_local
                    and is_stdlib_path(str(imported_path))
                ):
                    continue
                if self.options.skip_external_modules and not is_within_path(
                    str(imported_path), self.project_root, real_root=real_project_root
                ):
                    continue
                normalized_path = os.path.realpath(imported_path)
                file_inode = None
                try:
                    st = os.stat(normalized_path)
                    file_inode = (st.st_dev, st.st_ino)
                except OSError:
                    pass
                existing_mod = modules_by_path.get(normalized_path)
                if existing_mod is None and file_inode is not None:
                    existing_mod = modules_by_inode.get(file_inode)
                if existing_mod is not None:
                    self.module_aliases[imported] = existing_mod
                    continue
                try:
                    with tokenize.open(imported_path) as handle:
                        src = handle.read()
                except (OSError, UnicodeError, SyntaxError) as exc:
                    self.diagnostics.append(f"Skipped {normalized_path}: {exc}")
                    continue
                try:
                    module_info = self._build_module_info(imported, src, imported_path)
                except SyntaxError as exc:
                    self.diagnostics.append(f"Skipped {normalized_path}: {exc}")
                    continue

                self.modules[imported] = module_info
                modules_by_path[normalized_path] = imported
                if file_inode is not None:
                    modules_by_inode[file_inode] = imported
                queue.append(imported)

    def _iter_imported_modules(self, module_info: ModuleInfo) -> Iterable[str]:
        """Yield imported module names and the enclosing packages of each name."""
        return module_info.imported_modules

    def _resolve_import_module_name(
        self, current_module: str, imported_module: Optional[str], level: int
    ) -> Optional[str]:
        """
        Resolve relative import targets to absolute module names when possible.

        The logic mirrors Python package semantics approximately and intentionally
        falls back conservatively when package/module boundaries are ambiguous.
        """
        module_info = self.modules.get(current_module)
        current_path = module_info.path if module_info else None
        resolved = self.project_context.resolve_import_name(
            current_module,
            imported_module,
            level,
            current_path=current_path,
        )
        return self.module_aliases.get(resolved, resolved)

    def _resolve_module_file(self, module_name: str) -> Optional[str]:
        """Map module name to a `.py` or package `__init__.py` under project root."""
        if not module_name:
            return None

        cache = getattr(self, "_module_file_cache", None)
        if cache is None:
            cache = {}
            self._module_file_cache = cache
        if module_name in cache:
            return cache[module_name]

        stub_path = self.stub_resolver.resolve_path(module_name)
        if stub_path is not None:
            cache[module_name] = stub_path
            return stub_path

        resolution = self.project_context.find_module(module_name)
        resolved = resolution.path if resolution is not None else None
        cache[module_name] = resolved
        return resolved

    def _eval_expr_text_static(
        self, expr_text: str, env: Mapping[str, Set[AbstractValue]]
    ) -> Set[AbstractValue]:
        """Resolve dotted identifiers/subscripted base texts against a binding map."""
        base_text = _strip_subscript_suffix(expr_text)
        if not base_text:
            return set()
        parts = [part.strip() for part in base_text.split(".")]
        if not parts or any(not part.isidentifier() for part in parts):
            return set()
        current: Set[AbstractValue] = set(env.get(parts[0], ()))
        for attr in parts[1:]:
            if not current:
                return set()
            next_vals: Set[AbstractValue] = set()
            for base_value in current:
                if base_value.kind == MODULE_KIND:
                    module_bindings = self.module_bindings.get(base_value.name, {})
                    next_vals.update(module_bindings.get(attr, set()))
                    nested_module = f"{base_value.name}.{attr}"
                    if nested_module in self.modules:
                        next_vals.add(make_module(nested_module))
                elif base_value.kind == CLASS_KIND:
                    next_vals.update(self.class_fields.get(base_value.name, {}).get(attr, set()))
                    nested_class = f"{base_value.name}.{attr}"
                    if nested_class in self.classes:
                        next_vals.add(make_class(nested_class))
            current = next_vals
        return current

    def _register_imported_module_chain(self, module_name: str) -> None:
        if not module_name:
            return
        self.module_bindings.setdefault(module_name, {})
        parts = module_name.split(".")
        for idx in range(1, len(parts)):
            parent = ".".join(parts[:idx])
            parent = self.module_aliases.get(parent, parent)
            child = ".".join(parts[: idx + 1])
            attr = parts[idx]
            parent_bindings = self.module_bindings.setdefault(parent, {})
            self._merge_value_set(
                parent_bindings.setdefault(attr, set()),
                {make_module(self.module_aliases.get(child, child))},
            )

    def _bind_import_alias(
        self,
        imported_name: str,
        local_name: str,
        env: Dict[str, Set[AbstractValue]],
        explicit_alias: bool = False,
    ) -> None:
        if not imported_name:
            return
        root_name = imported_name.split(".")[0]
        if not explicit_alias and "." in imported_name and local_name == root_name:
            imported_value = make_module(self.module_aliases.get(root_name, root_name))
        else:
            imported_value = make_module(self.module_aliases.get(imported_name, imported_name))
        self._merge_value_set(
            env.setdefault(local_name, set()),
            {imported_value},
            preserve_callables=True,
        )
        self._register_imported_module_chain(imported_name)

    def _bind_import_instr(
        self,
        instr: ImportModule,
        module_name: str,
        env: Optional[Dict[str, Set[AbstractValue]]] = None,
    ) -> Set[AbstractValue]:
        """Apply canonical ``ImportModule`` bindings and return imported value abstractions."""
        if instr.module is None and instr.level == 0:
            out: Set[AbstractValue] = set()
            for imported_name, asname in instr.names:
                self._register_imported_module_chain(imported_name)
                canonical_name = self.module_aliases.get(imported_name, imported_name)
                imported_value = make_module(canonical_name)
                out.add(imported_value)
                if env is not None and asname:
                    self._merge_value_set(
                        env.setdefault(asname, set()),
                        {imported_value},
                        preserve_callables=True,
                    )
            return out

        source_module = self._resolve_import_module_name(module_name, instr.module, instr.level)
        if not source_module:
            return set()

        source_exports = self.module_bindings.get(source_module, {})
        self._register_module_dependency(source_module)
        out = set()
        if instr.is_star:
            if env is not None:
                for exported_name, exported_values in source_exports.items():
                    self._merge_value_set(
                        env.setdefault(exported_name, set()),
                        set(exported_values),
                        preserve_callables=True,
                    )
            return out

        for alias_name, asname in instr.names:
            if alias_name == "*":
                if env is not None:
                    for exported_name, exported_values in source_exports.items():
                        self._merge_value_set(
                            env.setdefault(exported_name, set()),
                            set(exported_values),
                            preserve_callables=True,
                        )
                continue
            local_name = asname or alias_name
            if alias_name in source_exports:
                alias_vals = set(source_exports[alias_name])
                out.update(alias_vals)
                if env is not None:
                    self._merge_value_set(
                        env.setdefault(local_name, set()),
                        alias_vals,
                        preserve_callables=True,
                    )
                continue

            candidate_module = f"{source_module}.{alias_name}"
            candidate_module = self.module_aliases.get(candidate_module, candidate_module)
            if candidate_module in self.modules or self._resolve_module_file(candidate_module):
                mod_val = make_module(candidate_module)
                out.add(mod_val)
                if env is not None:
                    self._merge_value_set(
                        env.setdefault(local_name, set()),
                        {mod_val},
                        preserve_callables=True,
                    )
                self._register_imported_module_chain(candidate_module)
                self._merge_value_set(
                    self.module_bindings.setdefault(source_module, {}).setdefault(
                        alias_name, set()
                    ),
                    {mod_val},
                )
            elif source_module not in self.modules:
                ext_val = make_func(f"{source_module}.{alias_name}")
                out.add(ext_val)
                if env is not None:
                    self._merge_value_set(
                        env.setdefault(local_name, set()),
                        {ext_val},
                        preserve_callables=True,
                    )
            elif env is not None:
                env.setdefault(local_name, set())
        return out

    def _merge_bindings(
        self,
        target: Dict[str, Set[AbstractValue]],
        source: Mapping[str, Set[AbstractValue]],
    ) -> bool:
        changed = False
        for name, values in source.items():
            current = target.get(name)
            if current is None:
                if not values:
                    target[name] = set()
                else:
                    target[name] = self._cap_values(values, preserve_callables=True)
                    changed = True
            elif values and not values.issubset(current):
                changed = self._merge_value_set(current, values, preserve_callables=True) or changed
        return changed
