"""Build modules, run lowering passes, and schedule configured analyses.

The pipeline is the orchestration boundary used by PyFlow's public k-CFA
bridge. It constructs the import graph, lowers reachable modules through the
required IR and CFG passes, and dispatches analysis drivers in dependency order.
"""

from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.analysis import AnalysisDriver
from pyflow.language.modules.workspace import read_python_source
from .world import World
from .config import Config
from .scope_manager import ModuleGraph
from .analysis_manager import AnalysisManager

from pathlib import Path
from typing import Generator, Sequence
from collections import deque
from queue import Queue
import logging

logger = logging.getLogger(__name__)


class Pipeline:
    """Coordinate project discovery, lowering, and analysis execution."""

    config: Config
    analysis_manager: AnalysisManager

    def __init__(self, config=None, filename=None):
        """Create a pipeline from a configuration mapping or config file.

        Construction initializes the shared :class:`World` and builds the
        module graph rooted at the configured entry file.
        """
        if config is not None:
            self.config = Config.from_dict(config)
        elif filename is not None:
            self.config = Config.from_file(filename)
        else:
            raise ValueError("No proper configuration for pipeline!")
        self.world = World.fresh()
        self.world.setup()
        self.world.build(self.config)
        self.analysis_manager = AnalysisManager()
        self.analysis_manager.build(self.config.get_analysis_list())
        self.analysis_manager.set_time_count(self.config.time_count)
        self.world.analysis_manager = self.analysis_manager
        self.world.pipeline = self
        self._lowered_modules = set()
        self._scheduled_modules = set()
        self._scheduled_by_name = {}
        self._truncated_recorded = set()
        self._unresolved_recorded = set()
        self.build_scope_graph(self.config.filename)

    def get_world(self):
        """Return the shared world populated by this pipeline."""
        return self.world

    def _lower_module(self, module: IRModule) -> None:
        """Run the prerequisite single-pass lowering once for ``module``."""
        self.analysis_manager.analysis("lower", module)

    def _record_truncated(self, mod: IRModule, stmt, depth: int) -> None:
        key = (mod, stmt)
        if key not in self._truncated_recorded:
            self._truncated_recorded.add(key)
            World().truncated_imports.append((mod, stmt, depth))

    def _record_unresolved(self, mod: IRModule, stmt) -> None:
        key = (mod, stmt)
        if key not in self._unresolved_recorded:
            self._unresolved_recorded.add(key)
            World().unresolved_imports.append((mod, stmt))

    def _lookup_existing_module(self, mod_ns_name: str, mod_path: str) -> IRModule | None:
        world = World()
        candidate = (
            self._scheduled_by_name.get(mod_ns_name)
            or world.scope_manager.file2mod.get(mod_path)
            or world.scope_manager.get_module(mod_ns_name)
        )
        return candidate if isinstance(candidate, IRModule) else None

    def _expand_queue(self, g: ModuleGraph, q: deque, *, top_level_only: bool) -> None:
        world = World()
        import_ir_key = "top_level_imports" if top_level_only else "imports"
        while q:
            ns, mod, level = q.popleft()
            module_name = mod.get_qualname()
            if module_name in self._lowered_modules:
                continue
            self._lowered_modules.add(module_name)
            self._scheduled_by_name.setdefault(module_name, mod)
            world.module2ns.setdefault(mod, ns)
            world.module_depths.setdefault(mod, level)

            self._lower_module(mod)
            imports = world.scope_manager.get_ir(mod, import_ir_key)
            if imports is None:
                imports = world.scope_manager.get_ir(mod, "imports") or ()
            in_stub_mod = world.namespace_manager.is_bundled_stub_path(mod.get_filename())

            for stmt in imports:
                get_import = world.namespace_manager.get_import(ns, stmt)
                if get_import is None:
                    if self._is_project_internal_import(stmt, mod):
                        self._record_unresolved(mod, stmt)
                    continue
                mod_ns, mod_path = get_import
                mod_ns_name = mod_ns.to_str()
                target_is_stub = world.namespace_manager.is_bundled_stub_path(mod_path)
                within_depth = (
                    self.config.import_level < 0
                    or level < self.config.import_level
                    or (self.config.import_level != 0 and in_stub_mod and target_is_stub)
                )
                existing_mod = self._lookup_existing_module(mod_ns_name, mod_path)
                if not within_depth and existing_mod is None:
                    self._record_truncated(mod, stmt, level + 1)
                    continue
                new_mod = existing_mod
                if new_mod is None:
                    try:
                        new_mod = world.scope_manager.add_module(mod_ns, mod_path)
                    except (SyntaxError, UnicodeDecodeError, OSError):
                        if self._is_project_internal_import(stmt, mod):
                            self._record_unresolved(mod, stmt)
                        continue
                if new_mod is None:
                    continue
                world.module2ns.setdefault(new_mod, mod_ns)
                world.module_depths.setdefault(new_mod, level + 1)
                g.add_edge(mod, stmt, new_mod)
                new_name = new_mod.get_qualname()
                self._scheduled_by_name.setdefault(new_name, new_mod)
                if (
                    new_name not in self._lowered_modules
                    and new_name not in self._scheduled_modules
                ):
                    self._scheduled_modules.add(new_name)
                    q.append((mod_ns, new_mod, level + 1))
                world.import_manager.set_import(mod, stmt, new_mod)

    def resolve_static_import(self, caller_mod: IRModule, stmt) -> IRModule | None:
        """Resolve and lower a static import on demand in lazy mode."""
        world = World()
        g = world.scope_manager.get_module_graph()
        existing = g.get_succ_module(caller_mod, stmt)
        if existing is not None and world.scope_manager.check_analysis_done(
            existing, "canonical_ir"
        ):
            return existing
        if not self.config.lazy_ir_construction or self.config.import_level == 0:
            return None
        caller_ns = world.module2ns.get(caller_mod)
        if caller_ns is None:
            caller_ns = world.namespace_manager.get_module(caller_mod.get_filename())
            world.module2ns[caller_mod] = caller_ns
        resolved = world.namespace_manager.get_import(caller_ns, stmt)
        if resolved is None:
            if self._is_project_internal_import(stmt, caller_mod):
                self._record_unresolved(caller_mod, stmt)
            return None
        mod_ns, mod_path = resolved
        mod_ns_name = mod_ns.to_str()
        caller_depth = world.module_depths.get(caller_mod, 0)
        in_stub_mod = world.namespace_manager.is_bundled_stub_path(caller_mod.get_filename())
        target_is_stub = world.namespace_manager.is_bundled_stub_path(mod_path)
        within_depth = (
            self.config.import_level < 0
            or caller_depth < self.config.import_level
            or (self.config.import_level != 0 and in_stub_mod and target_is_stub)
        )
        existing_mod = self._lookup_existing_module(mod_ns_name, mod_path)
        if not within_depth and existing_mod is None:
            self._record_truncated(caller_mod, stmt, caller_depth + 1)
            return None
        new_mod = existing_mod
        if new_mod is None:
            try:
                new_mod = world.scope_manager.add_module(mod_ns, mod_path)
            except (SyntaxError, UnicodeDecodeError, OSError):
                if self._is_project_internal_import(stmt, caller_mod):
                    self._record_unresolved(caller_mod, stmt)
                return None
        if new_mod is None:
            return None
        target_depth = world.module_depths.setdefault(new_mod, caller_depth + 1)
        world.module2ns.setdefault(new_mod, mod_ns)
        g.add_edge(caller_mod, stmt, new_mod)
        world.import_manager.set_import(caller_mod, stmt, new_mod)
        new_name = new_mod.get_qualname()
        self._scheduled_by_name.setdefault(new_name, new_mod)
        expand_q: deque = deque()
        if new_name not in self._lowered_modules:
            if new_name not in self._scheduled_modules:
                self._scheduled_modules.add(new_name)
            expand_q.append((mod_ns, new_mod, target_depth))
        if expand_q:
            self._expand_queue(g, expand_q, top_level_only=True)
        return new_mod

    def build_scope_graph(self, entry_path: str):
        """Discover modules and run prerequisite lowering passes.

        Lazy mode lowers only the entry module and resolves reachable imports
        on demand. Otherwise imports are followed transitively up to the
        configured import depth.
        """
        world = World()
        entry_ns = world.namespace_manager.set_entry_module(entry_path, self.config.project_path)
        entry_mod = world.scope_manager.add_module(entry_ns, entry_path)
        world.entry_module = entry_mod
        world.module2ns[entry_mod] = entry_ns
        world.module_depths[entry_mod] = 0
        g = ModuleGraph()
        g.ensure_node(entry_mod)
        entry_name = entry_mod.get_qualname()
        self._scheduled_modules.add(entry_name)
        self._scheduled_by_name[entry_name] = entry_mod
        q = deque([(entry_ns, entry_mod, 0)])

        if self.config.lazy_ir_construction:
            self._lowered_modules.add(entry_name)
            self._lower_module(entry_mod)
            world.scope_manager.set_module_graph(g)
            if self.config.import_level == 0:
                imports = world.scope_manager.get_ir(entry_mod, "imports") or ()
                for stmt in imports:
                    self._record_truncated(entry_mod, stmt, 1)
        else:
            self._expand_queue(g, q, top_level_only=False)
            world.scope_manager.set_module_graph(g)

    _NATIVE_MODULE_SUFFIXES = (
        ".so",
        ".pyd",
        ".pyx",
        ".pyx.tp",
        ".pxd",
        ".pxd.tp",
        ".pxi",
        ".c",
        ".cpp",
        ".cc",
        ".cxx",
    )

    @classmethod
    def _has_native_module_source(cls, base_dir: Path, parts: Sequence[str]) -> bool:
        if not parts:
            return False
        parent = base_dir.joinpath(*parts[:-1])
        stem = parts[-1]
        for suffix in cls._NATIVE_MODULE_SUFFIXES:
            if (parent / f"{stem}{suffix}").is_file():
                return True
        if stem == "__init__":
            return False
        pkg_dir = base_dir.joinpath(*parts)
        if pkg_dir.is_dir():
            for suffix in cls._NATIVE_MODULE_SUFFIXES:
                if (pkg_dir / f"__init__{suffix}").is_file():
                    return True
        return False

    @staticmethod
    def _is_namespace_extended_package(search_root: Path, parts: Sequence[str]) -> bool:
        cur = search_root
        for part in parts[:-1]:
            cur = cur / part
            init_file = cur / "__init__.py"
            if not init_file.is_file():
                continue
            try:
                text = read_python_source(init_file)
            except (UnicodeError, SyntaxError):
                try:
                    text = init_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
            except OSError:
                continue
            if "pkgutil" in text and "extend_path" in text:
                return True
            if "declare_namespace" in text:
                return True
        return False

    def _is_project_internal_import(self, stmt, cur_mod=None) -> bool:
        """Return True when ``stmt`` should resolve inside the project tree."""
        level = getattr(stmt, "level", 0)
        if level > 0:
            if cur_mod is not None:
                mod_file = getattr(
                    cur_mod, "filename", None
                ) or World().namespace_manager.ns2path.get(cur_mod.namespace)
                if mod_file:
                    mod_path = Path(mod_file)
                    base_dir = mod_path.parent
                    for _ in range(level - 1):
                        base_dir = base_dir.parent
                    rel_parts = [p for p in (stmt.module or "").split(".") if p]
                    if stmt.name and stmt.name != "*":
                        candidate = [*rel_parts, stmt.name]
                        if self._has_native_module_source(base_dir, candidate):
                            return False
                    if rel_parts and self._has_native_module_source(base_dir, rel_parts):
                        return False
            return True
        full_name = stmt.module or stmt.name or ""
        parts = [p for p in full_name.split(".") if p]
        if not parts:
            return False
        target = parts[0]
        for search_root in World().namespace_manager.paths:
            root_path = Path(search_root)
            if (root_path / target).is_dir() or (root_path / f"{target}.py").is_file():
                if self._has_native_module_source(root_path, parts):
                    return False
                if (
                    stmt.module
                    and stmt.name
                    and stmt.name != "*"
                    and self._has_native_module_source(root_path, [*parts, stmt.name])
                ):
                    return False
                if self._is_namespace_extended_package(root_path, parts):
                    return False
                return True
        return False

    def analyse_intra_procedure(self, analyzer):
        """Run ``analyzer`` independently on every reachable module."""
        module_graph = World().scope_manager.get_module_graph()
        q = Queue()
        for entry in module_graph.get_entries():
            q.put(entry)
        visited = {*()}
        while not q.empty():
            cur_module = q.get()
            self.analysis_manager.do_analysis(analyzer, cur_module)
            visited.add(cur_module)
            for succ in module_graph.succs_of(cur_module):
                if succ not in visited:
                    q.put(succ)

    def analyse_inter_procedure(self, analyzer: AnalysisDriver):
        """Run an interprocedural analyzer from the entry module."""
        entry_mod = World().get_entry_module()
        self.analysis_manager.do_analysis(analyzer, entry_mod)

    def do_transform(self, analyzer):
        """Apply a transform to modules in import-graph order."""
        module_graph = World().scope_manager.get_module_graph()
        q = Queue()
        for entry in module_graph.get_entries():
            q.put(entry)
        visited = {*()}
        while not q.empty():
            cur_module = q.get()
            self.analysis_manager.do_analysis(analyzer, cur_module)
            visited.add(cur_module)
            for succ in module_graph.succs_of(cur_module):
                if succ not in visited:
                    q.put(succ)

    def do_analysis(self, analyzer_generator: Generator[AnalysisDriver, None, None]):
        """Dispatch configured drivers according to their analysis type."""
        for analyzer in analyzer_generator:
            if analyzer.config.type == "dataflow analysis":
                if analyzer.config.inter_procedure:
                    self.analyse_inter_procedure(analyzer)
                else:
                    self.analyse_intra_procedure(analyzer)
            elif analyzer.config.type == "transform":
                self.do_transform(analyzer)
            elif analyzer.config.type == "inter-procedure":
                self.analyse_inter_procedure(analyzer)
            elif analyzer.config.type == "pointer analysis":
                # Pointer analysis is typically inter-procedural
                self.analyse_inter_procedure(analyzer)
            elif analyzer.config.type == "ai analysis":
                self.analyse_inter_procedure(analyzer)

    def run(self):
        """Execute configured analyses in dependency order."""
        World.set_current(self.world)
        analyzer_generator = self.analysis_manager.generator()
        self.do_analysis(analyzer_generator)
