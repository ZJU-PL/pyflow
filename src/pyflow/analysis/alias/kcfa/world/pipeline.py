"""Build modules, run lowering passes, and schedule configured analyses.

The pipeline is the orchestration boundary used by PyFlow's public k-CFA
bridge. It constructs the import graph, lowers reachable modules through the
required IR and CFG passes, and dispatches analysis drivers in dependency order.
"""

from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.analysis import AnalysisDriver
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
        self.build_scope_graph(self.config.filename)

    def get_world(self):
        """Return the shared world populated by this pipeline."""
        return self.world

    def _lower_module(self, module: IRModule) -> None:
        """Run the prerequisite lowering pipeline once for ``module``."""
        self.analysis_manager.analysis("lower", module)
        self.analysis_manager.analysis("three address", module)
        self.analysis_manager.analysis("ir", module)
        self.analysis_manager.analysis("block cfg", module)
        self.analysis_manager.analysis("cfg", module)
        self.analysis_manager.analysis("closure", module)

    def build_scope_graph(self, entry_path: str):
        """Discover modules and run prerequisite lowering passes.

        Lazy mode lowers only the entry module. Otherwise imports are followed
        transitively up to the configured import depth.
        """
        entry_ns = World().namespace_manager.set_entry_module(entry_path, self.config.project_path)
        entry_mod = World().scope_manager.add_module(entry_ns, entry_path)
        World().entry_module = entry_mod
        q = deque([(entry_ns, entry_mod, 0)])
        g = ModuleGraph()
        g.add_node(entry_mod)
        lowered_modules = set()
        scheduled_modules = {entry_mod.get_qualname()}

        # Lazy IR construction: only process entry module, skip imports
        if self.config.lazy_ir_construction:
            # Only process the entry module
            _, mod, _ = q.pop()
            lowered_modules.add(mod.get_qualname())
            # Run transformations only on entry module
            self._lower_module(mod)
            # Preserve skipped imports as native summaries without resolving
            # or parsing their source modules.
            imports = World().scope_manager.get_ir(mod, "imports")
            for stmt in imports:
                World().truncated_imports.append((mod, stmt, 1))

        else:
            # Original behavior: process all imports transitively
            while q:
                ns, mod, level = q.popleft()

                module_name = mod.get_qualname()
                if module_name in lowered_modules:
                    continue
                lowered_modules.add(module_name)

                # Preprocess module
                self._lower_module(mod)
                # self.analysis_manager.analysis("ssa", mod)
                imports = World().scope_manager.get_ir(mod, "imports")

                should_traverse = self.config.import_level < 0 or level < self.config.import_level
                if not should_traverse:
                    World().truncated_imports.extend((mod, stmt, level + 1) for stmt in imports)
                    continue

                for stmt in imports:
                    get_import = World().namespace_manager.get_import(ns, stmt)
                    if get_import is not None:
                        mod_ns, mod_path = get_import

                        try:
                            new_mod = World().scope_manager.add_module(mod_ns, mod_path)
                        except (SyntaxError, UnicodeError, OSError):
                            if self._is_project_internal_import(stmt):
                                World().unresolved_imports.append((mod, stmt))
                            continue
                        if new_mod is None:
                            continue

                        g.add_edge(mod, stmt, new_mod)
                        new_name = new_mod.get_qualname()
                        if new_name not in lowered_modules and new_name not in scheduled_modules:
                            scheduled_modules.add(new_name)
                            q.append((mod_ns, new_mod, level + 1))
                        World().import_manager.set_import(mod, stmt, new_mod)
                    elif self._is_project_internal_import(stmt, mod):
                        # A relative or project-local import that does not
                        # resolve is a real gap, not an external dependency.
                        World().unresolved_imports.append((mod, stmt))
        World().scope_manager.set_module_graph(g)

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
                text = init_file.read_text(encoding="utf-8", errors="ignore")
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
