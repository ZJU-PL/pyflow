"""Manage lowered lexical scopes and the project's module import graph."""

import ast
import os
import tokenize
from typing import Set, List, Dict, Tuple, Any, Optional, FrozenSet

from .namespace import Namespace
from pyflow.analysis.alias.kcfa.ir import IRScope, IRFunc, IRClass, IRModule, IRImport


class ModuleGraph:
    """Directed graph of modules connected by concrete import statements."""

    preds: Dict[IRModule, List[IRModule]]
    succs: Dict[IRModule, List[IRModule]]
    succ_module_index: Dict[Tuple[IRModule, IRImport], IRModule]
    succ_module_by_spec: Dict[Tuple[IRModule, Optional[str], str, int], IRModule]
    nodes = Set[IRModule]

    def __init__(self):
        self.preds = {}
        self.succs = {}
        self.nodes = {*()}
        self.succ_module_index = {}
        self.succ_module_by_spec = {}

    def ensure_node(self, node: IRModule) -> None:
        """Register ``node`` in the graph without clearing existing edges."""
        if node not in self.preds:
            self.preds[node] = []
            self.succs[node] = []
            self.nodes.add(node)

    def add_edge(self, src: IRModule, stmt, tgt: IRModule):
        """Record that import ``stmt`` in ``src`` resolves to ``tgt``."""
        self.ensure_node(src)
        self.ensure_node(tgt)
        if src not in self.preds[tgt]:
            self.preds[tgt].append(src)
        if tgt not in self.succs[src]:
            self.succs[src].append(tgt)
        self.succ_module_index[(src, stmt)] = tgt
        spec_key = (
            src,
            getattr(stmt, "module", None) or None,
            getattr(stmt, "name", ""),
            int(getattr(stmt, "level", 0) or 0),
        )
        self.succ_module_by_spec.setdefault(spec_key, tgt)

    def add_node(self, node: IRModule):
        """Add an isolated module node."""
        self.ensure_node(node)

    def preds_of(self, node: IRModule):
        return self.preds[node]

    def succs_of(self, node: IRModule):
        return self.succs[node]

    def get_entries(self):
        """Return modules with no incoming import edges."""
        return [u for u in self.nodes if len(self.preds[u]) == 0]

    def get_modules(self) -> FrozenSet[IRModule]:
        """Return an immutable snapshot of all registered modules."""
        return frozenset(self.nodes)

    def get_succ_module(self, src: IRModule, stmt: Any) -> Optional[IRModule]:
        """Return the module resolved for ``stmt`` in ``src``, if known."""
        found = self.succ_module_index.get((src, stmt), None)
        if found is not None or stmt is None:
            return found
        spec_key = (
            src,
            getattr(stmt, "module", None) or None,
            getattr(stmt, "name", ""),
            int(getattr(stmt, "level", 0) or 0),
        )
        return self.succ_module_by_spec.get(spec_key, None)


class ScopeManager:
    """Index modules, classes, functions, and per-scope analysis artifacts.

    Derived representations such as imports, CFGs, and closure information are
    stored by scope and format name for reuse by later analysis passes.
    """

    module_graph: ModuleGraph
    scopes: Set[IRScope]
    subscope_idx: Dict[Tuple[IRScope, str], IRScope]
    subscopes: Dict[IRScope, List[IRScope]]
    father: Dict[IRScope, IRScope]
    names2scope: Dict[str, IRScope]
    scope_ir: Dict[Tuple[str, str], Any]
    _scope_obj_ir: Dict[Tuple[int, str], Any]
    file2mod: Dict[str, IRModule]

    def build(self):
        """Initialize empty scope and artifact indexes."""
        self.scopes = {*()}
        self.subscope_idx = {}
        self.subscopes = {}
        self.father = {}
        self.names2scope = {}
        self.scope_ir = {}
        self._scope_obj_ir = {}
        self.file2mod = {}

    def get_module_graph(self) -> ModuleGraph:
        return self.module_graph

    def set_module_graph(self, graph: ModuleGraph):
        self.module_graph = graph

    def set_ir(self, scope: IRScope, fmt: str, ir: Any):
        """Associate a derived artifact named ``fmt`` with ``scope``."""
        self._scope_obj_ir[(id(scope), fmt)] = ir
        self.scope_ir[(scope.qualname, fmt)] = ir

    def get_ir(self, scope: IRScope, fmt: str) -> Any:
        """Return a previously stored artifact, or ``None``."""
        obj_key = (id(scope), fmt)
        if obj_key in self._scope_obj_ir:
            return self._scope_obj_ir[obj_key]
        return self.scope_ir.get((scope.qualname, fmt), None)

    def check_analysis_done(self, scope: IRScope, analysis_name: str) -> bool:
        return (id(scope), analysis_name) in self._scope_obj_ir or (
            scope.qualname,
            analysis_name,
        ) in self.scope_ir

    def add_func(self, scope: IRScope, func: IRFunc):
        """Register ``func`` as a lexical child of ``scope``."""
        self.names2scope[func.get_qualname()] = func
        self.scopes.add(func)
        self.father[func] = scope
        self.subscope_idx[(scope, func.name)] = func
        if scope in self.subscopes:
            self.subscopes[scope].append(func)
        else:
            self.subscopes[scope] = [func]

    def add_class(self, scope: IRScope, cls: IRClass):
        """Register ``cls`` as a lexical child of ``scope``."""
        self.names2scope[cls.get_qualname()] = cls
        self.scopes.add(cls)
        self.father[cls] = scope
        self.subscope_idx[(scope, cls.name)] = cls
        if scope in self.subscopes:
            self.subscopes[scope].append(cls)
        else:
            self.subscopes[scope] = [cls]

    def add_module(self, ns: Namespace, filename: str) -> Optional[IRModule]:
        """Parse and register a source module, returning ``None`` if absent."""
        if filename in self.file2mod:
            return self.file2mod[filename]

        existing = self.names2scope.get(ns.to_str())
        if isinstance(existing, IRModule):
            # A namespace can be resolved through more than one concrete path
            # (notably real stdlib modules and bundled ``__builtin__`` stubs).
            # Keep both indexes coherent instead of assuming a namespace hit
            # also implies that this exact filename was cached.
            self.file2mod[filename] = existing
            return existing
        if os.path.isdir(filename):
            m_ast = ast.Module(body=[], type_ignores=[])
            mod = IRModule(ns.to_str(), m_ast, ns.get_name(), filename)
            self.scopes.add(mod)
            self.names2scope[mod.get_qualname()] = mod
            self.file2mod[filename] = mod
            return mod
        if not os.path.isfile(filename):
            return None
        from pyflow.frontend.source import read_python_source
        from pyflow.language.source_compat import parse_python_source

        source_text = read_python_source(filename)
        m_ast = parse_python_source(source_text, filename)
        mod = IRModule(ns.to_str(), m_ast, ns.get_name(), filename)
        self.scopes.add(mod)
        self.names2scope[mod.get_qualname()] = mod
        self.file2mod[filename] = mod
        return mod

    def get_module(self, names: str) -> IRScope:
        return self.names2scope.get(names, None)

    def get_subscope(self, scope: IRScope, name: str) -> IRScope:
        return self.subscope_idx.get((scope, name), None)

    def get_subscopes(self, scope: IRScope) -> List[IRScope]:
        return self.subscopes.get(scope, [])

    def get_scopes(self) -> Set[IRScope]:
        return self.scopes
