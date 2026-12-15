"""k-CFA transform pass delegating canonical IR lowering to ``pyflow.frontend.canonical``."""

from __future__ import annotations

from typing import Any

from pyflow.analysis.alias.kcfa.analysis.analysis import AnalysisConfig
from pyflow.analysis.alias.kcfa.analysis.transform.transform import Transform
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.frontend.canonical.lower import prepare_module_lowering
from pyflow.ir.canonical import IRScopeGraph, ImportModule

__all__ = ["Lower"]


class Lower(Transform):
    """Transform driver lowering an ``IRModule`` directly into an ``IRScopeGraph``."""

    def __init__(self, config: AnalysisConfig):
        super().__init__(config)
        self.results = None

    def transform(self, module: Any):
        from pyflow.analysis.alias.kcfa.world import World

        tree = (
            module.get_ast()
            if callable(getattr(module, "get_ast", None))
            else getattr(module, "stmt", None)
        )
        if tree is None:
            tree = getattr(module, "ast", None)
        if tree is None:
            tree = IRModule.empty(module.get_qualname()).get_ast()
        world = World()
        world_cfg = getattr(world, "config", None)
        analyze_all = any(
            bool(cfg.options.get("analyze_all_scopes", False))
            for cfg in getattr(world_cfg, "analysis", {}).values()
        )
        use_lazy_functions = bool(
            getattr(world_cfg, "lazy_ir_construction", False) and not analyze_all
        )
        session = prepare_module_lowering(
            tree,
            qualname=module.get_qualname(),
            name=getattr(module, "name", module.get_qualname()),
            filename=getattr(module, "filename", "<module>"),
            lazy_functions=use_lazy_functions,
        )
        graph = session.module_graph
        scope_mgr = world.scope_manager

        def _bind_canonical_subscopes(parent_scope: Any, scope_graph: IRScopeGraph) -> None:
            for sub in scope_graph.subscopes:
                scope_mgr.set_ir(sub, "canonical_ir", sub)
                scope_mgr.set_ir(sub, "lexical_info", sub.lexical)
                scope_mgr.set_ir(sub, "lowering_session", session)
                scope_mgr.father.setdefault(sub, parent_scope)
                scope_mgr.scopes.add(sub)
                scope_mgr.names2scope[sub.qualname] = sub
                scope_mgr.subscope_idx[(parent_scope, sub.name)] = sub
                children = scope_mgr.subscopes.setdefault(parent_scope, [])
                if sub not in children:
                    children.append(sub)
                _bind_canonical_subscopes(sub, sub)

        def _iter_eager_scopes(scope_graph: IRScopeGraph):
            yield scope_graph
            for sub in scope_graph.subscopes:
                if sub.lexical.kind != "function":
                    yield from _iter_eager_scopes(sub)

        imports = [
            ins
            for scope_graph in graph.iter_all_scopes()
            for blk in scope_graph.blocks
            for ins in blk.instrs
            if isinstance(ins, ImportModule)
        ]
        top_level_imports = [
            ins
            for scope_graph in _iter_eager_scopes(graph)
            for blk in scope_graph.blocks
            for ins in blk.instrs
            if isinstance(ins, ImportModule)
        ]
        scope_mgr.set_ir(module, "canonical_ir", graph)
        scope_mgr.set_ir(module, "lexical_info", graph.lexical)
        scope_mgr.set_ir(module, "lowering_session", session)
        scope_mgr.set_ir(module, "imports", imports)
        scope_mgr.set_ir(module, "top_level_imports", top_level_imports)
        _bind_canonical_subscopes(module, graph)
        self.results = graph
