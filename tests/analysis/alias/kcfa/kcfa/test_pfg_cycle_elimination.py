from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CopyConstraint,
    LoadConstraint,
    StoreConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import AllocKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    NormalNode,
    PointerFlowEdge,
    PointerFlowKind,
    SelectorNode,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor import Processor
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver import PointerSolver
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable
from pyflow.analysis.alias.kcfa.utils.scc import extract_nontrivial_sccs, nuutila_sccs


def test_nuutila_sccs_handles_cycles_and_deep_chains():
    # Deep chain > default recursion limit (1000) with a cycle at the tail.
    depth = 1500
    adj = {i: [i + 1] for i in range(depth)}
    adj[depth] = [depth - 2]

    reps_rev_topo, node_to_rep = nuutila_sccs([0], adj.get)
    sccs = extract_nontrivial_sccs(reps_rev_topo, node_to_rep)

    assert len(sccs) == 1
    _rep, members = sccs[0]
    assert set(members) == {depth - 2, depth - 1, depth}
    # Tail SCC must appear before upstream singleton nodes in reverse topo order.
    assert reps_rev_topo.index(sccs[0][0]) < reps_rev_topo.index(0)


def test_online_cycle_elimination_collapses_scc_and_preserves_fixpoint(
    module_scope, simple_context, alloc_site_factory
):
    obj_site = alloc_site_factory(AllocKind.OBJECT)
    val_site = alloc_site_factory(AllocKind.LIST)

    def run_case(*, enable_cycle_elimination: bool, policy: str = "fifo", seed: int = 0):
        state = PointerAnalysisState(worklist_policy=policy, worklist_seed=seed)
        solver = PointerSolver(
            state,
            Config(
                max_iterations=200,
                worklist_policy=policy,
                worklist_seed=seed,
                enable_cycle_elimination=enable_cycle_elimination,
                cycle_elimination_min_edges=2,
                cycle_elimination_factor=1.0,
            ),
            Processor(),
        )

        # Build cycle a -> b -> c -> a, plus LoadConstraint on c (non-rep member)
        # and an outgoing CopyConstraint b -> out.
        for constraint in (
            AllocConstraint(Variable("a"), obj_site),
            AllocConstraint(Variable("v"), val_site),
            StoreConstraint(Variable("a"), attr("item"), Variable("v")),
            CopyConstraint(Variable("a"), Variable("b")),
            CopyConstraint(Variable("b"), Variable("c")),
            CopyConstraint(Variable("c"), Variable("a")),
            CopyConstraint(Variable("b"), Variable("out")),
            LoadConstraint(Variable("c"), attr("item"), Variable("loaded")),
        ):
            solver.add_constraint(module_scope, simple_context, constraint)

        solver.solve_to_fixpoint()
        results = {}
        for name in ("a", "b", "c", "out", "loaded"):
            cvar = state.get_variable(module_scope, simple_context, Variable(name))
            results[name] = {(o.kind, o.alloc_site) for o in state.get_points_to(cvar)}
        return solver, state, results

    baseline_solver, _base_state, baseline_res = run_case(enable_cycle_elimination=False)
    opt_solver, opt_state, opt_res = run_case(enable_cycle_elimination=True)

    assert opt_res == baseline_res
    assert len(opt_res["loaded"]) == 1
    opt_stats = opt_solver.query().get_statistics()
    assert opt_stats["fixpoint_complete"] is True
    assert opt_stats["cycle_elimination_runs"] >= 1
    assert opt_stats["cycle_nodes_collapsed"] >= 2
    assert len(opt_state.pointer_flow_graph.get_edges()) < len(
        baseline_solver.state.pointer_flow_graph.get_edges()
    )

    for policy, seed in (("lifo", 0), ("random", 3), ("random", 11)):
        _s, _st, res = run_case(
            enable_cycle_elimination=True,
            policy=policy,
            seed=seed,
        )
        assert res == baseline_res


def test_online_cycle_elimination_preserves_completeness_and_selector_edges(
    module_scope, simple_context, object_factory
):
    state = PointerAnalysisState()
    solver = PointerSolver(
        state,
        Config(
            max_iterations=100,
            enable_cycle_elimination=True,
            cycle_elimination_min_edges=2,
            cycle_elimination_factor=1.0,
        ),
        Processor(),
    )
    a = state.get_variable(module_scope, simple_context, Variable("a"))
    b = state.get_variable(module_scope, simple_context, Variable("b"))
    c = state.get_variable(module_scope, simple_context, Variable("c"))
    out = state.get_variable(module_scope, simple_context, Variable("out"))
    sel = SelectorNode()

    a_node = state.normal_node(a)
    b_node = state.normal_node(b)
    c_node = state.normal_node(c)
    out_node = state.normal_node(out)

    # Wire cycle a -> b -> c -> a and attach a SelectorNode edge on b.
    state._add_points_flow_edge(PointerFlowEdge(a_node, b_node, PointerFlowKind.NORMAL))
    state._add_points_flow_edge(PointerFlowEdge(b_node, c_node, PointerFlowKind.NORMAL))
    state._add_points_flow_edge(PointerFlowEdge(c_node, a_node, PointerFlowKind.NORMAL))
    sel_edge = PointerFlowEdge(b_node, sel, PointerFlowKind.NORMAL)
    sel.add_edge(sel_edge, 0)
    state._add_points_flow_edge(sel_edge)
    state._add_points_flow_edge(PointerFlowEdge(sel, out_node, PointerFlowKind.NORMAL))

    solver.mark_semantic_incomplete(variables=(a,), kind="test_gap", message="gap on a")
    obj = object_factory(AllocKind.OBJECT)
    solver.handle_new_points_to(c, module_scope, PointsToSet.singleton(obj))
    solver.solve_to_fixpoint()

    assert set(state.get_points_to(out)) == {obj}
    complete, reasons = solver.query().completeness_for((c,))
    assert complete is False
    assert any(r["kind"] == "test_gap" for r in reasons)


def test_end_to_end_cycle_elimination_matches_uncollapsed_analysis(tmp_path):
    from pyflow.analysis.alias.kcfa.bridge import PointerAnalysisResult
    from pyflow.analysis.alias.kcfa.world.pipeline import Pipeline

    source = """
class Box:
    def __init__(self, v):
        self.v = v

def ping(n, x):
    if n > 0:
        return pong(n - 1, x)
    return x

def pong(n, y):
    a = y
    b = a
    c = b
    if n > 0:
        return ping(n - 1, c)
    return Box(c)

item = [1, 2]
res = ping(3, item)
"""
    entry = tmp_path / "__main__.py"
    entry.write_text(source, encoding="utf-8")

    def run_with_options(opts):
        pipeline = Pipeline(
            config={
                "filename": str(entry),
                "project_path": str(tmp_path),
                "library_paths": [],
                "mock_libs": True,
                "prefer_mock_libs": True,
                "lazy_ir_construction": False,
                "import_level": -1,
                "time_count": False,
                "analysis": [
                    {
                        "name": "pointer-analysis",
                        "id": "PointerAnalysis",
                        "description": "k-CFA pointer analysis",
                        "prev_analysis": ["lower"],
                        "inter_procedure": True,
                        "options": {
                            "type": "pointer analysis",
                            "k": 1,
                            "index_sensitive": True,
                            **opts,
                        },
                    }
                ],
            }
        )
        pipeline.run()
        raw = pipeline.analysis_manager.get_results("pointer-analysis")
        return PointerAnalysisResult(raw, raw.query()._state)

    base = run_with_options({"enable_cycle_elimination": False})
    collapsed = run_with_options(
        {
            "enable_cycle_elimination": True,
            "cycle_elimination_min_edges": 4,
            "cycle_elimination_factor": 1.0,
        }
    )

    assert collapsed.points_to("res") == base.points_to("res")
    assert set(collapsed.call_edges()) == set(base.call_edges())
    assert collapsed.statistics()["cycle_elimination_runs"] >= 1
