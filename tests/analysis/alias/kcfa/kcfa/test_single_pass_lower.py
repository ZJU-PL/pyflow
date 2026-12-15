"""Tests for Phase C single-pass ScopeBinder, direct AST->IRScopeGraph Lowerer, AI, and Dataflow."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import textwrap

from pyflow.analysis.alias.kcfa.analysis import AnalysisConfig
from pyflow.analysis.alias.kcfa.analysis.ai import (
    AbstractInterpretationSolver,
    ContextType,
    FlowSensitivity,
)
from pyflow.analysis.alias.kcfa.analysis.dataflow import (
    LivenessAnalysis,
    ReachingDefinitionAnalysis,
)
from pyflow.analysis.alias.kcfa.analysis.dataflow.solver import WorklistSolver
from pyflow.frontend.canonical.lower import (
    lower_module_to_graph,
    lower_statements_to_graph,
)
from pyflow.frontend.canonical.scope_binder import bind_module_scopes
from pyflow.frontend.canonical.verify import (
    assert_canonical_ir,
    verify_canonical_ir,
)
from pyflow.ir.canonical import (
    Branch,
    Call,
    ExceptionEdge,
    GuardNarrow,
    IRScopeGraph,
    Phi,
    Raise,
    Reg,
    Return,
    StorageKind,
    WrapExceptionGroup,
    assert_valid_scope_graph,
)
from pyflow.analysis.alias.kcfa.world.pipeline import Pipeline


def _lower(source: str, *, flow_sensitive_ssa: bool = True) -> IRScopeGraph:
    tree = ast.parse(textwrap.dedent(source))
    return lower_module_to_graph(
        tree,
        qualname="testmod",
        name="testmod",
        filename="<testmod>",
        flow_sensitive_ssa=flow_sensitive_ssa,
    )


def _find_subscope(graph: IRScopeGraph, name: str) -> IRScopeGraph:
    for sub in graph.iter_all_scopes():
        if sub.name == name:
            return sub
    raise AssertionError(f"subscope {name!r} not found")


def test_scope_binder_closures_classes_walrus_and_class_fields() -> None:
    source = """
    from dataclasses import dataclass, field
    from typing import ClassVar, InitVar, NamedTuple, Protocol

    GLOBAL_X = 1

    def outer(arg):
        captured = [arg]
        not_captured = 2

        class InnerClass:
            cls_attr = captured
            hidden = not_captured

            def method(self):
                # Must NOT capture InnerClass.cls_attr as closure, only Global or Outer.
                return GLOBAL_X, captured

        return InnerClass

    def gen_with_walrus(items):
        total = 0
        g = ((last := item) for item in items)
        res = [x * 2 for x in items if (kept := x)]
        return g, res, last, kept

    @dataclass
    class Point:
        x: int
        y: int = field(default=0, kw_only=True)
        z: list = field(default_factory=list, init=False)
        tag: ClassVar[str] = "pt"
        scale: InitVar[int] = 1

    class Proto(Protocol):
        def render(self) -> str: ...

    class Pair(NamedTuple):
        first: int
        second: str
    """
    tree = ast.parse(textwrap.dedent(source))
    root = bind_module_scopes(tree, qualname="m", filename="<m>")

    outer_b = next(c for c in root.children if c.name == "outer")
    assert "captured" in outer_b.cell_vars
    assert "not_captured" in outer_b.cell_vars  # captured via InnerClass.hidden
    inner_cls = next(c for c in outer_b.children if c.name == "InnerClass")
    assert "captured" in inner_cls.free_vars
    assert "cls_attr" in inner_cls.definitely_declared_names
    method_b = next(c for c in inner_cls.children if c.name == "method")
    assert "captured" in method_b.free_vars
    assert "cls_attr" not in method_b.free_vars

    gen_outer = next(c for c in root.children if c.name == "gen_with_walrus")
    assert "last" in gen_outer.locals
    assert "kept" in gen_outer.locals
    genexp = next(c for c in gen_outer.children if c.name == "<genexpr>")
    assert genexp.is_generator is True
    assert "last" in genexp.nonlocals

    point_b = next(c for c in root.children if c.name == "Point")
    assert point_b.is_dataclass is True
    assert point_b.defines_init is False
    field_map = {f.name: f for f in point_b.class_fields}
    assert field_map["y"].kw_only is True and field_map["y"].default_const_value == 0
    assert field_map["z"].factory_name == "list" and field_map["z"].init is False
    assert field_map["tag"].is_classvar is True
    assert field_map["scale"].is_initvar is True

    assert next(c for c in root.children if c.name == "Proto").is_protocol is True
    assert next(c for c in root.children if c.name == "Pair").is_namedtuple is True


def test_direct_lowerer_constructs_valid_bb_ssa_python_310_to_313() -> None:
    source = """
    from typing import TYPE_CHECKING, overload

    if TYPE_CHECKING:
        only_typing = object()

    @overload
    def poly(v: int) -> int: ...

    def poly(v):
        return v

    a = b = [1, *[2, 3]]
    c = (d := {"k": a[0], **{"x": 4}})
    p, *q, r = (a[0:2], b[-1:])

    class C[T](list):
        val: int = 1
        def __init__(self, x=a[0]):
            self.x = x
        def method[U](self, y: U) -> U:
            return y

    type Alias[T] = dict[str, T] | None

    def loop_ssa(items, flag):
        acc = 0
        for item in items:
            if item is not None and isinstance(item, C):
                acc += item.val
            elif callable(item):
                acc = item(acc)
            else:
                continue
        else:
            done = True
        while flag:
            if acc:
                break
        return acc, done

    async def coro(cm, items):
        async with cm as handle:
            async for item in items:
                try:
                    val = await handle(item)
                except ValueError as exc:
                    raise RuntimeError(exc) from exc
                else:
                    return val
                finally:
                    del handle.attr
                try:
                    await handle(item)
                except* TypeError as eg:
                    seen = eg

    match a:
        case [head, *tail] if head:
            mres = head
        case {"k": mv, **rest}:
            mres = mv
        case C(x=attr_x):
            mres = attr_x
        case _:
            mres = None
    """
    graph = _lower(source)
    assert_valid_scope_graph(graph, recursive=True)
    assert_canonical_ir(graph, recursive=True)

    # Verify @overload was skipped and TYPE_CHECKING pruned.
    poly_scopes = [s for s in graph.iter_all_scopes() if s.name == "poly"]
    assert len(poly_scopes) == 1
    assert "only_typing" not in graph.lexical.locals

    # Verify native Braun SSA Phi & GuardNarrow in loop_ssa.
    loop_fn = _find_subscope(graph, "loop_ssa")
    loop_phis = [ins for _, ins in loop_fn.iter_instrs() if isinstance(ins, Phi)]
    loop_guards = [ins for _, ins in loop_fn.iter_instrs() if isinstance(ins, GuardNarrow)]
    assert any(p.target.name == "acc" for p in loop_phis)
    assert any(g.guard.exclude_none for g in loop_guards)
    assert any(g.guard.include_types for g in loop_guards)
    assert any(g.guard.require_callable for g in loop_guards)

    # Verify TryStar WrapExceptionGroup and AsyncWith cleanup ExceptionEdge in coro.
    coro_fn = _find_subscope(graph, "coro")
    assert any(isinstance(ins, WrapExceptionGroup) for _, ins in coro_fn.iter_instrs())
    assert any(e.is_with_cleanup for e in coro_fn.exception_edges)
    assert any(e.is_trystar for e in coro_fn.exception_edges)


def test_long_elif_ladder_and_try_pre_write_phi_soundness() -> None:
    lines = ["def dispatch(x):", "    y = 0", "    if x == 0:", "        y = 1"]
    for i in range(1, 350):
        lines.append(f"    elif x == {i}:")
        lines.append(f"        y = {i + 1}")
    lines.append("    else:")
    lines.append("        y = -1")
    lines.append("    return y")
    lines.append("")
    lines.append("def try_merge(fn):")
    lines.append("    state = 'init'")
    lines.append("    try:")
    lines.append("        state = 'before_call'")
    lines.append("        fn()")
    lines.append("        state = 'after_call'")
    lines.append("    except RuntimeError:")
    lines.append("        return state")
    lines.append("    return state")

    graph = _lower("\n".join(lines))
    assert_canonical_ir(graph, recursive=True)

    try_fn = _find_subscope(graph, "try_merge")
    except_phis = [
        ins
        for blk in try_fn.blocks
        if blk.label.startswith("except_")
        for ins in blk.instrs
        if isinstance(ins, Phi) and ins.target.name == "state"
    ]
    assert except_phis, "handler must merge multiple pre/post call assignments to state"
    assert len(except_phis[0].incoming) >= 2


def test_eval_statements_lowering_and_stdlib_corpus() -> None:
    dyn_stmts = ast.parse("res = [x + 1 for x in items if x is not None]").body
    dyn_graph = lower_statements_to_graph(dyn_stmts, qualname="<eval>", token="t0")
    assert_canonical_ir(dyn_graph, recursive=True)

    for mod_name in ("json", "pathlib", "dataclasses", "functools", "collections", "inspect"):
        spec = importlib.util.find_spec(mod_name)
        assert spec is not None and spec.origin is not None
        text = Path(spec.origin).read_text(encoding="utf-8")
        tree = ast.parse(text, filename=spec.origin)
        graph = lower_module_to_graph(tree, qualname=mod_name, filename=spec.origin)
        violations = verify_canonical_ir(graph, recursive=True)
        assert not violations, f"{mod_name} failed canonical IR checks: {violations[:5]}"


def test_flow_insensitive_canonical_lower_and_comprehension_closure() -> None:
    source = """
    def mk():
        fns = [lambda: idx for idx in (1, 2)]
        return fns
    def assign_twice(flag):
        v = 1
        v = 2
        return v
    """
    graph = _lower(source, flow_sensitive_ssa=False)
    assert_canonical_ir(graph, recursive=True)
    assign_fn = _find_subscope(graph, "assign_twice")
    assert not any(isinstance(ins, Phi) for _, ins in assign_fn.iter_instrs())
    mk_fn = _find_subscope(graph, "mk")
    lam = next(s for s in mk_fn.subscopes if s.name == "<lambda>")
    assert any(
        isinstance(ins, Return)
        and isinstance(ins.value, Reg)
        and ins.value.storage is StorageKind.CELL_SLOT
        for blk in lam.blocks
        for ins in (blk.terminator,)
    )


def test_ai_and_dataflow_operate_directly_on_canonical_scope_graph() -> None:
    source = """
    class Box:
        pass

    def make(flag):
        if flag:
            x = 10
        else:
            x = 20
        return x

    out = make(True)
    dead = 99
    use = out
    """
    graph = _lower(source)

    # AI Solver directly interprets IRScopeGraph.
    solver = AbstractInterpretationSolver(
        context_type=ContextType.CALL_SITE,
        flow_sensitivity=FlowSensitivity.SENSITIVE,
    )
    state = solver.analyze_scope_graph(graph)
    out_val = state.get_variable("out")
    assert out_val is not None and out_val.objects

    # Dataflow Liveness and ReachingDefinitions directly analyze IRScopeGraph.
    live_cfg = AnalysisConfig(
        name="live", id="LivenessAnalysis", options={"type": "dataflow analysis"}
    )
    live = LivenessAnalysis(graph, graph, live_cfg)
    _, live_out = WorklistSolver.solve(live)
    make_fn = _find_subscope(graph, "make")
    make_live = LivenessAnalysis(make_fn, make_fn, live_cfg)
    make_in, _ = WorklistSolver.solve(make_live)
    entry_blk = make_fn.block_map()[make_fn.entry_block]
    assert "flag" in make_in[entry_blk] or any("flag" in s for s in make_in.values())

    rd_cfg = AnalysisConfig(
        name="rd", id="ReachingDefinitionAnalysis", options={"type": "dataflow analysis"}
    )
    rd = ReachingDefinitionAnalysis(graph, graph, rd_cfg)
    _, rd_out = WorklistSolver.solve(rd)
    last_blk = graph.blocks[-1]
    assert any(
        getattr(getattr(ins, "target", None), "name", None) == "use" for ins in rd_out[last_blk]
    )


def test_pipeline_populates_canonical_ir_in_scope_manager(tmp_path) -> None:
    from pyflow.ir.canonical import ImportModule

    entry = tmp_path / "mod.py"
    entry.write_text(
        "import os\n" "def f(x):\n" "    if x is not None:\n" "        return x\n" "    return 0\n",
        encoding="utf-8",
    )
    pipeline = Pipeline(
        config={
            "filename": str(entry),
            "project_path": str(tmp_path),
            "library_paths": [],
            "mock_libs": True,
            "prefer_mock_libs": True,
            "lazy_ir_construction": True,
            "import_level": 0,
            "time_count": False,
            "analysis": [],
        }
    )
    mod = pipeline.world.entry_module
    canon = pipeline.world.scope_manager.get_ir(mod, "canonical_ir")
    assert isinstance(canon, IRScopeGraph)
    assert_canonical_ir(canon, recursive=True)
    lexical = pipeline.world.scope_manager.get_ir(mod, "lexical_info")
    assert lexical == canon.lexical
    imports = pipeline.world.scope_manager.get_ir(mod, "imports")
    assert isinstance(imports, list) and len(imports) == 1
    assert isinstance(imports[0], ImportModule) and imports[0].name == "os"
    for retired in ("three address form", "ir", "block cfg", "cfg", "closure"):
        assert pipeline.world.scope_manager.get_ir(mod, retired) is None


def test_lazy_per_function_lowering_defers_uncalled_scopes_until_demanded(tmp_path) -> None:
    import ast
    from pyflow.analysis.alias.kcfa.bridge import PointerAnalysis
    from pyflow.frontend.canonical.lower import (
        lower_function_to_graph,
        prepare_module_lowering,
    )

    source = (
        "GLOBAL_VAL = 1\n"
        "def called_fn(x):\n"
        "    if x:\n"
        "        return x\n"
        "    return GLOBAL_VAL\n"
        "\n"
        "def uncalled_fn(y):\n"
        "    fns = [lambda z: item for item in y]\n"
        "    return fns\n"
        "\n"
        "out = called_fn(42)\n"
    )
    tree = ast.parse(source)
    session = prepare_module_lowering(
        tree,
        qualname="demo",
        filename="demo.py",
        lazy_functions=True,
    )
    assert_canonical_ir(session.module_graph, recursive=True)
    called_stub = next(s for s in session.module_graph.subscopes if s.name == "called_fn")
    uncalled_stub = next(s for s in session.module_graph.subscopes if s.name == "uncalled_fn")
    assert called_stub.deferred is True and called_stub.blocks == ()
    assert uncalled_stub.deferred is True and uncalled_stub.blocks == ()
    assert set(session.pending_qualnames()) == {"demo.called_fn", "demo.uncalled_fn"}

    materialized_uncalled = session.materialize("demo.uncalled_fn")
    assert materialized_uncalled is not None and not materialized_uncalled.deferred
    assert materialized_uncalled.blocks
    assert_canonical_ir(materialized_uncalled, recursive=True)
    assert any(
        sub.deferred is True and sub.name == "<lambda>" for sub in materialized_uncalled.subscopes
    )
    lam_q = next(sub.qualname for sub in materialized_uncalled.subscopes if sub.name == "<lambda>")
    lam_mat = session.materialize(lam_q)
    assert lam_mat is not None and not lam_mat.deferred
    assert_canonical_ir(lam_mat, recursive=True)

    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "called_fn")
    single = lower_function_to_graph(
        fn_node,
        qualname="demo.py::called_fn",
        module_tree=tree,
        filename="demo.py",
        flow_sensitive_ssa=False,
    )
    assert single.qualname == "demo.py::called_fn"
    assert not single.deferred and single.blocks
    assert_canonical_ir(single, recursive=True)

    entry = tmp_path / "demo.py"
    entry.write_text(source, encoding="utf-8")
    result = PointerAnalysis.from_project(entry, lazy_ir_construction=True).run()
    assert result.complete
    assert any("42" in str(obj) for obj in result.points_to("out"))
    mod = result._state.scope_manager.get_module("demo")
    lowering_session = result._state.scope_manager.get_ir(mod, "lowering_session")
    assert lowering_session is not None
    assert "demo.called_fn" not in lowering_session.pending_qualnames()
    assert "demo.uncalled_fn" in lowering_session.pending_qualnames()
