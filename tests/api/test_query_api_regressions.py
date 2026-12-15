import re
from types import SimpleNamespace

import pytest

from pyflow.model.entrypoints import ExistingWrapper, InterfaceDeclaration, nullWrapper
from pyflow.model.errors import TemporaryLimitation
from pyflow.analysis.typeinfo import TypeInfoService
from pyflow.analysis.typeinfo.core.typesystem import Instance
from pyflow.api.queries.call_graph import CallGraphQueries
from pyflow.api.queries.context import QueryContext
from pyflow.api.queries.engine import GraphQueryEngine
from pyflow.api.queries.localization import LocalizationCandidate, LocalizationQueries
from pyflow.api.queries import create_query_components
from pyflow.api.queries.test_generation import TestGenerationQueries as _TestGenerationQueries
from pyflow.language.modules.project_resolution import ProjectContext
from pyflow.ir.core import (
    Capabilities,
    FactResult,
    IRCatalog,
    SourceAnchor,
    SourceOrigin,
    SourceSpan,
)


class DummyCode:
    def __init__(self, name, filename=None, lineno=None):
        self.name = name
        self.annotation = SimpleNamespace(origin=SimpleNamespace(filename=filename, lineno=lineno))

    def codeName(self):
        return self.name


class DummyBlock:
    def __init__(self, bid):
        self.bid = bid
        self.next = None

    def forward(self):
        nxt = self.next
        if nxt is None:
            return []
        if isinstance(nxt, dict):
            return list(nxt.values())
        return [nxt]


class DummyIpaContext:
    def __init__(self, code):
        self.signature = SimpleNamespace(code=code)
        self.invokeOut = {}


def test_cfg_structure_handles_linear_successor(monkeypatch):
    entry = DummyBlock(1)
    tail = DummyBlock(2)
    entry.next = tail

    cfg = SimpleNamespace(entryTerminal=entry)
    code = DummyCode("f")
    compiler = object()
    program = SimpleNamespace(liveCode=[code], interface=None)
    context = QueryContext(compiler, program)
    engine = GraphQueryEngine(context)

    from pyflow.api.queries import engine as engine_module

    monkeypatch.setattr(engine_module.cfg_transform, "evaluate", lambda _c, _f: cfg)
    result = engine.get_cfg_structure("f")

    assert {"src": 1, "dst": 2, "type": "normal"} in result["edges"]


def test_ssa_query_verifies_before_caching(monkeypatch):
    from pyflow.api.queries import engine as engine_module
    from pyflow.ir.cfg import SSAVerificationError

    code, cfg = DummyCode("f"), object()
    context = QueryContext(object(), SimpleNamespace(liveCode=[code], interface=None))
    engine = GraphQueryEngine(context)
    monkeypatch.setattr(engine_module.cfg_transform, "evaluate", lambda *_: cfg)
    monkeypatch.setattr(engine_module.cfg_ssa, "evaluate", lambda *_: None)

    def reject(graph):
        assert graph is cfg
        raise SSAVerificationError("invalid SSA")

    monkeypatch.setattr(engine_module, "verify_ssa", reject)
    with pytest.raises(SSAVerificationError, match="invalid SSA"):
        engine.get_ssa("f")
    assert code not in engine._ssa_cache


def test_test_scenarios_do_not_break_on_cfg_cycles():
    entry = DummyBlock(1)
    loop = DummyBlock(2)
    end = DummyBlock(3)
    entry.next = {"go": loop}
    loop.next = {"repeat": loop, "exit": end}
    end.next = {}

    cfg = SimpleNamespace(entryTerminal=entry)
    queries = _TestGenerationQueries(
        context=SimpleNamespace(
            resolve_function_name=lambda _: "f", resolve_function=lambda _: None
        ),
        graph_engine=None,
        call_graph_queries=SimpleNamespace(get_callees=lambda _: [], get_callers=lambda _: []),
        control_flow_queries=SimpleNamespace(get_cfg=lambda _: cfg),
        data_flow_queries=SimpleNamespace(get_ipa_function_summaries=lambda *_: []),
    )

    scenarios = queries.get_test_scenarios("f")
    assert scenarios
    assert all(s.path_description for s in scenarios)


def test_function_test_profile_computes_complexity_from_cfg_without_reading_source(tmp_path):
    # Even if a missing or mismatched source file is referenced by origin metadata,
    # test profile complexity must come cleanly from the CFG structure without reparsing source.
    missing_source = tmp_path / "does_not_exist.py"

    entry = DummyBlock(1)
    first_branch = DummyBlock(2)
    second_branch = DummyBlock(3)
    merge = DummyBlock(4)
    entry.next = {"true": first_branch, "false": second_branch, "error": merge}
    first_branch.next = {"true": merge, "false": DummyBlock(5)}
    second_branch.next = {"normal": merge}
    merge.next = {}

    cfg = SimpleNamespace(entryTerminal=entry)
    code = DummyCode("f", str(missing_source), 2)
    catalog = IRCatalog()
    procedure = catalog.register_code(
        code,
        module="sample",
        qualname="f",
        anchor=SourceAnchor(str(missing_source), 2, 0),
    )
    catalog.register_node(
        procedure.code_id,
        code,
        origin=SourceOrigin(SourceSpan(str(missing_source), 2, 0)),
    )
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code], interface=None, ir=catalog),
    )
    queries = _TestGenerationQueries(
        context=context,
        graph_engine=None,
        call_graph_queries=SimpleNamespace(
            get_callees=lambda _: [],
            get_callers=lambda _: [],
        ),
        control_flow_queries=SimpleNamespace(get_cfg=lambda _: cfg),
        data_flow_queries=SimpleNamespace(get_ipa_function_summaries=lambda *_: []),
    )

    profile = queries.get_function_test_profile("f")
    assert profile.complexity == 3
    assert profile.has_branches is True
    assert profile.has_loops is False


def test_function_test_profile_falls_back_to_cfg_complexity():
    entry = DummyBlock(1)
    left = DummyBlock(2)
    right = DummyBlock(3)
    entry.next = {"left": left, "right": right}
    left.next = {}
    right.next = {}

    cfg = SimpleNamespace(entryTerminal=entry)
    code = DummyCode("f", "/path/does/not/exist.py", 1)
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code], interface=None),
    )
    queries = _TestGenerationQueries(
        context=context,
        graph_engine=None,
        call_graph_queries=SimpleNamespace(
            get_callees=lambda _: [],
            get_callers=lambda _: [],
        ),
        control_flow_queries=SimpleNamespace(get_cfg=lambda _: cfg),
        data_flow_queries=SimpleNamespace(get_ipa_function_summaries=lambda *_: []),
    )

    profile = queries.get_function_test_profile("f")
    assert profile.complexity == 2


def test_function_test_profile_distinguishes_diamond_from_loop_and_follows_linear_next():
    diamond_entry = DummyBlock(1)
    left = DummyBlock(2)
    right = DummyBlock(3)
    join = DummyBlock(4)
    tail = DummyBlock(5)
    diamond_entry.next = left  # single non-dict next should still be traversed
    left.next = {"true": right, "false": join}
    right.next = {"normal": tail}
    join.next = {"normal": tail}
    tail.next = {}

    diamond_cfg = SimpleNamespace(entryTerminal=diamond_entry)
    code = DummyCode("diamond", "/nonexistent.py", 1)
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code], interface=None),
    )
    queries = _TestGenerationQueries(
        context=context,
        graph_engine=None,
        call_graph_queries=SimpleNamespace(get_callees=lambda _: [], get_callers=lambda _: []),
        control_flow_queries=SimpleNamespace(get_cfg=lambda _: diamond_cfg),
        data_flow_queries=SimpleNamespace(get_ipa_function_summaries=lambda *_: []),
    )
    diamond_profile = queries.get_function_test_profile("diamond")
    assert diamond_profile.has_branches is True
    assert diamond_profile.has_loops is False
    assert diamond_profile.complexity == 2

    loop_entry = DummyBlock(10)
    header = DummyBlock(11)
    body = DummyBlock(12)
    exit_block = DummyBlock(13)
    loop_entry.next = header
    header.next = {"body": body, "exit": exit_block}
    body.next = header
    exit_block.next = {}

    loop_cfg = SimpleNamespace(entryTerminal=loop_entry)
    queries.control_flow = SimpleNamespace(get_cfg=lambda _: loop_cfg)
    loop_profile = queries.get_function_test_profile("diamond")
    assert loop_profile.has_branches is True
    assert loop_profile.has_loops is True
    assert loop_profile.complexity == 2


def test_callgraph_uses_disambiguated_node_ids():
    src = DummyCode("foo", "/tmp/a.py", 10)
    dst = DummyCode("foo", "/tmp/b.py", 22)
    catalog = IRCatalog()
    src_procedure = catalog.register_code(
        src,
        module="a",
        qualname="foo",
        anchor=SourceAnchor("/tmp/a.py", 10, 0),
    )
    dst_procedure = catalog.register_code(
        dst,
        module="b",
        qualname="foo",
        anchor=SourceAnchor("/tmp/b.py", 22, 0),
    )
    call_id = catalog.register_node(src_procedure.code_id, object())
    catalog.facts.publish(
        Capabilities.CALL_TARGET_CODES,
        "test",
        {
            call_id: FactResult.exact((dst_procedure.code_id,), "test"),
        },
    )

    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(
            liveCode=[src, dst],
            interface=None,
            ir=catalog,
        ),
    )
    engine = GraphQueryEngine(context)
    queries = CallGraphQueries(context, engine)

    graph = queries.get_callgraph().get()
    assert len(graph.keys()) == 2
    assert set(graph) == {
        context.code_identifier(src),
        context.code_identifier(dst),
    }
    assert queries.get_callees("foo")
    assert queries.get_callgraph_data() == {
        caller: sorted(callees)
        for caller, callees in sorted(graph.items(), key=lambda item: item[0])
    }


def test_compute_slice_respects_variable_filter():
    call_graph = SimpleNamespace(
        get_upstream_functions=lambda *_args, **_kw: ["u1", "u2"],
        get_downstream_functions=lambda *_args, **_kw: ["d1", "d2"],
        get_callees=lambda *_args, **_kw: [],
        get_callers=lambda *_args, **_kw: [],
        get_shortest_path=lambda *_args, **_kw: None,
        get_callgraph=lambda: SimpleNamespace(get=lambda: {}),
    )
    queries = LocalizationQueries(
        context=SimpleNamespace(resolve_function_name=lambda _: "target"),
        graph_engine=None,
        call_graph_queries=call_graph,
        control_flow_queries=SimpleNamespace(get_ssa=lambda _: None),
        data_flow_queries=SimpleNamespace(
            get_reaching_defs=lambda *_: {},
            get_aliases=lambda *_: {},
            get_points_to=lambda *_: {},
            get_variable_uses=lambda *_: [],
        ),
    )
    queries.get_localization_candidates = lambda *_args, **_kwargs: [
        LocalizationCandidate("u1", 0.9, "touches 'x'", [], []),
        LocalizationCandidate("u2", 0.8, "no evidence for 'x'", [], []),
    ]
    queries._get_data_deps = lambda name: ["x"] if name == "d2" else []

    back = queries.compute_backward_slice("target", variable="x")
    fwd = queries.compute_forward_slice("target", variable="x")

    assert back.backward_slice == ["u1"]
    assert fwd.forward_slice == ["d2"]


def test_compute_backward_slice_prefers_structured_evidence_over_reason():
    call_graph = SimpleNamespace(
        get_upstream_functions=lambda *_args, **_kw: ["u1", "u2"],
        get_downstream_functions=lambda *_args, **_kw: [],
        get_callees=lambda *_args, **_kw: [],
        get_callers=lambda *_args, **_kw: [],
        get_shortest_path=lambda *_args, **_kw: None,
        get_callgraph=lambda: SimpleNamespace(get=lambda: {}),
    )
    queries = LocalizationQueries(
        context=SimpleNamespace(resolve_function_name=lambda _: "target"),
        graph_engine=None,
        call_graph_queries=call_graph,
        control_flow_queries=SimpleNamespace(get_ssa=lambda _: None),
        data_flow_queries=SimpleNamespace(
            get_reaching_defs=lambda *_: {},
            get_aliases=lambda *_: {},
            get_points_to=lambda *_: {},
            get_variable_uses=lambda *_: [],
        ),
    )
    queries.get_localization_candidates = lambda *_args, **_kwargs: [
        LocalizationCandidate(
            "u1",
            0.9,
            "no match for 'x'",
            [],
            [],
            evidence=SimpleNamespace(variable_match=True),
        ),
        LocalizationCandidate(
            "u2",
            0.8,
            "touches 'x'",
            [],
            [],
            evidence=SimpleNamespace(variable_match=False),
        ),
    ]

    back = queries.compute_backward_slice("target", variable="x")
    assert back.backward_slice == ["u1"]


def test_trace_data_flow_returns_richer_backward_compatible_shape():
    queries = LocalizationQueries(
        context=SimpleNamespace(resolve_function_name=lambda _: "target"),
        graph_engine=None,
        call_graph_queries=SimpleNamespace(
            get_callees=lambda *_args, **_kw: ["d1"],
            get_callers=lambda *_args, **_kw: ["u1"],
            get_upstream_functions=lambda *_args, **_kw: ["u1"],
            get_downstream_functions=lambda *_args, **_kw: ["d1"],
        ),
        control_flow_queries=SimpleNamespace(get_ssa=lambda _: None),
        data_flow_queries=SimpleNamespace(
            get_reaching_defs=lambda *_: {
                "x": [SimpleNamespace(def_location=3, def_value="var:y")]
            },
            get_aliases=lambda *_: {},
            get_points_to=lambda *_: {},
            get_variable_uses=lambda *_: ["line 4"],
        ),
    )
    queries.get_localization_candidates = lambda *_args, **_kwargs: [
        LocalizationCandidate(
            "u1", 0.7, "match", [], [], evidence=SimpleNamespace(variable_match=True)
        )
    ]

    trace = queries.trace_data_flow("target", "x")

    assert trace["origin_function"] == "target"
    assert trace["definitions"]
    assert trace["uses"]
    assert trace["interprocedural_flow"] == ["d1"]
    assert trace["upstream_functions"] == ["u1"]
    assert trace["candidate_locations"] == ["u1"]


def test_change_impact_includes_downstream_dependencies():
    queries = LocalizationQueries(
        context=SimpleNamespace(resolve_function_name=lambda _: "target"),
        graph_engine=None,
        call_graph_queries=SimpleNamespace(
            get_callers=lambda *_args, **_kw: ["u1"],
            get_upstream_functions=lambda *_args, **_kw: ["u1", "u2"],
            get_callees=lambda *_args, **_kw: ["d1"],
            get_downstream_functions=lambda *_args, **_kw: ["d1", "d2"],
        ),
        control_flow_queries=SimpleNamespace(get_ssa=lambda _: None),
        data_flow_queries=SimpleNamespace(),
    )

    impact = queries.get_change_impact("target")

    assert impact["changed_function"] == "target"
    assert impact["directly_affected"] == ["u1"]
    assert impact["transitively_affected"] == ["u1", "u2"]
    assert impact["direct_dependencies"] == ["d1"]
    assert impact["transitive_dependencies"] == ["d1", "d2"]
    assert "impact_score" in impact


def test_entrypoint_maps_keyword_arguments_to_positional():
    interface = InterfaceDeclaration()
    code = SimpleNamespace(codeParameters=lambda: SimpleNamespace(paramnames=["x", "y"]))

    ep = interface.createEntryPoint(
        code=code,
        selfarg=nullWrapper,
        args=(ExistingWrapper(1),),
        kwds=[("y", ExistingWrapper(2))],
        varg=nullWrapper,
        karg=nullWrapper,
    )
    assert len(ep.args) == 2
    assert not ep.kwds


def test_resolve_function_errors_on_ambiguous_short_name():
    code_a = DummyCode("foo", "/tmp/a.py", 1)
    code_b = DummyCode("foo", "/tmp/b.py", 2)
    catalog = IRCatalog()
    catalog.register_code(
        code_a,
        module="a",
        qualname="foo",
        anchor=SourceAnchor("/tmp/a.py", 1, 0),
    )
    catalog.register_code(
        code_b,
        module="b",
        qualname="foo",
        anchor=SourceAnchor("/tmp/b.py", 2, 0),
    )
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code_a, code_b], interface=None, ir=catalog),
    )

    with pytest.raises(ValueError, match="ambiguous"):
        context.resolve_function("foo")

    resolved = context.resolve_function(context.code_identifier(code_a))
    assert resolved is code_a


def test_get_all_cfgs_raises_when_any_cfg_construction_fails(monkeypatch):
    code_a = DummyCode("ok", "/tmp/a.py", 1)
    code_b = DummyCode("broken", "/tmp/b.py", 2)
    catalog = IRCatalog()
    catalog.register_code(
        code_a,
        module="a",
        qualname="ok",
        anchor=SourceAnchor("/tmp/a.py", 1, 0),
    )
    catalog.register_code(
        code_b,
        module="b",
        qualname="broken",
        anchor=SourceAnchor("/tmp/b.py", 2, 0),
    )
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code_a, code_b], interface=None, ir=catalog),
    )
    engine = GraphQueryEngine(context)

    from pyflow.api.queries import engine as engine_module

    def fake_evaluate(_compiler, code):
        if code is code_b:
            raise RuntimeError("CFG boom")
        return SimpleNamespace(entryTerminal=DummyBlock(1))

    monkeypatch.setattr(engine_module.cfg_transform, "evaluate", fake_evaluate)

    with pytest.raises(
        TemporaryLimitation,
        match=re.escape(context.code_identifier(code_b)),
    ):
        engine.get_all_cfgs()


def test_get_ifds_supergraph_propagates_cfg_failures(monkeypatch):
    code_a = DummyCode("ok", "/tmp/a.py", 1)
    code_b = DummyCode("broken", "/tmp/b.py", 2)
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code_a, code_b], interface=None),
    )
    engine = GraphQueryEngine(context)

    from pyflow.api.queries import engine as engine_module

    class DummyCfg:
        def __init__(self, code):
            self.code = code
            self.entryTerminal = DummyBlock(1)

    def fake_evaluate(_compiler, code):
        if code is code_b:
            raise RuntimeError("CFG boom")
        return DummyCfg(code)

    monkeypatch.setattr(engine_module.cfg_transform, "evaluate", fake_evaluate)
    with pytest.raises(RuntimeError, match="CFG boom"):
        engine.get_ifds_supergraph()


def test_get_ifds_supergraph_rebuilds_after_reset_cache(monkeypatch):
    code = DummyCode("ok", "/tmp/a.py", 1)
    context = QueryContext(
        compiler=object(),
        program=SimpleNamespace(liveCode=[code], interface=None),
    )
    engine = GraphQueryEngine(context)

    from pyflow.api.queries import engine as engine_module

    class DummyCfg:
        def __init__(self, code):
            self.code = code
            self.entryTerminal = DummyBlock(1)

    calls = []

    monkeypatch.setattr(
        engine_module.cfg_transform,
        "evaluate",
        lambda _compiler, _code: DummyCfg(_code),
    )

    def fake_build_supergraph(cfgs, include_exceptional_edges=True):
        calls.append((cfgs, include_exceptional_edges))
        return object()

    monkeypatch.setattr(engine_module, "build_supergraph_from_cfgs", fake_build_supergraph)

    first = engine.get_ifds_supergraph()
    second = engine.get_ifds_supergraph()
    engine.reset_cache()
    third = engine.get_ifds_supergraph()

    assert first is second
    assert third is not first
    assert len(calls) == 2


def test_query_components_expose_typeinfo_service():
    type_info = TypeInfoService(ProjectContext(None))
    type_info.collect_module("pkg.mod", source="value: int\n")
    queries = create_query_components(
        compiler=object(),
        program=SimpleNamespace(liveCode=[], interface=None),
        type_info_service=type_info,
    )

    typ = queries.type_info.get_symbol_type("pkg.mod", "value")
    fact = queries.type_info.get_type_fact("pkg.mod", "value")

    assert isinstance(typ, Instance)
    assert typ.type.raw_type is int
    assert fact is not None
    assert fact.raw_annotation == "int"
    assert queries.type_info.available is True


def test_query_callgraph_cache_tracks_fact_publication_and_ir_changes():
    from pyflow.application.program import Program

    program = Program()
    queries = create_query_components(object(), program)
    program.ir.facts.publish(Capabilities.CALL_TARGET_CODES, "callgraph", {})
    first = queries.call_graph.get_callgraph()
    program.ir.facts.publish(Capabilities.CALL_TARGET_CODES, "callgraph", {})
    second = queries.call_graph.get_callgraph()
    assert second is not first

    program.session.mark_changed()
    with pytest.raises(TemporaryLimitation, match="Call-target facts"):
        queries.call_graph.get_callgraph()


def test_query_cfg_cache_tracks_ir_revisions(monkeypatch):
    from pyflow.application.program import Program
    from pyflow.api.queries import engine as engine_module

    program = Program()
    code = DummyCode("f")
    program.liveCode.add(code)
    queries = create_query_components(object(), program)
    cfgs = iter([object(), object()])
    monkeypatch.setattr(engine_module.cfg_transform, "evaluate", lambda *_: next(cfgs))

    first = queries.control_flow.get_cfg("f")
    assert queries.control_flow.get_cfg("f") is first
    program.ir.commit_revision()
    assert queries.control_flow.get_cfg("f") is not first


def test_function_resolution_accepts_unique_method_suffixes_and_module_names():
    code = DummyCode("Flask.dispatch_request", "/tmp/app.py", 10)
    catalog = IRCatalog()
    procedure = catalog.register_code(
        code,
        module="app",
        qualname="Flask.dispatch_request",
        anchor=SourceAnchor("/tmp/app.py", 10, 0),
    )
    context = QueryContext(None, SimpleNamespace(liveCode=[code], ir=catalog))
    for name in (
        "dispatch_request",
        "Flask.dispatch_request",
        "app.Flask.dispatch_request",
        str(procedure.code_id),
    ):
        assert context.resolve_function(name) is code


def test_function_resolution_reports_ambiguity_and_missing_candidates():
    import pytest

    left = DummyCode("app.Left.run", "/tmp/app.py", 1)
    right = DummyCode("app.Right.run", "/tmp/app.py", 5)
    context = QueryContext(None, SimpleNamespace(liveCode=[left, right, left]))
    with pytest.raises(ValueError, match="ambiguous.*app.Left.run.*app.Right.run"):
        context.resolve_function("run")
    with pytest.raises(ValueError, match="Available candidates:.*app.Left.run"):
        context.resolve_function("Left.rnu")
    assert context.resolve_function("Left.run") is left


def test_public_function_names_flatten_synthetic_module_and_local_scope_markers():
    code = DummyCode("blend_rgb", "/tmp/color.py", 580)
    catalog = IRCatalog()
    procedure = catalog.register_code(
        code,
        module="color",
        qualname="color.<module>.<locals>.blend_rgb",
        anchor=SourceAnchor("/tmp/color.py", 580, 0),
    )
    context = QueryContext(None, SimpleNamespace(liveCode=[code], ir=catalog))
    for name in ("blend_rgb", "color.blend_rgb", str(procedure.code_id)):
        assert context.resolve_function(name) is code


def test_public_nested_function_aliases_remain_disambiguated():
    catalog = IRCatalog()
    codes = []
    for module in ("left", "right"):
        code = DummyCode("inner", f"/tmp/{module}.py", 3)
        catalog.register_code(
            code,
            module=module,
            qualname=f"{module}.<module>.<locals>.outer.<locals>.inner",
            anchor=SourceAnchor(f"/tmp/{module}.py", 3, 0),
        )
        codes.append(code)
    context = QueryContext(None, SimpleNamespace(liveCode=codes, ir=catalog))
    assert context.resolve_function("left.outer.inner") is codes[0]
    assert context.resolve_function("right.outer.inner") is codes[1]
    with pytest.raises(ValueError, match="ambiguous"):
        context.resolve_function("outer.inner")


def test_synthetic_module_alias_does_not_shadow_a_function_named_main():
    catalog = IRCatalog()
    module = DummyCode("main.<module>", "/tmp/main.py", 1)
    function = DummyCode("main", "/tmp/main.py", 2)
    catalog.register_code(
        module, module="main", qualname="main.<module>", anchor=SourceAnchor("/tmp/main.py", 1, 0)
    )
    catalog.register_code(
        function,
        module="main",
        qualname="main.<module>.<locals>.main",
        anchor=SourceAnchor("/tmp/main.py", 2, 0),
    )
    context = QueryContext(None, SimpleNamespace(liveCode=[module, function], ir=catalog))
    assert context.resolve_function("main") is function
    assert context.resolve_function("main.main") is function
    assert context.resolve_function("main.<module>") is module


def test_query_resolves_catalog_nested_functions_outside_live_code():
    outer, inner = DummyCode("deco"), DummyCode("wrapper")
    catalog = IRCatalog()
    catalog.register_code(outer, module="sample", qualname="deco")
    catalog.register_code(
        inner, module="sample", qualname="sample.<module>.<locals>.deco.<locals>.wrapper"
    )
    context = QueryContext(None, SimpleNamespace(liveCode=[outer], ir=catalog))
    for name in ("wrapper", "deco.wrapper", "sample.deco.wrapper"):
        assert context.resolve_function(name) is inner
