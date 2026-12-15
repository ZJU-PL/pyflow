"""Solver identity and annotation regressions from callgraph sweep profiling."""

import ast
import gc
import textwrap
import warnings

import pytest

from pyflow.analysis.callgraph.constraint_based import _types
from pyflow.analysis.callgraph.constraint_based.engine import ConstraintCallGraphBuilder
from pyflow.analysis.callgraph.constraint_based.model import (
    AnalysisOptions,
    CallSpec,
    GLOBAL_CONTEXT,
    UNKNOWN_VALUE,
    make_class,
    make_bound_method,
    make_bound_class_method,
    make_func,
    make_instance,
    make_string,
)
from pyflow.language.annotations import GenericAnnotation, NameAnnotation


@pytest.mark.parametrize("binding_map", ["scope_inputs", "scope_flow_bindings"])
def test_solver_change_detection_distinguishes_closure_definition_contexts(binding_map):
    builder = ConstraintCallGraphBuilder("def apply(callback): callback()")
    builder.build()
    scope = builder.scopes["main.apply"]
    bindings = getattr(builder, binding_map).setdefault((scope.name, GLOBAL_CONTEXT), {})
    bindings["callback"] = {make_func("main.factory.inner", ("<decorator>", "first"))}
    before = builder._scope_state_fingerprint(scope, GLOBAL_CONTEXT)
    bindings["callback"] = {make_func("main.factory.inner", ("<decorator>", "second"))}
    assert builder._scope_state_fingerprint(scope, GLOBAL_CONTEXT) != before


@pytest.mark.parametrize("annotation_text", ["Alias", "Alias[int]"])
def test_annotation_syntax_is_cached_but_late_bindings_are_resolved(annotation_text, monkeypatch):
    import pyflow.language.annotations as annotations_mod

    builder = ConstraintCallGraphBuilder("")
    _types._parse_annotation_cached.cache_clear()
    original = annotations_mod.parse_annotation_str
    parses = 0

    def counted_parse(source, *args, **kwargs):
        nonlocal parses
        if source == annotation_text:
            parses += 1
        return original(source, *args, **kwargs)

    monkeypatch.setattr(annotations_mod, "parse_annotation_str", counted_parse)
    builder.module_bindings["main"] = {"Alias": {make_class("main.First")}}
    for _ in range(20):
        assert builder._resolve_type_expression_text(
            annotation_text, "main", env=builder.module_bindings["main"]
        ) == {make_class("main.First")}
    builder.module_bindings["main"]["Alias"] = {make_class("main.Second")}
    assert builder._resolve_type_expression_text(
        annotation_text, "main", env=builder.module_bindings["main"]
    ) == {make_class("main.Second")}
    assert parses == 1


def test_widened_bindings_stabilize_but_still_admit_late_callables():
    builder = ConstraintCallGraphBuilder("", options=AnalysisOptions(max_values_per_binding=2))
    values = set()
    builder._merge_value_set(
        values,
        {make_string("x"), make_string("y"), make_string("z")},
        preserve_callables=True,
    )
    assert UNKNOWN_VALUE in values
    before = set(values)
    assert not builder._merge_value_set(values, {make_string("a")}, preserve_callables=True)
    assert values == before
    callback = make_func("main.callback")
    assert builder._merge_value_set(values, {callback}, preserve_callables=True)
    assert callback in values
    assert UNKNOWN_VALUE in values


def test_priority_queue_does_not_starve_other_scopes_behind_recursive_growth():
    builder = ConstraintCallGraphBuilder(
        'def a(value): return a(value + "x")\n' 'def leaf(): pass\ndef z(): leaf()\na("s")\nz()\n',
        options=AnalysisOptions(
            strict_precision_mode=True,
            semi_naive_presolve=False,
            fixpoint_max_iterations=12,
            warn_on_fixpoint_truncation=False,
        ),
    )
    graph = builder.build()
    assert "main.leaf" in graph.get()["main.z"]
    assert not graph.converged


@pytest.mark.parametrize("class_method", [False, True])
def test_equivalent_method_targets_bind_all_receivers_once(class_method, monkeypatch):
    decorator = "@classmethod\n    " if class_method else ""
    builder = ConstraintCallGraphBuilder(
        f"class Box:\n    {decorator}def run(self): pass\ndef caller(): pass\n",
        options=AnalysisOptions(analyze_reachable_only=True),
    )
    builder.build()
    receivers = (
        {make_class("main.Box"), make_class("main.Other")}
        if class_method
        else {make_instance("main.Box", "first"), make_instance("main.Box", "second")}
    )
    make_target = make_bound_class_method if class_method else make_bound_method
    targets = {make_target("main.Box.run", receiver.name) for receiver in receivers}
    original = builder._bind_call_arguments
    calls = []

    def bind(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(builder, "_bind_call_arguments", bind)
    builder._invoke_targets(
        builder.scopes["main.caller"],
        GLOBAL_CONTEXT,
        targets,
        CallSpec(lineno=1, col_offset=0, callee_name="callee"),
        {},
        set(),
        set(),
    )
    assert calls == [None]
    assert builder.scope_inputs[("main.Box.run", GLOBAL_CONTEXT)]["self"] == receivers


def test_container_write_wakeups_match_between_priority_and_fifo():
    source = textwrap.dedent("""
        class Handler:
            def handle(self):
                return 1

        class Box:
            def __init__(self):
                self.items: list[Handler] = []
                self.table = {}
                self.dyn = list()

            def populate(self, flag):
                h = Handler()
                self.table["k"] = h
                self.dyn.append(h)
                pair = (h,)
                [first, *rest] = [h, h]
                self.unpacked = first
                self.slice_view = [h, h][:]
                self.comp = [x for x in pair]

            def dispatch(self):
                self.items[0].handle()
                self.table["k"].handle()
                self.dyn[0].handle()
                self.unpacked.handle()
                self.slice_view[0].handle()
                self.comp[0].handle()

        def run():
            box = Box()
            box.dispatch()
            box.populate(True)

        run()
    """)
    edges_by_policy = {}
    for policy in ("priority", "fifo"):
        builder = ConstraintCallGraphBuilder(
            source,
            options=AnalysisOptions(requeue_policy=policy),
        )
        graph = builder.build()
        assert graph.converged
        edges = {(src, dst) for src, dsts in graph.get().items() for dst in dsts}
        assert ("main.Box.dispatch", "main.Handler.handle") in edges
        edges_by_policy[policy] = edges
    assert edges_by_policy["priority"] == edges_by_policy["fifo"]


def test_hasattr_negative_guard_preserves_optional_instance_attributes_and_dynamic_names():
    source = textwrap.dedent("""
        class Widget:
            def build_parts(self):
                self.opt_parts = Helper()

            def fallback(self):
                return 1

            def __getitem__(self, index):
                if hasattr(self, "opt_parts"):
                    return self.opt_parts
                return self.fallback()

        class Helper:
            pass

        def check_dynamic(w, attr_name):
            if hasattr(w, attr_name):
                return w.fallback()
            return 0

        w = Widget()
        w.build_parts()
        _ = w[0]
        check_dynamic(w, input())
    """)
    edges_by_policy = {}
    for policy in ("priority", "fifo"):
        graph = ConstraintCallGraphBuilder(
            source,
            options=AnalysisOptions(requeue_policy=policy),
        ).build()
        assert graph.converged
        edges = {(src, dst) for src, dsts in graph.get().items() for dst in dsts}
        assert ("main.Widget.__getitem__", "main.Widget.fallback") in edges
        assert ("main.check_dynamic", "main.Widget.fallback") in edges
        edges_by_policy[policy] = edges
    assert edges_by_policy["priority"] == edges_by_policy["fifo"]


def test_unpopulated_parameter_assignment_avoids_spurious_unknown_field_poisoning():
    source = textwrap.dedent("""
        def target():
            return 1

        class Runner:
            def __init__(self, cb):
                self.cb = cb

            def invoke(self):
                return self.cb()

        def z_consumer():
            r = Runner(target)
            return r.invoke()
    """)
    edges_by_policy = {}
    for policy in ("priority", "fifo"):
        graph = ConstraintCallGraphBuilder(
            source,
            options=AnalysisOptions(requeue_policy=policy, analyze_reachable_only=False),
        ).build()
        assert graph.converged
        edges = {(src, dst) for src, dsts in graph.get().items() for dst in dsts}
        assert ("main.Runner.invoke", "main.target") in edges
        assert not any(dst.startswith("<dynamic>.main.Runner.invoke@") for _, dst in edges), edges
        edges_by_policy[policy] = edges
    assert edges_by_policy["priority"] == edges_by_policy["fifo"]


def test_context_sensitive_closure_fallback_uses_indexed_contexts():
    source = textwrap.dedent("""
        def leaf():
            return 1

        def make(fn):
            def inner():
                return fn()
            return inner

        def call_indirect(cb):
            return cb()

        def run():
            c = make(leaf)
            return call_indirect(c)

        run()
    """)
    builder = ConstraintCallGraphBuilder(
        source,
        options=AnalysisOptions(context_sensitive=True, context_depth=2),
    )
    graph = builder.build()
    assert graph.converged
    assert "main.leaf" in graph.get().get("main.make.inner", set())


def test_constraint_builder_and_stub_cache_close_sqlite_without_resource_warnings(tmp_path):
    from pyflow.analysis.typeinfo.resolution.stub_cache import StubCache
    from pyflow.language.modules.type_stubs import StubInfo

    source = textwrap.dedent("""
        class Worker:
            def run(self) -> int:
                return 1

        def make_worker() -> Worker:
            return Worker()

        w: Worker = make_worker()
        w.run()
    """)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        cache = StubCache(tmp_path / "cache")
        stub_file = tmp_path / "sample.pyi"
        stub_file.write_text("x: int\n", encoding="utf-8")
        cache.put(stub_file, (3, 13), StubInfo())
        assert cache.get(stub_file, (3, 13)) is not None
        del cache

        builder = ConstraintCallGraphBuilder(
            source,
            entry_path=str(tmp_path / "app.py"),
            project_root=str(tmp_path),
            options=AnalysisOptions(use_type_hints=True, use_typeinfo_facts=True),
        )
        graph = builder.build()
        assert "main.Worker.run" in graph.get().get("main", set())
        del builder
        gc.collect()


def test_post_import_annotated_export_propagates_and_primitive_hints_skip_bridge(tmp_path):
    leaf_file = tmp_path / "leaf.py"
    mid_file = tmp_path / "mid.py"
    app_file = tmp_path / "app.py"
    leaf_src = "class Service:\n    def ping(self):\n        return 1\n"
    mid_src = (
        "from leaf import Service\n\n"
        "active_service: Service\n"
        "alias_service = active_service\n"
    )
    app_src = (
        "from mid import alias_service\n\n"
        "def run():\n"
        "    return alias_service.ping()\n\n"
        "run()\n"
    )
    leaf_file.write_text(leaf_src, encoding="utf-8")
    mid_file.write_text(mid_src, encoding="utf-8")
    app_file.write_text(app_src, encoding="utf-8")

    graph = ConstraintCallGraphBuilder(
        app_src,
        entry_path=str(app_file),
        project_root=str(tmp_path),
        additional_sources={str(leaf_file): leaf_src, str(mid_file): mid_src},
        options=AnalysisOptions(use_type_hints=True, use_typeinfo_facts=True),
    ).build()
    assert "leaf.Service.ping" in graph.get().get("main.run", set())

    plain_src = (
        "from typing import Any\n\n"
        "title: str\n"
        "count: int | None\n"
        "tags: list[str]\n"
        "mapping: dict[str, Any]\n"
    )
    plain_builder = ConstraintCallGraphBuilder(
        plain_src,
        entry_path=str(tmp_path / "plain.py"),
        project_root=str(tmp_path),
        options=AnalysisOptions(use_type_hints=True, use_typeinfo_facts=True),
    )
    plain_builder.build()
    assert plain_builder._typeinfo_bridge is None


def test_constraint_based_subpackage_is_ast_free():
    from pathlib import Path
    import pyflow.analysis.callgraph.constraint_based as pkg

    pkg_dir = Path(pkg.__file__).parent
    for py_path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "ast" for alias in node.names), py_path
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "ast", py_path
