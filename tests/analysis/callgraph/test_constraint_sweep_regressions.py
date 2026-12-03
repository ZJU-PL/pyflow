"""Solver identity and annotation regressions from callgraph sweep profiling."""

import ast

import pytest

from pyflow.analysis.callgraph.constraint_based import _types
from pyflow.analysis.callgraph.constraint_based.engine import ConstraintCallGraphBuilder
from pyflow.analysis.callgraph.constraint_based.model import (
    AnalysisOptions,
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


@pytest.mark.parametrize("annotation", [NameAnnotation("Alias"), GenericAnnotation("Alias", ())])
def test_annotation_syntax_is_cached_but_late_bindings_are_resolved(annotation, monkeypatch):
    builder = ConstraintCallGraphBuilder("")
    _types._parse_type_expression.cache_clear()
    original = ast.parse
    parses = 0

    def counted_parse(source, *args, **kwargs):
        nonlocal parses
        if source == "Alias":
            parses += 1
        return original(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", counted_parse)
    builder.module_bindings["main"] = {"Alias": {make_class("main.First")}}
    for _ in range(20):
        assert builder._resolve_parsed_annotation(annotation, "main") == {make_class("main.First")}
    builder.module_bindings["main"]["Alias"] = {make_class("main.Second")}
    assert builder._resolve_parsed_annotation(annotation, "main") == {make_class("main.Second")}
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
        ast.parse("callee()").body[0].value,
        {},
        set(),
        set(),
    )
    assert calls == [None]
    assert builder.scope_inputs[("main.Box.run", GLOBAL_CONTEXT)]["self"] == receivers
