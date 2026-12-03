"""Attribute-flow and diagnostic regressions from repository sweep profiling."""

import ast
from dataclasses import replace

import pytest

from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CallConstraint,
    CopyConstraint,
)
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    ObjectFactory,
)
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.processor import Processor
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.processor.attribute_semantics import (
    AttributeResolver,
)
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.solver import PointerSolver
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa._pythonstan.analysis.pointer.kcfa.variable import Variable
from pyflow.analysis.alias.kcfa._pythonstan.ir.ir_statements import IRClass, IRFunc


@pytest.fixture
def lookup(module_scope, simple_context, alloc_site_factory):
    state = PointerAnalysisState()
    solver = PointerSolver(state, Config(), Processor())
    resolver = AttributeResolver()
    cls_ir = IRClass("Box", ast.parse("class Box: pass").body[0])
    cls = ClassObject(simple_context, AllocSite(cls_ir, AllocKind.CLASS), module_scope, cls_ir)
    obj = InstanceObject(simple_context, alloc_site_factory(), cls)
    return solver, resolver, obj


@pytest.mark.parametrize("semantic_read", [False, True])
def test_repeated_attribute_lookup_reuses_graph_and_observes_late_field_growth(
    lookup, module_scope, simple_context, call_site_factory, object_factory, semantic_read
):
    solver, resolver, obj = lookup
    state = solver.state
    target = Variable("result")
    site = call_site_factory()

    def read():
        if semantic_read:
            resolver._apply_instance_attr_read(
                solver, module_scope, obj, attr("value"), "value", target, site
            )
        else:
            resolver.handle_field_read(
                solver, module_scope, simple_context, obj, attr("value"), target
            )

    read()
    edges = set(state.pointer_flow_graph.get_edges())
    for _ in range(20):
        read()
    assert state.pointer_flow_graph.get_edges() == edges

    # Reusing the lookup must not turn it into a snapshot of an empty field.
    value = object_factory()
    field = state.raw_field(module_scope, simple_context, obj, attr("value"))
    solver.handle_new_points_to(field, module_scope, PointsToSet.singleton(value))
    solver.solve_to_fixpoint()
    result = state.get_variable(module_scope, simple_context, target)
    assert value in state.get_points_to(result)


def test_internal_instance_lookup_preserves_plain_function_identity(
    lookup, module_scope, simple_context
):
    solver, resolver, obj = lookup
    fn_ir = IRFunc("callback", ast.parse("def callback(value): return value").body[0])
    function = FunctionObject(
        simple_context, AllocSite(fn_ir, AllocKind.FUNCTION), module_scope, fn_ir
    )
    field = solver.state.raw_field(module_scope, simple_context, obj, attr("callback"))
    solver.handle_new_points_to(field, module_scope, PointsToSet.singleton(function))
    target = Variable("callback")
    resolver.handle_field_read(solver, module_scope, simple_context, obj, attr("callback"), target)
    solver.solve_to_fixpoint()
    result = solver.state.get_variable(module_scope, simple_context, target)
    assert set(solver.state.get_points_to(result)) == {function}


def test_empty_callee_diagnostics_scan_constraints_a_constant_number_of_times(
    module_scope, simple_context, call_site_factory, monkeypatch
):
    state = PointerAnalysisState()
    solver = PointerSolver(state, Config(), Processor())
    builtin = ObjectFactory.create_builtin_function("print", simple_context)
    for index in range(40):
        site = call_site_factory()
        resolved = Variable(f"resolved_{index}")
        cvar = state.get_variable(module_scope, simple_context, resolved)
        state.set_points_to(cvar, PointsToSet.singleton(builtin))
        for callee in (resolved, Variable(f"$call@{index}")):
            call = CallConstraint(callee, (), (), None, site)
            state.constraints.add(module_scope, callee, call)
    # An unrelated unresolved call still needs its own diagnostic.
    missing = Variable("missing")
    state.constraints.add(
        module_scope, missing, CallConstraint(missing, (), (), None, call_site_factory())
    )
    scans = 0
    original = state.constraints.all

    def counted_all():
        nonlocal scans
        scans += 1
        return original()

    monkeypatch.setattr(state.constraints, "all", counted_all)
    solver._record_empty_callees()
    assert scans <= 3
    assert solver.query().get_unknown_summary()["unknown_callee_empty"] == 1


def test_repeated_constraints_do_not_consume_the_budget_before_late_values_arrive(
    module_scope, simple_context, alloc_site_factory
):
    state = PointerAnalysisState()
    solver = PointerSolver(state, Config(max_iterations=6), Processor())
    source, target = Variable("source"), Variable("target")
    for _ in range(100):
        solver.add_constraint(module_scope, simple_context, CopyConstraint(source, target))
    solver.add_constraint(
        module_scope, simple_context, AllocConstraint(source, alloc_site_factory())
    )
    solver.solve_to_fixpoint()
    assert solver.query().get_statistics()["fixpoint_complete"]
    target_ctx = state.get_variable(module_scope, simple_context, target)
    assert len(state.get_points_to(target_ctx)) == 1


@pytest.mark.parametrize("policy, expected_scopes", [("0-cfa", 1), ("1-cfa", 2), ("1-obj", 2)])
@pytest.mark.parametrize("kind", ["ordinary", "generator", "coroutine"])
def test_method_body_sharing_follows_the_selected_context_policy(policy, expected_scopes, kind):
    prefix = "async " if kind == "coroutine" else ""
    body = "yield self" if kind == "generator" else "return self"
    result = PointerAnalysis(
        f"class Box:\n    {prefix}def read(self): {body}\n"
        "a = Box()\nb = Box()\nleft = a.read()\nright = b.read()\n",
        context_policy=policy,
    ).run()
    assert result.fixpoint_complete
    scopes = {
        variable.scope
        for variable in result._state._env
        if hasattr(variable, "scope")
        and variable.scope is not None
        and variable.scope.name.endswith("Box.read")
    }
    assert len(scopes) == expected_scopes
    assert result.points_to_name_union("left")
    assert result.points_to_name_union("right")


@pytest.mark.parametrize("kind", ["generator", "coroutine"])
def test_suspended_classmethods_receive_the_class(kind):
    definition = (
        "def produce(cls): yield cls"
        if kind == "generator"
        else "async def produce(cls): return cls"
    )
    consume = (
        "result = next(Box.produce())"
        if kind == "generator"
        else "async def consume():\n    result = await Box.produce()\nconsume()"
    )
    result = PointerAnalysis(
        f"class Box:\n    @classmethod\n    {definition}\nmarker = Box\n{consume}\n"
    ).run()
    assert result.fixpoint_complete
    assert result.points_to_name_union("marker") <= result.points_to_name_union("result")


def test_immutable_object_hash_does_not_revisit_its_context(alloc_site_factory):
    calls = []

    class Context:
        def __hash__(self):
            calls.append(None)
            return 7

    obj = AbstractObject(Context(), alloc_site_factory())
    hash(obj)
    before = len(calls)
    for _ in range(100):
        hash(obj)
    assert len(calls) == before


def test_cached_method_hash_preserves_receiver_identity(lookup, module_scope, simple_context):
    _solver, _resolver, instance = lookup
    other = replace(instance, alloc_site=AllocSite("other", AllocKind.INSTANCE))
    ir = IRFunc("read", ast.parse("def read(self): return self").body[0])
    method = MethodObject(
        simple_context,
        AllocSite(ir, AllocKind.METHOD),
        module_scope,
        ir,
        instance.class_obj,
        instance,
    )
    equivalent = replace(method)
    rebound = replace(method, instance_obj=other)
    assert method == equivalent
    assert hash(method) == hash(equivalent)
    assert {method, equivalent, rebound} == {method, rebound}
    assert len({method, rebound}) == 2


@pytest.mark.parametrize("hook", ["__getattr__", "__getattribute__", "__get__"])
def test_late_attribute_protocol_targets_reach_earlier_reads(hook):
    if hook == "__get__":
        source = """
class Descriptor: pass
class Box:
    value = Descriptor()
marker = object()
box = Box()
before = box.value
def hook(self, instance, owner): return marker
Descriptor.__get__ = hook
after = box.value
"""
    else:
        source = f"""
class Box: pass
marker = object()
box = Box()
before = box.value
def hook(self, name): return marker
Box.{hook} = hook
after = box.value
"""
    result = PointerAnalysis(source).run()
    assert result.fixpoint_complete
    marker = result.points_to_name_union("marker")
    assert marker <= result.points_to_name_union("before")
    assert marker <= result.points_to_name_union("after")
