"""Attribute-flow and diagnostic regressions from repository sweep profiling."""

import ast
from dataclasses import replace

import pytest

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CallConstraint,
    CopyConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import attr
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    ObjectFactory,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor import Processor
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.processor.attributes import (
    AttributeResolver,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.solver import PointerSolver
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable
from pyflow.analysis.alias.kcfa.graph.call_graph import (
    AbstractCallGraph,
    CallEdge,
    CallKind,
)
from pyflow.ir.canonical import (
    AllocDict,
    AssignConst,
    BasicBlock,
    ClassMetadata,
    ConstOperand,
    Exit,
    FuncMetadata,
    IRScopeGraph,
    Reg,
    ScopeLexicalInfo,
    SourceSpan,
)


def _canon_class(qualname: str) -> IRScopeGraph:
    return IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname=qualname, name=qualname.rsplit(".", 1)[-1], kind="class"),
        blocks=(BasicBlock(block_id=0, instrs=(), terminator=Exit()),),
        class_meta=ClassMetadata(),
    )


def _canon_func(qualname: str) -> IRScopeGraph:
    return IRScopeGraph(
        lexical=ScopeLexicalInfo(
            qualname=qualname, name=qualname.rsplit(".", 1)[-1], kind="function"
        ),
        blocks=(BasicBlock(block_id=0, instrs=(), terminator=Exit()),),
        func_meta=FuncMetadata(),
    )


@pytest.fixture
def lookup(module_scope, simple_context, alloc_site_factory):
    state = PointerAnalysisState()
    solver = PointerSolver(state, Config(), Processor())
    resolver = AttributeResolver()
    cls_ir = _canon_class("Box")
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
    fn_ir = _canon_func("callback")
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
    ir = _canon_func("read")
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


def test_call_edge_equality_and_call_graph_deduplication(call_site_factory):
    class _Graph(AbstractCallGraph):
        def __init__(self):
            super().__init__()

    site = call_site_factory("site")
    other_site = call_site_factory("other")
    edge_a = CallEdge(CallKind.FUNCTION, site, "callee_a")
    edge_dup = CallEdge(CallKind.FUNCTION, site, "callee_a")
    edge_diff_kind = CallEdge(
        CallKind.METHOD if hasattr(CallKind, "METHOD") else CallKind.STATIC, site, "callee_a"
    )
    edge_diff_site = CallEdge(CallKind.FUNCTION, other_site, "callee_a")
    edge_diff_callee = CallEdge(CallKind.FUNCTION, site, "callee_b")

    assert edge_a == edge_dup
    assert hash(edge_a) == hash(edge_dup)
    assert edge_a != edge_diff_kind
    assert edge_a != edge_diff_site
    assert edge_a != edge_diff_callee
    assert edge_a != None  # noqa: E711

    graph = _Graph()
    graph.add_edge(edge_a)
    graph.add_edge(edge_dup)
    assert graph.get_number_of_edges() == 1
    assert len(graph.edges_out_of(site)) == 1
    assert len(graph.edges_in_to("callee_a")) == 1


@pytest.mark.parametrize("policy,seed", [("fifo", 0), ("lifo", 0), ("random", 11)])
def test_demand_driven_descriptor_and_setattr_hooks_preserve_writes_and_deletes(policy, seed):
    source = """
class Token:
    pass

token = Token()
seen = []

class Descriptor:
    def __get__(self, instance, owner):
        return self.saved
    def __set__(self, instance, value):
        self.saved = value
    def __delete__(self, instance):
        seen.append(instance)

class Holder:
    def __setattr__(self, name, value):
        seen.append(value)

Holder.slot = Descriptor()
h = Holder()
h.slot = token
loaded = h.slot
del h.slot
h.extra = token
setattr(h, "dyn_key", token)
exact_dyn_loaded = h.dyn_key
setattr(h, input(), token)
dyn_loaded = h.missing_name
"""
    result = PointerAnalysis(source, worklist_policy=policy, worklist_seed=seed).run()
    assert result.fixpoint_complete
    token_pts = result.points_to_name_union("token")
    assert token_pts <= result.points_to_name_union("loaded")
    assert token_pts <= result.points_to_name_union("exact_dyn_loaded")
    assert token_pts <= result.points_to_name_union("dyn_loaded")
    callees = {callee for _, callee in result.call_edges()}
    assert any("__set__" in c for c in callees)
    assert any("__get__" in c for c in callees)
    assert any("__delete__" in c for c in callees)
    assert any("__setattr__" in c for c in callees)


def test_fstring_format_spec_lowering_preserves_parts():
    from pyflow.frontend.canonical.lower import lower_module_to_graph
    from pyflow.frontend.canonical.verify import assert_canonical_ir
    from pyflow.ir.canonical import FormatString, Reg

    module_ast = ast.parse(
        "def fmt(value, width, prec):\n"
        '    a = f"{value:.2f}"\n'
        '    b = f"{value:{width}.{prec}f}"\n'
        "    return a, b\n"
    )
    graph = lower_module_to_graph(module_ast, qualname="fmt_mod")
    assert_canonical_ir(graph, recursive=True)
    fmt_fn = graph.subscopes[0]
    fmt_instrs = [ins for _, ins in fmt_fn.iter_instrs() if isinstance(ins, FormatString)]
    assert len(fmt_instrs) >= 2
    assert any(part.format_spec is not None for ins in fmt_instrs for part in ins.parts)
    used_reg_names = {
        part.value.name for ins in fmt_instrs for part in ins.parts if isinstance(part.value, Reg)
    }
    assert {"value", "width", "prec"} <= used_reg_names

    result = PointerAnalysis(
        "def f(x):\n" '    return f"{x:.2f}"\n' "out = f(3.14)\n",
        max_points_to_size=2,
    ).run()
    assert result.fixpoint_complete


def test_analysis_arena_summarize_caches_and_preserves_masks(module_scope, alloc_site_factory):
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import (
        CallStringContext,
        CallSite,
    )
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
        SuperObject,
        summarize_object,
    )
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import (
        AnalysisArena,
    )

    arena = AnalysisArena()
    site_fn = AllocSite(_canon_func("f"), AllocKind.FUNCTION)
    site_m = AllocSite(_canon_func("m"), AllocKind.METHOD)
    cls_ir = _canon_class("C")
    ctx = CallStringContext(call_sites=(CallSite(site_fn.stmt, scope_name="mod"),), k=1)
    cls_obj = ClassObject(ctx, AllocSite(cls_ir, AllocKind.CLASS), module_scope, cls_ir)
    fn_obj = FunctionObject(ctx, site_fn, module_scope, site_fn.stmt)
    method_obj = MethodObject(ctx, site_m, module_scope, site_m.stmt, cls_obj, None)
    super_obj = SuperObject(ctx, alloc_site_factory(), None, None, None)

    pts = PointsToSet.from_objects([cls_obj, fn_obj, method_obj, super_obj], arena=arena)
    assert arena.super_mask != 0
    assert arena.callable_target_mask != 0

    summarized_once = arena.summarize(pts)
    summarized_twice = arena.summarize(pts)
    expected = PointsToSet.from_objects(
        [summarize_object(obj) for obj in pts],
        arena=arena,
    )
    assert summarized_once == expected
    assert summarized_twice == expected
    assert arena.summarize(summarized_once) == expected


def test_mapping_key_hints_avoids_scanning_all_constraint_definitions(
    module_scope, simple_context, monkeypatch
):
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.call_binding import mapping_key_hints

    state = PointerAnalysisState()
    solver = PointerSolver(state, Config(), Processor())

    key_stmt = AssignConst(
        target=Reg("key_name"),
        value=ConstOperand("alpha"),
        span=SourceSpan(filename="test.py", lineno=1),
    )
    key_var = Variable("key_name")
    solver.add_constraint(
        module_scope,
        simple_context,
        AllocConstraint(target=key_var, alloc_site=AllocSite(key_stmt, AllocKind.CONSTANT)),
    )

    for idx in range(200):
        unrelated_stmt = AssignConst(
            target=Reg(f"x_{idx}"),
            value=ConstOperand(f"v_{idx}"),
            span=SourceSpan(filename="test.py", lineno=idx + 2),
        )
        solver.add_constraint(
            module_scope,
            simple_context,
            AllocConstraint(
                target=Variable(f"x_{idx}"),
                alloc_site=AllocSite(unrelated_stmt, AllocKind.CONSTANT),
            ),
        )

    dict_stmt = AllocDict(
        target=Reg("payload"),
        entries=((Reg("key_name"), ConstOperand(1)),),
        span=SourceSpan(filename="test.py", lineno=205),
    )
    dict_obj = ObjectFactory.create_dict(simple_context, dict_stmt)
    source_cvar = state.get_variable(module_scope, simple_context, Variable("payload"))
    state.set_points_to(source_cvar, PointsToSet.singleton(dict_obj, arena=state.arena))

    def fail_on_full_scan(_self):
        raise AssertionError("mapping_key_hints must not scan state.constraint_definitions")

    monkeypatch.setattr(PointerAnalysisState, "constraint_definitions", property(fail_on_full_scan))

    assert mapping_key_hints(state, source_cvar) == (frozenset({"alpha"}),)
