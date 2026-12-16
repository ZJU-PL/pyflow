"""Precision experiments separating variables from heap object identity."""

import pytest

from pyflow.analysis.alias.kcfa import (
    AliasStatus,
    HeapAbstraction,
    PointerAnalysis,
    validate_analysis,
)
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config


@pytest.mark.parametrize(
    "expr", ["[]", "{}", "list()", "dict()", "set()", "(1,)", "[1].copy()", "Box()"]
)
def test_project_only_heap_history(expr):
    source = f"""
class Box: pass
def make(value): return {expr}
def relay(item): return make(item)
a = relay(1)
b = relay(2)
"""
    for depth in (0, 1, 2):
        r = PointerAnalysis(source, k=2, h=depth).run()
        assert r.complete and validate_analysis(r).valid
        bindings = r.binding_ids_for_name("value")
        assert len(bindings) == 2
        assert r.alias_status(*bindings) == AliasStatus.DOES_NOT_ALIAS
        expected = AliasStatus.ALIASES if depth < 2 else AliasStatus.DOES_NOT_ALIAS
        assert r.alias_status("a", "b") == expected
        (obj,) = DerivedFacts(r).modref.objects("a")
        assert len(obj.context.call_sites) == depth


def test_heap_policy_project_summaries_and_reentrant_default(tmp_path):
    (tmp_path / "lib.py").write_text("def make(v): return [v]\ndef relay(x): return make(x)\n")
    entry = tmp_path / "app.py"
    entry.write_text("from lib import relay\na=relay([])\nb=relay({})\nx=a[0]\ny=b[0]")
    for summaries in (True, False):
        shared = PointerAnalysis.from_project(
            entry, context_policy="2-cfa", heap_context_policy="1-cfa", modular_summaries=summaries
        ).run()
        separate = PointerAnalysis.from_project(entry, k=2, modular_summaries=summaries).run()
        for result, expected in (
            (shared, AliasStatus.ALIASES),
            (separate, AliasStatus.DOES_NOT_ALIAS),
        ):
            assert result.alias_status("a", "b") == expected
            (x,) = (b for b in result.binding_ids_for_name("x") if b.lexical_scope == "app")
            assert result.alias_status(x, "y") == expected
        assert validate_analysis(shared).valid


@pytest.mark.parametrize("policy", ["2-obj", "2-rcv", "2-param", "2c1o"])
def test_receiver_heap_projection(policy):
    src = """
class C:
    def alloc(self): return []
a = C().alloc()
b = C().alloc()
"""
    insensitive = PointerAnalysis(src, context_policy=policy, h=0).run()
    sensitive = PointerAnalysis(src, context_policy=policy, h=1).run()
    assert insensitive.alias_status("a", "b") == AliasStatus.ALIASES
    assert sensitive.alias_status("a", "b") == AliasStatus.DOES_NOT_ALIAS
    assert validate_analysis(insensitive).valid and validate_analysis(sensitive).valid


def test_object_families_and_capture_identity():
    src = """
class Box: pass
def create(v):
    def closed(): return 42
    def captured(): return v
    return closed, captured, Box(), []
a,f,p,u = create([])
b,g,q,w = create({})
x=f()
y=g()
"""
    heap = HeapAbstraction(functions="definition-site", instances="allocation-site")
    r = PointerAnalysis(src, heap_abstraction=heap).run()
    assert r.complete
    for pair in ("ab", "pq"):
        assert r.alias_status(*pair) == AliasStatus.ALIASES
    for pair in ("fg", "xy", "uw"):
        assert r.alias_status(*pair) == AliasStatus.DOES_NOT_ALIAS


def test_mutable_and_immutable_container_policy_overrides():
    src = "def mutable():return []\ndef frozen():return (1,)\na=mutable()\nb=mutable()\nx=frozen()\ny=frozen()"
    heap = HeapAbstraction(containers="call-context", immutable_containers="allocation-site")
    r = PointerAnalysis(src, k=1, h=0, heap_abstraction=heap).run()
    assert r.alias_status("a", "b") == AliasStatus.DOES_NOT_ALIAS
    assert r.alias_status("x", "y") == AliasStatus.ALIASES


def test_scalar_merging_preserves_literal_keys_and_protocol_values():
    heap = HeapAbstraction(
        strings="selective-constant", integers="type", keep_strings=("pinned text",)
    )
    r = PointerAnalysis(
        """
a = "first payload"
b = "second payload"
c = "pinned text"
d = "key"
i = 100
j = 200
t = True
m = {"a-key": [], "b-key": {}}
x = m["a-key"]
y = m["b-key"]
""",
        heap_abstraction=heap,
    ).run()
    assert r.complete
    for pair in ("ab", "ij"):
        assert r.alias_status(*pair) == AliasStatus.ALIASES
    for pair in ("ac", "ad", "it", "xy"):
        assert r.alias_status(*pair) == AliasStatus.DOES_NOT_ALIAS


@pytest.mark.parametrize("schedule", ["fifo", "lifo", "random"])
def test_merged_allocations_do_not_pick_a_last_writer(schedule):
    r = PointerAnalysis(
        "def build():\n    b=[]\n    b.append(1)\n    return b\na=build()\nc=build()",
        h=0,
        worklist_policy=schedule,
    ).run()
    summaries = DerivedFacts(r).functions.for_function("__main__.build")
    assert len(summaries) == 2
    assert all(s.returns_fresh is None and s.side_effect_free is None for s in summaries)


def test_policy_validation_and_roundtrip():
    c = Config.from_dict(
        {
            "context_policy": "2-obj",
            "heap_context_policy": "1-obj",
            "heap_abstraction": {"strings": "value"},
        }
    )
    assert Config.from_dict(c.to_dict()) == c
    for options in [
        dict(h=-1),
        dict(h=True),
        dict(k=1, h=2),
        dict(k=2, h=1, heap_context_policy="0-cfa"),
        dict(context_policy="1-obj", heap_context_policy="1-cfa"),
    ]:
        with pytest.raises(ValueError):
            PointerAnalysis("x=[]", **options).run()
    with pytest.raises(ValueError):
        HeapAbstraction(containers="typo")


def test_native_access_path_and_scalar_value_modes():
    source = """
def lookup():
    import unmodeled_library
    return unmodeled_library
a = lookup()
b = lookup()
one = "same text"
two = "same text"
three = "other text"
"""
    separated = PointerAnalysis(source).run()
    combined = PointerAnalysis(
        source, heap_abstraction=HeapAbstraction(strings="value", native_objects="access-path")
    ).run()
    left = DerivedFacts(separated).modref
    right = DerivedFacts(combined).modref
    assert left.objects("a").isdisjoint(left.objects("b"))
    assert right.objects("a") == right.objects("b") != frozenset()
    assert combined.alias_status("one", "two") == AliasStatus.ALIASES
    assert combined.alias_status("one", "three") == AliasStatus.DOES_NOT_ALIAS
    assert validate_analysis(combined).valid


def test_heap_projection_does_not_merge_constructor_argument_scopes():
    src = """
class Box:
    def __init__(self, value):
        self.data = value
def build(arg): return Box(arg)
a = build([])
b = build({})
x = a.data
y = b.data
"""
    collapsed = PointerAnalysis(src, k=2, h=0).run()
    precise = PointerAnalysis(src, k=2, h=1).run()
    assert collapsed.alias_status("x", "y") == AliasStatus.ALIASES
    assert precise.alias_status("x", "y") == AliasStatus.DOES_NOT_ALIAS
    assert len(collapsed.binding_ids_for_name("value")) == 2
    assert validate_analysis(collapsed).valid
