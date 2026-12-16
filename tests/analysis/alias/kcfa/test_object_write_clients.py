"""End-to-end tests with CPython witnesses for iteration and object-write checks."""

import json

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.derived import DerivedFacts, ModRefQuery
from pyflow.analysis.alias.kcfa.clients import (
    check_iteration_invalidation,
    check_shared_state_writes,
    check_protected_object_writes,
)
from pyflow.analysis.alias.kcfa.statistics import compare_checks


def _analyze(src, **options):
    return PointerAnalysis(src, **options).run()


@pytest.mark.parametrize("depth", [1, 2])
def test_iteration_precision_and_runtime_witness(depth):
    source = """
def inner(d):
    return d

def pick(d):
    return inner(d)

def reset(d):
    d.clear()

a = {'x': 1}
b = {'y': 2}
current = pick(a)
other = pick(b)
for key in current:
    reset(other)
"""
    if depth == 1:
        source = source.replace("return inner(d)", "return d")
    exec(source, {})
    base = _analyze(source, k=depth - 1)
    candidate = _analyze(source, k=depth)
    before = check_iteration_invalidation(DerivedFacts(base))
    after = check_iteration_invalidation(DerivedFacts(candidate))
    changes = compare_checks(before, after)
    assert changes["removed"] == ["iteration_invalidation:__main__:15:0"]
    assert not changes["incomparable"]
    assert after.findings == ()
    assert json.loads(json.dumps(after.to_dict()))["findings"] == []
    buggy = source.replace("other = pick(b)", "other = pick(a)")
    with pytest.raises(RuntimeError, match="dictionary changed size"):
        exec(buggy, {})
    report = check_iteration_invalidation(DerivedFacts(_analyze(buggy, k=depth)))
    assert report.complete
    (finding,) = report.findings
    assert (finding.kind, finding.scope, finding.operation) == (
        "iteration_invalidation",
        "__main__.reset",
        "clear",
    )
    assert finding.line == 9
    assert "16:" in finding.context


@pytest.mark.parametrize(
    ("src", "op"),
    [
        ("for key in d:\n    del d[key]", "__delitem__"),
        ("for key in d:\n    d['new'] = 2", "__setitem__"),
        ("for key in d.keys():\n    d.pop(key)", "pop"),
        ("for k, v in d.items():\n    d.clear()", "clear"),
        ("for x in s:\n    s.discard(x)", "discard"),
        ("for x in l:\n    l.remove(x)", "remove"),
        ("for x in l:\n    l[0] = 0", None),
        ("for key in d:\n    d[key] = 3", None),
        ("for key in d.keys():\n    d[key] = 3", None),
        ("for key in d:\n    d['x'] = 3", None),
        ("for key in list(d):\n    d.clear()", None),
        ("for key in d.copy():\n    d.clear()", None),
        ("for key in d:\n    d.clear()\n    break", None),
        ("for key in d:\n    pass\nelse:\n    d.clear()", None),
        ("for key in d:\n    pass\nd.clear()", None),
    ],
)
def test_structural_mutation_and_loop_boundaries(src, op):
    report = check_iteration_invalidation(
        DerivedFacts(_analyze("d = {'x': 1}\ns = {1}\nl = [2]\n" + src))
    )
    assert report.complete
    assert any(k.startswith("iteration_invalidation:") for k in report.checks)
    assert [f.operation for f in report.findings] == ([op] if op else [])


def test_modref_query_contexts_transitive_effects_and_heap_cycles():
    result = _analyze(
        """
def update(x):
    x.append(x)
def helper(y):
    update(y)
left = []
right = []
helper(left)
helper(right)
""",
        k=2,
    )
    q = ModRefQuery(result)
    left, right = q.objects("left"), q.objects("right")
    assert left.isdisjoint(right)
    assert q.modified_objects("__main__.helper") == left | right
    assert not q.modified_objects("__main__.helper", transitive=False)
    assert q.read_objects("__main__.helper") == left | right
    assert q.reachable_objects(left) == left
    assert not q.shared_mutable_objects(left, right)
    contexts = [s for s in q.scopes if s.stmt.get_qualname() == "__main__.helper"]
    assert len(contexts) == 2
    assert {q.modified_objects(s) for s in contexts} == {left, right}
    assert {q.may_modify(s, next(iter(left))) for s in contexts} == {True, False}
    assert q.may_modify("unseen", next(iter(left))) is None
    assert {q.objects(b) for b in result.binding_ids_for_name("x")} == {left, right}


@pytest.mark.parametrize("summaries", [False, True])
def test_policy_and_cross_module_shallow_copy(tmp_path, summaries):
    (tmp_path / "helpers.py").write_text("def update(cfg):\n    cfg['roles'].append(1)\n")
    entry = tmp_path / "app.py"
    entry.write_text("""from helpers import update
policy = {'roles': []}
local = policy.copy()
update(local)
""")
    r = PointerAnalysis.from_project(entry, modular_summaries=summaries).run()
    q = ModRefQuery(r)
    policy, local = q.objects("policy"), q.objects("local")
    assert policy.isdisjoint(local)
    (child,) = q.shared_mutable_objects(policy, local)
    assert q.explain_reachability(next(iter(policy)), child) == ("['roles']",)
    facts = DerivedFacts(r)
    shared = check_shared_state_writes(facts, pairs=(("policy", "local"),))
    protected = check_protected_object_writes(facts, roots=("policy",))
    assert shared.complete and protected.complete
    findings = shared.findings + protected.findings
    assert {f.kind for f in findings} == {
        "shallow_copy",
        "shared_state_write",
        "protected_object_write",
    }
    for f in findings:
        assert f.operation == "append"
        assert f.scope == "helpers.update"
        assert f.path == ("['roles']",)
        assert f.allocation == "app:2:19"
    for allow in (
        dict(allowed_scopes=("helpers.update",)),
        dict(allowed_sites=(("helpers.update", 2),)),
    ):
        report = check_protected_object_writes(facts, roots=("policy",), **allow)
        assert report.findings == ()


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("def f(x=[]):\n    helper(x)\ndef helper(y):\n    y.append(1)\nf()", "mutable_default"),
        ("def f(x=[]):\n    x.append(1)\nf([])", None),
        ("x = [[]] * 3\nx[0].append(1)", "repeated_element"),
        ("x = [[]] * 1\nx[0].append(1)", None),
        ("from copy import copy\na = [[]]\nb = copy(a)\nb[0].append(1)", "shallow_copy"),
        ("a = [[]]\nb = a.copy()\nb.append(1)", None),
        ("a = [[]]\nb = a.copy()\nb[0].append(1)", "shallow_copy"),
        ("a = [[]]\nb = [[]]\nb[0].append(1)", None),
        (
            "class Box:\n    def get(self):\n        return self.data\nx = Box()\nx.data=[]\nx.get().append(1)",
            "returned_field",
        ),
    ],
)
def test_sharing_needs_a_mutation(source, kind):
    report = check_shared_state_writes(DerivedFacts(_analyze(source)))
    assert report.complete
    assert [f.kind for f in report.findings] == ([kind] if kind else [])


def test_protected_object_distinguishes_initialization_and_scoped_bindings():
    result = _analyze("""
class C: pass
def init(x):
    x.enabled = True
def modify(x):
    x.enabled = False
one = C()
two = C()
init(one)
modify(two)
""")
    facts = DerivedFacts(result)
    report = check_protected_object_writes(facts, roots=("one",), allowed_scopes=("__main__.init",))
    assert report.complete and not report.findings
    (binding,) = result.binding_ids_for_name("two")
    (f,) = check_protected_object_writes(facts, roots=(binding,)).findings
    assert f.scope == "__main__.modify" and f.operation == "StoreAttr.enabled"


def test_incomplete_checks_are_not_improvements():
    roots = ("data", "missing")
    r = _analyze("data = []\ndata.append(1)")
    partial = _analyze("data = []\nunknown(data)")
    before = check_protected_object_writes(DerivedFacts(r), roots=roots)
    after = check_protected_object_writes(DerivedFacts(partial), roots=roots)
    changes = compare_checks(before, after)
    assert changes["removed"] == []
    assert changes["incomparable"] == [
        "protected_object_write:data",
        "protected_object_write:missing",
    ]
    assert before.checks["protected_object_write:missing"] == "unknown"
    assert not after.complete
    assert (
        ModRefQuery(partial).may_modify(
            "__main__", next(iter(ModRefQuery(partial).objects("data")))
        )
        is None
    )
    limited = _analyze("data = []\ndata.append(1)", max_iterations=1)
    assert not check_protected_object_writes(DerivedFacts(limited), roots=roots).complete


def test_merged_reads_ablation_preserves_container_effects(tmp_path):
    entry = tmp_path / "main.py"
    entry.write_text("""a = {"a": 1}
b = {"b": 2}
seq = [a, b]
for key in seq[0]:
    seq[1].clear()
""")
    precise = PointerAnalysis.from_project(entry).run()
    merged = PointerAnalysis.from_project(entry, merge_subscript_reads=True).run()
    changes = compare_checks(
        check_iteration_invalidation(DerivedFacts(merged)),
        check_iteration_invalidation(DerivedFacts(precise)),
    )
    assert changes["removed"] == ["iteration_invalidation:main:4:0"]
    assert merged.complete and precise.complete


def test_loop_inside_closure_and_reentrant_analysis():
    result = _analyze("""
def f():
    d = {'a': 1}
    def mutate():
        for key in d:
            d['new'] = 2
    mutate()
f()
""")
    _analyze("pass")
    before = result.statistics()
    (f,) = check_iteration_invalidation(DerivedFacts(result)).findings
    assert f.scope == "__main__.f.mutate"
    assert result.statistics() == before
