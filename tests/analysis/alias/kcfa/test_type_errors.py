"""Type-error checks consume solved facts without changing the solver."""

import json

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.clients import check_type_errors, Verdict
from pyflow.analysis.alias.kcfa.derived import DerivedFacts


def check(src, *, audit=False, k=1, **options):
    return check_type_errors(
        DerivedFacts(PointerAnalysis(src, k=k, analyze_all_scopes=audit).run()), **options
    )


@pytest.mark.parametrize(
    "bad,good,code",
    [
        ("1 + 'hi'", "1 + 2", "unsupported-binary-operation"),
        ("[1] + (1,)", "[1] + [2]", "unsupported-binary-operation"),
        ("'s' + b'b'", "b's' + b'b'", "unsupported-binary-operation"),
        ("None < 2", "2 < 3", "unsupported-comparison"),
        ("1 in 2", "1 in [1]", "unsupported-comparison"),
        ("-'s'", "-3", "unsupported-unary-operation"),
        ("v=None\nv[0]", "[1][0]", "not-subscriptable"),
        ("v=[1]\nv['a']", "[1][-1]", "invalid-index-type"),
        ("{[]:2}", "{1:2}", "unhashable-object"),
        ("hash([])", "hash('str')", "unhashable-object"),
        ("len(1)", "len([])", "invalid-protocol-operation"),
        ("for x in 42: pass", "for x in [1]: pass", "not-iterable"),
        ("v = 2\nv()", "v = lambda: 1\nv()", "not-callable"),
        ("def f(x): pass\nf()", "def f(x): pass\nf(3)", "invalid-argument-binding"),
        ("d = (1,)\nd[0]=1", "d=[1]\nd[0]=1", "unsupported-subscript-write"),
    ],
)
def test_runtime_type_error_pairs(bad, good, code):
    with pytest.raises(TypeError):
        exec(bad, {})
    exec(good, {})
    assert any(
        row.code == code and row.verdict is Verdict.DEFINITELY_INVALID
        for row in check(bad).findings
    )
    assert not check(good).findings


def test_contexts_separate_correlated_arguments():
    src = """
def combine(left, right):
    return left + right
a = combine('abc', 'def')
b = combine(1, 2)
"""
    assert check(src, k=0).findings[0].verdict is Verdict.POSSIBLY_INVALID
    specialized = check(src)
    ops = [c for c in specialized.checks if c.code == "unsupported-binary-operation"]
    assert len({c.context for c in ops}) == 2
    assert all(c.verdict == Verdict.VALID for c in ops)
    assert not specialized.findings


def test_collection_access_and_source_lines():
    report = check("""a = [1, "s"]
d = {1: 1, '2': 'two'}
bad = a[0] + 's'
ok = a[1] + 's'
bad2 = d[1] + 's'
ok2 = d[1] + 1
""")
    assert [f.line for f in report.findings] == [3, 5]
    assert all(f.operands == (("int",), ("str",)) for f in report.findings)
    assert json.loads(json.dumps(report.to_dict()))["statistics"]["finding_sites"] == 2


def test_unseen_none_guard_and_early_return():
    source = "def update(t):\n    if t is None: print('missing')\n    return t < 0"
    (row,) = check(source, audit=True).findings
    assert row.verdict is Verdict.POSSIBLY_INVALID and "none-branch" in row.hints
    assert not check(source.replace("print('missing')", "return False"), audit=True).findings
    assert not check(source.replace("print('missing')", "t = 1"), audit=True).findings


def test_unknown_is_distinct_from_valid_and_reflected_operators_are_not_rejected():
    src = """class Symbol:
    def __radd__(self,x):
        return x + 1
v = 1 + Symbol()
def opaque(arg):
    return arg + 3
"""
    report = check(src, audit=True)
    assert not report.findings
    assert any(c.verdict == Verdict.UNKNOWN and c.line == 4 for c in report.checks)
    assert any("empty_operand" in c.reasons for c in report.checks if c.line == 6)


def test_ambiguous_operand_is_possible_not_definite():
    report = check("x = None if flag else 3\ny = x + 1")
    assert report.findings[0].verdict is Verdict.POSSIBLY_INVALID
    partial = check("x = missing() if flag else 'a'\ny=x+1")
    assert partial.findings[0].verdict is Verdict.POSSIBLY_INVALID
    assert partial.findings[0].reasons


def test_usage_score_and_ties_do_not_invent_points_to_facts():
    src = """
class First:
    def render(self, full=False) -> tuple: ...
    def keys(self): return []
class Second:
    def render(self, **kw): return []
    def keys(self): return ()
def format_output(c):
    columns = c.render(full=True)
    c.keys()
    return [1] + columns
"""
    result = PointerAnalysis(src, analyze_all_scopes=True).run()
    before = result.statistics()
    facts = DerivedFacts(result)
    assert not check_type_errors(facts, infer_usage=False).findings
    (row,) = check_type_errors(facts).findings
    assert row.verdict is Verdict.POSSIBLY_INVALID
    assert "usage:__main__.First.render" in row.hints
    assert not result.points_to("columns") and before == result.statistics()
    assert not check(src.replace("**kw", "full=False"), audit=True).findings


def test_member_refinement_separates_setup_from_late_reset():
    prefix = """
class Range:
    def __init__(self, n): self.bound = n
    def reset(self, n=None): self.bound = n
    def check(self, value): return value < self.bound
c=Range(2)
"""
    unsafe = prefix + "c.reset()\nc.check(3)"
    safe = prefix + "c.check(3)\nc.reset()"
    assert check(unsafe).findings[0].verdict is Verdict.POSSIBLY_INVALID
    assert check(safe, refine_members=False).findings
    assert not check(safe).findings
    assert check(prefix + "if flag: c.reset()\nc.check(1)").findings


def test_guarded_optional_member_is_not_a_diagnostic():
    src = """
class Limit:
    def compare(self, n:int):
        if self.bound is not None:
            return n < self.bound
"""
    assert not check(src, audit=True).findings


def test_call_shape_and_unpacking():
    report = check("def f(x=1,y=1):pass\nd = {'z': 2}\nf(**d)")
    row = report.findings[0]
    assert row.code == "invalid-argument-binding"
    assert row.verdict is Verdict.POSSIBLY_INVALID and "z" in row.operation
    assert not check("def f(x=1): pass\nf(**{'x':2})").findings


def test_annotations_and_typeshed():
    report = check("""import json
def combine(x:int, y:int) -> int:
    return 'bad'
a = combine('str', 1)
b = json.loads(1)
c = json.loads('{}')
""")
    assert {(f.code, f.line) for f in report.findings} == {
        ("invalid-return-type", 3),
        ("invalid-argument-type", 4),
        ("invalid-argument-type", 5),
    }
    assert not check("def f(x:int|None) -> float: return 42\nf(None)\nf(1)").findings


def test_stub_reexport_uses_tentative_evidence():
    (row,) = check("import socket\nsocket.inet_aton(3)").findings
    assert "socket.inet_aton" in row.operation
    assert row.verdict is Verdict.POSSIBLY_INVALID


def test_async_and_context_protocols():
    report = check("async def task(): return await 2\nwith 3: pass", audit=True)
    assert {c.operation for c in report.findings} == {"await", "context"}


def test_no_definite_negative_when_solver_stops_early():
    result = PointerAnalysis("x=1+'bad'", max_iterations=1).run()
    assert not result.fixpoint_complete
    report = check_type_errors(DerivedFacts(result))
    assert report.findings[0].verdict is Verdict.POSSIBLY_INVALID
    assert "solver_budget" in report.findings[0].reasons


def test_merged_ssa_preserves_both_types_instead_of_losing_the_register():
    src = "def f():\n    x=1\n    x='s'\n    return x+1\nf()"
    merged = PointerAnalysis(src, flow_sensitive_ssa=False).run()
    (row,) = check_type_errors(DerivedFacts(merged)).findings
    assert row.verdict == Verdict.POSSIBLY_INVALID
    assert row.operands[0] == ("int", "str")
    assert check(src).findings[0].verdict == Verdict.DEFINITELY_INVALID
