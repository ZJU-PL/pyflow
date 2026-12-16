"""Typeinfo supplies local evidence, never independent PTA diagnostics."""

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.clients import Verdict, check_type_errors
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.typeinfo import OperandEvidence, StaticTypeInferenceEngine


def compare(source, module="__main__"):
    facts = DerivedFacts(PointerAnalysis(source, analyze_all_scopes=True).run())
    original = check_type_errors(facts)
    inferred = StaticTypeInferenceEngine().infer_source(module, source)
    evidence = OperandEvidence(source, inferred)
    combined = check_type_errors(facts, typeinfo=evidence)
    assert check_type_errors(facts) == original
    return original, combined


def test_guard_type_fills_only_missing_operand():
    source = """
def extend(value):
    if isinstance(value, (list, tuple)):
        return [0] + value
"""
    before, after = compare(source)
    assert not before.findings
    (issue,) = after.findings
    assert issue.operands == (("list",), ("list", "tuple"))
    assert issue.verdict == Verdict.POSSIBLY_INVALID
    assert "typeinfo:operand-1" in issue.hints
    assert not compare(source, module="other")[1].findings


def test_nested_unary_expression_uses_inner_operand_span():
    original, combined = compare("""
def negative(x):
    if isinstance(x, tuple):
        return -x
""")
    assert not original.findings
    (issue,) = combined.findings
    assert issue.operands == (("tuple",),)
    assert issue.verdict == Verdict.POSSIBLY_INVALID


def test_no_cross_product_of_incompatible_call_contexts():
    before, after = compare("""
def add(x,y): return x+y
add(1,2)
add("a","b")
""")
    assert not before.findings
    assert before == after


def test_guard_only_downgrades_speculative_none():
    before, after = compare("""
class Range:
    def __init__(self, limit=None): self.limit=limit
    def full(self):
        if self.limit:
            return len([]) >= self.limit
""")
    assert before.findings
    assert not after.findings
    assert any(c.verdict == Verdict.UNKNOWN and "guarded-none" in c.hints for c in after.checks)


def test_guard_does_not_cross_an_intervening_write():
    _, after = compare("""
class Range:
    def __init__(self, limit=None): self.limit=limit
    def full(self):
        if self.limit:
            self.limit=None
            return len([]) >= self.limit
""")
    assert after.findings


def test_membership_with_unknown_key_still_requires_a_container():
    before, after = compare("def absent(key, table=None): return key not in table")
    assert before == after
    (issue,) = before.findings
    assert issue.verdict == Verdict.POSSIBLY_INVALID
    assert issue.operation == "not_in"
