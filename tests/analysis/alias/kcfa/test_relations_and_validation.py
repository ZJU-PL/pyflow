"""Integrity and dependency coverage of the post-solve k-CFA facts."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis, validate_analysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import AnalysisArena
from pyflow.analysis.alias.kcfa.clients import (
    check_iteration_invalidation,
    check_protected_object_writes,
)
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.alias.kcfa.statistics import collect_statistics


def test_relations_include_call_bindings_despite_packing_and_default_values():
    r = PointerAnalysis("""
class Holder: pass
def put(x, *values, default=[], **labels):
    x.field = values[0]
    return x.field

item = Holder()
inp = []
out = put(item, inp, tag=inp)
""").run()
    rel = r.relations
    assert r.complete
    assert {s.stmt.get_qualname() for s in rel.reachable_contexts()} >= {"__main__", "__main__.put"}
    assert {e.callee.stmt.get_qualname() for e in rel.call_edges()} >= {"__main__.put"}
    assert {b.formal.content.name for b in rel.argument_bindings()} >= {
        "x",
        "values",
        "default",
        "labels",
    }
    assert any(b.formal != b.destination for b in rel.argument_bindings())
    assert any(flow.source.content.name == "$return" for flow in rel.return_flows())
    (item,) = [o for v, o in rel.var_points_to() if v.content.name == "item"]
    assert (item.alloc_site, item) in rel.allocations()
    assert any(
        obj == item and field.name == "field" and str(value) in r.points_to("inp")
        for obj, field, value in rel.field_points_to()
    )
    assert all(
        any(row.owner == item and row.name == "field" for row in rows)
        for rows in (rel.attribute_reads(), rel.attribute_writes())
    )
    report = validate_analysis(r)
    assert report.valid, report.violations
    assert report.checked["return"] and report.checked["argument"]


@pytest.mark.parametrize(
    "extra, loop_known, protected_known",
    [
        ("missing()", True, True),
        ("other = []\nmissing(other)", True, True),
        ("missing(data)", False, False),
        ("    missing()", False, True),
        ("unknown = data\nmissing(unknown)", False, False),
        ("box = [data]\nmissing(box)", False, False),
    ],
)
def test_local_coverage(extra, loop_known, protected_known):
    r = PointerAnalysis("""
def count(a):
    return len(a)
data = {"k": 1}
n = count(data)
for key in data:
    data[key] = 2
""" + extra).run()
    assert r.fixpoint_complete and not r.complete
    facts = DerivedFacts(r)
    assert r.completeness.for_variable("data").complete
    assert not r.completeness.for_variable("typo").complete
    assert r.completeness.for_function("__main__.count").complete
    assert facts.functions.for_function("__main__.count")[0].readonly
    (obj,) = facts.modref.objects("data")
    assert r.completeness.for_object(obj).complete == protected_known
    assert check_iteration_invalidation(facts).complete == loop_known
    report = check_protected_object_writes(facts, roots=("data",))
    assert report.complete == protected_known
    assert report.findings


def test_callee_gap_propagates_to_caller_and_relevant_checks():
    r = PointerAnalysis("""
def helper(arg):
    missing(arg)
def caller(data):
    helper(data)
d = {}
caller(d)
""").run()
    assert not r.completeness.for_function("__main__.caller").complete
    assert not check_protected_object_writes(DerivedFacts(r), roots=("d",)).complete


def test_validation_detects_corruption_and_does_not_repair_it():
    r = PointerAnalysis("def f(x): return x\na=[]\nb=f(a)").run()
    state = r.state
    binding = next(r.relations.argument_bindings())
    original = state._env[binding.formal]
    state._env[binding.formal] = original.rebase(AnalysisArena())
    assert "arena" in {v.invariant for v in validate_analysis(r).violations}
    state._env[binding.formal] = state._empty_pts
    names = {v.invariant for v in validate_analysis(r).violations}
    assert {"argument", "pfg_closure"} <= names
    assert state._env[binding.formal].is_empty()


def test_queries_are_read_only_even_after_budget_stop():
    r = PointerAnalysis("def f(x): return x.missing\na=f([])", max_iterations=1).run()
    state = r.state

    def snapshot():
        return (
            state.facts.epoch,
            len(state._env),
            len(state._field_ctx_cache),
            sum(map(len, state._heap.heap.values())),
            len(state.arena._id_to_obj),
        )

    before = snapshot()
    assert not r.completeness.for_variable("a").complete
    assert not r.completeness.global_coverage.complete
    collect_statistics(r)
    list(r.relations.attribute_reads())
    assert validate_analysis(r).skipped
    assert snapshot() == before


def test_hydrated_module_relations(tmp_path):
    (tmp_path / "lib.py").write_text("def wrap(x): return x\nitem = wrap([])\n")
    entry = tmp_path / "main.py"
    entry.write_text("from lib import item, wrap\nvalue = wrap(item)\n")
    r = PointerAnalysis.from_project(entry).run()
    v = validate_analysis(r)
    assert v.valid, v.violations
    assert v.checked["summary"] > 0
    assert any(row.callee.stmt.get_qualname() == "lib.wrap" for row in r.relations.return_flows())


def test_relation_exports_join_and_repeat_across_runs(tmp_path):
    import csv

    src = """
class Box: pass
def put(obj, val):
    obj.payload = val
    return obj.payload
x = put(Box(), [])
"""

    def export(name):
        result = PointerAnalysis(src).run()
        directory = tmp_path / name
        counts = result.relations.export(directory)
        assert counts["Allocation"] == len(list(result.relations.allocations()))
        assert counts["ArgumentBinding"] == 2
        assert counts["ReturnFlow"] > 0
        return {f.name: f.read_text() for f in directory.glob("*.tsv")}

    rows = export("first")
    assert rows == export("second")

    def read(name):
        return list(csv.DictReader(rows[name + ".tsv"].splitlines(), delimiter="\t"))

    ids = {row["object"] for row in read("Allocation")}
    assert all(row["object"] in ids for row in read("VarPointsTo"))
    assert all(row["owner"] in ids and row["object"] in ids for row in read("FieldPointsTo"))
    assert {row["site"] for row in read("ArgumentBinding")} <= {
        row["site"] for row in read("CallGraphEdge")
    }


def test_filtered_effect_and_variable_uncertainty():
    r = PointerAnalysis("""
def fail(x): missing(x)
def ok(y): y.append(1)
a = []
b = []
fail(a)
ok(b)
""").run()
    q = DerivedFacts(r).modref
    (access,) = [e for e in q.effects("__main__.ok") if e.write]
    assert r.completeness.for_effect(access).complete
    assert not r.completeness.for_function("__main__.fail").complete
    assert r.completeness.for_function("__main__.ok").complete
    assert not r.completeness.for_function("unseen").complete


def test_closed_constant_summary_is_queryable(tmp_path):
    (tmp_path / "constants.py").write_text("def default(): return 42\n")
    entry = tmp_path / "app.py"
    entry.write_text("from constants import default\nout = default()\n")
    result = PointerAnalysis.from_project(entry).run()
    rows = [row for row in result.relations.return_flows() if row.callee.stmt.name == "default"]
    assert rows and result.points_to("out")
    assert any(
        result.state.get_points_to(row.source) == result.state.get_points_to(row.target)
        for row in rows
    )
    assert validate_analysis(result).valid


def test_partial_overlap_counts_unknowns_through_phi_dependencies():
    result = PointerAnalysis("a = []\nb = {}\nc = missing() if flag else a").run()
    from pyflow.analysis.alias.kcfa import AliasStatus

    assert result.alias_status("b", "c") is AliasStatus.UNKNOWN
    assert result.alias_status("a", "b") is AliasStatus.DOES_NOT_ALIAS
    points = collect_statistics(result, max_alias_vars_per_scope=100).points_to
    assert points.unknown_alias_pairs > 0
    assert points.does_not_alias_pairs > 0
