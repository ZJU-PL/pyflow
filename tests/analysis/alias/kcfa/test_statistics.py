"""Tests for k-CFA precision statistics, comparisons, and dynamic trace oracle."""

from pyflow.analysis.alias.kcfa import (
    PointerAnalysis,
)
from pyflow.analysis.alias.kcfa.statistics import (
    capability_statistics,
    compare_statistics,
    collect_statistics,
    evaluate_dynamic_recall,
    trace_python_execution,
)
from pyflow.checker.capability import DefensiveCapabilityAnalysis


def test_devirtualization_and_context_comparison():
    source = """
class Dog:
    def speak(self):
        return "woof"

class Cat:
    def speak(self):
        return "meow"

def call_speak(pet):
    return pet.speak()

d_out = call_speak(Dog())
c_out = call_speak(Cat())
"""
    res_0 = PointerAnalysis(source, context_policy="0-cfa").run()
    res_1 = PointerAnalysis(source, context_policy="1-cfa").run()

    comp = compare_statistics(
        "0-cfa", collect_statistics(res_0), "1-cfa", collect_statistics(res_1)
    )
    assert comp.common_call_sites >= 1
    assert comp.candidate_common_mono_rate >= comp.baseline_common_mono_rate
    assert comp.candidate_common_var_singleton_rate >= comp.baseline_common_var_singleton_rate
    assert comp.baseline_report.call_graph.plain_edges >= 2
    assert (
        comp.candidate_report.call_graph.context_edges
        >= comp.baseline_report.call_graph.plain_edges
    )


def test_cast_safety_clients_attr_binding_and_isinstance():
    source = """
class Box:
    label = "box"

    def __init__(self, value):
        self.value = value

def helper(x):
    return x

def probe():
    b = Box(1)
    items = [1, 2]
    items.append(3)
    good_cls_attr = b.label
    good_inst_attr = b.value
    missing_attr = b.nonexistent
    ok_call = helper(b)
    bad_call = helper()
    t_check = isinstance(b, Box)
    f_check = isinstance(b, str)
    return good_cls_attr, good_inst_attr, missing_attr, ok_call, bad_call, t_check, f_check, items

res = probe()
"""
    result = PointerAnalysis(source, context_policy="1-cfa").run()
    report = collect_statistics(result)
    assert report.call_graph.all_callee_sites >= 3

    attrs = report.cast_safety.attribute_safety
    assert attrs.total_attr_sites >= 3
    assert attrs.must_safe_sites >= 1
    assert attrs.resolved_safe_sites >= 2
    assert attrs.may_fail_sites >= 1

    bindings = report.cast_safety.call_binding_safety
    assert bindings.checked_call_sites >= 2
    assert bindings.valid_sites >= 1
    assert bindings.definitely_invalid_sites >= 1

    isinst = report.cast_safety.isinstance_folding
    assert isinst.total_sites >= 2
    assert isinst.folded_true_sites >= 1
    assert isinst.folded_false_sites >= 1


def test_ssa_strong_updates_improve_alias_escape_and_capability():
    source = """
class Safe:
    def run(self):
        return 1

def dangerous():
    return eval("1")

def build(flag):
    local_buf = [1, 2, 3]
    handler = dangerous
    handler = Safe().run
    other = local_buf
    other = [4, 5]
    return handler()

val = build(True)
"""
    cap_analyzer = DefensiveCapabilityAnalysis(k=1, context_policy="1-cfa")
    effects = cap_analyzer._pointer_effects()
    audit_paths, audit_names = cap_analyzer._audit_scope_filters()
    res_no_ssa = PointerAnalysis(
        source,
        context_policy="1-cfa",
        native_effects=effects,
        audit_scope_paths=audit_paths,
        audit_scope_names=audit_names,
        flow_sensitive_ssa=False,
    ).run()
    res_ssa = PointerAnalysis(
        source,
        context_policy="1-cfa",
        native_effects=effects,
        audit_scope_paths=audit_paths,
        audit_scope_names=audit_names,
        flow_sensitive_ssa=True,
    ).run()

    cap_no_ssa = cap_analyzer.analyze_pointer_result(res_no_ssa)
    cap_ssa = cap_analyzer.analyze_pointer_result(res_ssa)

    rep_no_ssa = collect_statistics(res_no_ssa)
    rep_ssa = collect_statistics(res_ssa)
    assert capability_statistics(res_no_ssa, cap_no_ssa).capability_count >= 1
    assert capability_statistics(res_ssa, cap_ssa).capability_count == 0
    assert rep_ssa.call_graph.monomorphic_rate >= rep_no_ssa.call_graph.monomorphic_rate
    assert rep_ssa.escape.scope_local_allocs >= 1
    assert rep_ssa.points_to.does_not_alias_pairs >= rep_no_ssa.points_to.does_not_alias_pairs


def test_dynamic_trace_oracle_recall_on_project(tmp_path):
    pkg = tmp_path / "miniapp"
    pkg.mkdir()
    (pkg / "models.py").write_text(
        "class Item:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "    def value(self):\n"
        "        return self.x\n",
        encoding="utf-8",
    )
    entry = pkg / "main.py"
    entry.write_text(
        "from models import Item\n\n"
        "def compute(n):\n"
        "    item = Item(n)\n"
        "    return item.value()\n\n"
        "def main():\n"
        "    return compute(42)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )

    trace = trace_python_execution(entry, project_roots=[pkg], extra_sys_paths=[pkg])
    assert trace.call_count >= 3

    result = PointerAnalysis.from_project(entry, project_path=pkg, context_policy="1-cfa").run()
    recall = evaluate_dynamic_recall(result, trace)
    assert recall.dynamic_unique_edges >= 3
    assert recall.recall_relaxed == 1.0
    assert recall.missed_edges == 0
    rec_dict = recall.to_dict()
    assert rec_dict["recall_relaxed"] == 1.0
    assert rec_dict["dynamic_unique_edges"] == recall.dynamic_unique_edges

    report = collect_statistics(result)
    rep_dict = report.to_dict()
    assert rep_dict["call_graph"]["plain_edges"] == report.call_graph.plain_edges
    assert rep_dict["escape"]["total_user_allocs"] == report.escape.total_user_allocs

    comp = compare_statistics(
        "0-cfa",
        collect_statistics(
            PointerAnalysis.from_project(entry, project_path=pkg, context_policy="0-cfa").run()
        ),
        "1-cfa",
        report,
    )
    comp_dict = comp.to_dict()
    assert comp_dict["baseline_label"] == "0-cfa"
    assert comp_dict["candidate_label"] == "1-cfa"
    assert comp_dict["common_user_vars"] >= 1
    assert comp_dict["common_attr_sites"] >= 1


def test_trace_python_execution_excludes_evaluation_harness_caller(tmp_path):
    from pathlib import Path
    import pyflow.analysis.alias.kcfa.statistics.dynamic as eval_mod

    entry = tmp_path / "target_app.py"
    entry.write_text(
        "def callee():\n    return 1\n\ndef main():\n    return callee()\n\nmain()\n",
        encoding="utf-8",
    )
    eval_root = str(Path(eval_mod.__file__).resolve().parent)
    trace = trace_python_execution(entry, project_roots=[tmp_path, eval_root])
    assert not any(
        edge.caller_qualname in {"_invoke_trace_target", "trace_python_execution"}
        for edge in trace.edges
    )
    assert any(edge.callee_qualname == "callee" for edge in trace.edges)
