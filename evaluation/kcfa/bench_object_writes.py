"""Reproducible, paired iteration and object write examples. Run with the project's Python.

Only the fixed examples below are executed. Each has a concrete CPython
witness; the static analysis is run separately on the same source.
"""

from __future__ import annotations

import ast
import gc
import json
import time
import tracemalloc

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.clients import (
    check_iteration_invalidation,
    check_protected_object_writes,
    check_shared_state_writes,
)
from pyflow.analysis.alias.kcfa.derived import DerivedFacts

CONFIGS = {
    "syntax": None,
    "0-cfa": {"k": 0},
    "1-cfa": {"k": 1},
    "2-cfa": {"k": 2},
    "1-obj": {"context_policy": "1-obj"},
    "1c1o": {"context_policy": "1c1o"},
    "1-cfa-no-ssa": {"k": 1, "flow_sensitive_ssa": False},
    "1-cfa-merged-reads": {"k": 1, "merge_subscript_reads": True},
}


def examples():
    helpers = """def identity(x):
    return x
def relay(x):
    return identity(x)
def reset(x):
    x.clear()
"""
    for positive in (False, True):
        side = "left" if positive else "right"
        for selector in ("direct", "identity", "relay", "overwrite", "index"):
            setup = helpers + "left = {'a': 1}\nright = {'b': 2}\n"
            if selector == "direct":
                loop = f"for k in left:\n    {side}.clear()\n"
            else:
                if selector == "overwrite":
                    setup += f"current = left\ntarget = left\ntarget = {side}\n"
                elif selector == "index":
                    setup += f"seq = [left, right]\ncurrent = seq[0]\ntarget = seq[{0 if positive else 1}]\n"
                else:
                    setup += f"current = {selector}(left)\ntarget = {selector}({side})\n"
                loop = "for k in current:\n    reset(target)\n"
            yield "iteration_invalidation", selector, positive, setup + loop

        setup = helpers + "left = {'roles': []}\nright = {'roles': []}\n"
        for selector in ("direct", "identity", "relay"):
            if selector == "direct":
                copy = "local = left.copy()\n"
                write = ("local" if positive else "right") + "['roles'].append(1)\n"
            else:
                copy = f"local = {selector}(left).copy()\n"
                write = f"target = {selector}({'local' if positive else 'right'})\ntarget['roles'].append(1)\n"
            yield "shared_state_writes", selector, positive, setup + copy + write
            if selector == "direct":
                body = f"{side}['roles'].append(1)\n"
            else:
                body = f"other = {selector}(left)\ntarget = {selector}({side})\ntarget['roles'].append(1)\n"
            yield "protected_object_writes", selector, positive, setup + body


def witness(source, kind):
    namespace = {}
    try:
        exec(source, namespace)
    except RuntimeError as exc:
        if kind == "iteration_invalidation" and "dictionary changed size" in str(exc):
            return True
        raise
    return kind != "iteration_invalidation" and bool(namespace["left"]["roles"])


def syntax_match(source, kind):
    """Local baseline: match receivers by spelling; no alias propagation."""
    tree = ast.parse(source)
    if kind == "iteration_invalidation":
        for loop in ast.walk(tree):
            if isinstance(loop, ast.For):
                for node in ast.walk(loop):
                    if isinstance(node, ast.Attribute) and node.attr == "clear":
                        if ast.dump(node.value) == ast.dump(loop.iter):
                            return True
        return False
    roots = {"left"}
    if kind == "shared_state_writes":
        roots = {
            node.targets[0].id
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "copy"
        }
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "append"
        and isinstance(n.value, ast.Subscript)
        and isinstance(n.value.value, ast.Name)
        and n.value.value.id in roots
        for n in ast.walk(tree)
    )


def classify(source, kind, config):
    if config is None:
        return syntax_match(source, kind)
    result = PointerAnalysis(source, **config).run()
    facts = DerivedFacts(result)
    if kind == "iteration_invalidation":
        report = check_iteration_invalidation(facts)
    elif kind == "shared_state_writes":
        report = check_shared_state_writes(facts)
    else:
        report = check_protected_object_writes(facts, roots=("left",))
    if not report.checks or not report.complete:
        return None
    return bool(report.findings)


def score(cases, predictions, baseline):
    positive = {key for key, (_, label) in cases.items() if label}
    alerts = {key for key, value in predictions.items() if value is True}
    unknown = {key for key, value in predictions.items() if value is None}
    tp = len(positive & alerts)
    fp = len(alerts - positive)
    fn = len(positive - alerts - unknown)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": len(cases) - tp - fp - fn - len(unknown),
        "unknown": sorted(unknown),
        "unknown_rate": len(unknown) / len(cases),
        "precision": tp / len(alerts) if alerts else None,
        # Unresolved positives are not recalled, and never count as TN.
        "recall": tp / len(positive),
        "f1": 2 * tp / (len(positive) + len(alerts)),
        "extra_tp_vs_syntax": sorted((positive & alerts) - baseline),
        "alerts": sorted(alerts),
    }


def main():
    cases = {}
    for kind, selector, positive, source in examples():
        name = f"{kind}:{selector}:{'positive' if positive else 'negative'}"
        if witness(source, kind) != positive:
            raise ValueError(f"CPython disagrees with label for {name}")
        cases[name] = source, positive
    results = {}
    baseline = set()
    for label, config in CONFIGS.items():
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()
        predictions = {
            key: classify(src, key.split(":")[0], config) for key, (src, _) in cases.items()
        }
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if config is None:
            baseline = {key for key, value in predictions.items() if value}
        row = score(cases, predictions, baseline)
        row["by_client"] = {}
        for kind in sorted({key.split(":")[0] for key in cases}):
            group = {key: case for key, case in cases.items() if key.startswith(kind + ":")}
            row["by_client"][kind] = score(group, {k: predictions[k] for k in group}, baseline)
        row.update(seconds=elapsed, peak_python_bytes=peak)
        results[label] = row
    false_alarms = {k for k in results["0-cfa"]["alerts"] if not cases[k][1]}
    for row in results.values():
        row["removed_fp_vs_0cfa"] = sorted(false_alarms.difference(row["alerts"], row["unknown"]))
    print(json.dumps({"examples": len(cases), "results": results}, indent=2))


if __name__ == "__main__":
    main()
