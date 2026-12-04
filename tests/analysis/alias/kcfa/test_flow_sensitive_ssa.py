# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT
"""Regression and soundness tests for flow-sensitive SSA strong updates in k-CFA."""

from __future__ import annotations

import ast
import pytest

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis
from pyflow.checker.capability import DefensiveCapabilityAnalysis


def test_local_and_module_straight_line_strong_updates_kill_dead_values() -> None:
    source = """
class First:
    pass

class Second:
    pass

a = First()
b = Second()

def local_overwrite(flag):
    x = a
    x = b
    return x

def branch_after_dead_init():
    x = a
    if object():
        x = b
    else:
        x = Second()
    return x

mod_x = a
mod_x = b

r_local = local_overwrite(object())
r_branch = branch_after_dead_init()
"""
    result = PointerAnalysis(source, k=1).run()

    assert result.complete is True
    assert result.points_to("r_local") == result.points_to("b")
    assert result.points_to("mod_x") == result.points_to("b")
    assert result.alias_status("mod_x", "a") is AliasStatus.DOES_NOT_ALIAS
    assert result.alias_status("r_local", "a") is AliasStatus.DOES_NOT_ALIAS
    assert result.points_to("a").isdisjoint(result.points_to("r_branch"))
    assert all("Second" in obj for obj in result.points_to("r_branch"))


def test_reassignment_breaks_self_referential_call_cycle() -> None:
    source = """
class Seed:
    pass

class Wrapped:
    def __init__(self, inner):
        self.inner = inner

def wrap(arg):
    return Wrapped(arg)

x = Seed()
before = x
x = wrap(x)
inner = x.inner
"""
    result = PointerAnalysis(source, k=1).run()

    assert result.complete is True
    assert result.points_to("before") == result.points_to("inner")
    assert all("Seed" in obj for obj in result.points_to("inner"))
    assert all("Wrapped" not in obj for obj in result.points_to("inner"))


def test_parameter_reassignment_preserves_entry_reads_and_kills_post_writes() -> None:
    source = """
class Input:
    pass

class Replacement:
    pass

def f(param):
    captured_entry = param
    param = Replacement()
    return captured_entry, param

inp = Input()
pair = f(inp)
first = pair[0]
second = pair[1]
"""
    result = PointerAnalysis(source, k=1).run()

    assert result.complete is True
    assert result.points_to("first") == result.points_to("inp")
    assert all("Replacement" in obj for obj in result.points_to("second"))
    assert all("Input" not in obj for obj in result.points_to("second"))


def test_while_loop_phi_joins_preheader_and_backedge_definitions() -> None:
    source = """
class Initial:
    pass

class Updated:
    pass

def run_loop():
    x = Initial()
    seen_inside = Initial()
    while object():
        seen_inside = x
        x = Updated()
    return seen_inside

res = run_loop()
"""
    result = PointerAnalysis(source, k=1).run()

    assert result.complete is True
    assert any("Initial" in obj for obj in result.points_to("res"))
    assert any("Updated" in obj for obj in result.points_to("res"))


def test_try_except_preserves_pre_try_definition_before_throwing_rhs() -> None:
    source = """
class Safe:
    pass

class Middle:
    pass

def risky():
    raise RuntimeError()

def test_pre_store_exception():
    x = Safe()
    try:
        x = risky()
    except RuntimeError:
        return x
    return Middle()

def test_mid_try_exception():
    x = Safe()
    try:
        x = Middle()
        _ = risky()
    except RuntimeError:
        return x
    return x

pre_res = test_pre_store_exception()
mid_res = test_mid_try_exception()
"""
    result = PointerAnalysis(source, k=1).run()

    assert any("Safe" in obj for obj in result.points_to("pre_res"))
    assert any("Safe" in obj for obj in result.points_to("mid_res"))
    assert any("Middle" in obj for obj in result.points_to("mid_res"))


def test_closures_and_mutated_module_globals_stay_flow_insensitive_and_sound() -> None:
    source = """
class First:
    pass

class Second:
    pass

GLOBAL_BOX = First()

def outer():
    cell = First()
    def inner():
        return cell
    cell = Second()
    return inner()

def mutate_global():
    global GLOBAL_BOX
    GLOBAL_BOX = Second()

mutate_global()
from_closure = outer()
from_global = GLOBAL_BOX
"""
    result = PointerAnalysis(source, k=1).run()

    assert any("First" in obj for obj in result.points_to("from_closure"))
    assert any("Second" in obj for obj in result.points_to("from_closure"))
    assert any("First" in obj for obj in result.points_to("from_global"))
    assert any("Second" in obj for obj in result.points_to("from_global"))


def test_module_global_escape_at_call_remains_sound_while_dead_init_is_killed() -> None:
    source = """
class Early:
    pass

class Late:
    pass

class Final:
    pass

def read_cfg():
    return CFG

early = Early()
late = Late()
CFG = early
CFG = late
captured_at_call = read_cfg()
CFG = Final()
at_exit = CFG
"""
    result = PointerAnalysis(source, k=1).run()

    assert result.complete is True
    assert any("Late" in obj for obj in result.points_to("captured_at_call"))
    assert any("Final" in obj for obj in result.points_to("captured_at_call"))
    assert all("Early" not in obj for obj in result.points_to("captured_at_call"))
    assert all("Early" not in obj for obj in result.points_to("at_exit"))


def test_ssa_strong_update_cleans_incomplete_overwrite_and_schedule_invariant() -> None:
    source = """
import missing_native

def choose():
    x = missing_native.secret()
    x = object()
    return x

def compare_schedule():
    x = object()
    if object():
        y = []
    else:
        y = {}
    x = y
    return x

clean = choose()
"""
    result = PointerAnalysis(source, k=1).run()
    query = result.points_to_query("clean")

    assert query.complete is True
    assert len(query.objects) == 1

    schedule_results = [
        PointerAnalysis(source, k=1, worklist_policy=policy, worklist_seed=seed)
        .run()
        .points_to("compare_schedule")
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 5), ("random", 17))
    ]
    assert all(r == schedule_results[0] for r in schedule_results[1:])


def test_capability_analysis_drops_overwritten_dead_public_export() -> None:
    source = """
import subprocess

def safe_noop():
    return None

runner = subprocess.run
runner = safe_noop
"""
    findings = (
        DefensiveCapabilityAnalysis(report_public_exports=True).analyze_source(source).findings
    )
    public_exports = [
        f
        for f in findings
        if f.capability == "process.execute" and "public module binding" in f.reason
    ]
    assert public_exports == []

    live_source = """
import subprocess

runner = subprocess.run
"""
    live_findings = (
        DefensiveCapabilityAnalysis(report_public_exports=True).analyze_source(live_source).findings
    )
    assert any(
        f.capability == "process.execute" and "public module binding" in f.reason
        for f in live_findings
    )


def test_ssa_handles_long_sequential_cfg_chain_without_recursion_error() -> None:
    branches = "\n".join(
        [
            "def long_chain(seed):",
            "    x = seed",
            *[
                f"    if object():\n        y_{i} = 1\n    else:\n        y_{i} = 2"
                for i in range(600)
            ],
            "    return x",
            "class Marker:",
            "    pass",
            "out = long_chain(Marker())",
        ]
    )
    result = PointerAnalysis(branches, k=1).run()

    assert result.complete is True
    assert any("Marker" in obj for obj in result.points_to("out"))
