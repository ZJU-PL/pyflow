"""Regression tests for canonical IRScopeGraph receiver binding inference."""

from __future__ import annotations

import ast
from pathlib import Path

from pyflow.analysis.taint_policy import TaintPolicy, TaintRule, call_types
from pyflow.analysis.taint_policy.call_types import (
    ast_receiver_bindings,
    canonical_receiver_bindings,
)
from pyflow.checker.ast_dataflow.frontend.canonical import CanonicalCFGBuilder
from pyflow.checker.ast_dataflow.semantics import TaintSinkEvent, analyze_ast_function
from pyflow.checker.ast_dataflow.solver.interprocedural import ASTInterproceduralAnalyzer


def _lower_func(source: str, name: str = "f", filename: str = "<test>"):
    tree = ast.parse(source)
    func = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    ir_graph = CanonicalCFGBuilder(name).build(func, filename=filename, module_tree=tree).ir_graph
    return func, ir_graph


def test_canonical_receiver_bindings_matches_ast_on_chains_and_invalidations():
    source = """
def f(param):
    db = sqlite3.connect(":memory:")
    cur = db.cursor()
    reassigned = db.cursor()
    reassigned = unknown()
    deleted = sqlite3.connect(":memory:")
    del deleted
    shadow = 1
    def inner():
        inner_cur = sqlite3.connect(":memory:")
        return inner_cur
    return cur
"""
    func, ir_graph = _lower_func(source)
    imports = {"sqlite3": "sqlite3", "shadow": "sqlite3"}
    assert canonical_receiver_bindings(ir_graph, imports) == ast_receiver_bindings(func, imports)


def test_canonical_receiver_bindings_handles_tarfile_guards_and_closures():
    source = """
def f(archive):
    def keep():
        return archive
    if archive is not None:
        names = tarfile.TarFile.getnames(archive)
        return names
    return []
"""
    func, ir_graph = _lower_func(source)
    imports = {"tarfile": "tarfile"}
    bindings = canonical_receiver_bindings(ir_graph, imports)
    assert bindings == ast_receiver_bindings(func, imports)
    assert bindings["archive"] == "tarfile.TarFile"


def test_canonical_receiver_bindings_resolves_local_import_inside_function():
    source = """
def f():
    import sqlite3 as db
    conn = db.connect(":memory:")
    cur = conn.cursor()
    return cur
"""
    _func, ir_graph = _lower_func(source)
    bindings = canonical_receiver_bindings(ir_graph, {})
    assert bindings["db"] == "sqlite3"
    assert bindings["conn"] == "sqlite3.Connection"
    assert bindings["cur"] == "sqlite3.Cursor"


def test_ast_dataflow_uses_canonical_receiver_bindings_without_ast_walk(tmp_path, monkeypatch):
    def fail_ast_receiver_bindings(*args, **kwargs):  # pragma: no cover - assertion guard
        raise AssertionError("ast_dataflow should not walk AST for receiver bindings")

    monkeypatch.setattr(call_types, "ast_receiver_bindings", fail_ast_receiver_bindings)

    policy = TaintPolicy(
        source_kinds_by_call={"source": frozenset({"user_input"})},
        sink_kinds_by_call={"sqlite3.Cursor.execute": frozenset({"sql"})},
        sink_positions_by_call={"sqlite3.Cursor.execute": frozenset({0})},
        rules=(TaintRule("SQLI", "SQL injection", frozenset({"user_input"}), frozenset({"sql"})),),
    )

    source = """
import sqlite3

def handler():
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    payload = source()
    cur.execute(payload)
"""
    tree = ast.parse(source)
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    single = analyze_ast_function(
        func,
        procedure="handler",
        filename="sample.py",
        policy=policy,
        import_aliases={"sqlite3": "sqlite3"},
    )
    assert any(
        isinstance(e, TaintSinkEvent) and e.sink_name == "sqlite3.Cursor.execute"
        for e in single.events
    )

    mod_file = Path(tmp_path) / "app.py"
    mod_file.write_text(source, encoding="utf-8")
    interproc = ASTInterproceduralAnalyzer(policy).analyze(
        {"app::handler": source},
        filenames={"app::handler": str(mod_file)},
    )
    assert any(
        isinstance(e, TaintSinkEvent) and e.sink_name == "sqlite3.Cursor.execute"
        for result in interproc.analyses.values()
        for e in result.events
    )
