"""Regression tests for canonical IRScopeGraph receiver binding inference."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from pyflow.analysis.taint_policy import TaintPolicy, TaintRule, call_types
from pyflow.analysis.taint_policy.call_types import (
    canonical_factory_return_types,
    canonical_receiver_bindings,
)
from pyflow.checker.legacy_dataflow.frontend.canonical import CanonicalCFGBuilder
from pyflow.checker.legacy_dataflow.semantics import TaintSinkEvent, analyze_legacy_function
from pyflow.checker.legacy_dataflow.solver.interprocedural import LegacyInterproceduralAnalyzer
from pyflow.frontend.canonical import lower_module_to_graph


def _lower_func(source: str, name: str = "f", filename: str = "<test>"):
    tree = ast.parse(source)
    func = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    ir_graph = CanonicalCFGBuilder(name).build(func, filename=filename, module_tree=tree).ir_graph
    return func, ir_graph


def test_call_types_module_is_canonical_ir_only_without_ast():
    module_ast = ast.parse(inspect.getsource(call_types))
    imported = {
        alias.name
        for node in ast.walk(module_ast)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported.update(
        node.module
        for node in ast.walk(module_ast)
        if isinstance(node, ast.ImportFrom) and node.module
    )
    assert "ast" not in imported
    assert not hasattr(call_types, "ast_receiver_bindings")
    assert not hasattr(call_types, "ast_factory_return_types")


def test_canonical_receiver_bindings_handles_chains_and_invalidations():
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
    _func, ir_graph = _lower_func(source)
    imports = {"sqlite3": "sqlite3", "shadow": "sqlite3"}
    assert canonical_receiver_bindings(ir_graph, imports) == {
        "sqlite3": "sqlite3",
        "db": "sqlite3.Connection",
        "cur": "sqlite3.Cursor",
    }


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
    _func, ir_graph = _lower_func(source)
    imports = {"tarfile": "tarfile"}
    bindings = canonical_receiver_bindings(ir_graph, imports)
    assert bindings == {"tarfile": "tarfile", "archive": "tarfile.TarFile"}


def test_canonical_factory_return_types_resolves_single_return_wrappers():
    source = """
import sqlite3

def direct():
    return sqlite3.connect(":memory:")

def named():
    conn = sqlite3.connect(":memory:")
    return conn.cursor()

def conditional(flag):
    if flag:
        return sqlite3.connect(":memory:")
    return sqlite3.connect(":memory:")

def literal():
    return 1

@decorator
def decorated():
    return sqlite3.connect(":memory:")
"""
    module_graph = lower_module_to_graph(ast.parse(source), qualname="<module>", filename="app.py")
    factories = canonical_factory_return_types(module_graph, {"sqlite3": "sqlite3"})
    assert factories == {"direct": "sqlite3.Connection", "named": "sqlite3.Cursor"}

    source_via_var = """
import sqlite3

def wrapped():
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    return cur
"""
    wrapped_graph = lower_module_to_graph(
        ast.parse(source_via_var), qualname="<module>", filename="app2.py"
    )
    assert canonical_factory_return_types(wrapped_graph, {"sqlite3": "sqlite3"}) == {
        "wrapped": "sqlite3.Cursor"
    }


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


def test_legacy_dataflow_uses_canonical_receiver_bindings(tmp_path):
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
    single = analyze_legacy_function(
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
    interproc = LegacyInterproceduralAnalyzer(policy).analyze(
        {"app::handler": source},
        filenames={"app::handler": str(mod_file)},
    )
    assert any(
        isinstance(e, TaintSinkEvent) and e.sink_name == "sqlite3.Cursor.execute"
        for result in interproc.analyses.values()
        for e in result.events
    )
