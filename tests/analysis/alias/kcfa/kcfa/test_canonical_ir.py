"""Canonical IR verifier and lowering invariant tests."""

from __future__ import annotations

import ast
import textwrap

from pyflow.analysis.alias.kcfa.analysis.transform.ir import lower_ast_statements
from pyflow.analysis.alias.kcfa.analysis.transform.verify import assert_canonical_ir
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRModule
from pyflow.analysis.alias.kcfa.world import World


def _lower_source(source: str):
    code = textwrap.dedent(source)
    tree = ast.parse(code)
    world = World.fresh()
    world.setup()
    world.scope_manager.build()
    module = IRModule("<verify_mod>", tree, name="verify_mod")
    stmts = lower_ast_statements(module, tree.body)
    return stmts, world.scope_manager


def test_canonical_ir_verifier_passes_across_python_constructs():
    source = """
    a = b = [1, *[2, 3]]
    c = (d := {"k": a[0], **{"x": 4}})
    p, *q, r = (a[0:2], b[-1:])

    class C[T]:
        val: int = 1
        def __init__(self, x=a[0]):
            self.x = x
        def method[U](self, y: U) -> U:
            return y

    def gen(items):
        for i, v in enumerate(items):
            if v:
                yield v + 1
            else:
                yield from [10, 20]

    async def coro(cm, items):
        async with cm as handle:
            async for item in items:
                try:
                    return await handle(item)
                except ValueError as exc:
                    raise RuntimeError(exc.args[0]) from exc
                finally:
                    del handle.attr

    with object() as ctx1, object() as ctx2:
        del a[0]
        del a[1:3]
        ok = (1 < 2 < 3) and not (a is b)
        s = f"val={c!r}"
        vals = [x * 2 for x in a if x]
        match p:
            case [head, *tail]:
                res = head
            case _:
                res = tail
    """
    stmts, scope_mgr = _lower_source(source)
    assert_canonical_ir(stmts, scope_manager=scope_mgr, recursive=True)


def test_canonical_ir_verifier_edge_forms_and_chained_mutations():
    source = """
    class Holder:
        pass

    h = Holder()
    d = {}
    d[h] = h.attr = (x := [object()])
    h.typed: list = (y := [object()])
    a = b = [x, y]

    def g():
        return Holder()

    del d[g()]
    del h.attr
    fn = lambda p=g(): (z := p)

    try:
        assert g(), g()
    except* (ValueError, RuntimeError) as eg:
        raised_eg = eg
    """
    stmts, scope_mgr = _lower_source(source)
    assert_canonical_ir(stmts, scope_manager=scope_mgr, recursive=True)


def test_canonical_ir_chained_and_walrus_share_single_list_allocation():
    source = """
    a = b = []
    c = (d := {})
    """
    stmts, _scope_mgr = _lower_source(source)
    list_allocs = [
        s for s in stmts if hasattr(s, "get_rval") and isinstance(s.get_rval(), ast.List)
    ]
    dict_allocs = [
        s for s in stmts if hasattr(s, "get_rval") and isinstance(s.get_rval(), ast.Dict)
    ]
    assert len(list_allocs) == 1
    assert len(dict_allocs) == 1


def test_canonical_ir_verifier_passes_on_real_stdlib_modules():
    from pathlib import Path

    stub_root = Path("src/pyflow/analysis/alias/kcfa/stubs/stdlib")
    for rel in (
        "functools.py",
        "dataclasses.py",
        "enum.py",
        "contextlib.py",
        "inspect.py",
        "collections/__init__.py",
    ):
        path = stub_root / rel
        tree = ast.parse(path.read_text(encoding="utf-8"))
        world = World.fresh()
        world.setup()
        world.scope_manager.build()
        module = IRModule(str(path), tree, name=rel)
        stmts = lower_ast_statements(module, tree.body)
        assert_canonical_ir(
            stmts, scope_manager=world.scope_manager, scope_label=rel, recursive=True
        )
