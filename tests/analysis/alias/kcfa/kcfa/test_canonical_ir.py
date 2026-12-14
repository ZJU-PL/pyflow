"""Canonical IR verifier and lowering invariant tests."""

from __future__ import annotations

import ast
from pathlib import Path
import textwrap

from pyflow.analysis.alias.kcfa.analysis.transform.lower import lower_module_to_graph
from pyflow.analysis.alias.kcfa.analysis.transform.verify import assert_canonical_ir
from pyflow.analysis.alias.kcfa.ir.canonical import AllocDict, AllocSequence, IRScopeGraph


def _lower_source(source: str) -> IRScopeGraph:
    code = textwrap.dedent(source)
    tree = ast.parse(code)
    return lower_module_to_graph(tree, qualname="<verify_mod>", name="verify_mod")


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
    graph = _lower_source(source)
    assert_canonical_ir(graph, recursive=True)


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
    graph = _lower_source(source)
    assert_canonical_ir(graph, recursive=True)


def test_canonical_ir_chained_and_walrus_share_single_list_allocation():
    source = """
    a = b = []
    c = (d := {})
    """
    graph = _lower_source(source)
    assert_canonical_ir(graph, recursive=True)
    instrs = [ins for _, ins in graph.iter_instrs()]
    list_allocs = [ins for ins in instrs if isinstance(ins, AllocSequence)]
    dict_allocs = [ins for ins in instrs if isinstance(ins, AllocDict)]
    assert len(list_allocs) == 1
    assert len(dict_allocs) == 1


def test_canonical_ir_verifier_passes_on_real_stdlib_modules():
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
        graph = lower_module_to_graph(tree, qualname=rel, name=rel, filename=str(path))
        assert_canonical_ir(graph, scope_label=rel, recursive=True)
