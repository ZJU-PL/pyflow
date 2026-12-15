"""Pointer flows through suspended frames and their active iterators."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_nested_delegation_follows_iterator_not_iterable(tmp_path, policy):
    (tmp_path / "shared.py").write_text(
        """
class Marker: pass
marker = Marker()
class Iterator:
    def __iter__(self): return self
    def __next__(self): return 0
    def send(self, value): return value
    def throw(self, error): return error.args[0]
    def close(self): self.closed = marker
it = Iterator()
class Source:
    def __iter__(self): return it
def inner():
    local = marker
    yield from Source()
def outer():
    yield from inner()
g = outer()
next(g)
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
from shared import g, marker, it
sent = g.send(marker)
thrown = g.throw(ValueError(marker))
delegate = g.gi_yieldfrom.gi_yieldfrom
local_value = g.gi_yieldfrom.gi_frame.f_locals["local"]
g.close()
closed = it.closed
""",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        max_import_depth=-1,
        modular_summaries=True,
        worklist_policy=policy,
    ).run()
    assert result.fixpoint_complete
    assert result.points_to("it") and result.points_to("it") <= result.points_to("delegate")
    marker = result.points_to("marker")
    for name in ("sent", "thrown", "local_value", "closed"):
        assert marker and marker <= result.points_to(name), name


@pytest.mark.parametrize("operation", ["send(marker)", "throw(ValueError(marker))"])
def test_stop_iteration_returns_to_the_suspended_yield_from(operation):
    result = PointerAnalysis(f"""
class Marker: pass
marker = Marker()
class End(StopIteration): pass
class Delegate:
    def __iter__(self): return self
    def __next__(self): return 0
    def send(self, value): raise End(*(value,))
    def throw(self, error): raise StopIteration(error.args[0])
def wrap():
    result = yield from Delegate()
    yield result
g = wrap()
next(g)
out = g.{operation}
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("out")


def test_generator_exception_construction_and_stop_args():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
def gen():
    try:
        yield 0
    except ValueError as caught:
        return caught.args[0]
g = gen()
next(g)
try:
    g.throw(ValueError, marker)
except StopIteration as stop:
    out = stop.args[0]
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("out")


def test_custom_await_iterator_stop_value():
    result = PointerAnalysis("""
import asyncio
class Marker: pass
marker = Marker()
class Awaitable:
    def __await__(self): return self
    def __iter__(self): return self
    def __next__(self): raise StopIteration(marker)
async def run(): return await Awaitable()
out = asyncio.run(run())
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("out")


@pytest.mark.parametrize("ssa", [True, False])
def test_frame_bindings_cover_intermediate_assignments_and_proxy_writes(ssa):
    result = PointerAnalysis(
        """
class Marker: pass
marker = Marker()
def gen():
    earlier = marker
    changed = None
    yield 0
    earlier = None
    yield changed
g = gen()
next(g)
saved = g.gi_frame.f_locals["earlier"]
global_value = g.gi_frame.f_globals["marker"]
g.gi_frame.f_locals["changed"] = marker
resumed = next(g)
async def async_gen(x): yield x
async def coroutine(x): return x
async_arg = async_gen(marker).ag_frame.f_locals["x"]
coro_arg = coroutine(marker).cr_frame.f_locals["x"]
""",
        flow_sensitive_ssa=ssa,
    ).run()
    marker = result.points_to("marker")
    for name in ("saved", "global_value", "resumed", "async_arg", "coro_arg"):
        assert marker and marker <= result.points_to(name), name


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_async_generator_injected_and_escaping_exceptions(policy):
    result = PointerAnalysis(
        """
import asyncio
class Incoming: pass
class Outgoing: pass
first = Incoming()
second = Outgoing()
async def source():
    try:
        yield 0
    except ValueError as caught:
        yield caught.args[0]
    raise RuntimeError(second)
async def run():
    g = source()
    await anext(g)
    sent = await g.athrow(ValueError(first))
    try:
        await anext(g)
    except RuntimeError as caught:
        return sent, caught.args[0]
received, escaped = asyncio.run(run())
""",
        worklist_policy=policy,
    ).run()
    for source, name in (("first", "received"), ("second", "escaped")):
        assert result.points_to(source) and result.points_to(source) <= result.points_to(name)


def test_coroutine_resume_reaches_custom_await_iterator():
    result = PointerAnalysis("""
class Marker: pass
class Box: pass
box = Box()
marker = Marker()
class Awaitable:
    def __await__(self):
        local = marker
        box.sent = yield local
        try:
            yield None
        except ValueError as caught:
            box.thrown = caught.args[0]
async def run():
    await Awaitable()
c = run()
yielded = c.send(None)
saved = c.cr_await.gi_frame.f_locals["local"]
c.send(marker)
try:
    c.throw(ValueError(marker))
except StopIteration:
    pass
sent = box.sent
thrown = box.thrown
""").run()
    marker = result.points_to("marker")
    for name in ("yielded", "saved", "sent", "thrown"):
        assert marker and marker <= result.points_to(name), name
