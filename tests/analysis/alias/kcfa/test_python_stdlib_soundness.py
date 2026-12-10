"""Regression tests covering Python language and stdlib soundness improvements."""

from pathlib import Path
import textwrap

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


def test_core_stdlib_concurrency_subprocess_sqlite_argparse_contextvars_and_sys() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            import argparse
            import contextvars
            import multiprocessing
            import socket
            import sqlite3
            import subprocess
            import sys
            import threading
            from concurrent.futures import ThreadPoolExecutor

            class Marker:
                pass

            m = Marker()
            cv = contextvars.ContextVar("cv", default=m)
            cv_val = cv.get()

            def worker(x):
                return x

            t = threading.Thread(target=worker, args=(m,))
            t.start()

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut = pool.submit(worker, m)
                exec_res = fut.result()

            mp_res = multiprocessing.Pool(1).apply(worker, (m,))

            parser = argparse.ArgumentParser()
            parser.add_argument("--cfg", default=m)
            parsed = parser.parse_args()
            parsed_cfg = parsed.cfg

            cp = subprocess.run(["echo", "hi"], capture_output=True)
            rc = cp.returncode

            conn = sqlite3.connect(":memory:")
            row = conn.execute("select 1").fetchone()

            sock = socket.socket()
            data = sock.recv(16)

            sys_argv = sys.argv
            sys.stdout.write("ok")
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "cv_val")
    assert _points(result, "m") <= _points(result, "exec_res")
    assert _points(result, "m") <= _points(result, "mp_res")
    assert _points(result, "m") <= _points(result, "parsed_cfg")
    assert result.points_to("rc")
    assert result.points_to("row")
    assert result.points_to("data")
    assert result.points_to("sys_argv")


def test_asyncio_stdlib_runners_futures_locks_queues_and_async_for_none() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            import asyncio

            class Marker:
                pass

            m = Marker()

            async def work():
                await asyncio.sleep(0)
                q = asyncio.Queue()
                await q.put(m)
                async with asyncio.Lock():
                    got = await q.get()
                return got

            async def agen():
                yield None
                yield m

            async def collect_agen():
                out = None
                async for item in agen():
                    out = item
                return out

            loop_res = asyncio.get_event_loop().run_until_complete(work())
            with asyncio.Runner() as runner:
                runner_res = runner.run(collect_agen())

            fut = asyncio.Future()
            seen = []
            fut.add_done_callback(lambda f: seen.append(f.result()))
            fut.set_result(m)
            cb_res = seen[0]
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "loop_res")
    assert _points(result, "m") <= _points(result, "runner_res")
    assert _points(result, "m") <= _points(result, "cb_res")


def test_cross_module_and_inherited_match_class_patterns(tmp_path: Path) -> None:
    (tmp_path / "shapes.py").write_text(
        textwrap.dedent("""
            from dataclasses import dataclass

            class Point:
                __match_args__ = ("x", "y")

                def __init__(self, x, y):
                    self.x = x
                    self.y = y

            @dataclass
            class BaseNode:
                head: object

            @dataclass
            class PairNode(BaseNode):
                tail: object
        """),
        encoding="utf-8",
    )
    entry = tmp_path / "app.py"
    entry.write_text(
        textwrap.dedent("""
            import shapes

            class A:
                pass

            class B:
                pass

            a = A()
            b = B()
            pt = shapes.Point(a, b)
            match pt:
                case shapes.Point(px, py):
                    out_px = px
                    out_py = py

            pair = shapes.PairNode(a, b)
            match pair:
                case shapes.PairNode(h, t):
                    out_h = h
                    out_t = t
        """),
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "a") <= _points(result, "out_px")
    assert _points(result, "b") <= _points(result, "out_py")
    assert _points(result, "a") <= _points(result, "out_h")
    assert _points(result, "b") <= _points(result, "out_t")


def test_with_and_async_with_pass_raised_exception_to_exit() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            import asyncio

            class Boom(Exception):
                pass

            seen_sync = []
            seen_async = []

            class SyncCM:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    seen_sync.append(exc_val)
                    return False

            class AsyncCM:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc_val, exc_tb):
                    seen_async.append(exc_val)
                    return False

            def trigger_sync():
                with SyncCM():
                    raise Boom()

            async def trigger_async():
                async with AsyncCM():
                    raise Boom()

            trigger_sync()
            asyncio.run(trigger_async())
            sync_exc = seen_sync[0]
            async_exc = seen_async[0]
        """)).run()

    assert result.complete
    assert any("Boom()" in obj for obj in _points(result, "sync_exc"))
    assert any("Boom()" in obj for obj in _points(result, "async_exc"))


def test_dynamic_getattr_reads_named_attrs_and_indirect_eval_ssa_backoff() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Box:
                pass

            class Marker:
                pass

            m = Marker()
            b = Box()
            b.secret = m
            dyn_name = "unknown_" + "name"
            read_dyn = getattr(b, dyn_name)

            def alias_eval(flag):
                val = m
                ev = eval
                if flag:
                    ev("val = 'updated'")
                return val

            after_eval = alias_eval(True)

            ns = {"src": m}
            exec("dst = src", ns)
            ns_dst = ns["dst"]
            dyn_eval = eval(dyn_name)
        """)).run()

    assert _points(result, "m") <= _points(result, "read_dyn")
    assert _points(result, "m") <= _points(result, "after_eval")
    assert _points(result, "m") <= _points(result, "ns_dst")
    assert result.points_to("dyn_eval")


def test_bytearray_memoryview_pow_divmod_complex_and_typed_implicit_exceptions() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Tag:
                pass

            t1 = Tag()
            t2 = Tag()
            ba = bytearray([t1])
            mv = memoryview(ba)
            mv[0] = t2
            from_ba = ba[0]
            from_tolist = mv.tolist()[0]

            class Num:
                def __pow__(self, other):
                    return t1

                def __divmod__(self, other):
                    return (t1, t2)

                def __complex__(self):
                    return t2

            n = Num()
            pow_out = pow(n, 2)
            dm_q, dm_r = divmod(n, 2)
            cmp_out = complex(n)

            def catch_implicit(obj):
                try:
                    return obj.missing_attr
                except AttributeError as err:
                    return err

            caught_attr = catch_implicit(Tag())
        """)).run()

    assert _points(result, "t1") <= _points(result, "from_ba")
    assert _points(result, "t2") <= _points(result, "from_ba")
    assert _points(result, "t1") <= _points(result, "from_tolist")
    assert _points(result, "t2") <= _points(result, "from_tolist")
    assert _points(result, "t1") <= _points(result, "pow_out")
    assert _points(result, "t1") <= _points(result, "dm_q")
    assert _points(result, "t2") <= _points(result, "dm_r")
    assert _points(result, "t2") <= _points(result, "cmp_out")
    assert result.points_to("caught_attr")
    assert any(
        "AttributeError" in obj or "UNKNOWN" in obj for obj in _points(result, "caught_attr")
    )
