"""Regression tests covering Python language and stdlib soundness improvements."""

from pathlib import Path
import textwrap

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


def test_argparse_nested_commands_dispatch_registered_callbacks() -> None:
    source = """
import argparse
class Token: pass
marker = Token()
def dispatch(ns):
    return ns.payload
parser = argparse.ArgumentParser()
commands = parser.add_subparsers(dest="command")
build = commands.add_parser("build", aliases=["b"])
task = build.add_subparsers().add_parser("run")
task.set_defaults(executor=dispatch)
build.add_argument("--payload", default=marker)
ns, rest = parser.parse_known_args(["b", "run"])
out = ns.executor(ns)
name = ns.command
"""
    for policy in ("fifo", "lifo"):
        result = PointerAnalysis(source, worklist_policy=policy).run()
        assert result.fixpoint_complete
        assert _points(result, "marker") and _points(result, "marker") <= _points(result, "out")
        assert any("'b'" in value for value in _points(result, "name"))
        assert any("dispatch(" in callee for _, callee in result.call_edges())
        assert not result.unknown_details()


def test_argparse_omitted_subcommand_dest_does_not_write_unrelated_fields() -> None:
    result = PointerAnalysis("""
import argparse
def route(ns): return ns
parser = argparse.ArgumentParser()
child = parser.add_subparsers().add_parser("build")
child.set_defaults(executor=route)
ns = parser.parse_args(["build"])
callback = ns.executor
unrelated = ns.other
""").run()
    assert _points(result, "callback") == _points(result, "route")
    assert _points(result, "callback")
    assert not _points(result, "unrelated")


def test_argparse_inherited_defaults_constants_and_repeated_options() -> None:
    result = PointerAnalysis("""
import argparse
class Base: pass
class Token: pass
class Item: pass
base = Base()
token = Token()
item = Item()
parent = argparse.ArgumentParser(add_help=False)
parent.set_defaults(inherited=base)
p = argparse.ArgumentParser(parents=[parent])
p.add_argument("--flag", action="store_const", const=token)
p.add_argument("--item", action="append", type=lambda value: item)
ns = p.parse_intermixed_args(["--flag", "--item", "x"])
inherited = ns.inherited
flag = ns.flag
value = ns.item[0]
""").run()
    assert result.fixpoint_complete
    for source, dest in (("base", "inherited"), ("token", "flag"), ("item", "value")):
        assert _points(result, source) and _points(result, source) <= _points(result, dest)


def test_argparse_registered_action_and_converter_reach_nested_namespace() -> None:
    source = """
import argparse
class Marker: pass
marker = Marker()
class Save(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.saved = values
        namespace.owner = parser
def convert(text): return marker
root = argparse.ArgumentParser()
child = root.add_subparsers().add_parser("build")
child.register("action", "save", Save)
child.register("type", "token", convert)
child.add_argument("--value", action="save", type="token")
ns = root.parse_args(["build", "--value", "x"])
saved = ns.saved
owner = ns.owner
"""
    for policy in ("fifo", "lifo"):
        result = PointerAnalysis(source, worklist_policy=policy).run()
        assert result.fixpoint_complete
        assert _points(result, "marker") and _points(result, "marker") <= _points(result, "saved")
        assert _points(result, "child") and _points(result, "child") <= _points(result, "owner")
        assert any("__call__(" in callee for _, callee in result.call_edges())
        assert not result.unknown_details()


def test_argparse_repeated_multi_value_options_keep_nested_elements() -> None:
    result = PointerAnalysis("""
import argparse
class Marker: pass
marker = Marker()
parser = argparse.ArgumentParser()
parser.add_argument("--tokens", action="append", nargs="+", type=lambda s: marker)
out = parser.parse_args(["--tokens", "a", "b"]).tokens[0][1]
""").run()
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "out")


def test_signal_registration_preserves_previous_handler_and_lookup() -> None:
    result = PointerAnalysis("""
import signal
def callback(signum, frame): pass
signal.signal(signal.SIGINT, callback)
current = signal.getsignal(signal.SIGINT)
old = signal.signal(signal.SIGINT, signal.SIG_DFL)
""").run()
    callback = _points(result, "callback")
    assert callback and callback <= _points(result, "current")
    assert callback <= _points(result, "old")


def test_urlopen_dispatches_handler_classes_instances_and_installed_opener() -> None:
    source = """
import urllib.request as u
class Marker: pass
marker = Marker()
class Handler(u.BaseHandler):
    def http_open(self, request):
        return marker
handler = Handler()
opener = u.build_opener(handler)
parent = handler.parent
direct = opener.open("http://example.org")
u.install_opener(opener)
installed = u.urlopen("http://example.org")
via_class = u.build_opener(Handler).open("http://example.org")
proxy = u.ProxyHandler({"http": marker})
option = proxy.proxies["http"]
"""
    for policy in ("fifo", "lifo"):
        result = PointerAnalysis(source, worklist_policy=policy).run()
        assert result.fixpoint_complete and not result.unknown_details()
        assert _points(result, "opener") and _points(result, "opener") <= _points(result, "parent")
        marker = _points(result, "marker")
        for name in ("direct", "installed", "via_class", "option"):
            assert marker and marker <= _points(result, name)


def test_platform_and_response_values_used_by_cli_handlers() -> None:
    result = PointerAnalysis("""
from datetime import date, time, datetime
import os, sys, http.client
today = date.today().isoformat()
clock = time().isoformat(timespec="seconds")
stamp = datetime.now().isoformat(sep=" ")
count = os.cpu_count()
version = sys.winver.replace(".", "")
connection = http.client.HTTPConnection("example.org")
response = connection.getresponse()
header = next(k.lower() for k, v in response.getheaders())
""").run()
    for name in ("today", "clock", "stamp", "count", "version", "header"):
        assert _points(result, name), name
    assert not result.unknown_details()


def test_standard_stream_file_descriptors() -> None:
    result = PointerAnalysis("""
import sys
stdin = sys.stdin.fileno()
stdout = sys.stdout.fileno()
stderr = sys.stderr.fileno()
""").run()
    for fd, name in enumerate(("stdin", "stdout", "stderr")):
        assert any(f"<const:{fd}:" in value for value in _points(result, name))
    assert not result.unknown_details()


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


def test_iter_callable_sentinel_genexp_walrus_and_compile_to_eval_exec() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Tag:
                pass

            t1 = Tag()
            t2 = Tag()

            def read_item():
                return t1

            iter_items = []
            for chunk in iter(read_item, None):
                iter_items.append(chunk)
            from_sentinel_iter = iter_items[0]

            def capture_from_genexp(seq):
                gen = ((wal := elem) for elem in seq)
                for _ in gen:
                    pass
                return wal

            wal_out = capture_from_genexp([t2])

            code_expr = compile("t1", "<string>", "eval")
            eval_compiled = eval(code_expr)
            code_exec = compile("exec_out = t2", "<string>", "exec")
            exec(code_exec)
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "t1") <= _points(result, "from_sentinel_iter")
    assert _points(result, "t2") <= _points(result, "wal_out")
    assert _points(result, "t1") <= _points(result, "eval_compiled")
    assert _points(result, "t2") <= _points(result, "exec_out")


def test_copy_pickle_hooks_descriptors_and_sys_modules_override() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            import copy
            import importlib
            import pickle
            import sys

            class Tag:
                pass

            t_copy = Tag()
            t_deep = Tag()
            t_pickle = Tag()
            t_mod = Tag()

            pickle_seen = []

            class CustomObj:
                def __copy__(self):
                    return t_copy

                def __deepcopy__(self, memo):
                    return t_deep

                def __getstate__(self):
                    pickle_seen.append(t_pickle)
                    return {}

            c = CustomObj()
            c_shallow = copy.copy(c)
            c_deep = copy.deepcopy(c)
            _ = pickle.dumps(c)
            p_seen = pickle_seen[0]

            class Desk:
                @classmethod
                def build(cls):
                    return cls()

                @property
                def val(self):
                    return t_copy

            inst = Desk.build()
            via_inst_cm = inst.build()
            prop_val = inst.val

            class FakeMod:
                def provide(self):
                    return t_mod

            sys.modules["virt_plugin_mod"] = FakeMod()
            import virt_plugin_mod
            dyn_mod = importlib.import_module("virt_plugin_mod")
            mod_out = virt_plugin_mod.provide()
            dyn_out = dyn_mod.provide()
        """)).run()

    assert _points(result, "t_copy") <= _points(result, "c_shallow")
    assert _points(result, "t_deep") <= _points(result, "c_deep")
    assert _points(result, "t_pickle") <= _points(result, "p_seen")
    assert any("AllocKind.INSTANCE" in obj for obj in _points(result, "via_inst_cm"))
    assert _points(result, "t_copy") <= _points(result, "prop_val")
    assert _points(result, "t_mod") <= _points(result, "mod_out")
    assert _points(result, "t_mod") <= _points(result, "dyn_out")


def test_nested_destructuring_posonly_super_numpy_errstate_and_audit_singleton() -> None:
    result = PointerAnalysis(
        textwrap.dedent("""
            import threading
            import numpy as np

            class Tag:
                pass

            t1 = Tag()
            t2 = Tag()
            t3 = Tag()

            class Holder:
                pass

            h = Holder()
            (h.first, nested_b), *h_rest = (t1, t2), t3
            first_out = h.first
            rest_out = h_rest[0]

            class Base:
                def work(self, /):
                    return t1

            class Sub(Base):
                def work(self, /):
                    return super().work()

            posonly_super_out = Sub().work()

            with np.errstate(divide="ignore"):
                arr = np.array([1, 2])

            class SingletonLock:
                _instance = None
                _lock = threading.Lock()

                def __new__(cls):
                    if cls._instance is None:
                        with cls._lock:
                            if cls._instance is None:
                                cls._instance = super().__new__(cls)
                                cls._instance._item_lock = threading.Lock()
                    return cls._instance

                def use_lock(self):
                    with self._item_lock:
                        return t2
        """),
        analyze_all_scopes=True,
    ).run()

    assert _points(result, "t1") <= _points(result, "first_out")
    assert _points(result, "t2") <= _points(result, "nested_b")
    assert _points(result, "t3") <= _points(result, "rest_out")
    assert _points(result, "t1") <= _points(result, "posonly_super_out")
    assert result.points_to("arr")
    with_empty = [d for d in result.unknown_details() if "$with_" in d.get("message", "")]
    assert not with_empty


def test_json_encoder_taint_isolation_enum_eq_exitstack_stat_and_path_file_read() -> None:
    result = PointerAnalysis(
        textwrap.dedent("""
            import asyncio
            import contextlib
            import enum
            import json
            import os
            import pathlib
            import gradio as gr
            import torch

            class Tag:
                pass

            t_enc = Tag()
            t_hook = Tag()
            t_cb = Tag()
            t_acb = Tag()

            class CustomEncoder(json.JSONEncoder):
                def default(self, obj):
                    return obj

            encoded_bytes = json.dumps({"tag": t_enc}, cls=CustomEncoder).encode()
            loaded_val = json.loads("{}", object_hook=lambda d: t_hook)

            class Color(enum.Enum):
                RED = 1
                BLUE = 2

            cmp_cls = Color == Color.RED
            cmp_inst = Color.RED == Color.BLUE

            st_os = os.stat("f.txt", follow_symlinks=False)
            for entry in os.scandir("."):
                st_entry = entry.stat(follow_symlinks=False)

            p = pathlib.Path("f.txt")
            with p.open("r") as f:
                chunk = f.read(16)
            p_text = p.read_text(newline="\\n")
            st_path = p.stat(follow_symlinks=False)

            cb_seen = None

            def on_exit(val):
                global cb_seen
                cb_seen = val

            with contextlib.ExitStack() as stack:
                stack.callback(on_exit, t_cb)

            acb_seen = None

            async def on_aexit(val):
                global acb_seen
                acb_seen = val

            async def run_async_stack():
                async with contextlib.AsyncExitStack() as astack:
                    astack.push_async_callback(on_aexit, t_acb)

            asyncio.run(run_async_stack())

            reshaped = torch.Tensor().reshape(shape=(2, 2))
            col = gr.Column()
            col.__enter__()
            col.__exit__()
        """),
        analyze_all_scopes=True,
    ).run()

    invalid_calls = [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert not invalid_calls
    assert _points(result, "t_hook") <= _points(result, "loaded_val")
    assert _points(result, "t_cb") <= _points(result, "cb_seen")
    assert _points(result, "t_acb") <= _points(result, "acb_seen")
    assert not (_points(result, "t_enc") <= _points(result, "encoded_bytes"))
    assert result.points_to("st_os")
    assert result.points_to("st_entry")
    assert result.points_to("st_path")
    assert result.points_to("reshaped")


def test_builtins_queue_urllib_importlib_html_xml_and_utility_stdlib_stubs() -> None:
    result = PointerAnalysis(
        textwrap.dedent("""
            import builtins
            import difflib
            import html.parser
            import importlib.metadata
            import importlib.util
            import ipaddress
            import queue
            import statistics
            import string
            import textwrap
            import tomllib
            import urllib.error
            import urllib.request
            import xml.etree.ElementTree as ET

            class Tag:
                pass

            t_builtin = Tag()
            t_q = Tag()
            t_url = Tag()
            t_html = Tag()
            t_xml = Tag()
            t_diff = Tag()
            t_mode = Tag()

            d = builtins.dict(k=t_builtin)
            builtin_out = d["k"]

            q = queue.Queue()
            q.put(t_q)
            q_out = q.get()

            req = urllib.request.Request("https://example.com", data=t_url)
            with urllib.request.urlopen(req) as resp:
                url_out = resp.read()

            spec = importlib.util.spec_from_file_location("mod", "mod.py")
            spec_mod = importlib.util.module_from_spec(spec)
            ep_out = importlib.metadata.version("pkg")

            html_seen = None

            class Collector(html.parser.HTMLParser):
                def handle_data(self, data):
                    global html_seen
                    html_seen = data

            Collector().feed(t_html)

            root = ET.Element("root")
            child = ET.SubElement(root, "child")
            child.text = t_xml
            found = root.find("child")
            xml_out = found.text

            diff_out = difflib.get_close_matches("a", [t_diff])[0]
            mode_out = statistics.mode([t_mode])
            addr_str = str(ipaddress.ip_address("127.0.0.1"))
            tpl_out = string.Template("hi").substitute()
            tw_out = textwrap.dedent("  hi")
            toml_out = tomllib.loads("a = 1")
        """),
    ).run()

    assert _points(result, "t_builtin") <= _points(result, "builtin_out")
    assert _points(result, "t_q") <= _points(result, "q_out")
    assert _points(result, "t_url") <= _points(result, "url_out")
    assert _points(result, "t_html") <= _points(result, "html_seen")
    assert _points(result, "t_xml") <= _points(result, "xml_out")
    assert _points(result, "t_diff") <= _points(result, "diff_out")
    assert _points(result, "t_mode") <= _points(result, "mode_out")
    assert result.points_to("spec_mod")
    assert result.points_to("ep_out")
    assert result.points_to("addr_str")
    assert result.points_to("tpl_out")
    assert result.points_to("tw_out")
    assert not result.unknown_details()
    assert not [r for r in result.incomplete_reasons() if r.get("kind") == "native_effect"]


def test_dynamic_type_new_class_weakref_finalize_copy_replace_and_http_email_packages() -> None:
    result = PointerAnalysis(
        textwrap.dedent("""
            import collections
            import copy
            import email.mime.multipart
            import email.mime.text
            import email.utils
            import http.client
            import http.cookies
            import http.server
            import types
            import weakref

            class Tag:
                pass

            t_dyn = Tag()
            t_nc = Tag()
            t_base = Tag()
            t_fin = Tag()
            t_refcb = Tag()
            t_repl = Tag()
            t_od = Tag()
            t_http = Tag()
            t_email = Tag()

            class Base:
                def hello(self):
                    return t_base

            Dyn = type("Dyn", (Base,), {"item": t_dyn, "get_item": lambda self: self.item})
            dyn_inst = Dyn()
            dyn_attr = dyn_inst.item
            dyn_method = dyn_inst.get_item()
            dyn_base = dyn_inst.hello()

            def exec_body(ns):
                ns.update({"extra": t_nc})

            NewCls = types.new_class("NewCls", (Base,), exec_body=exec_body)
            nc_out = NewCls().extra
            nc_base = NewCls().hello()

            ref_seen = None

            def on_ref(_r):
                global ref_seen
                ref_seen = t_refcb

            wr = weakref.ref(t_dyn, on_ref)
            wr_val = wr()

            fin_seen = None

            def on_finalize(val):
                global fin_seen
                fin_seen = val

            weakref.finalize(t_dyn, on_finalize, t_fin)

            class ReplHost:
                def __replace__(self, **kw):
                    return kw["val"]

            repl_out = copy.replace(ReplHost(), val=t_repl)

            od = collections.OrderedDict()
            od["k"] = t_od
            od_k, od_v = od.popitem(last=True)

            conn = http.client.HTTPConnection("example.com")
            conn.request("POST", "/api", body=t_http)
            http_body = conn.getresponse().read()
            cookie = http.cookies.SimpleCookie()
            srv = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)

            msg = email.mime.multipart.MIMEMultipart()
            part = email.mime.text.MIMEText(t_email)
            msg.attach(part)
            email_out = msg.get_payload(0).get_payload()
            formatted_addr = email.utils.formataddr(("User", "u@example.com"))
        """),
    ).run()

    assert _points(result, "t_dyn") <= _points(result, "dyn_attr")
    assert _points(result, "t_dyn") <= _points(result, "dyn_method")
    assert _points(result, "t_base") <= _points(result, "dyn_base")
    assert _points(result, "t_nc") <= _points(result, "nc_out")
    assert _points(result, "t_base") <= _points(result, "nc_base")
    assert _points(result, "t_refcb") <= _points(result, "ref_seen")
    assert _points(result, "t_dyn") <= _points(result, "wr_val")
    assert _points(result, "t_fin") <= _points(result, "fin_seen")
    assert _points(result, "t_repl") <= _points(result, "repl_out")
    assert _points(result, "t_od") <= _points(result, "od_v")
    assert _points(result, "t_http") <= _points(result, "http_body")
    assert _points(result, "t_email") <= _points(result, "email_out")
    assert result.points_to("formatted_addr")
    assert not result.unknown_details()
    assert not [r for r in result.incomplete_reasons() if r.get("kind") == "native_effect"]


def test_project_builtin_type_nonidentifier_root_eval_syntax_and_runner_stubs(
    tmp_path: Path,
) -> None:
    subproj = tmp_path / "apps" / "my-app"
    api_pkg = subproj / "api"
    api_pkg.mkdir(parents=True)
    (subproj / "__init__.py").write_text("", encoding="utf-8")
    (api_pkg / "__init__.py").write_text("", encoding="utf-8")
    (api_pkg / "routes.py").write_text(
        "class EndpointTag:\n    pass\nTAG = EndpointTag()\n",
        encoding="utf-8",
    )
    entry = subproj / "main.py"
    entry.write_text(
        textwrap.dedent("""
            import asyncio
            import inspect
            import unittest
            from api.routes import TAG

            t_str = type("abc")
            t_int = type(1)
            t_list = type([])
            t_dict = type({})
            t_none = type(None)

            def target_fn(x: int) -> int:
                return x

            sig = inspect.signature(target_fn, eval_str=True, annotation_format=None)
            lock = asyncio.Lock(loop=None)
            suite = unittest.TestSuite()
            suite.addTest(lambda _r: None)
            runner_res = unittest.TextTestRunner().run(suite)

            mod_tag = TAG
        """),
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        max_import_depth=-1,
    ).run()

    assert result.points_to("t_str")
    assert result.points_to("t_int")
    assert result.points_to("t_list")
    assert result.points_to("t_dict")
    assert any("EndpointTag()" in obj for obj in _points(result, "mod_tag"))
    assert result.points_to("sig")
    assert result.points_to("runner_res")
    assert not [d for d in result.unknown_details() if d.get("kind") == "import_not_found"]
    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]

    eval_result = PointerAnalysis(textwrap.dedent("""
            src = "01"
            val = eval(src)
        """)).run()
    reasons = eval_result.incomplete_reasons()
    assert not any(r.get("kind") == "translation_error" for r in reasons)
    assert any(r.get("kind") == "unknown_builtin" for r in reasons)

    cyclic_result = PointerAnalysis(textwrap.dedent("""
            class Cycle:
                pass

            Orig = Cycle

            class Sub(Cycle):
                pass

            Cycle = Sub
            inst = Orig()
        """)).run()
    assert cyclic_result.points_to("inst")


def test_kwargs_and_sequence_unpacking_preserve_key_precision_and_soundness() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class DefaultTag:
                pass

            class NoiseTag:
                pass

            class KeyTag:
                pass

            class ValTag:
                pass

            class ExtraTag:
                pass

            def read_kw(**kwargs):
                return kwargs.get("default")

            kw_res = read_kw(default=DefaultTag(), other=NoiseTag())
            extra = {"default": ExtraTag()}
            kw_dstar_res = read_kw(other=NoiseTag(), **extra)

            mapping = {KeyTag(): ValTag()}
            for item_k, item_v in mapping.items():
                pass

            for enum_idx, enum_item in enumerate([ValTag()], 1):
                pass

            for zip_l, zip_r in zip([KeyTag()], [ValTag()]):
                pass

            last_via_neg = next(iter(mapping.items()))[-1]
        """)).run()

    assert result.complete
    assert any("DefaultTag()" in obj for obj in _points(result, "kw_res"))
    assert not any("NoiseTag()" in obj for obj in _points(result, "kw_res"))
    assert any("ExtraTag()" in obj for obj in _points(result, "kw_dstar_res"))

    assert any("KeyTag()" in obj for obj in _points(result, "item_k"))
    assert not any("ValTag()" in obj for obj in _points(result, "item_k"))
    assert any("ValTag()" in obj for obj in _points(result, "item_v"))
    assert not any("KeyTag()" in obj for obj in _points(result, "item_v"))

    assert any("ValTag()" in obj for obj in _points(result, "enum_item"))
    assert not any("ValTag()" in obj for obj in _points(result, "enum_idx"))

    assert any("KeyTag()" in obj for obj in _points(result, "zip_l"))
    assert not any("ValTag()" in obj for obj in _points(result, "zip_l"))
    assert any("ValTag()" in obj for obj in _points(result, "zip_r"))
    assert not any("KeyTag()" in obj for obj in _points(result, "zip_r"))

    assert any("KeyTag()" in obj for obj in _points(result, "last_via_neg"))
    assert any("ValTag()" in obj for obj in _points(result, "last_via_neg"))


def test_getattr_mro_guard_fstring_dunders_and_custom_new_foreign_return() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            import functools

            class MissingAttrTag:
                pass

            class Target:
                def __repr__(self):
                    return "Target"

                def __str__(self):
                    return "Target"

                def write(self, data):
                    return data

                def flush(self):
                    return None

            class Wrapper:
                def __init__(self, inner):
                    self._inner = inner

                def flush(self):
                    return self._inner.flush()

                def __getattr__(self, name):
                    if name == "dynamic_only":
                        return MissingAttrTag()
                    return getattr(self._inner, name)

            w = Wrapper(Target())
            flushed = w.flush()
            dyn = w.dynamic_only
            formatted = f"{w}"

            class DescriptorProxy:
                def __new__(cls, func):
                    return functools.partial(func)

                def __init__(self, func, extra_required):
                    self.func = func

            def sample_fn():
                return 1

            proxy = DescriptorProxy(sample_fn)
        """)).run()

    assert result.complete
    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert any("MissingAttrTag()" in obj for obj in _points(result, "dyn"))
    assert _points(result, "formatted")


def test_stdlib_and_project_root_imports_from_top100_findings(tmp_path: Path) -> None:
    root_init = tmp_path / "__init__.py"
    core_dir = tmp_path / "core"
    core_dir.mkdir()
    (core_dir / "__init__.py").write_text("", encoding="utf-8")
    (core_dir / "mod.py").write_text(
        "class RootImportTag:\n    pass\nTAG = RootImportTag()\n",
        encoding="utf-8",
    )
    (tmp_path / "native_ext.pyx").write_text("def fast(): pass\n", encoding="utf-8")
    ns_pkg = tmp_path / "nspkg"
    ns_pkg.mkdir()
    (ns_pkg / "__init__.py").write_text(
        "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )

    root_init.write_text(
        textwrap.dedent("""
            import argparse
            import ctypes
            import importlib.machinery
            import ssl
            import sys
            from pathlib import Path
            from typing import Generic, TypeVar
            import torch.nn.utils as nn_utils
            from torch.nn.utils import weight_norm
            from torch.nn.utils.rnn import pack_padded_sequence

            from .core.mod import TAG
            import native_ext
            from nspkg.remote_sub import RemoteThing

            T = TypeVar("T")

            class Box(Generic[T]):
                pass

            box_alias = Box[int]

            parser = argparse.ArgumentParser()
            parser.add_argument("--root", type=Path, required=True)
            args = parser.parse_args()
            resolved_root = args.root.resolve()
            root_exists = args.root.exists()

            ctx = ssl.SSLContext(protocol=ssl.PROTOCOL_TLS_SERVER, verify_mode=ssl.CERT_NONE)
            loaded = importlib.machinery.SourceFileLoader("demo_mod", "demo.py").load_module()
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")

            class Entry(ctypes.Structure):
                pass

            pair_array = Entry * 2
            inst = Entry(field=1)
            ptr_t = ctypes.POINTER(ctypes.c_int)

            class DummyModule:
                pass

            weighted = weight_norm(DummyModule())
            packed = pack_padded_sequence([], [])
            rel_tag = TAG
        """),
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        root_init,
        project_path=tmp_path,
        max_import_depth=-1,
    ).run()

    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert not [d for d in result.unknown_details() if d.get("kind") == "import_not_found"]
    assert any("RootImportTag()" in obj for obj in _points(result, "rel_tag"))
    assert any("DummyModule()" in obj for obj in _points(result, "weighted"))
    assert result.points_to("resolved_root")
    assert result.points_to("packed")
    assert result.points_to("loaded")
    assert result.points_to("ctx")
    assert result.points_to("pair_array")
    assert result.points_to("inst")
    assert result.points_to("ptr_t")
    assert result.points_to("box_alias")


def test_qualified_dataclass_initvar_and_shadowed_overloads():
    result = PointerAnalysis(textwrap.dedent("""
        import dataclasses as dc
        import typing as t

        class Extra:
            pass

        class Marker:
            pass

        @dc.dataclass
        class Destination:
            name: str
            shared: t.ClassVar[int] = 1
            args: dc.InitVar[tuple[str, ...]] = ()

            def __post_init__(self, args: tuple[str, ...]):
                self.captured = args

        dest = Destination("out", args=(Extra(),))
        captured = dest.captured

        @t.overload
        def format_tag(cls): ...

        @t.overload
        def format_tag(*, angular=None): ...

        def format_tag(cls=None, *, angular=None):
            return cls if cls is not None else Marker()

        a = format_tag(Extra)
        b = format_tag(angular=True)
    """)).run()

    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert any("Extra" in obj for obj in _points(result, "a"))
    assert any("Marker" in obj for obj in _points(result, "b"))
    assert result.points_to("captured")


def test_datetime_arithmetic_and_combine_retain_timezone():
    result = PointerAnalysis(textwrap.dedent("""
        from datetime import date, datetime, time, timedelta, timezone, tzinfo, UTC
        class Zone(tzinfo): pass
        custom_zone = Zone()
        instant = datetime(2020, 1, 1, tzinfo=custom_zone)
        delta = timedelta(days=1)
        later = (instant + delta).tzinfo
        reversed_add = (delta + instant).tzinfo
        earlier = (instant - delta).tzinfo
        combined = datetime.combine(date.today(), time(tzinfo=custom_zone)).tzinfo
        extracted = instant.timetz().tzinfo
        converted = datetime.now(UTC).astimezone(custom_zone).tzinfo
        utc_alias = timezone.utc
        midnight = datetime.min.time()
    """)).run()
    zone = _points(result, "custom_zone")
    assert zone
    for name in ("later", "reversed_add", "earlier", "combined", "extracted", "converted"):
        assert zone <= _points(result, name), name
    assert _points(result, "utc_alias") == _points(result, "UTC")
    assert _points(result, "midnight")


def test_context_decorators_and_transferred_exit_callbacks():
    result = PointerAnalysis(textwrap.dedent("""
        import asyncio
        from contextlib import ExitStack, AsyncExitStack, contextmanager, asynccontextmanager, aclosing
        class Marker: pass
        marker = Marker()
        sync_seen, async_seen, closed = [], [], []
        @contextmanager
        def sync_scope():
            yield
        @asynccontextmanager
        async def async_scope():
            yield
        @sync_scope()
        def run(item):
            stack = ExitStack()
            stack.callback(sync_seen.append, item)
            stack.pop_all().close()
            return item
        class Resource:
            async def aclose(self):
                closed.append(marker)
        async def record(item):
            async_seen.append(item)
        @async_scope()
        async def work(item):
            async with aclosing(Resource()):
                stack = AsyncExitStack()
                stack.push_async_callback(record, item)
                await stack.pop_all().aclose()
            return item
        first = run(marker)
        second = asyncio.run(work(marker))
        sync_exit = sync_seen[0]
        async_exit = async_seen[0]
        cleaned = closed[0]
    """)).run()
    marker = _points(result, "marker")
    assert marker
    for name in ("first", "second", "sync_exit", "async_exit", "cleaned"):
        assert marker <= _points(result, name), name
    assert not result.unknown_details()


def test_logging_record_factory_boolean_filter_and_stream_callbacks():
    result = PointerAnalysis(textwrap.dedent("""
        import logging
        class Marker: pass
        marker = Marker()
        created, formatted, writes, flushes = [], [], [], []
        previous = logging.getLogRecordFactory()
        def factory(*args, **kwargs):
            created.append(marker)
            return previous(*args, **kwargs)
        class Sink:
            def write(self, text):
                writes.append(marker)
            def flush(self):
                flushes.append(marker)
        class Handler(logging.StreamHandler):
            def filter(self, record):
                return True
            def format(self, record):
                formatted.append(record.payload)
                return "message"
        logging.setLogRecordFactory(factory)
        logger = logging.getLogger("sample")
        logger.addHandler(Handler(Sink()))
        logger.warning("message", extra={"payload": marker})
        made = created[0]
        payload = formatted[0]
        written = writes[0]
        flushed = flushes[0]
    """)).run()
    marker = _points(result, "marker")
    assert marker
    for name in ("made", "payload", "written", "flushed"):
        assert marker <= _points(result, name)
    assert not result.unknown_details()


def test_logging_adapter_extra_reaches_filters_handler_and_formatter():
    result = PointerAnalysis(textwrap.dedent("""
        import logging
        class Marker: pass
        marker = Marker()
        handled, filtered, formatted, checked = [], [], [], []
        class Sink(logging.Handler):
            def emit(self, record):
                handled.append(record.payload)
                self.format(record)
        class Format(logging.Formatter):
            def format(self, record):
                formatted.append(record.payload)
                return "done"
        class Check(logging.Filter):
            def filter(self, record):
                filtered.append(record.payload)
                return True
        def check(record):
            checked.append(record.payload)
            return True
        class Adapter(logging.LoggerAdapter):
            def process(self, msg, kwargs):
                kwargs["extra"] = {"payload": self.extra["item"]}
                return msg, kwargs

        sink = Sink()
        sink.setFormatter(Format())
        sink.addFilter(Check())
        logging.basicConfig(handlers=[sink])
        logger = logging.getLogger("app")
        logger.addFilter(check)
        Adapter(logger, {"item": marker}).warning("test")
        emitted = handled[0]
        by_formatter = formatted[0]
        by_handler_filter = filtered[0]
        by_logger_filter = checked[0]
    """)).run()
    marker = _points(result, "marker")
    assert marker
    for name in ("emitted", "by_formatter", "by_handler_filter", "by_logger_filter"):
        assert marker <= _points(result, name)


def test_file_methods_async_generator_close_and_dict_view_update():
    result = PointerAnalysis(textwrap.dedent("""
        import asyncio

        class Payload:
            pass

        class Model:
            def __init__(self, **data):
                self.__dict__.update(data)

            def model_dump(self):
                return self.payload

        m = Model(payload=Payload())
        dumped = m.model_dump()
        dyn_payload = getattr(m, "non_constant" if True else "payload")

        class Unpacked:
            def __init__(self, **data):
                self.__dict__.update(**data)

            def inspect(self):
                return self.item

        u = Unpacked(item=Payload())
        unpacked_item = u.inspect()

        fh = open("out.log", "w")
        tty = fh.isatty()
        fd = fh.fileno()
        r_ok = fh.readable()
        w_ok = fh.writable()
        s_ok = fh.seekable()
        fh.reconfigure(encoding="utf-8")
        raw = fh.detach()

        async def agen():
            yield Payload()

        async def drive():
            g = agen()
            closed = await g.aclose()
            thrown = await g.athrow(RuntimeError("boom"))
            return closed, thrown

        loop_res = asyncio.run(drive())
    """)).run()

    assert not [d for d in result.unknown_details() if d.get("kind") == "unknown_builtin"]
    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert any("Payload()" in obj for obj in _points(result, "dumped"))
    assert any("Payload()" in obj for obj in _points(result, "dyn_payload"))
    assert any("Payload()" in obj for obj in _points(result, "unpacked_item"))
    assert result.points_to("loop_res")


def test_dunder_protocol_avoids_unbound_class_or_dict_calls_and_isolates_threads():
    result = PointerAnalysis(textwrap.dedent("""
        import threading

        class Item:
            pass

        def make_repr(cls):
            def auto_repr(self):
                return ""

            cls.__repr__ = auto_repr
            return cls

        @make_repr
        class Styled:
            def __bool__(self):
                return True

        def inspect(flag):
            x = Styled if flag else Styled()
            return str(x), repr(x), f"{x!r}", (not x)

        res_mixed = inspect(True)

        seen_zero = []
        seen_one = []

        def worker_zero():
            seen_zero.append(Item())

        def worker_one(arg):
            seen_one.append(arg)

        t0 = threading.Thread(target=worker_zero, daemon=True)
        t1 = threading.Thread(target=worker_one, args=(Item(),), daemon=True)
        t0.start()
        t1.start()
        first_zero = seen_zero[0]
        first_one = seen_one[0]
    """)).run()

    assert not [d for d in result.unknown_details() if d.get("kind") == "invalid_call"]
    assert any("Item()" in obj for obj in _points(result, "first_zero"))
    assert any("Item()" in obj for obj in _points(result, "first_one"))
    assert result.points_to("res_mixed")
