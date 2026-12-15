"""Identity flows through exception construction, propagation and inspection."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_unmatched_handler_does_not_block_exception_and_traceback(tmp_path, policy):
    (tmp_path / "lib.py").write_text(
        """
class Token: pass
token = Token()
class Reason(Exception):
    def __init__(self): self.payload = token
def inner(local, cause):
    raise ValueError(local) from cause
def outer(arg):
    try:
        inner(arg, Reason)
    except KeyError:
        pass
try:
    outer(token)
except ValueError as caught:
    saved = caught
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
from lib import saved, token
payload = saved.args[0]
reason = saved.__cause__.payload
outer_arg = saved.__traceback__.tb_next.tb_frame.f_locals["arg"]
inner_arg = saved.__traceback__.tb_next.tb_next.tb_frame.f_locals["local"]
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
    token = result.points_to("token")
    assert token
    for name in ("payload", "reason", "outer_arg", "inner_arg"):
        assert token <= result.points_to(name), name


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_builtin_exception_fields_and_bound_super_arguments(policy):
    result = PointerAnalysis(
        """
class Token(str): pass
token = Token("file")
class Custom(AttributeError):
    def __init__(self):
        super().__init__(obj=token)
class End(StopIteration):
    def __init__(self):
        super().__init__(*(token,))
custom = Custom().obj
end = End().value
kwargs = {"name": token}
name = ImportError(**kwargs.copy()).name
filename = IsADirectoryError(1, "message", token).filename
detail = SyntaxError("bad", ("file", 1, 1, token)).text
message = ExceptionGroup(token, [ValueError()]).message
code = SystemExit(1, token).code[1]
""",
        worklist_policy=policy,
    ).run()
    token = result.points_to("token")
    assert token and result.fixpoint_complete
    for name in ("custom", "end", "name", "filename", "detail", "message", "code"):
        assert token <= result.points_to(name), name


def test_exc_info_type_traceback_and_exception_notes():
    result = PointerAnalysis("""
import sys
class Token(str): pass
token = Token("text")
def fail(local):
    raise ValueError(local)
try:
    fail(token)
except ValueError:
    cls, error, trace = sys.exc_info()
    rebuilt = cls(token).args[0]
    error.add_note(token)
    noted = error.__notes__[0]
    same = error.with_traceback(trace)
    local_value = same.__traceback__.tb_next.tb_frame.f_locals["local"]
""").run()
    token = result.points_to("token")
    assert token and result.fixpoint_complete
    for name in ("rebuilt", "noted", "local_value"):
        assert token <= result.points_to(name), name


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_exit_sees_exception_triple_and_checks_suppression(asynchronous, policy):
    prefix, suffix = ("async ", "a") if asynchronous else ("", "")
    run = "import asyncio\nasyncio.run(run(marker))" if asynchronous else "run(marker)"
    result = PointerAnalysis(
        f"""
bool = None
type = None
class Marker: pass
marker = Marker()
class Error(Exception): pass
class Suppress:
    def __bool__(self):
        manager.checked = marker
        return True
class Manager:
    {prefix}def __{suffix}enter__(self):
        return self
    {prefix}def __{suffix}exit__(self, typ, value, tb):
        self.rebuilt = typ(marker)
        self.error = value
        self.trace = tb
        return Suppress()
manager = Manager()
def fail(arg):
    raise Error(arg)
{prefix}def run(local):
    {prefix}with manager:
        fail(local)
{run}
rebuilt = manager.rebuilt.args[0]
payload = manager.error.args[0]
saved = manager.trace.tb_frame.f_locals["local"]
checked = manager.checked
""",
        worklist_policy=policy,
    ).run()
    assert result.fixpoint_complete
    marker = result.points_to("marker")
    for name in ("rebuilt", "payload", "saved", "checked"):
        assert marker and marker <= result.points_to(name), name


def test_normal_exit_none_arguments_and_type_only_lookup():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
class Manager:
    def __enter__(self): return marker
    def __exit__(self, typ, value, tb): self.triple = (typ, value, tb)
manager = Manager()
manager.__enter__ = lambda: manager
with manager as entered: pass
explicit = manager.__enter__()
a, b, c = manager.triple
""").run()
    assert result.points_to("marker") and result.points_to("marker") == result.points_to("entered")
    assert result.points_to("manager") <= result.points_to("explicit")
    for name in ("a", "b", "c"):
        assert any("<const:None:" in item for item in result.points_to(name)), name
