# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT
"""Soundness, isolation, precision, and performance tests for SCC modular summaries."""

from __future__ import annotations

import pytest

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.module_analysis import (
    compute_module_sccs,
)
from pyflow.checker.capability import DefensiveCapabilityAnalysis


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
def test_sibling_modules_share_replaced_attribute_dict(tmp_path, order):
    (tmp_path / "shared.py").write_text(
        "def fn(): pass\nclass C: pass\nobj = C()\n"
        "a = {}\nb = {}\nfn.__dict__ = a\nobj.__dict__ = b\n",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        "from shared import fn, obj, a, b\nmarker = object()\n"
        "fn.x = marker\nobj.x = marker\na['y'] = marker\nb['y'] = marker\n",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text(
        "from shared import fn, obj, a, b\n" "p = a['x']\nq = b['x']\nr = fn.y\ns = obj.y\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        f"import {order}\nfrom reader import p,q,r,s\nfrom writer import marker\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, modular_summaries=True
    ).run()
    marker = result.points_to("marker")
    assert marker and result.fixpoint_complete
    for name in "pqrs":
        assert marker <= result.points_to(name), name


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_sibling_summaries_rebind_runtime_defaults(tmp_path, order, policy):
    (tmp_path / "shared.py").write_text(
        """
class Marker: pass
def required(x): return x
def keyword(*, y): return y
def optional(x=None): return x
class Box:
    def __init__(self, x): self.x = x
class Factory:
    def __new__(cls, x): return x
""",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        """
from shared import Marker, required, keyword, optional, Box, Factory
marker = Marker()
required.__defaults__ = (marker,)
keyword.__kwdefaults__ = {"y": marker}
optional.__defaults__ = (marker,)
Box.__init__.__defaults__ = (marker,)
Factory.__new__.__defaults__ = (marker,)
""",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text(
        """
from shared import required, keyword, optional, Box, Factory
a = required()
b = keyword()
c = optional()
d = Box().x
e = Factory()
def bad(x): return x
bad()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        f"import {order}\nfrom reader import a,b,c,d,e\nfrom writer import marker\n",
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
    marker = result.points_to("marker")
    assert marker
    for name in "abcde":
        assert marker <= result.points_to(name), name
    assert {d["context"] for d in result.unknown_details() if d["kind"] == "invalid_call"} == {
        "reader.bad"
    }


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_sibling_summaries_reconnect_dynamic_reads_and_late_methods(tmp_path, order, policy):
    (tmp_path / "shared.py").write_text(
        """
class Box: pass
class Initial: pass
box = Box()
initial = Initial()
box.field = initial
""",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        """
from shared import Box, box
class Later: pass
later = Later()
box.added = later
Box.shared_value = later
def read(self):
    return self.added
Box.read = read
Box.__call__ = read
""",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text(
        """
from shared import Box, box
dynamic = getattr(box, input())
namespace = vars(box)[input()]
class_dynamic = getattr(Box, input())
inherited = box.shared_value
called = box.read()
implicit = box()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        f"""
import {order}
from shared import initial, box
from writer import later
from reader import dynamic, namespace, class_dynamic, inherited, called, implicit
in_entry = getattr(box, input())
""",
        encoding="utf-8",
    )
    for modular in (True, False):
        result = PointerAnalysis.from_project(
            entry,
            project_path=tmp_path,
            max_import_depth=-1,
            modular_summaries=modular,
            worklist_policy=policy,
        ).run()
        initial, later = result.points_to("initial"), result.points_to("later")
        assert initial and later and initial.isdisjoint(later)
        for name in ("dynamic", "namespace", "in_entry"):
            assert initial | later <= result.points_to(name), (modular, name)
        for name in ("class_dynamic", "inherited", "called", "implicit"):
            assert later <= result.points_to(name), (modular, name)
        assert result.complete and not result.unknown_details()


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_summary_reconnects_implicit_protocols_and_mapping_keys(tmp_path, order, policy):
    (tmp_path / "shared.py").write_text(
        """
class Parent: pass
class State: pass
state = State()
settings = {}
""",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        """
from shared import Parent, State, state, settings
class Child(Parent): pass
class Marker: pass
marker = Marker()
class Awaitable:
    def __await__(self):
        if False:
            yield
        return marker
state.pending = Awaitable()
State.field = marker
settings["value"] = marker
""",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text(
        """
import asyncio
from shared import Parent, State, state, settings
async def consume():
    return await state.pending
def collect(**kwargs):
    return kwargs["value"]
received = consume()
awaited = asyncio.run(received)
forwarded = collect(**settings)
copied = {}
copied.update(settings)
updated = copied["value"]
via_class = vars(State)["field"]
child_type = Parent.__subclasses__()[0]
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        f"""
import {order}
from writer import marker, Child
from reader import awaited, forwarded, updated, via_class, child_type
""",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, worklist_policy=policy, max_import_depth=-1
    ).run()
    marker = result.points_to("marker")
    assert marker and result.fixpoint_complete
    for name in ("awaited", "forwarded", "updated", "via_class"):
        assert marker <= result.points_to(name), name
    assert result.alias_status("child_type", "Child") is AliasStatus.ALIASES


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_summary_class_reassignment_updates_existing_method_and_property_reads(tmp_path, policy):
    (tmp_path / "shared.py").write_text(
        """
class Previous: pass
class Marker: pass
marker = Marker()
class Current:
    def __call__(self): return marker
    def method(self): return marker
    @property
    def prop(self): return marker
obj = Previous()
""",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        "from shared import obj, Current\nobj.__class__ = Current\n", encoding="utf-8"
    )
    (tmp_path / "reader.py").write_text(
        "from shared import obj\ncalled = obj()\nbound = obj.method()\nprop_value = obj.prop\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        "import writer, reader\nfrom shared import marker\n"
        "from reader import called, bound, prop_value\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, worklist_policy=policy
    ).run()
    marker = result.points_to("marker")
    assert marker
    for name in ("called", "bound", "prop_value"):
        assert marker <= result.points_to(name)
    assert not result.unknown_details()


@pytest.mark.parametrize("lazy", [True, False])
def test_star_import_follows_export_list_extended_by_sibling(tmp_path, lazy):
    (tmp_path / "shared.py").write_text(
        "class Marker: pass\n_token = Marker()\n__all__ = []\n", encoding="utf-8"
    )
    (tmp_path / "writer.py").write_text(
        "import shared\nshared.__all__.append('_token')\n", encoding="utf-8"
    )
    (tmp_path / "reader.py").write_text("from shared import *\nalias = _token\n", encoding="utf-8")
    entry = tmp_path / "entry.py"
    entry.write_text(
        "import writer, reader, shared\nsource = shared._token\nout = reader.alias\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, lazy_ir_construction=lazy
    ).run()
    assert result.alias_status("source", "out") is AliasStatus.ALIASES


@pytest.mark.parametrize("modular", [True, False])
def test_module_namespace_round_trips_across_imports(tmp_path, modular):
    (tmp_path / "shared.py").write_text(
        "class Original: pass\noriginal = Original()\nexported = globals()\n", encoding="utf-8"
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
import shared
class Marker: pass
marker = Marker()
namespace = shared.__dict__
view = vars(shared)
exported = shared.exported
namespace["first"] = marker
view["second"] = marker
shared.third = marker
exported["fourth"] = marker
first = shared.first
second = shared.second
third = view["third"]
fourth = shared.fourth
original = shared.original
precise = view["original"]
dynamic = getattr(shared, input())
""",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, modular_summaries=modular
    ).run()
    assert result.points_to("namespace") == result.points_to("view") == result.points_to("exported")
    marker = result.points_to("marker")
    assert marker
    for name in ("first", "second", "third", "fourth", "dynamic"):
        assert marker <= result.points_to(name)
    assert result.points_to("original") == result.points_to("precise")
    assert result.points_to("precise").isdisjoint(marker)


def test_dynamic_module_writes_reach_global_loads(tmp_path):
    (tmp_path / "shared.py").write_text("def read(): return injected\n", encoding="utf-8")
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
import shared
class Marker: pass
marker = Marker()
setattr(shared, input(), marker)
in_function = shared.read()
named = shared.injected
globals()[input()] = marker
direct = added
""",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()
    for name in ("in_function", "named", "direct"):
        assert result.alias_status(name, "marker") is AliasStatus.ALIASES


def test_unresolved_summary_call_still_reported_at_entry_fixpoint(tmp_path):
    (tmp_path / "dependency.py").write_text("value = missing()\n", encoding="utf-8")
    entry = tmp_path / "entry.py"
    entry.write_text("from dependency import value\n", encoding="utf-8")
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()
    assert not result.points_to_query("value").complete
    assert any(reason["kind"] == "callee_empty" for reason in result.unknown_details())


def test_budget_exhaustion_covers_possible_writes_to_shared_imports(tmp_path):
    (tmp_path / "shared.py").write_text(
        """
class Box: pass
box = Box()
marker = Box()
box.value = 0
""",
        encoding="utf-8",
    )
    (tmp_path / "heavy.py").write_text(
        "import shared\n"
        + "".join(f"item{i} = object()\n" for i in range(200))
        + "shared.box.value = shared.marker\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
import heavy, shared
result = shared.box.value
marker = shared.marker
unrelated = []
""",
        encoding="utf-8",
    )
    partial = PointerAnalysis.from_project(
        entry, project_path=tmp_path, summary_max_iterations=200
    ).run()
    assert partial.fixpoint_complete
    assert partial.points_to_query("unrelated").complete
    assert any(r["kind"] == "solver_budget" for r in partial.points_to_query("result").reasons)
    assert partial.alias_status("result", "marker") is AliasStatus.UNKNOWN
    complete = PointerAnalysis.from_project(
        entry, project_path=tmp_path, summary_max_iterations=5000
    ).run()
    assert complete.complete
    assert complete.alias_status("result", "marker") is AliasStatus.ALIASES


def test_cross_module_summary_hydrates_classes_closures_fields_and_containers(tmp_path) -> None:
    (tmp_path / "base_mod.py").write_text(
        """
class Base:
    tag = "base"
    def who(self):
        return self

REGISTRY = []

def make_getter(val):
    def get():
        return val
    return get
""",
        encoding="utf-8",
    )
    (tmp_path / "mid_mod.py").write_text(
        """
import base_mod

class Mid(base_mod.Base):
    extra = object()

class SecretToken:
    pass

secret = SecretToken()
getter = base_mod.make_getter(secret)
base_mod.REGISTRY.append(Mid())
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import base_mod
import mid_mod

class App(mid_mod.Mid):
    pass

app = App()
self_ref = app.who()
captured = mid_mod.getter()
reg_elem = base_mod.REGISTRY[0]
tag_val = app.tag
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, modular_summaries=False
    ).run()

    assert modular.complete is True
    assert monolithic.complete is True
    for name in ("self_ref", "captured", "reg_elem", "tag_val"):
        assert modular.points_to(name) == monolithic.points_to(name)
        assert modular.points_to(name)
    assert any("SecretToken" in obj for obj in modular.points_to("captured"))
    assert any("Mid" in obj for obj in modular.points_to("reg_elem"))


def test_cyclic_import_scc_solves_together_and_hydrates_both(tmp_path) -> None:
    (tmp_path / "cyc_a.py").write_text(
        """
import cyc_b

class Alpha:
    pass

def from_a():
    return Alpha()

def cross_from_a():
    return cyc_b.from_b()
""",
        encoding="utf-8",
    )
    (tmp_path / "cyc_b.py").write_text(
        """
import cyc_a

class Beta:
    pass

def from_b():
    return Beta()

def cross_from_b():
    return cyc_a.from_a()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import cyc_a
import cyc_b

r_alpha = cyc_b.cross_from_b()
r_beta = cyc_a.cross_from_a()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, modular_summaries=True
    ).run()

    assert result.complete is True
    assert any("Alpha" in obj for obj in result.points_to("r_alpha"))
    assert any("Beta" in obj for obj in result.points_to("r_beta"))
    assert result.alias_status("r_alpha", "r_beta") is AliasStatus.DOES_NOT_ALIAS

    sccs, mod_to_scc = compute_module_sccs(result.state.scope_manager.module_graph)
    mod_a = result.state.scope_manager.get_module("cyc_a")
    mod_b = result.state.scope_manager.get_module("cyc_b")
    mod_main = result.state.scope_manager.get_module("__main__") or next(
        m for m in result.state.scope_manager.module_graph.nodes if m not in (mod_a, mod_b)
    )
    assert mod_to_scc[mod_a] == mod_to_scc[mod_b]
    assert len(sccs[mod_to_scc[mod_a]]) == 2
    assert mod_to_scc[mod_a] < mod_to_scc[mod_main]


def test_dependency_budget_exhaustion_is_isolated_to_dependents(tmp_path) -> None:
    lines = ["class Heavy:\n    pass\n", "class Out:\n    pass\n"]
    for i in range(40):
        lines.append(f"def step_{i}(v):\n    return Heavy()\n")
    lines.append("exported_val = step_0(Out())\n")
    (tmp_path / "heavy_dep.py").write_text("".join(lines), encoding="utf-8")

    entry = tmp_path / "main.py"
    entry.write_text(
        """
import heavy_dep

class LocalOnly:
    pass

imported_val = heavy_dep.exported_val
local_only = LocalOnly()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        max_iterations=5000,
        summary_max_iterations=8,
        modular_summaries=True,
    ).run()

    # Entry completes its own fixpoint, while overall completeness reflects the
    # truncated dependency SCC and scopes budget incompleteness cleanly.
    assert result.fixpoint_complete is True
    assert result.complete is False

    imported_q = result.points_to_query("imported_val")
    assert imported_q.complete is False
    assert any(reason.get("kind") == "solver_budget" for reason in imported_q.reasons)

    local_q = result.points_to_query("local_only")
    assert local_q.complete is True
    assert result.points_to("local_only")


def test_unreached_nested_import_is_not_solved_or_tainted(tmp_path) -> None:
    (tmp_path / "heavy_unused.py").write_text(
        "".join(f"x_{i} = object()\n" for i in range(30)),
        encoding="utf-8",
    )
    (tmp_path / "child.py").write_text(
        """
def safe():
    return "ok"

def load_later():
    import heavy_unused
    return heavy_unused.x_0
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import child

res = child.safe()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        summary_max_iterations=30,
        modular_summaries=True,
    ).run()

    assert result.complete is True
    unused_mod = result.state.scope_manager.get_module("heavy_unused")
    if unused_mod is not None:
        assert unused_mod.get_filename() not in {
            m.scope.module.stmt.get_filename()
            for m in result.state._env
            if hasattr(m, "scope")
            and getattr(getattr(m, "scope", None), "module", None) is not None
            and hasattr(getattr(getattr(m, "scope", None), "module", None), "stmt")
            and hasattr(m.scope.module.stmt, "get_filename")
        }


@pytest.mark.parametrize("ssa", [True, False])
def test_closed_helpers_preserve_bindings_and_parameter_cycles(tmp_path, ssa):
    (tmp_path / "helpers.py").write_text(
        """
def plain(argument):
    return argument
def copied(parameter):
    local = parameter
    return local
def cycle(value):
    temp = value
    value = temp
    return value
def unused(unused_arg):
    local_const = 42
    return local_const
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
from helpers import plain, copied, cycle, unused
class Marker: pass
marker = Marker()
argument = []
parameter = []
local = []
plain(marker)
copied(marker)
result = cycle(marker)
constant = unused(marker)
""",
        encoding="utf-8",
    )
    for modular in (True, False):
        result = PointerAnalysis.from_project(
            entry,
            project_path=tmp_path,
            max_import_depth=-1,
            modular_summaries=modular,
            flow_sensitive_ssa=ssa,
        ).run()
        for name in ("argument", "parameter", "local", "result", "unused_arg"):
            assert result.alias_status("marker", name) is AliasStatus.ALIASES, name
        assert result.alias_status("local_const", "constant") is AliasStatus.ALIASES


def test_closed_pure_helpers_preserve_context_sensitivity_and_reduce_work(tmp_path) -> None:
    (tmp_path / "helpers.py").write_text(
        """
def passthrough(x):
    return x

def tag_const():
    return "pure-tag"

class Box:
    def identity(self):
        return self
""",
        encoding="utf-8",
    )
    calls = "\n".join(
        [
            "first = helpers.passthrough(Alpha())",
            "second = helpers.passthrough(Beta())",
            "box1 = helpers.Box()",
            "box2 = helpers.Box()",
            "b_left = box1.identity()",
            "b_right = box2.identity()",
            "cval = helpers.tag_const()",
        ]
        + [f"extra_{i} = helpers.passthrough(Alpha())" for i in range(25)]
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        f"""
import helpers

class Alpha:
    pass

class Beta:
    pass

{calls}
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=False
    ).run()

    assert modular.complete is True
    assert monolithic.complete is True
    assert modular.points_to("first") == monolithic.points_to("first")
    assert modular.points_to("second") == monolithic.points_to("second")
    assert modular.points_to("b_left") == monolithic.points_to("b_left")
    assert modular.points_to("b_right") == monolithic.points_to("b_right")
    assert modular.points_to("cval") == monolithic.points_to("cval")
    assert modular.alias_status("first", "second") is AliasStatus.DOES_NOT_ALIAS
    assert modular.alias_status("b_left", "b_right") is AliasStatus.DOES_NOT_ALIAS
    assert modular.statistics()["iterations"] < monolithic.statistics()["iterations"]


def test_non_closed_allocator_keeps_distinct_call_contexts(tmp_path) -> None:
    (tmp_path / "alloc_mod.py").write_text(
        """
class Token:
    pass

def allocate():
    return Token()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import alloc_mod

t1 = alloc_mod.allocate()
t2 = alloc_mod.allocate()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True
    ).run()

    assert result.complete is True
    assert result.alias_status("t1", "t2") is AliasStatus.DOES_NOT_ALIAS


def test_modular_diamond_equivalence_and_schedule_independence(tmp_path) -> None:
    (tmp_path / "leaf.py").write_text(
        """
import os

class Shared:
    def __init__(self, v):
        self.v = v

def run_cmd(cmd):
    return os.system(cmd)
""",
        encoding="utf-8",
    )
    (tmp_path / "left.py").write_text(
        """
import leaf

def make_left(x):
    return leaf.Shared(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "right.py").write_text(
        """
import leaf

def make_right(y):
    return leaf.Shared(y)
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import left
import right
import leaf

class LVal:
    pass

class RVal:
    pass

l_obj = left.make_left(LVal())
r_obj = right.make_right(RVal())
l_field = l_obj.v
r_field = r_obj.v
""",
        encoding="utf-8",
    )

    mono = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=False
    ).run()
    fifo = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True, worklist_policy="fifo"
    ).run()
    lifo = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True, worklist_policy="lifo"
    ).run()
    rand = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        k=1,
        modular_summaries=True,
        worklist_policy="random",
        worklist_seed=7,
    ).run()

    for res in (fifo, lifo, rand):
        assert res.complete is True
        for name in ("l_obj", "r_obj", "l_field", "r_field"):
            assert res.points_to(name) == mono.points_to(name)
        assert res.alias_status("l_field", "r_field") is AliasStatus.DOES_NOT_ALIAS


def test_capability_findings_preserved_across_summarized_modules(tmp_path) -> None:
    (tmp_path / "runner.py").write_text(
        """
import subprocess

def exec_tool(cmd):
    dead = subprocess.run
    dead = safe_noop
    return subprocess.Popen(cmd)

def safe_noop(cmd):
    return None
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import runner

out = runner.exec_tool("echo hi")
""",
        encoding="utf-8",
    )

    cap_mod = DefensiveCapabilityAnalysis().analyze_project(entry, project_path=tmp_path)
    assert any(
        f.capability == "process.execute" and "Popen" in (f.access_path or "")
        for f in cap_mod.findings
    )
    assert all("subprocess.run" not in (f.access_path or "") for f in cap_mod.findings)


def test_rehydrated_dependency_inside_later_dynamic_scc_does_not_recurse(tmp_path) -> None:
    (tmp_path / "common.py").write_text(
        """
class Shared:
    pass
VAL = Shared()
""",
        encoding="utf-8",
    )
    (tmp_path / "mid.py").write_text(
        """
import common

def make():
    return common.VAL
""",
        encoding="utf-8",
    )
    (tmp_path / "late_dyn.py").write_text(
        """
def load_both():
    import importlib
    common = importlib.import_module("common")
    return common.VAL
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import mid
import late_dyn

x = mid.make()
y = late_dyn.load_both()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(entry, project_path=tmp_path, k=1).run()
    assert result.complete is True
    assert result.points_to("x")
    assert result.points_to("x") == result.points_to("y")


def test_split_scc_trigger_hydrates_subsequent_modules_in_same_scc(tmp_path) -> None:
    (tmp_path / "scc_a.py").write_text(
        """
class Base:
    def run(self):
        return "base"

def lazy_use_b():
    import scc_b
    return scc_b.make()
""",
        encoding="utf-8",
    )
    (tmp_path / "scc_b.py").write_text(
        """
from scc_a import Base

class Token:
    pass

def make():
    return Token()

def wrap(base_cls):
    return Base()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import scc_a
import scc_b

made = scc_b.make()
wrapped = scc_b.wrap(scc_a.Base)
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=False
    ).run()

    assert modular.complete is True
    assert monolithic.complete is True
    assert modular.points_to("made") == monolithic.points_to("made")
    assert modular.points_to("wrapped") == monolithic.points_to("wrapped")
    assert any("Token" in obj for obj in modular.points_to("made"))
    assert any("Base" in obj for obj in modular.points_to("wrapped"))


@pytest.mark.parametrize("policy", ["0-cfa", "1-cfa"])
def test_shared_callee_same_context_preserves_caller_callbacks_across_sccs(
    tmp_path, policy: str
) -> None:
    (tmp_path / "framework.py").write_text(
        """
class Command:
    def __init__(self, cb=None):
        self.cb = cb

    def run(self):
        return self.cb()

def command():
    def decorator(fn):
        return Command(cb=fn)
    return decorator
""",
        encoding="utf-8",
    )
    (tmp_path / "plugin.py").write_text(
        """
from framework import command

@command()
def lib_cmd():
    return "lib"
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import plugin
from framework import command

@command()
def user_cmd():
    return "user"

out_user = user_cmd.run()
out_lib = plugin.lib_cmd.run()
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, context_policy=policy, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, context_policy=policy, modular_summaries=False
    ).run()

    mod_callees = {callee for _, callee in modular.call_edges()}
    mono_callees = {callee for _, callee in monolithic.call_edges()}
    assert any("user_cmd" in c for c in mono_callees)
    assert any("user_cmd" in c for c in mod_callees)
    assert any("lib_cmd" in c for c in mod_callees)
    assert modular.points_to("out_user") == monolithic.points_to("out_user")
    assert modular.points_to("out_lib") == monolithic.points_to("out_lib")


def test_diamond_shared_field_mutation_flows_to_later_hydrated_reader(tmp_path) -> None:
    (tmp_path / "shared_box.py").write_text(
        """
class Holder:
    item = None
""",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        """
import shared_box

class Tag:
    def ping(self):
        return "pong"

shared_box.Holder.item = Tag()
""",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text(
        """
import shared_box

exported = shared_box.Holder.item
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import writer
import reader

res = reader.exported.ping()
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=False
    ).run()

    assert modular.points_to("res") == monolithic.points_to("res")
    assert any("ping" in callee for _, callee in modular.call_edges())


def test_modular_monolithic_parity_across_async_decorators_and_builtins(tmp_path) -> None:
    (tmp_path / "proto_lib.py").write_text(
        """
import dataclasses
import functools

@dataclasses.dataclass
class Envelope:
    value: object

@functools.lru_cache
def pass_through(item):
    return item

class CustomExc(Exception):
    def __init__(self, data):
        self.data = data

class DunderNum:
    def __init__(self, val):
        self.val = val
    def __abs__(self):
        return self.val
    def __round__(self, ndigits=None):
        return self.val

async def compute(x):
    if object():
        raise CustomExc(x)
    return pass_through(Envelope(x)).value
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import asyncio
import proto_lib

class Alpha:
    pass

class Beta:
    pass

a = Alpha()
b = Beta()
d_abs = abs(proto_lib.DunderNum(a))
d_round = round(proto_lib.DunderNum(b))

async def drive():
    g = await asyncio.gather(proto_lib.compute(a), proto_lib.compute(b))
    return g[0]

exc_payload = None
try:
    out = asyncio.run(drive())
except proto_lib.CustomExc as err:
    exc_payload = err.data
""",
        encoding="utf-8",
    )

    modular = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=True
    ).run()
    monolithic = PointerAnalysis.from_project(
        entry, project_path=tmp_path, k=1, modular_summaries=False
    ).run()

    assert modular.fixpoint_complete is True
    assert monolithic.fixpoint_complete is True
    assert modular.complete == monolithic.complete
    assert modular.points_to("a") <= modular.points_to("d_abs")
    assert modular.points_to("b") <= modular.points_to("d_round")
    assert modular.points_to("a") <= modular.points_to("exc_payload")
    assert modular.points_to("b") <= modular.points_to("exc_payload")
    for var_name in ("d_abs", "d_round", "out", "exc_payload"):
        assert modular.points_to(var_name) == monolithic.points_to(var_name)


def test_multimodule_schedule_and_modular_parity_with_cycles_and_closures(tmp_path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "leaf.py").write_text(
        """
class Box:
    def __init__(self, item):
        self.item = item

def make_closure(seed):
    captured = Box(seed)
    def reader():
        return captured.item
    return reader
""",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "ring_a.py").write_text(
        """
import pkg.ring_b as ring_b
from .leaf import make_closure

def bounce(x, depth=0):
    if depth:
        return make_closure(x)()
    return ring_b.bounce_back(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "ring_b.py").write_text(
        """
import pkg.ring_a as ring_a

def bounce_back(y):
    def gen():
        yield ring_a.bounce(y, depth=1)
    return next(gen())
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
from pkg.ring_a import bounce

class TokenA:
    pass

class TokenB:
    pass

a = TokenA()
b = TokenB()
out_a = bounce(a)
out_b = bounce(b)
""",
        encoding="utf-8",
    )

    runs = [
        PointerAnalysis.from_project(
            entry,
            project_path=tmp_path,
            k=1,
            modular_summaries=mod_flag,
            worklist_policy=policy,
            worklist_seed=seed,
        ).run()
        for mod_flag in (True, False)
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 7))
    ]
    baseline = runs[0]
    assert baseline.fixpoint_complete is True
    assert baseline.complete is True
    assert baseline.points_to("a") <= baseline.points_to("out_a")
    assert baseline.points_to("b") <= baseline.points_to("out_b")
    for other in runs[1:]:
        assert other.fixpoint_complete is True
        assert other.complete is True
        assert other.points_to("out_a") == baseline.points_to("out_a")
        assert other.points_to("out_b") == baseline.points_to("out_b")
