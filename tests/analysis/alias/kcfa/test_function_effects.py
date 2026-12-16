"""Behavioral tests for context-sensitive function effects."""

import json

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.alias.kcfa.clients import check_effect_contracts
from pyflow.analysis.alias.kcfa.statistics import effect_statistics


def summary(source, name, **options):
    result = PointerAnalysis(source, **options).run()
    (effect,) = DerivedFacts(result).functions.for_function("__main__." + name)
    return effect


def test_fresh_copy_can_mutate_nested_input():
    src = """
def normalize(config):
    local = config.copy()
    local["options"].sort()
    return local

config = {"options": [2, 1]}
result = normalize(config)
"""
    namespace = {}
    exec(src, namespace)
    assert namespace["result"] is not namespace["config"]
    assert namespace["result"]["options"] is namespace["config"]["options"]
    assert namespace["config"]["options"] == [1, 2]

    s = summary(src, "normalize")
    assert s.complete and s.returns_fresh and s.shares_input
    assert not s.return_aliases
    assert s.modified_arguments == ("config",)
    assert s.modified_globals == ()
    assert "argument:config['options']" in s.reads
    assert s.writes == ("argument:config['options']",)
    assert s.side_effect_free is False
    (write,) = [e for e in s.effects if e.write]
    assert (write.operation, write.line) == ("sort", 4)


def test_method_initialization_and_local_mutation_are_relative_to_caller():
    source = """
class Box:
    def __init__(self):
        self.values = []
    def add(self, element):
        self.values.append(element)
        return self.values

def create():
    b = Box()
    b.add(1)
    return b

created = create()
"""
    report = DerivedFacts(PointerAnalysis(source).run()).functions
    (add,) = report.for_function("__main__.Box.add")
    assert add.modifies_receiver and not add.modified_arguments
    assert add.return_aliases == ("receiver:self.values",)
    assert add.returns_fresh is False and add.shares_input
    (create,) = report.for_function("__main__.create")
    assert create.side_effect_free and create.returns_fresh and not create.shares_input
    assert all(e.kind == "local" for e in create.effects if e.write)


def test_rebinding_global_and_transitive_mutation():
    s = summary(
        """
state = []
version = 0
def push(items):
    items.append(1)
def update():
    global version
    version = 2
    push(state)
update()
""",
        "update",
    )
    assert s.modified_globals == ("__main__.state", "__main__.version")
    assert {e.operation for e in s.effects if e.write} == {"append", "rebind"}
    assert any(e.scope == "__main__.push" and e.write for e in s.effects)


def test_closure_effects_are_relative_to_the_owning_function():
    report = DerivedFacts(PointerAnalysis("""
def outer():
    items = []
    def inner():
        nonlocal items
        items.append(1)
        items = []
    inner()
outer()
""").run()).functions
    (inner,) = report.for_function("__main__.outer.inner")
    (outer,) = report.for_function("__main__.outer")
    assert "capture:__main__.outer.items" in inner.writes
    assert not inner.readonly
    assert outer.side_effect_free


def test_callee_context_separates_argument_modifications():
    src = """
def pick(x):
    return x
def run(a, b):
    x = pick(a)
    y = pick(b)
    x.clear()
    return y
result = run([], [])
"""
    base = PointerAnalysis(src, k=0).run()
    candidate = PointerAnalysis(src, k=1).run()
    a = DerivedFacts(base).functions
    facts = DerivedFacts(candidate)
    b = facts.functions
    assert a.for_function("__main__.run")[0].modified_arguments == ("a", "b")
    (s,) = b.for_function("__main__.run")
    assert s.modified_arguments == ("a",)
    assert s.return_aliases == ("argument:b",)
    assert len(b.for_function("__main__.pick")) == 2
    assert json.loads(json.dumps(effect_statistics(facts)))["contexts"] == 3
    assert facts.functions is b


def test_contracts_io_and_local_writes():
    facts = DerivedFacts(PointerAnalysis("""
def pure(fn): return fn
def readonly(fn): return fn

@pure
def log(x):
    print(x)
@readonly
def update(x):
    x["counter"] = 1
@pure
def build():
    local = []
    local.append(42)
    return local
log(1)
update({})
output = build()
""").run())
    report = facts.functions
    checks = {check.function: check for check in check_effect_contracts(facts)}
    (log,) = report.for_function("__main__.log")
    assert log.readonly and not log.side_effect_free
    assert checks[log.function].contract == "pure"
    assert checks[log.function].status == "may_violate"
    assert "external:print" in log.writes
    (update,) = report.for_function("__main__.update")
    assert checks[update.function].contract == "readonly"
    assert checks[update.function].status == "may_violate"
    assert "argument:x['counter']" in update.writes
    (build,) = report.for_function("__main__.build")
    assert build.side_effect_free and checks[build.function].status == "no_match"
    assert "violations" not in report.to_dict()
    assert effect_statistics(facts)["no_writes"] < effect_statistics(facts)["side_effect_free"]


def test_partial_results_preserve_evidence_without_certifying_purity():
    src = """
def f(x):
    missing(x)
    return x
f([])
"""
    s = summary(src, "f")
    assert s.side_effect_free is None and s.readonly is None
    assert s.unknown and s.returns_fresh is None
    s = summary(src.replace("missing(x)", "x.clear()\n    missing(x)"), "f")
    assert not s.complete and s.side_effect_free is False
    assert s.modified_arguments == ("x",)


@pytest.mark.parametrize("modular", [True, False])
def test_cross_module_helper_and_recursion(tmp_path, modular):
    (tmp_path / "helper.py").write_text("""def push(xs, n):
    if n:
        push(xs, n-1)
    xs.append(n)
""")
    entry = tmp_path / "main.py"
    entry.write_text("""from helper import push
def wrapper(a):
    push(a, 2)
wrapper([])
""")
    result = PointerAnalysis.from_project(entry, modular_summaries=modular).run()
    (wrapper,) = DerivedFacts(result).functions.for_function("main.wrapper")
    assert wrapper.modified_arguments == ("a",)
    assert any(e.write and e.scope == "helper.push" for e in wrapper.effects)


def test_callers_observe_writes_to_a_retained_default():
    result = PointerAnalysis("""
def collect(items=[]):
    items.append(1)
def shared():
    collect()
def private():
    collect([])
shared()
private()
""").run()
    report = DerivedFacts(result).functions
    (shared,) = report.for_function("__main__.shared")
    (private,) = report.for_function("__main__.private")
    assert shared.writes == ("default:__main__.collect.items",)
    assert shared.side_effect_free is False
    assert private.side_effect_free is True


def test_local_reassignment_and_empty_body():
    report = DerivedFacts(PointerAnalysis("""
def noop():
    pass
def build(items):
    items = []
    items.append(1)
    noop()
    return items
result = build([])
""").run()).functions
    (noop,) = report.for_function("__main__.noop")
    (build,) = report.for_function("__main__.build")
    assert noop.side_effect_free and not noop.effects
    assert build.side_effect_free and not build.modified_arguments
    assert build.returns_fresh and not build.shares_input
