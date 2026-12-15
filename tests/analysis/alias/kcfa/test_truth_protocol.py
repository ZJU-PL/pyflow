"""Regression cases for implicit truth protocol dispatch."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def test_implicit_truth_ignores_shadowed_builtin_and_prefers_inherited_bool():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
class Base:
    def __bool__(self):
        self.seen = marker
        return True
class Child(Base):
    def __len__(self):
        self.wrong = marker
        return 1
child = Child()
def check(bool):
    if child:
        pass
check(None)
seen = child.seen
wrong = child.wrong
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("seen")
    assert not result.points_to("wrong")


@pytest.mark.parametrize("expression", ["len(value)", "not value", "any([value])", "bool(value)"])
def test_length_is_converted_via_index(expression):
    result = PointerAnalysis(f"""
class Marker: pass
marker = Marker()
class Length:
    def __index__(self):
        self.seen = marker
        return 1
length = Length()
class Value:
    def __len__(self): return length
value = Value()
result = {expression}
seen = length.seen
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("seen")
    assert result.points_to("length").isdisjoint(result.points_to("result"))


def test_truth_handles_descriptor_metaclass_and_changed_runtime_class():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
class Base: pass
class Other:
    def __bool__(self):
        self.seen = marker
        return True
class Descriptor:
    @property
    def __bool__(self):
        self.seen = marker
        return lambda: True
class Meta(type): pass
class Target(metaclass=Meta): pass
def check(cls):
    cls.seen = marker
    return True
Meta.__bool__ = check
changed = Base()
changed.__class__ = Other
descriptor = Descriptor()
if changed: pass
if descriptor: pass
if Target: pass
a = changed.seen
b = descriptor.seen
c = Target.seen
""").run()
    marker = result.points_to("marker")
    for name in "abc":
        assert marker and marker <= result.points_to(name), name


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_truth_tracks_length_method_added_in_sibling_module(tmp_path, order, policy):
    (tmp_path / "shared.py").write_text("class C: pass\nobj = C()\n", encoding="utf-8")
    (tmp_path / "reader.py").write_text("from shared import obj\nif obj: pass\n", encoding="utf-8")
    (tmp_path / "writer.py").write_text(
        """
from shared import C
class Marker: pass
marker = Marker()
class Length:
    def __index__(self):
        self.owner.seen = marker
        return 1
def size(instance):
    result = Length()
    result.owner = instance
    return result
C.__len__ = size
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        f"import {order}\nfrom shared import obj\nfrom writer import marker\nseen = obj.seen\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        max_import_depth=-1,
        worklist_policy=policy,
        modular_summaries=True,
    ).run()
    assert result.fixpoint_complete and not result.unknown_details()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("seen")
