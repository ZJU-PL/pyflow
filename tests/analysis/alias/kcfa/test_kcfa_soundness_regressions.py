"""Regression tests for k-CFA soundness and termination gaps."""

import builtins
import ast

import pytest

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def test_positional_only_parameter_is_bound_in_return_flow():
    result = PointerAnalysis("""
class A: pass
a = A()

def f(x, /):
    return x

y = f(a)
""").run()

    assert result.complete
    assert _points(result, "y") == _points(result, "a")


def test_name_default_resolves_in_definition_scope():
    result = PointerAnalysis("""
class A: pass
a = A()

def f(x=a):
    return x

y = f()
""").run()

    assert result.complete
    assert _points(result, "y") == _points(result, "a")


@pytest.mark.skipif(
    not hasattr(builtins, "ExceptionGroup"), reason="ExceptionGroup requires Python 3.11+"
)
def test_exception_group_members_flow_through_exceptions_attribute():
    result = PointerAnalysis("""
member = ValueError()
group = ExceptionGroup("request failed", [member])
direct = group.exceptions[0]
try:
    raise group
except* ValueError as caught:
    handled = caught.exceptions[0]
""").run()

    assert _points(result, "member") <= _points(result, "direct")
    assert _points(result, "member") <= _points(result, "handled")
    assert result.points_to_query("direct").complete


def test_match_sequence_captures_point_to_items_and_starred_remainder():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
other = object()
items = [marker, other]
match items:
    case [head, *tail]:
        first = head
tail_item = tail[0]
""").run()

    assert _points(result, "marker") <= _points(result, "first")
    assert _points(result, "marker") <= _points(result, "head")
    assert _points(result, "head").isdisjoint(_points(result, "items"))
    assert _points(result, "tail").isdisjoint(_points(result, "items"))
    assert _points(result, "other") <= _points(result, "tail_item")


def test_match_mapping_capture_reads_the_matched_value():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
record = {"item": marker}
match record:
    case {"item": captured}:
        result = captured
""").run()

    assert _points(result, "marker") <= _points(result, "result")


def test_match_or_capture_unions_values_from_all_alternatives():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
record = {"left": a, "right": b}
match record:
    case {"left": captured} | {"right": captured}:
        result = captured
""").run()

    assert _points(result, "a") <= _points(result, "result")
    assert _points(result, "b") <= _points(result, "result")


def test_match_class_positional_capture_uses_match_args():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
class Record:
    __match_args__ = ("payload",)
    def __init__(self, payload):
        self.payload = payload
record = Record(marker)
match record:
    case Record(captured):
        result = captured
""").run()

    assert _points(result, "marker") <= _points(result, "result")
    assert result.points_to_query("result").complete


def test_match_builtin_class_capture_preserves_subject_value():
    result = PointerAnalysis("""
value = "connected"
match value:
    case str(captured):
        result = captured
""").run()

    assert _points(result, "value") <= _points(result, "result")
    assert result.points_to_query("result").complete


def test_match_dataclass_positional_capture_uses_field_order():
    result = PointerAnalysis("""
from dataclasses import dataclass
class Marker: pass
marker = Marker()
@dataclass
class Record:
    payload: object
record = Record(marker)
match record:
    case Record(captured):
        result = captured
""").run()

    assert _points(result, "marker") <= _points(result, "result")
    assert result.points_to_query("result").complete


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="type statements require Python 3.12+")
def test_type_alias_binds_runtime_alias_object_and_value():
    result = PointerAnalysis("""
class Marker: pass
type Alias = Marker
alias_object = Alias
alias_value = Alias.__value__
""").run()

    assert _points(result, "Alias")
    assert _points(result, "Alias") <= _points(result, "alias_object")
    assert _points(result, "Marker") <= _points(result, "alias_value")
    assert result.points_to_query("Alias").complete


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="type statements require Python 3.12+")
def test_generic_type_alias_preserves_type_parameters_and_arguments():
    result = PointerAnalysis("""
class Bound: pass
type Alias[T: Bound] = list[T]
alias_value = Alias.__value__
type_param = Alias.__type_params__[0]
bound = type_param.__bound__
argument = alias_value.__args__[0]
""").run()

    assert _points(result, "Alias")
    assert _points(result, "Bound") <= _points(result, "bound")
    assert _points(result, "type_param") <= _points(result, "argument")
    assert result.points_to_query("argument").complete


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="type statements require Python 3.12+")
def test_constrained_type_alias_preserves_type_parameter_constraints():
    result = PointerAnalysis("""
class A: pass
class B: pass
type Alias[T: (A, B)] = list[T]
constraints = Alias.__type_params__[0].__constraints__
first_constraint = constraints[0]
""").run()

    assert _points(result, "A") <= _points(result, "first_constraint")
    assert result.points_to_query("first_constraint").complete


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="type parameters require Python 3.12+")
def test_generic_class_preserves_runtime_type_parameters():
    result = PointerAnalysis("""
class Bound: pass
class Container[T: Bound]:
    pass
parameter = Container.__type_params__[0]
bound = parameter.__bound__
def identity[T: Bound](value):
    return value
function_parameter = identity.__type_params__[0]
function_bound = function_parameter.__bound__
def constrained[T: (Bound, str)](value):
    return value
function_constraints = constrained.__type_params__[0].__constraints__
first_function_constraint = function_constraints[0]
""").run()

    assert _points(result, "Container")
    assert _points(result, "Bound") <= _points(result, "bound")
    assert _points(result, "identity")
    assert _points(result, "Bound") <= _points(result, "function_bound")
    assert _points(result, "Bound") <= _points(result, "first_function_constraint")
    assert result.points_to_query("parameter").complete
    assert result.points_to_query("function_parameter").complete


@pytest.mark.skipif(
    "default_value" not in getattr(getattr(ast, "TypeVar", ast.AST), "_fields", ()),
    reason="type parameter defaults require Python 3.13+",
)
def test_generic_function_preserves_type_parameter_default():
    result = PointerAnalysis("""
class Default: pass
def identity[T = Default](value):
    return value
default = identity.__type_params__[0].__default__
""").run()

    assert _points(result, "Default") <= _points(result, "default")
    assert result.points_to_query("default").complete


def test_depth_limited_same_name_import_terminates(tmp_path):
    entry = tmp_path / "main.py"
    entry.write_text("from datetime import datetime\nx = datetime.now()\n", encoding="utf-8")

    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        max_import_depth=0,
        max_iterations=5_000,
    ).run()

    # Before the import-base fix this created ``datetime.datetime.datetime...``
    # native paths until the iteration budget was exhausted.
    assert result.fixpoint_complete
    assert _points(result, "x")


def test_slice_is_a_distinct_container_that_preserves_elements():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
xs = [a, b]
ys = xs[1:]
y0 = ys[0]
""").run()

    assert result.complete
    assert _points(result, "ys")
    assert _points(result, "ys") != _points(result, "xs")
    assert _points(result, "y0") == _points(result, "a") | _points(result, "b")


def test_starred_literal_and_rest_target_keep_element_flow():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
src = [a, b]
items = [*src]
first, *rest = src
item0 = items[0]
rest0 = rest[0]
""").run()

    assert result.complete
    assert _points(result, "a") <= _points(result, "item0")
    assert _points(result, "b") <= _points(result, "item0")
    assert _points(result, "a") <= _points(result, "rest0")
    assert _points(result, "b") <= _points(result, "rest0")


def test_sequence_concat_repeat_and_mapping_union_keep_element_flow():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
xs = [a]
xs = xs + [b]
repeated = xs * 2
mapping = {"x": a}
merged = {**mapping}
union = {"x": a} | {"y": b}
merged_x = merged["x"]
union_y = union["y"]
xs0 = xs[0]
repeated0 = repeated[0]
""").run()

    assert result.complete
    assert _points(result, "a") <= _points(result, "xs0")
    assert _points(result, "b") <= _points(result, "xs0")
    assert _points(result, "a") <= _points(result, "repeated0")
    assert _points(result, "b") <= _points(result, "repeated0")
    assert _points(result, "merged_x") == _points(result, "a")
    assert _points(result, "b") <= _points(result, "union_y")


def test_builtin_container_subclasses_use_user_defined_subscript_methods():
    result = PointerAnalysis("""
list_marker = object()
add_marker = object()
dict_marker = object()
stored = object()

class CustomList(list):
    def __getitem__(self, index):
        return list_marker
    def __add__(self, other):
        return add_marker

class CustomDict(dict):
    def __getitem__(self, key):
        return dict_marker
    def __setitem__(self, key, value):
        self.saved = value

items = CustomList()
mapping = CustomDict()
list_value = items[0]
combined = items + []
dict_value = mapping["key"]
mapping["key"] = stored
saved_value = mapping.saved
""").run()

    assert _points(result, "list_marker") <= _points(result, "list_value")
    assert _points(result, "add_marker") <= _points(result, "combined")
    assert _points(result, "dict_marker") <= _points(result, "dict_value")
    assert _points(result, "stored") <= _points(result, "saved_value")


def test_rich_comparison_can_return_user_pointer_values():
    result = PointerAnalysis("""
marker = object()
class Equality(list):
    def __eq__(self, other):
        return marker
left = Equality()
right = Equality()
comparison = left == right
""").run()

    assert _points(result, "marker") <= _points(result, "comparison")


def test_contains_dispatches_to_the_container_operand():
    result = PointerAnalysis("""
sentinel = object()
seen = None
class Container:
    def __contains__(self, value):
        global seen
        seen = sentinel
        return True
item = object()
container = Container()
result = item in container
""").run()

    assert _points(result, "sentinel") <= _points(result, "seen")


def test_len_and_bool_execute_user_defined_special_methods():
    length = PointerAnalysis("""
sentinel = object()
seen = None
class Length(list):
    def __len__(self):
        global seen
        seen = sentinel
        return 1
value = len(Length())
""").run()
    truth = PointerAnalysis("""
sentinel = object()
seen = None
class Truth(list):
    def __bool__(self):
        global seen
        seen = sentinel
        return True
value = bool(Truth())
""").run()

    assert _points(length, "sentinel") <= _points(length, "seen")
    assert _points(truth, "sentinel") <= _points(truth, "seen")


def test_if_condition_invokes_user_truth_protocol():
    source = """
sentinel = object()
seen = None
class Condition(list):
    def __bool__(self):
        global seen
        seen = sentinel
        return True
if Condition():
    pass
"""
    result = PointerAnalysis(source).run()
    negated = PointerAnalysis(source.replace("if Condition():", "if not Condition():")).run()

    assert result.points_to("sentinel") <= result.points_to("seen")
    assert negated.points_to("sentinel") <= negated.points_to("seen")
    assert result.complete


def test_not_preserves_the_possible_boolean_values():
    result = PointerAnalysis("""
known = not False
unknown = not object()
""").run()

    assert any("True" in value for value in _points(result, "known"))
    assert any("False" in value for value in _points(result, "unknown"))
    assert any("True" in value for value in _points(result, "unknown"))


def test_alias_query_for_unbound_name_is_unknown():
    result = PointerAnalysis("""
class A: pass
a = A()
""").run()

    assert result.alias_status("does_not_exist", "a") is AliasStatus.UNKNOWN
    query = result.points_to_query("does_not_exist")
    assert query.complete is False
    assert query.reasons[0]["kind"] == "unbound_name"


def test_native_access_paths_are_bounded_and_idempotent():
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
        MAX_NATIVE_ACCESS_PATH_DEPTH,
        canonicalize_native_access_path,
    )

    deep = ".".join(["step"] * (MAX_NATIVE_ACCESS_PATH_DEPTH * 4))
    bounded = canonicalize_native_access_path(deep)

    assert bounded.count(".") <= MAX_NATIVE_ACCESS_PATH_DEPTH
    assert canonicalize_native_access_path(bounded + ".next") == bounded


def test_typing_cast_and_overload_are_transparent_by_default():
    cast_result = PointerAnalysis("""
class A: pass
a = A()
from typing import cast
x = cast(A, a)
""").run()
    assert cast_result.complete
    assert _points(cast_result, "x") == _points(cast_result, "a")

    overload_result = PointerAnalysis("""
from typing import overload

@overload
def f(x):
    ...

g = f
""").run()
    assert overload_result.complete
    assert _points(overload_result, "g")
    assert any("fn [overload] f(" in callee for callee in _points(overload_result, "g"))


def test_min_and_max_return_elements_not_opaque_objects():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
values = [a, b]
low = min(values)
high = max(a, b)
""").run()

    assert result.complete
    assert _points(result, "a") <= _points(result, "low")
    assert _points(result, "b") <= _points(result, "low")
    assert _points(result, "a") <= _points(result, "high")
    assert _points(result, "b") <= _points(result, "high")


def test_container_copy_union_and_frozenset_preserve_elements():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
values = [a, b]
copied = values.copy()
copied0 = copied[0]
mapping = {"x": a}
mapping_copy = mapping.copy()
mapping_x = mapping_copy["x"]
frozen = frozenset([a, b])
frozen0 = next(iter(frozen))
""").run()

    assert result.complete
    assert _points(result, "a") <= _points(result, "copied0")
    assert _points(result, "b") <= _points(result, "copied0")
    assert _points(result, "mapping_x") == _points(result, "a")
    assert _points(result, "a") <= _points(result, "frozen0")
    assert _points(result, "b") <= _points(result, "frozen0")


def test_from_project_infers_package_root_for_relative_imports(tmp_path):
    package = tmp_path / "pkg"
    subpackage = package / "sub"
    subpackage.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (subpackage / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text(
        "class A: pass\n\ndef make():\n    return A()\n",
        encoding="utf-8",
    )
    entry = subpackage / "use.py"
    entry.write_text(
        "from ..model import A, make\nc = A()\nd = make()\n",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(entry).run()

    assert result.complete
    assert _points(result, "c")
    assert _points(result, "d")


def test_dataclass_fields_defaults_and_inheritance():
    result = PointerAnalysis("""
from dataclasses import dataclass, field
class A: pass
class B: pass
a = A()
b = B()

@dataclass
class Base:
    x: object

@dataclass
class Child(Base):
    y: object = None
    items: list = field(default_factory=list)

c = Child(a, b)
cx = c.x
cy = c.y
items = c.items
""").run()

    assert result.complete
    assert _points(result, "cx") == _points(result, "a")
    assert _points(result, "cy") == _points(result, "b")
    assert any("AllocKind.LIST" in obj for obj in _points(result, "items"))
    assert all("AllocKind.INSTANCE" not in obj or "Child" in obj for obj in _points(result, "c"))


def test_namedtuple_and_enum_members_resolve():
    named = PointerAnalysis("""
from typing import NamedTuple
class A: pass
class Pair(NamedTuple):
    left: object
    right: object
a = A()
p = Pair(a, a)
value = p.left
""").run()
    assert named.complete
    assert _points(named, "value") == _points(named, "a")

    enum = PointerAnalysis("""
import enum
class Color(enum.Enum):
    RED = 1
    BLUE = 2
selected = Color.RED
number = selected.value
""").run()
    assert enum.complete
    assert any("enum-member" in obj for obj in _points(enum, "selected"))
    assert any("AllocKind.CONSTANT" in obj for obj in _points(enum, "number"))


def test_property_getter_survives_setter_decorator():
    result = PointerAnalysis("""
class A: pass
class B: pass
class Box:
    def __init__(self):
        self._value = A()
    @property
    def value(self):
        return self._value
    @value.setter
    def value(self, new):
        self._value = new
box = Box()
read = box.value
""").run()

    assert result.complete
    assert _points(result, "a").issubset(_points(result, "read")) if _points(result, "a") else True
    # The getter must contribute the initial A value.
    assert any("A()" in obj for obj in _points(result, "read"))


def test_constant_index_loads_are_precise_and_mutations_stay_sound():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
items = [a, b]
first = items[0]
second = items[1]
mutated = [a]
mutated.append(B())
after_append = mutated[0]
""").run()

    assert result.complete
    assert _points(result, "first") == _points(result, "a")
    assert _points(result, "second") == _points(result, "b")
    assert _points(result, "a") <= _points(result, "after_append")
    assert any("B()" in obj for obj in _points(result, "after_append"))


def test_augmented_assignment_uses_inplace_dunder():
    result = PointerAnalysis("""
class A: pass
class Box:
    def __iadd__(self, other):
        return A()
box = Box()
box += 1
result = box
""").run()

    assert result.complete
    assert any("A()" in obj for obj in _points(result, "result"))


def test_star_import_copy_chain_and_scope_dicts():
    result = PointerAnalysis.from_project if False else PointerAnalysis("""
import copy
import itertools
from math import *
class A: pass
a = A()
items = [a]
copied = copy.copy(items)
chained = list(itertools.chain(items, [a]))[0]
scope = globals()
from_scope = scope["a"]
local_scope = locals()
from_local = local_scope["a"]
""").run()

    assert result.complete
    assert _points(result, "a") <= _points(result, "chained")
    assert _points(result, "from_scope") == _points(result, "a")
    assert _points(result, "from_local") == _points(result, "a")


def test_starred_class_bases_do_not_crash():
    result = PointerAnalysis("""
class MyTimeout(Exception):
    pass

Bases = (ValueError, LookupError)

class Combined(*Bases):
    pass

instance = Combined()
""").run()

    assert _points(result, "instance")
    assert result.complete is False
    assert any(reason["kind"] == "starred_class_base" for reason in result.incomplete_reasons())


def test_yield_from_yields_inner_elements():
    result = PointerAnalysis("""
class A: pass
class B: pass

def inner():
    yield A()
    returned = B()
    return returned

def outer():
    value = yield from inner()
    yield value

it = outer()
first = next(it)
second = next(it)
""").run()

    assert any("A()" in obj for obj in _points(result, "first"))
    assert any("A()" in obj for obj in _points(result, "second"))
    assert _points(result, "returned") <= _points(result, "second")


def test_next_with_default_includes_default_for_empty_iterator():
    result = PointerAnalysis("""
class Fallback: pass
fallback = Fallback()
value = next(iter(()), fallback)
""").run()

    assert _points(result, "fallback") <= _points(result, "value")


def test_advanced_dataclass_fields_post_init_and_asdict():
    result = PointerAnalysis("""
from dataclasses import dataclass, field, InitVar, asdict, astuple
from typing import ClassVar
class A: pass
class B: pass
a = A()
b = B()

@dataclass
class D:
    cv: ClassVar[object] = None
    iv: InitVar[object] = None
    x: object = field(init=False)
    y: object = field(default=b)

    def __post_init__(self, iv):
        self.x = a

d = D()
dx = d.x
dy = d.y
mapping = asdict(d)
mapping_x = mapping["x"]
values = astuple(d)
value_x = values[0]
""").run()

    assert result.complete
    assert _points(result, "dx") == _points(result, "a")
    assert _points(result, "dy") == _points(result, "b")
    assert _points(result, "mapping_x") == _points(result, "a")
    assert _points(result, "value_x") == _points(result, "a")


@pytest.mark.parametrize("policy", ["fifo", "lifo", "random"])
def test_reassigned_class_affects_guards_and_implicit_method_lookup(policy):
    result = PointerAnalysis(
        """
class Previous: pass
class Current:
    def __call__(self):
        return self
def checked(value):
    if isinstance(value, Current):
        return value
def rejected_old(value):
    if not isinstance(value, Previous):
        return value
instance = Previous()
instance.__class__ = Current
positive = checked(instance)
negative = rejected_old(instance)
called = instance()
reported = type(instance)
""",
        worklist_policy=policy,
    ).run()
    instance = _points(result, "instance")
    assert instance
    for name in ("positive", "negative", "called"):
        assert instance <= _points(result, name), name
    assert _points(result, "Current") <= _points(result, "reported")
    assert not result.unknown_details()


def test_proxy_class_property_is_observed_by_isinstance_but_not_type():
    result = PointerAnalysis("""
class Reported: pass
seen = []
class Parent:
    @property
    def __class__(self):
        seen.append(self)
        return Reported
class Proxy(Parent): pass
def check(value):
    if isinstance(value, Reported):
        return value
proxy = Proxy()
guarded = check(proxy)
observed = seen[0]
actual = type(proxy)
""").run()
    assert _points(result, "proxy") and _points(result, "proxy") <= _points(result, "guarded")
    assert _points(result, "proxy") <= _points(result, "observed")
    assert _points(result, "actual") == _points(result, "Proxy")


@pytest.mark.parametrize(
    "expected, expression",
    [
        ("list", "[]"),
        ("tuple", "()"),
        ("dict", "{}"),
        ("set", "set()"),
        ("int", "1 + 1"),
        ("str", "'x'.strip()"),
        ("bool", "True"),
        ("float", "1.5"),
        ("bytes", "b'data'"),
        ("object", "object()"),
        ("frozenset", "frozenset([1]).copy()"),
        ("bytearray", "bytearray()"),
        ("ValueError", "ValueError()"),
        ("type", "type"),
        ("type", "Example"),
        ("Meta", "Custom"),
        ("map", "map(str, [1])"),
    ],
)
def test_type_and_class_reads_alias_the_runtime_constructor(expected, expression):
    result = PointerAnalysis(f"""
class Example: pass
class Meta(type): pass
class Custom(metaclass=Meta): pass
constructor = {expected}
value = {expression}
inspected = type(value)
reported = value.__class__
""").run()
    assert result.alias_status("constructor", "inspected") is AliasStatus.ALIASES
    assert result.alias_status("constructor", "reported") is AliasStatus.ALIASES


def test_super_getattribute_bypasses_interceptor_without_losing_property_binding():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
class Proxy:
    def __init__(self, fn):
        self.fn = fn
    def __getattribute__(self, name):
        return super().__getattribute__(name)
    @property
    def current(self):
        return marker
callback = lambda: marker
match Proxy(callback):
    case Proxy() as bound:
        selected = bound.fn
        value = selected()
        prop = object.__getattribute__(bound, "current")
""").run()
    assert _points(result, "selected") == _points(result, "callback")
    assert _points(result, "marker") == _points(result, "value") == _points(result, "prop")
    assert not result.unknown_details()


def test_explicit_object_writes_bypass_interceptors_but_call_descriptors():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
intercepted = []
written = []
deleted = []
class Proxy:
    def __setattr__(self, name, value): intercepted.append(value)
    def __delattr__(self, name): intercepted.append(self)
    @property
    def field(self): return marker
    @field.setter
    def field(self, value): written.append(value)
    @field.deleter
    def field(self): deleted.append(self)
proxy = Proxy()
object.__setattr__(proxy, "field", marker)
object.__delattr__(proxy, "field")
by_setter = written[0]
by_deleter = deleted[0]
by_hook = intercepted[0] if intercepted else None
""").run()
    assert _points(result, "marker") == _points(result, "by_setter")
    assert _points(result, "proxy") == _points(result, "by_deleter")
    assert _points(result, "by_hook").isdisjoint(
        _points(result, "proxy") | _points(result, "marker")
    )


def test_type_and_class_attributes_resolve_class_objects():
    result = PointerAnalysis("""
class A: pass
a = A()
class_of_a = a.__class__
via_type = type(a)
first = class_of_a()
second = via_type()
""").run()

    assert result.complete
    assert any("class A" in obj for obj in _points(result, "class_of_a"))
    assert any("class A" in obj for obj in _points(result, "via_type"))
    assert _points(result, "first")
    assert _points(result, "second")


def test_typing_newtype_is_identity():
    result = PointerAnalysis("""
from typing import NewType
class A: pass
a = A()
UserId = NewType("UserId", int)
value = UserId(a)
""").run()

    assert result.complete
    assert _points(result, "value") == _points(result, "a")


def test_boolean_and_integer_constants_do_not_alias():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
values = [a, b]
zero = values[False]
one = values[True]
mapping = {False: a, True: b}
mapping_zero = mapping[0]
mapping_one = mapping[1]
""").run()

    assert result.complete
    assert _points(result, "zero") == _points(result, "a")
    assert _points(result, "one") == _points(result, "b")
    assert _points(result, "mapping_zero") == _points(result, "a")
    assert _points(result, "mapping_one") == _points(result, "b")


def test_singledispatch_registered_implementation_flows():
    result = PointerAnalysis("""
import functools
class A: pass
class B: pass

@functools.singledispatch
def convert(value):
    return A()

@convert.register
def _(value: int):
    return B()

value = convert(1)
""").run()

    assert result.complete
    assert any("A()" in obj for obj in _points(result, "value"))
    assert any("B()" in obj for obj in _points(result, "value"))


def test_inherited_method_alloc_binds_across_scopes_sharing_context():
    code = """
class Box: pass

class Base:
    def make(self):
        return Box()

class Sub(Base):
    pass

def call_make(x):
    return x.make()

a = call_make(Base())
b = call_make(Sub())
"""
    for policy in ("fifo", "lifo"):
        result = PointerAnalysis(code, k=0, worklist_policy=policy).run()
        assert result.complete
        assert any("Box()" in obj for obj in _points(result, "a"))
        assert any("Box()" in obj for obj in _points(result, "b"))


def test_inherited_method_super_starts_from_defining_class():
    code = """
class TagA: pass
class TagB: pass

class A:
    def who(self):
        return TagA()

class B(A):
    def who(self):
        return TagB()
    def call_super(self):
        return super().who()

class C(B):
    pass

r = C().call_super()
"""
    result = PointerAnalysis(code).run()
    assert result.complete
    assert any("TagA()" in obj for obj in _points(result, "r"))
    assert not any("TagB()" in obj for obj in _points(result, "r"))


def test_builtin_dict_subclass_super_and_method_override():
    code = """
class Tag: pass

class CustomDict(dict):
    def load(self, extra):
        super().update(extra)
    def get(self, key):
        return Tag()

d = CustomDict()
val_tag = Tag()
d.load({"k": val_tag})
custom_get = d.get("k")
"""
    result = PointerAnalysis(code).run()
    assert any("Tag()" in obj for obj in _points(result, "custom_get"))


def test_native_bases_metaclass_and_metaclass_inheritance_order_independent():
    code = """
from collections.abc import MutableMapping

class Sentinel: pass

class BaseMeta(type):
    pass

class SubMeta(BaseMeta):
    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        cls._tag = Sentinel()
        return cls

class Item(MutableMapping, metaclass=SubMeta):
    pass

tag = Item._tag
"""
    results = {
        pol: PointerAnalysis(code, k=1, worklist_policy=pol).run() for pol in ("fifo", "lifo")
    }
    assert any("Sentinel()" in obj for obj in _points(results["fifo"], "tag"))
    assert _points(results["fifo"], "tag") == _points(results["lifo"], "tag")


def test_dynamic_and_builtin_import_order_independent(tmp_path):
    pkg = tmp_path / "dynpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "helper.py").write_text("class Loaded: pass\nVALUE = Loaded()\n")
    entry = tmp_path / "main.py"
    entry.write_text("""
import importlib

def pick(flag):
    if flag:
        return "dynpkg.helper"
    return "dynpkg.helper"

mod1 = importlib.import_module(pick(True))
mod2 = __import__(pick(True), fromlist=["VALUE"])
v1 = mod1.VALUE
v2 = mod2.VALUE
""")
    res_fifo = PointerAnalysis.from_project(
        entry, project_path=tmp_path, worklist_policy="fifo"
    ).run()
    res_lifo = PointerAnalysis.from_project(
        entry, project_path=tmp_path, worklist_policy="lifo"
    ).run()
    assert _points(res_fifo, "v1") == _points(res_lifo, "v1")
    assert _points(res_fifo, "v2") == _points(res_lifo, "v2")
    assert any("Loaded()" in obj for obj in _points(res_fifo, "v1"))
    assert any("Loaded()" in obj for obj in _points(res_fifo, "v2"))


def test_getattr_indirect_name_no_spurious_unknown_and_fifo_matches_lifo():
    code = """
class Val: pass
class Holder:
    x = Val()

def attr_name():
    return "x"

h = Holder()
y = getattr(h, attr_name(), None)
"""
    res_fifo = PointerAnalysis(code, worklist_policy="fifo").run()
    res_lifo = PointerAnalysis(code, worklist_policy="lifo").run()
    assert _points(res_fifo, "y") == _points(res_lifo, "y")
    assert any("Val()" in obj for obj in _points(res_fifo, "y"))


def test_container_empty_index_and_late_imprecise_base():
    code = """
class A: pass
class B: pass

def unknown_key():
    return external_missing()

d = {}
d[unknown_key()] = A()
v1 = d["x"]

c = [{"a": B()}]
d2 = {"a": A()}
v2 = d2[unknown_key()]
"""
    for pol in ("fifo", "lifo"):
        res = PointerAnalysis(code, worklist_policy=pol).run()
        assert any("A()" in obj for obj in _points(res, "v1"))
        assert any("A()" in obj for obj in _points(res, "v2"))

    late_code = """
class ElemA: pass
class ElemB: pass

def build_imprecise():
    lst = []
    lst.append(ElemB())
    return lst

def get_flag():
    return True

def read_first(seq):
    return seq[0]

def get_precise():
    return [ElemA()]

mixed = get_precise()
if get_flag():
    mixed = build_imprecise()
r_first = read_first(mixed)
"""
    r_fifo = PointerAnalysis(late_code, worklist_policy="fifo").run()
    r_lifo = PointerAnalysis(late_code, worklist_policy="lifo").run()
    assert _points(r_fifo, "r_first") == _points(r_lifo, "r_first")
    assert any("ElemA()" in obj for obj in _points(r_fifo, "r_first"))
    assert any("ElemB()" in obj for obj in _points(r_fifo, "r_first"))


def test_default_arg_captures_in_nested_and_module_scopes():
    code = """
class A: pass
class B: pass

gval = A()
def mod_fn(x=gval):
    return x
gval = B()
mod_res = mod_fn()

def outer():
    val = A()
    def inner(x=val):
        return x
    val = B()
    return inner()

nested_res = outer()
"""
    result = PointerAnalysis(code, flow_sensitive_ssa=True).run()
    assert any("A()" in obj for obj in _points(result, "mod_res"))
    assert any("A()" in obj for obj in _points(result, "nested_res"))


def test_not_in_reflected_binop_and_compare_exception_ssa():
    code = """
class TagIn: pass
class TagRAdd: pass
class TagLt: pass
class A: pass
class B: pass

class Box:
    def __contains__(self, item):
        return TagIn()

class Right:
    def __radd__(self, other):
        return TagRAdd()
    def __gt__(self, other):
        return TagLt()

r_not_in = 1 not in Box()
r_add = 1 + Right()
r_cmp = 1 < Right()

x = A()
c = object()
try:
    cond = c == 1
    x = B()
    cond2 = c == 2
except ValueError:
    err_x = x
"""
    result = PointerAnalysis(code, flow_sensitive_ssa=True).run()
    assert any("TagIn()" in obj for obj in _points(result, "r_not_in"))
    assert any("TagRAdd()" in obj for obj in _points(result, "r_add"))
    assert any("TagLt()" in obj for obj in _points(result, "r_cmp"))
    assert any("A()" in obj for obj in _points(result, "err_x"))
    assert any("B()" in obj for obj in _points(result, "err_x"))


def test_transitive_builtin_list_subclass_exposes_methods():
    code = """
class Item: pass
class MyList(list): pass
class SubList(MyList): pass

xs = SubList()
xs.append(Item())
out = xs[0]
"""
    result = PointerAnalysis(code).run()
    assert any("Item()" in obj for obj in _points(result, "out"))


def test_module_hoisted_constants_and_random_agenda_determinism():
    code = """
class TagA: pass
class TagB: pass

REGISTRY = {
    "alpha": {"inner": TagA()},
    "beta": {"inner": TagB()},
}

def extract(flag):
    key = "alpha" if flag else "beta"
    entry = REGISTRY[key]
    return getattr(entry, "missing", entry["inner"])

def caller(flag):
    return extract(flag)

out_a = caller(True)
out_b = caller(False)
"""
    expected = _points(PointerAnalysis(code, worklist_policy="fifo").run(), "out_a")
    assert any("TagA()" in obj for obj in expected)
    for pol, seed in [("lifo", 0), ("random", 7), ("random", 99), ("random", 123)]:
        res = PointerAnalysis(code, worklist_policy=pol, worklist_seed=seed).run()
        assert _points(res, "out_a") == expected
        assert _points(res, "out_b") == _points(
            PointerAnalysis(code, worklist_policy="fifo").run(), "out_b"
        )


def test_globals_dict_is_precise_shared_and_order_independent():
    code = """
class Tag: pass

def _target():
    return Tag()

ref = globals()["_target"]
out = ref()

def _make_name():
    return "_dyn"

globals()[_make_name()] = Tag()
dyn_out = globals()["_dyn"]

def read_from_func():
    return globals()["_target"]()

func_out = read_from_func()
"""
    baseline_ref = _points(
        PointerAnalysis(code, worklist_policy="fifo", worklist_seed=0).run(), "ref"
    )
    assert any("_target" in obj for obj in baseline_ref)
    assert not any("globals" in obj for obj in baseline_ref)
    for pol, seed in [("fifo", 99), ("lifo", 0), ("random", 7), ("random", 99)]:
        res = PointerAnalysis(code, worklist_policy=pol, worklist_seed=seed).run()
        assert _points(res, "ref") == baseline_ref
        assert any("Tag()" in obj for obj in _points(res, "out"))
        assert any("Tag()" in obj for obj in _points(res, "dyn_out"))
        assert any("Tag()" in obj for obj in _points(res, "func_out"))


def test_dynamic_import_expands_already_graphed_depth_limited_module(tmp_path):
    pkg = tmp_path / "lazypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "c.py").write_text("class DeepTag: pass\nDEEP = DeepTag()\n")
    (pkg / "b.py").write_text("from lazypkg.c import DEEP\nVALUE = DEEP\n")
    (pkg / "a.py").write_text("from lazypkg import b\n")
    entry = tmp_path / "main.py"
    entry.write_text("""
import importlib

def load_mod(name):
    return importlib.import_module(name)

m_a = load_mod("lazypkg.a")
m_b = load_mod("lazypkg.b")
val = m_b.VALUE
""")
    for k_val, pol, seed in [(0, "fifo", 0), (1, "fifo", 0), (1, "random", 99)]:
        res = PointerAnalysis.from_project(
            entry,
            project_path=tmp_path,
            k=k_val,
            max_import_depth=1,
            worklist_policy=pol,
            worklist_seed=seed,
        ).run()
        assert any("DeepTag()" in obj for obj in _points(res, "val"))


def test_async_generator_expression_and_send_asend_flow():
    code = """
import asyncio

class Tag: pass
class Ack: pass

async def produce(x):
    return x

async def run():
    gen = (await produce(x) for x in [Tag()])
    async for item in gen:
        gen_out = item
    return gen_out

res_coro = asyncio.run(run())

def relay():
    val = yield Ack()
    yield val

g = relay()
first_val = g.__next__()
sent_out = g.send(Tag())

async def arelay():
    v = yield Ack()
    yield v

ag = arelay()
async def consume_async():
    a = await ag.asend(Tag())
    return a

ares = asyncio.run(consume_async())
"""
    res = PointerAnalysis(code).run()
    assert any("Tag()" in obj for obj in _points(res, "res_coro"))
    assert any("Ack()" in obj for obj in _points(res, "first_val"))
    assert any("Tag()" in obj for obj in _points(res, "sent_out"))
    assert any("Tag()" in obj for obj in _points(res, "ares"))


def test_augassign_on_attribute_and_subscript_dispatches_inplace_dunders():
    code = """
class Tag: pass

class Box:
    def __init__(self, v):
        self.v = v
    def __iadd__(self, other):
        return Box(other)

class Holder:
    def __init__(self):
        self.inner = Box(object())

h = Holder()
h.inner += Tag()
attr_out = h.inner.v

d = {"k": Box(object())}
d["k"] += Tag()
sub_out = d["k"].v
"""
    res = PointerAnalysis(code).run()
    assert any("Tag()" in obj for obj in _points(res, "attr_out"))
    assert any("Tag()" in obj for obj in _points(res, "sub_out"))


def test_builtin_fromkeys_key_callbacks_default_and_slice_negative_store():
    code = """
class TagA: pass
class TagB: pass
class TagC: pass
class KeySeen: pass
class KeyName: pass

seen_sort = []
seen_min = []
seen_lsort = []

def key_sort(x):
    seen_sort.append(x)
    return 0

def key_min(x):
    seen_min.append(x)
    return 0

def key_lsort(x):
    seen_lsort.append(x)
    return 0

s_res = sorted([TagA()], key=key_sort)
s_none = sorted([TagB()], key=None)
m_res = min([], default=TagC(), key=key_min)
m_key = min([TagA()], key=key_min)
xs = [TagA(), TagB()]
xs.sort(key=key_lsort)

s_out = s_res[0]
s_none_out = s_none[0]
xs_out = xs[0]
seen_sort_out = seen_sort[0]
seen_min_out = seen_min[0]
seen_lsort_out = seen_lsort[0]

mapped = dict.fromkeys([KeyName()], TagA())
mapped_val = mapped["missing_or_dyn"]

arr = [TagA(), TagB()]
arr[0:1] = [TagC()]
slice_out = arr[0]

arr2 = [TagA(), TagB()]
arr2[-1] = TagC()
neg_out = arr2[1]
"""
    res = PointerAnalysis(code).run()
    assert any("TagA()" in obj for obj in _points(res, "s_out"))
    assert any("TagB()" in obj for obj in _points(res, "s_none_out"))
    assert any("TagC()" in obj for obj in _points(res, "m_res"))
    assert any("TagA()" in obj for obj in _points(res, "m_key"))
    assert any("TagA()" in obj for obj in _points(res, "xs_out"))
    assert any("TagA()" in obj for obj in _points(res, "seen_sort_out"))
    assert any("TagA()" in obj for obj in _points(res, "seen_min_out"))
    assert any("TagA()" in obj for obj in _points(res, "seen_lsort_out"))
    assert any("TagA()" in obj for obj in _points(res, "mapped_val"))
    assert any("TagC()" in obj for obj in _points(res, "slice_out"))
    assert any("TagC()" in obj for obj in _points(res, "neg_out"))


def test_dataclass_custom_default_factory_fstring_and_try_nameerror():
    code = """
from dataclasses import dataclass, field

class FactoryTag: pass
class FmtTag: pass

def make_items():
    return [FactoryTag()]

@dataclass
class Bag:
    items: list = field(default_factory=make_items)

b = Bag()
dc_out = b.items[0]

fmt_seen = []
class Printable:
    def __str__(self):
        fmt_seen.append(FmtTag())
        return "ok"

txt = f"{Printable()}"
fmt_out = fmt_seen[0]

try:
    compat_types = (int, unresolved_long_name)
except NameError:
    compat_types = (int,)
compat_int = compat_types[-1]
"""
    res = PointerAnalysis(code).run()
    assert any("FactoryTag()" in obj for obj in _points(res, "dc_out"))
    assert any("FmtTag()" in obj for obj in _points(res, "fmt_out"))
    assert any("int" in obj for obj in _points(res, "compat_int"))


def test_canonical_module_object_order_independent_across_from_imports(tmp_path):
    pkg = tmp_path / "modpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "sub.py").write_text("class A: pass\nclass B: pass\n")
    entry = tmp_path / "main.py"
    entry.write_text("""
from modpkg.sub import A
from modpkg.sub import B
import modpkg.sub as sub_mod

a_cls = A
b_cls = B
m_ref = sub_mod
""")
    base = PointerAnalysis.from_project(
        entry, project_path=tmp_path, worklist_policy="fifo", worklist_seed=0
    ).run()
    base_m = _points(base, "m_ref")
    assert len(base_m) == 1
    for pol, seed in [("lifo", 0), ("random", 7), ("random", 42)]:
        res = PointerAnalysis.from_project(
            entry, project_path=tmp_path, worklist_policy=pol, worklist_seed=seed
        ).run()
        assert _points(res, "m_ref") == base_m
        assert _points(res, "a_cls") == _points(base, "a_cls")
        assert _points(res, "b_cls") == _points(base, "b_cls")


def test_while_condition_ssa_nonsimple_annassign_and_with_return_exit():
    code = """
class Tag1: pass
class Tag2: pass
class ExitTag: pass
class AnnTag: pass

seen_while = []
def check(v):
    seen_while.append(v)
    return 0

x = Tag1()
while check(x):
    x = Tag2()
while_out = seen_while[0]

class Inner: pass
class Box:
    def __init__(self):
        self.inner = Inner()

def set_ann(b):
    b.inner.val: object = AnnTag()

box = Box()
set_ann(box)
ann_out = box.inner.val

seen_exit = []
class CM:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        seen_exit.append(ExitTag())

def with_early_return():
    with CM():
        return 1

with_early_return()
exit_out = seen_exit[0]
"""
    res = PointerAnalysis(code, flow_sensitive_ssa=True).run()
    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "while_out"))
    assert any("Tag2()" in obj for obj in _points(res, "while_out"))
    assert any("AnnTag()" in obj for obj in _points(res, "ann_out"))
    assert any("ExitTag()" in obj for obj in _points(res, "exit_out"))


def test_builtin_iterables_all_any_reversed_dunders_and_functools_cache():
    code = """
import functools

class TagIter: pass
class TagRev: pass
class TagBool: pass
class TagStr: pass
class TagRepr: pass
class TagInt: pass
class TagHash: pass
class TagCache: pass

seen = []

class CustomIter:
    def __iter__(self):
        return self
    def __next__(self):
        return TagIter()

class BoolItem:
    def __bool__(self):
        seen.append(TagBool())
        return True

class RevSeq:
    def __reversed__(self):
        return [TagRev()]

class CustomObj:
    def __str__(self):
        seen.append(TagStr())
        return "s"
    def __repr__(self):
        seen.append(TagRepr())
        return "r"
    def __int__(self):
        seen.append(TagInt())
        return 1
    def __hash__(self):
        seen.append(TagHash())
        return 7

@functools.cache
def cached_fn(v):
    return v

sorted_out = sorted(CustomIter())[0]
rev_out = list(reversed(RevSeq()))[0]
_ = all([BoolItem()])
_ = filter(None, [BoolItem()])
_ = str(CustomObj())
_ = repr(CustomObj())
_ = int(CustomObj())
_ = hash(CustomObj())
seen_out = seen[0]
cache_out = cached_fn(TagCache())
"""
    res = PointerAnalysis(code).run()
    assert res.complete is True
    assert any("TagIter()" in obj for obj in _points(res, "sorted_out"))
    assert any("TagRev()" in obj for obj in _points(res, "rev_out"))
    assert any("TagBool()" in obj for obj in _points(res, "seen_out"))
    assert any("TagStr()" in obj for obj in _points(res, "seen_out"))
    assert any("TagRepr()" in obj for obj in _points(res, "seen_out"))
    assert any("TagInt()" in obj for obj in _points(res, "seen_out"))
    assert any("TagHash()" in obj for obj in _points(res, "seen_out"))
    assert any("TagCache()" in obj for obj in _points(res, "cache_out"))


def test_modular_summary_lazy_getattr_rehydrates_growing_names(tmp_path):
    pkg = tmp_path / "lazypkg"
    pkg.mkdir()
    (pkg / "mods.py").write_text("class Alpha: pass\nclass Beta: pass\n")
    (pkg / "__init__.py").write_text("""
_EXPORTS = {
    "Alpha": ("lazypkg.mods", "Alpha"),
    "Beta": ("lazypkg.mods", "Beta"),
}

def __getattr__(name):
    mod_name, cls_name = _EXPORTS[name]
    mod = __import__(mod_name, fromlist=[cls_name])
    return getattr(mod, cls_name)
""")
    (pkg / "helper.py").write_text("from lazypkg import Alpha\nA_REF = Alpha\n")
    entry = tmp_path / "main.py"
    entry.write_text("""
from lazypkg import helper
from lazypkg import Beta

a = helper.A_REF
b = Beta
""")
    res = PointerAnalysis.from_project(entry, project_path=tmp_path, k=1, max_import_depth=2).run()
    assert any("class Alpha" in obj for obj in _points(res, "a"))
    assert any("class Beta" in obj for obj in _points(res, "b"))


def test_starred_tuple_literal_preserves_trailing_elements_in_call_binding():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

def f(a, b, c):
    return c

rest = [Tag1()]
t2 = (1, *rest)
r2 = f(1, *t2)

t3 = (1, 2, *rest)
r3 = f(1, *t3)

def g(a, b, c, d=None):
    return d

t4 = (Tag2(), *rest)
r4 = g(1, *t4)
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "r2"))
    assert any("Tag1()" in obj for obj in _points(res, "r3"))
    assert any("Tag1()" in obj for obj in _points(res, "r4"))


def test_vars_zero_arg_bails_out_of_ssa_like_locals():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

def read_vars():
    x = Tag1()
    x = Tag2()
    return vars()["x"]

out = read_vars()
""").run()

    assert res.complete is True
    out = _points(res, "out")
    assert any("Tag1()" in obj for obj in out)
    assert any("Tag2()" in obj for obj in out)


def test_fstring_format_hook_triggers_module_escape_before_later_write():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

class Fmt:
    def __format__(self, spec):
        global captured
        captured = g
        return ""

g = Tag1()
s = f"{Fmt()}"
g = Tag2()
""").run()

    assert res.complete is True
    captured = _points(res, "captured")
    assert any("Tag1()" in obj for obj in captured)
    assert any("Tag2()" in obj for obj in captured)


def test_itertools_islice_and_slice_builtin_yield_elements_cleanly():
    res = PointerAnalysis("""
import itertools

class Tag1: pass
class Tag2: pass

s = slice(1, None)
elem = list(itertools.islice([Tag1(), Tag2()], 1, None))[0]
""").run()

    assert res.complete is True
    elem = _points(res, "elem")
    assert any("Tag1()" in obj for obj in elem)
    assert any("Tag2()" in obj for obj in elem)


def test_object_and_super_attr_and_init_dunder_hooks():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass
class Tag4: pass

class Desc:
    def __delete__(self, inst):
        inst._deleted_via_desc = Tag3()

class CustomAttr:
    d = Desc()
    def __setattr__(self, k, v):
        object.__setattr__(self, "_hook", v)
    def __getattribute__(self, k):
        if k == "special":
            return Tag4()
        return object.__getattribute__(self, k)

ca = CustomAttr()
ca.x = Tag1()
hook_val = ca._hook
special_val = ca.special
object.__delattr__(ca, "d")
del_val = ca._deleted_via_desc

class SuperHook:
    d = Desc()
    def __init__(self, v):
        super().__init__()
        super().__setattr__("_s_hook", v)
    def __getattribute__(self, k):
        return super().__getattribute__(k)
    def drop_d(self):
        super().__delattr__("d")

sh = SuperHook(Tag2())
sh_val = sh._s_hook
sh.drop_d()
sh_del_val = sh._deleted_via_desc
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "hook_val"))
    assert any("Tag4()" in obj for obj in _points(res, "special_val"))
    assert any("Tag3()" in obj for obj in _points(res, "del_val"))
    assert any("Tag2()" in obj for obj in _points(res, "sh_val"))
    assert any("Tag3()" in obj for obj in _points(res, "sh_del_val"))


def test_translation_boundaries_do_not_swallow_timeout_error(monkeypatch):
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator import IRTranslator

    pa = PointerAnalysis("def f():\n    return 1\nx = f()\n")

    def boom(_self, _func_ir):
        raise TimeoutError("alarm fired")

    monkeypatch.setattr(IRTranslator, "translate_function", boom)
    with pytest.raises(TimeoutError, match="alarm fired"):
        pa.run()


def test_namedtuple_and_typing_namedtuple_support_indexing_iteration_and_unpacking():
    res = PointerAnalysis("""
from collections import namedtuple
from typing import NamedTuple

class Tag1: pass
class Tag2: pass

P1 = namedtuple("P1", ["a", "b"])
p1 = P1(Tag1(), Tag2())
u1, u2 = p1
f1 = [x for x in p1][0]

class P2(NamedTuple):
    x: object
    y: object

p2 = P2(Tag1(), Tag2())
o_attr = p2.x
o_idx = p2[1]
v1, v2 = p2
f2 = [x for x in p2][0]
is_t = isinstance(p2, tuple)
""").run()

    assert res.complete is True
    for name in ("u1", "u2", "f1", "o_idx", "v1", "v2", "f2"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name
    assert any("Tag1()" in obj for obj in _points(res, "o_attr"))


def test_custom_iter_returning_container_iter_and_reassigned_list_unpacking():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

class CustomIterList:
    def __iter__(self):
        return iter([Tag1()])

cil = list(CustomIterList())[0]

def reassigned_list(other):
    xs = [Tag2()]
    xs = other
    a, b = xs
    return a

rl_out = reassigned_list([Tag3()])
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "cil"))
    assert any("Tag3()" in obj for obj in _points(res, "rl_out"))


def test_operator_attrgetter_and_constant_str_split_preserve_attributes():
    res = PointerAnalysis("""
import operator

class Tag1: pass

class Inner:
    def __init__(self, z):
        self.z = z

class Outer:
    def __init__(self, inner):
        self.inner = inner

o = Outer(Inner(Tag1()))
ag_single = operator.attrgetter("inner")(o)
ag_dotted = operator.attrgetter("inner.z")(o)
""").run()

    assert res.complete is True
    assert any("Inner(" in obj for obj in _points(res, "ag_single"))
    assert any("Tag1()" in obj for obj in _points(res, "ag_dotted"))


def test_property_setter_and_deleter_hooks_run_without_leaking_methods():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

class PropBox:
    @property
    def val(self):
        return self._real

    @val.setter
    def val(self, value):
        self._real = value

    @val.deleter
    def val(self):
        self._deleted = Tag2()

pb = PropBox()
pb.val = Tag1()
real_v = pb._real
pv = pb.val
del pb.val
pd = pb._deleted
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "real_v"))
    pv = _points(res, "pv")
    assert any("Tag1()" in obj for obj in pv)
    assert not any("val.setter" in obj or "val.deleter" in obj for obj in pv)
    assert any("Tag2()" in obj for obj in _points(res, "pd"))


def test_collections_chainmap_and_counter_resolve_values_cleanly():
    res = PointerAnalysis("""
import collections

class Tag1: pass
class Tag2: pass
class Tag3: pass

cm = collections.ChainMap({"a": Tag1()}, {"b": Tag2()})
cm_a = cm["a"]
cm_b = cm["b"]
cm["c"] = Tag3()
cm_vals = list(cm.values())[0]
cnt = collections.Counter(["x"])
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "cm_a"))
    assert any("Tag2()" in obj for obj in _points(res, "cm_b"))
    cm_vals_pts = _points(res, "cm_vals")
    assert any("Tag1()" in obj for obj in cm_vals_pts)
    assert any("Tag2()" in obj for obj in cm_vals_pts)
    assert any("Tag3()" in obj for obj in cm_vals_pts)


def test_zip_map_and_min_max_preserve_starred_iterable_elements():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

pairs = [[Tag1(), Tag2()]]
z = list(zip(*pairs))[0]
z0 = z[0]
z1 = z[1]

def fn2(a, b):
    return b

rows = [[1], [Tag3()]]
m_out = list(map(fn2, *rows))[0]
mm_min = min(Tag1(), *[Tag2(), Tag3()])
mm_max = max(Tag1(), *[Tag2(), Tag3()])
""").run()

    assert res.complete is True
    for name in ("z0", "z1"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name
    assert any("Tag3()" in obj for obj in _points(res, "m_out"))
    for name in ("mm_min", "mm_max"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name
        assert any("Tag3()" in obj for obj in pts), name


def test_functools_partialmethod_and_weakref_dicts_resolve_cleanly():
    res = PointerAnalysis("""
import functools, weakref

class Tag1: pass
class Tag2: pass
class Tag3: pass

class WithPM:
    def f(self, a, b):
        return a
    pm = functools.partialmethod(f, Tag2())

pm_out = WithPM().pm(1)

t3 = Tag3()
wvd = weakref.WeakValueDictionary()
wvd["k"] = t3
wvd_out = wvd["k"]

wkd = weakref.WeakKeyDictionary()
wkd[t3] = Tag1()
wkd_out = wkd[t3]
""").run()

    assert res.complete is True
    assert any("Tag2()" in obj for obj in _points(res, "pm_out"))
    assert any("Tag3()" in obj for obj in _points(res, "wvd_out"))
    assert any("Tag1()" in obj for obj in _points(res, "wkd_out"))


def test_enum_subscripting_and_iteration_resolve_members_completely():
    res = PointerAnalysis("""
import enum

class Tag1: pass
class Tag2: pass

class Color(enum.Enum):
    RED = Tag1()
    BLUE = Tag2()

e_sub = Color["BLUE"].value
e_iter = list(Color)[0].value
e_for = [c.value for c in Color][0]
""").run()

    assert res.complete is True
    for name in ("e_sub", "e_iter", "e_for"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name


def test_simultaneous_swap_and_try_finally_break_continue_ssa():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

def swap_locals():
    a = Tag1()
    b = Tag2()
    a, b = b, a
    return (a, b)

sw = swap_locals()
sw_a = sw[0]
sw_b = sw[1]

def break_in_try_finally(flag):
    x = Tag1()
    for _ in [1]:
        try:
            if flag:
                x = Tag2()
                break
        finally:
            seen = x
        x = Tag3()
    return (seen, x)

bf = break_in_try_finally(True)
bf_seen = bf[0]
bf_x = bf[1]

def continue_in_try_finally(flag):
    x = Tag1()
    seen = Tag1()
    for _ in [1, 2]:
        try:
            if flag:
                x = Tag2()
                continue
        finally:
            seen = x
    return seen

cf_seen = continue_in_try_finally(True)
""").run()

    assert res.complete is True
    assert any("Tag2()" in obj for obj in _points(res, "sw_a"))
    assert any("Tag1()" in obj for obj in _points(res, "sw_b"))
    assert any("Tag2()" in obj for obj in _points(res, "bf_seen"))
    assert any("Tag2()" in obj for obj in _points(res, "bf_x"))
    assert any("Tag2()" in obj for obj in _points(res, "cf_seen"))


def test_clear_reverse_and_numeric_unary_bitwise_ops():
    res = PointerAnalysis("""
class Tag1: pass

xs = [Tag1()]
c_res = xs.clear()
r_res = xs.reverse()
inv_v = ~5
neg_v = -5
pos_v = +5
bit_v = (3 & 6) | (1 ^ 2) << 1
""").run()

    assert res.complete is True
    assert _points(res, "inv_v")
    assert _points(res, "neg_v")
    assert _points(res, "pos_v")
    assert _points(res, "bit_v")


def test_set_binary_and_inplace_operations_and_dict_popitem():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

s1 = {Tag1()}
s2 = {Tag2()}
r_and = list(s1 & s2)[0]
r_sub = list(s1 - s2)[0]
r_xor = list(s1 ^ s2)[0]
r_inter = list(s1.intersection(s2))[0]
r_diff = list(s1.difference(s2))[0]
r_sym = list(s1.symmetric_difference(s2))[0]

s3 = {Tag3()}
s3.difference_update(s2)
r_du = list(s3)[0]

s4 = {Tag1()}
s4 ^= {Tag2()}
r_ixor = list(s4)[0]

d = {"k": Tag1()}
r_pi = d.popitem()[1]
""").run()

    assert res.complete is True
    for name in ("r_and", "r_sub", "r_inter", "r_diff", "r_pi"):
        assert any("Tag1()" in obj for obj in _points(res, name)), name
    assert any("Tag3()" in obj for obj in _points(res, "r_du"))
    for name in ("r_xor", "r_sym", "r_ixor"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name


def test_str_format_format_map_percent_and_builtin_format_invoke_dunders():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

seen = []

class F:
    def __format__(self, spec):
        seen.append(Tag1())
        return "ok"

class R:
    def __str__(self):
        seen.append(Tag2())
        return "r"

class Q:
    def __repr__(self):
        seen.append(Tag3())
        return "q"

_ = format(F())
_ = "val={0}".format(F())
_ = "{k}".format_map({"k": F()})
_ = "%s %s" % (R(), Q())
r_fmt = seen[0]
""").run()

    assert res.complete is True
    pts = _points(res, "r_fmt")
    assert any("Tag1()" in obj for obj in pts)
    assert any("Tag2()" in obj for obj in pts)
    assert any("Tag3()" in obj for obj in pts)


def test_builtin_subclass_super_new_resolves_completely():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

class MyTuple(tuple):
    def __new__(cls, items, extra):
        obj = super().__new__(cls, items)
        obj._extra = extra
        return obj

mt = MyTuple([Tag1()], Tag2())
r_mt0 = mt[0]
r_mte = mt._extra
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "r_mt0"))
    assert any("Tag2()" in obj for obj in _points(res, "r_mte"))


def test_list_reordering_and_shifting_mutations_preserve_positional_reads():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

xs_rev = [Tag1(), Tag2()]
xs_rev.reverse()
r_rev0 = xs_rev[0]

xs_pop = [Tag1(), Tag2()]
xs_pop.pop(0)
r_pop0 = xs_pop[0]

xs_sort = [Tag1(), Tag2()]
xs_sort.sort()
r_sort0 = xs_sort[0]

xs_del = [Tag1(), Tag2()]
del xs_del[0]
r_del0 = xs_del[0]

xs_rem = [Tag1(), Tag2()]
xs_rem.remove(Tag1())
r_rem0 = xs_rem[0]

xs_sl = [Tag1(), Tag2()]
xs_sl[0:1] = []
r_sl0 = xs_sl[0]
""").run()

    assert res.complete is True
    for name in ("r_rev0", "r_pop0", "r_sort0", "r_del0", "r_rem0", "r_sl0"):
        pts = _points(res, name)
        assert any("Tag1()" in obj for obj in pts), name
        assert any("Tag2()" in obj for obj in pts), name


@pytest.mark.skipif(
    not hasattr(builtins, "ExceptionGroup"), reason="ExceptionGroup requires Python 3.11+"
)
def test_trystar_except_star_wraps_non_group_exception():
    res = PointerAnalysis("""
class Tag1: pass

class MyE(Exception):
    def __init__(self, p):
        self.p = p

try:
    raise MyE(Tag1())
except* MyE as eg:
    r_eg = eg.exceptions[0].p
""").run()

    assert any("Tag1()" in obj for obj in _points(res, "r_eg"))


def test_aiter_anext_dict_keys_set_ops_and_instance_fromkeys():
    res = PointerAnalysis("""
import asyncio

class Tag1: pass
class Tag2: pass
class Tag3: pass

async def ag():
    yield Tag1()

class AIter:
    def __aiter__(self):
        return self
    async def __anext__(self):
        return Tag2()

async def main():
    it1 = aiter(ag())
    v1 = await anext(it1)
    it2 = aiter(AIter())
    v2 = await anext(it2)
    return (v1, v2)

out = asyncio.run(main())
r1 = out[0]
r2 = out[1]

d1 = {"a": Tag1()}
d2 = {"b": Tag2()}
kv = list(d1.keys() | d2.keys())[0]

dfk = {}.fromkeys(["x"], Tag3())
r_fk = dfk["x"]
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "r1"))
    assert any("Tag2()" in obj for obj in _points(res, "r2"))
    assert any("'a'" in obj for obj in _points(res, "kv"))
    assert any("'b'" in obj for obj in _points(res, "kv"))
    assert any("Tag3()" in obj for obj in _points(res, "r_fk"))


def test_uncalled_nested_scope_resolves_builtins_and_module_globals():
    res = PointerAnalysis(
        """
class Tag: pass

def mod_fn():
    return Tag()

class Box:
    def method(self):
        n = len([1])
        def inner():
            a = mod_fn()
            b = len([2])
            return a, b
        return inner
""",
        analyze_all_scopes=True,
    ).run()

    assert res.complete is True
    assert any("Tag()" in obj for obj in _points(res, "a"))
    assert any("AllocKind.INTEGER" in obj for obj in _points(res, "b"))


def test_iter_getitem_fallback_dict_update_pairs_and_pep585_class_getitem():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

class Seq:
    def __init__(self, v):
        self.v = v
    def __getitem__(self, i):
        if i == 0:
            return self.v
        raise IndexError

for item in Seq(Tag1()):
    r_seq = item

d = {}
d.update(a=Tag1())
d.update([("b", Tag2())])
r_da = d["a"]
r_db = d["b"]

class Base:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

class Sub(Base):
    pass

r_sub = Sub[int]()
r_list = list[int]()
r_dict = dict[str, int]()
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "r_seq"))
    assert any("Tag1()" in obj for obj in _points(res, "r_da"))
    assert any("Tag2()" in obj for obj in _points(res, "r_db"))
    assert any("AllocKind.INSTANCE" in obj for obj in _points(res, "r_sub"))
    assert any("AllocKind.LIST" in obj for obj in _points(res, "r_list"))
    assert any("AllocKind.DICT" in obj for obj in _points(res, "r_dict"))


def test_custom_awaitable_return_yield_from_send_and_exception_super_init():
    res = PointerAnalysis("""
import asyncio
import json

class Tag1: pass
class Tag2: pass

class MyAwaitable:
    def __await__(self):
        yield
        return Tag1()

async def main():
    return await MyAwaitable()

r_await = asyncio.run(main())

class MyErr(Exception):
    def __init__(self, msg, extra, *, req=None):
        self.req = req
        super().__init__(msg, extra)

err = MyErr(Tag1(), Tag2(), req=Tag1())
r_req = err.req
r_arg0 = err.args[0]
r_arg1 = err.args[1]

seen = []
def hook(d):
    return Tag1()
def dfn(o):
    seen.append(o)
    return o

r_json_loads = json.loads("{}", object_hook=hook)
r_json_dumps = json.dumps(Tag2(), default=dfn)
r_json_seen = seen[0]
""").run()

    assert any("Tag1()" in obj for obj in _points(res, "r_await"))
    assert any("Tag1()" in obj for obj in _points(res, "r_req"))
    assert any("Tag1()" in obj for obj in _points(res, "r_arg0"))
    assert any("Tag2()" in obj for obj in _points(res, "r_arg1"))
    assert any("Tag1()" in obj for obj in _points(res, "r_json_loads"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_json_dumps"))
    assert any("Tag2()" in obj for obj in _points(res, "r_json_seen"))
    assert res.points_to_query("r_req").complete is True
    assert res.points_to_query("r_arg0").complete is True
    assert res.points_to_query("r_json_loads").complete is True
    assert res.points_to_query("r_json_dumps").complete is True


def test_yield_from_send_forwards_to_subgenerator_and_stop_iteration_value():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

def sub():
    v = yield Tag1()
    return v

def outer():
    res = yield from sub()
    return res

g = outer()
a = next(g)
try:
    g.send(Tag2())
except StopIteration as exc:
    b = exc.value
""").run()

    assert any("Tag1()" in obj for obj in _points(res, "a"))
    assert any("Tag2()" in obj for obj in _points(res, "b"))


def test_re_sub_path_rtruediv_metaclass_ns_slice_obj_match_args_and_abs_round():
    res = PointerAnalysis("""
import re
from pathlib import Path

class Tag1: pass
class Tag2: pass
class Tag3: pass

r_re_str = re.sub("a", "b", "abc")
def repl(m):
    return Tag1()
r_re_fn = re.sub("a", repl, "abc")

p = "prefix" / Path("suffix")
r_path_name = p.name

class Meta(type):
    def __new__(mcs, name, bases, ns):
        ns["injected"] = Tag2()
        return super().__new__(mcs, name, bases, ns)

class Host(metaclass=Meta):
    pass

r_meta = Host.injected

xs = [Tag1(), Tag2()]
sl = slice(0, 1)
r_slice_load = xs[sl][0]
xs[sl] = [Tag3()]
r_slice_store = xs[0]

class MatchBase:
    __match_args__ = ("x",)
    def __init__(self, x):
        self.x = x

class MatchSub(MatchBase):
    pass

match MatchSub(Tag1()):
    case MatchSub(val):
        r_match = val

class NumBox:
    def __abs__(self):
        return Tag1()
    def __round__(self, n=None):
        return Tag2()

nb = NumBox()
r_abs = abs(nb)
r_round = round(nb)
""").run()

    assert res.complete is True
    assert any("AllocKind.CONSTANT" in obj for obj in _points(res, "r_re_str"))
    assert any("Tag1()" in obj for obj in _points(res, "r_re_fn"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_path_name"))
    assert any("Tag2()" in obj for obj in _points(res, "r_meta"))
    assert any("Tag1()" in obj for obj in _points(res, "r_slice_load"))
    assert any("Tag3()" in obj for obj in _points(res, "r_slice_store"))
    assert any("Tag1()" in obj for obj in _points(res, "r_match"))
    assert any("Tag1()" in obj for obj in _points(res, "r_abs"))
    assert any("Tag2()" in obj for obj in _points(res, "r_round"))


def test_nested_def_scoping_no_cross_function_collision():
    res = PointerAnalysis(
        """
from functools import lru_cache

class Tag1: pass
class Tag2: pass

def f1():
    @lru_cache(maxsize=None)
    def _matches(a, b):
        if a == 0:
            return Tag1()
        return _matches(a + 1, b + 1)
    return _matches(0, 0)

def f2():
    def _eval():
        def _matches(rel, p, path_relative=False):
            return Tag2(), f1()
        return _matches("a", "b", path_relative=True)
    return _eval()

r_pair = f2()
r_tag2 = r_pair[0]
r_tag1 = r_pair[1]
""",
        analyze_all_scopes=True,
    ).run()

    assert res.complete is True
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    assert any("Tag1()" in obj for obj in _points(res, "r_tag1"))
    assert any("Tag2()" in obj for obj in _points(res, "r_tag2"))


def test_hashlib_usedforsecurity_bytes_mul_inspect_and_unbound_super():
    res = PointerAnalysis("""
import hashlib
import inspect

class Tag1: pass

r_hex = hashlib.md5(b"abc", usedforsecurity=False).hexdigest()
r_dig = hashlib.sha256(b"abc", usedforsecurity=False).digest()
r_dec = (b"\\x00" * 16).decode()
r_bhex = (b"\\x00" * 16).hex()

class Box:
    x = Tag1()

def fn():
    return Tag1()

pairs = inspect.getmembers(Box)
r_unwrap = inspect.unwrap(fn)()

class Base:
    @classmethod
    def mk(cls):
        return Tag1()

class Sub(Base):
    pass

sup = super(Sub)
r_super = sup.__get__(Sub(), Sub).mk()
""").run()

    assert res.complete is True
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_hex"))
    assert any("builtin_instance of 'bytes'" in obj for obj in _points(res, "r_dig"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_dec"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_bhex"))
    assert any("Tag1()" in obj for obj in _points(res, "r_unwrap"))
    assert any("Tag1()" in obj for obj in _points(res, "r_super"))


def test_native_factory_return_class_base_does_not_fail_mro_entries():
    res = PointerAnalysis("""
from nonexistent_orm import declarative_base

Base = declarative_base()

class Model(Base):
    value = 1

m = Model()
""").run()

    assert any("Model()@AllocKind.INSTANCE" in obj for obj in _points(res, "m"))
    assert not [u for u in res.unknown_details() if u.get("kind") == "base_resolution"]


def test_cooperative_init_subclass_fstr_class_frozenset_datetime_fold_and_urlencode():
    res = PointerAnalysis("""
import datetime
import urllib.parse

class Tag1: pass

class Base:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        label = f"cls={cls}"
        cls.added = Tag1()

    def __str__(self):
        return "base"

class Child(Base):
    pass

r_sub = Child.added

class MyFrozen(frozenset):
    def __new__(cls, items):
        return super().__new__(cls, items)

fs = MyFrozen([Tag1()])
r_fs = list(fs)[0]

dt = datetime.datetime(2025, 1, 1, fold=1)
tm = datetime.time(12, 0, fold=1)
r_dt_fold = dt.fold
r_tm_fold = tm.fold
r_q1 = urllib.parse.urlencode({"k": "v"})
r_q2 = urllib.parse.urlencode([("k", "v")])
""").run()

    assert res.complete is True
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    assert any("Tag1()" in obj for obj in _points(res, "r_sub"))
    assert any("Tag1()" in obj for obj in _points(res, "r_fs"))
    assert any("AllocKind.CONSTANT" in obj for obj in _points(res, "r_dt_fold"))
    assert any("AllocKind.CONSTANT" in obj for obj in _points(res, "r_tm_fold"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_q1"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "r_q2"))


def test_for_loop_sentinel_does_not_leak_none_or_trigger_spurious_callee_empty():
    res = PointerAnalysis("""
try:
    from nonexistent_pkg import option
except ImportError:
    option = lambda name: (lambda fn: fn)

def id_fn(v):
    return v

def apply(f):
    decorators = [option("a"), option("b")]
    for d in decorators:
        f = d(f)
    return f

@apply
def g():
    return id_fn

for item in [id_fn]:
    loop_res = item

after_res = g()
""").run()

    loop_pts = _points(res, "loop_res")
    assert any("id_fn" in obj for obj in loop_pts)
    assert not any("= None@" in obj for obj in loop_pts)
    assert not [u for u in res.unknown_details() if u.get("kind") == "callee_empty"]


def test_class_bases_and_mro_attributes_resolve_hierarchies():
    res = PointerAnalysis("""
class Base:
    pass

class Mid(Base):
    pass

class Leaf(Mid):
    pass

class MyStr(str):
    pass

class Plain:
    pass

leaf_b0 = Leaf.__bases__[0]
leaf_m1 = Leaf.__mro__[1]
leaf_mro_all = [c for c in Leaf.__mro__][0]
mystr_b0 = MyStr.__bases__[0]
plain_b0 = Plain.__bases__[0]
""").run()

    assert res.complete is True
    assert any("class Mid" in obj for obj in _points(res, "leaf_b0"))
    assert any("class Mid" in obj for obj in _points(res, "leaf_m1"))
    mro_all = _points(res, "leaf_mro_all")
    assert any("class Leaf" in obj for obj in mro_all)
    assert any("class Mid" in obj for obj in mro_all)
    assert any("class Base" in obj for obj in mro_all)
    assert any("<builtin_function 'str'>" in obj for obj in _points(res, "mystr_b0"))
    assert any("<builtin_function 'object'>" in obj for obj in _points(res, "plain_b0"))


def test_contextlib_abstract_managers_nullcontext_and_re_class_getitem():
    res = PointerAnalysis("""
import contextlib
import re

class Tag1: pass
class Tag2: pass

Pat = re.Pattern[str]
Mat = re.Match[str]

class MyCM(contextlib.AbstractContextManager):
    def __enter__(self):
        return Tag1()

with MyCM() as cm_val:
    pass

with contextlib.nullcontext(Tag2()) as nc_val:
    pass

class MyACM(contextlib.AbstractAsyncContextManager):
    async def __aenter__(self):
        return Tag1()

async def run_async():
    async with MyACM() as acm_val:
        return acm_val

async_coro = run_async()
""").run()

    assert res.complete is True
    assert any("Tag1()" in obj for obj in _points(res, "cm_val"))
    assert any("Tag2()" in obj for obj in _points(res, "nc_val"))
    assert not res.unknown_details()


def test_asyncio_gather_starred_wait_for_shield_and_to_thread():
    res = PointerAnalysis("""
import asyncio

class Tag1: pass
class Tag2: pass
class Tag3: pass

def worker(fn, arg):
    return fn(arg)

def cb(v):
    return v

async def c1():
    return Tag1()

async def c2():
    return Tag2()

async def main():
    coros = [c1(), c2()]
    g = await asyncio.gather(*coros)
    g_elem = g[0]
    wf = await asyncio.wait_for(c1(), timeout=1.0)
    sh = await asyncio.shield(c2())
    th = await asyncio.to_thread(worker, cb, Tag3())
    return g_elem, wf, sh, th

res_tuple = asyncio.run(main())
""").run()

    assert res.complete is True
    g_pts = _points(res, "g_elem")
    assert any("Tag1()" in obj for obj in g_pts)
    assert any("Tag2()" in obj for obj in g_pts)
    assert any("Tag1()" in obj for obj in _points(res, "wf"))
    assert any("Tag2()" in obj for obj in _points(res, "sh"))
    assert any("Tag3()" in obj for obj in _points(res, "th"))


def test_input_exit_and_quit_builtins_are_modeled():
    res = PointerAnalysis("""
class Prompt:
    def __init__(self, label):
        self.label = label

    def __str__(self):
        return self.label

val = input(Prompt("name: "))
stripped = val.strip()
if False:
    exit(0)
    quit(1)
""").run()

    assert res.complete is True
    assert any("AllocKind.STRING" in obj for obj in _points(res, "val"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "stripped"))
    assert not res.unknown_details()


def test_class_subclasses_discovers_direct_subclasses_monotonically():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass

class Base:
    def m(self):
        return None

all_subs = Base.__subclasses__()

class First(Base):
    def m(self):
        return Tag1()

class Second(Base):
    def m(self):
        return Tag2()

first_item = Base.__subclasses__()[0]
res_indexed = first_item().m()
res_loop = None
for sub_cls in all_subs:
    res_loop = sub_cls().m()
""").run()

    assert res.complete is True
    assert not res.unknown_details()
    for var_name in ("res_indexed", "res_loop"):
        pts = _points(res, var_name)
        assert any("Tag1()" in obj for obj in pts), var_name
        assert any("Tag2()" in obj for obj in pts), var_name


def test_class_attribute_descriptors_and_explicit_descriptor_builtins():
    res = PointerAnalysis("""
class Tag1: pass
class Tag2: pass
class Tag3: pass

class CustomClassMethod:
    def __init__(self, fn):
        self.__func__ = fn

    def __get__(self, inst, owner=None):
        def bound(*args, **kwargs):
            return self.__func__(owner, *args, **kwargs)

        return bound

def raw_custom(cls, v):
    return cls.marker

def raw_classmethod(cls, v):
    return cls.marker

def raw_staticmethod(v):
    return v

def raw_get(self):
    return self._stored

def raw_set(self, v):
    self._stored = v

def raw_del(self):
    self._deleted = Tag3()

class Base:
    marker = Tag1()
    custom_cm = CustomClassMethod(raw_custom)
    cm = classmethod(raw_classmethod)
    st = staticmethod(raw_staticmethod)
    prop = property(raw_get, raw_set, raw_del)

class Sub(Base):
    marker = Tag2()

fn_custom = Sub.custom_cm
fn_cm = Sub.cm
fn_st = Sub.st
res_custom = Sub.custom_cm(Tag1())
res_cm = Sub.cm(Tag1())
res_inst_cm = Sub().cm(Tag1())
res_st = Sub.st(Tag3())
res_inst_st = Sub().st(Tag2())

sub_inst = Sub()
sub_inst.prop = Tag1()
res_prop_get = sub_inst.prop
del sub_inst.prop
res_prop_del = sub_inst._deleted
cls_prop = Sub.prop
""").run()

    assert res.complete is True
    assert not res.unknown_details()
    assert any("static_helper" in obj or "raw_staticmethod" in obj for obj in _points(res, "fn_st"))
    assert not any("raw_custom" in obj or "raw_classmethod" in obj for obj in _points(res, "fn_st"))
    assert any("Tag2()" in obj for obj in _points(res, "res_custom"))
    assert any("Tag2()" in obj for obj in _points(res, "res_cm"))
    assert any("Tag2()" in obj for obj in _points(res, "res_inst_cm"))
    assert any("Tag3()" in obj for obj in _points(res, "res_st"))
    assert any("Tag2()" in obj for obj in _points(res, "res_inst_st"))
    assert any("Tag1()" in obj for obj in _points(res, "res_prop_get"))
    assert any("Tag3()" in obj for obj in _points(res, "res_prop_del"))
    assert any("property(" in obj for obj in _points(res, "cls_prop"))


def test_polymorphic_callsite_isolates_self_per_receiver_method():
    res = PointerAnalysis("""
class TagA: pass
class TagB: pass

class BoxA:
    def __init__(self, v):
        self.v = v

    def get(self):
        self.seen_a = self.v
        return self.v

    def gen(self):
        yield self.v

class BoxB:
    def __init__(self, v):
        self.v = v

    def get(self):
        self.seen_b = self.v
        return self.v

    def gen(self):
        yield self.v

a = BoxA(TagA())
b = BoxB(TagB())
for obj in (a, b):
    got = obj.get()
    gen_item = next(obj.gen())

seen_a = a.seen_a
seen_b = b.seen_b
""").run()

    assert res.complete is True
    assert any("TagA()" in obj for obj in _points(res, "seen_a"))
    assert not any("TagB()" in obj for obj in _points(res, "seen_a"))
    assert any("TagB()" in obj for obj in _points(res, "seen_b"))
    assert not any("TagA()" in obj for obj in _points(res, "seen_b"))


def test_namedtuple_string_specs_inherited_dataclass_factory_and_dict_subclasses():
    res = PointerAnalysis("""
from collections import namedtuple
import dataclasses
import typing
from typing import TypedDict as TDType

class Tag1: pass
class Tag2: pass
class Tag3: pass

PtSpace = namedtuple("PtSpace", "x y")
pt1 = PtSpace(Tag1(), Tag2())
pt1_x, pt1_y = pt1

PtComma = namedtuple("PtComma", "a, b")
pt2 = PtComma(Tag1(), Tag2())
pt2_a, pt2_b = pt2

class MyDict(dict):
    pass

md1 = MyDict({"k": Tag1()})["k"]
md2 = MyDict(k=Tag2())["k"]

class MyTD(TDType, total=False):
    val: object

td_v = MyTD(val=Tag3())["val"]

def make_tag():
    return Tag1()

@dataclasses.dataclass
class BaseDC:
    a: object = dataclasses.field(default_factory=make_tag)

@dataclasses.dataclass(kw_only=True)
class ChildDC(BaseDC):
    b: object

cdc = ChildDC(b=Tag2())
cdc_a = cdc.a
cdc_b = cdc.b
""").run()

    assert res.complete is True
    assert not res.unknown_details()
    assert any("Tag1()" in obj for obj in _points(res, "pt1_x"))
    assert any("Tag2()" in obj for obj in _points(res, "pt1_y"))
    assert any("Tag1()" in obj for obj in _points(res, "pt2_a"))
    assert any("Tag2()" in obj for obj in _points(res, "pt2_b"))
    assert any("Tag1()" in obj for obj in _points(res, "md1"))
    assert any("Tag2()" in obj for obj in _points(res, "md2"))
    assert any("Tag3()" in obj for obj in _points(res, "td_v"))
    assert any("Tag1()" in obj for obj in _points(res, "cdc_a"))
    assert any("Tag2()" in obj for obj in _points(res, "cdc_b"))


def test_bare_lru_cache_and_stdlib_keyword_signatures():
    res = PointerAnalysis("""
import functools
import glob
import io
import json
import pathlib
import tempfile

class Tag1: pass
class Tag2: pass

@functools.lru_cache
def bare_cached(v):
    return v

@functools.lru_cache(maxsize=4)
def paren_cached(v):
    return v

class Box:
    @classmethod
    @functools.lru_cache
    def cls_cached(cls, v):
        return (cls, v)

r_bare = bare_cached(Tag1())
r_paren = paren_cached(Tag2())
r_cls = Box.cls_cached(Tag1())

loaded = json.load(io.StringIO("{}"), strict=False)
matches = glob.glob("*.py", root_dir=".", recursive=True, include_hidden=True)
with tempfile.TemporaryDirectory(prefix="p_", ignore_cleanup_errors=True, delete=False) as td:
    rel = pathlib.Path(td).relative_to("/", walk_up=True)

s_slice = "hello"[1:].upper()
b_slice = b"hello"[1:].hex()
t_slice_0 = (Tag1(), Tag2())[1:][0]
f_val = float(1)

class CustomSlicer:
    def __getitem__(self, item):
        return Tag1()

c_slice = CustomSlicer()[1:2]
""").run()

    assert res.complete is True
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    assert any("Tag1()" in obj for obj in _points(res, "r_bare"))
    assert any("Tag2()" in obj for obj in _points(res, "r_paren"))
    assert any("AllocKind.TUPLE" in obj for obj in _points(res, "r_cls"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "s_slice"))
    assert any("AllocKind.STRING" in obj for obj in _points(res, "b_slice"))
    assert any("Tag1()" in obj for obj in _points(res, "t_slice_0"))
    assert any("Tag2()" in obj for obj in _points(res, "t_slice_0"))
    assert any("Tag1()" in obj for obj in _points(res, "c_slice"))
    assert any("AllocKind.FLOAT" in obj for obj in _points(res, "f_val"))


def test_precise_kwargs_unpacking_and_forwarding_no_smearing() -> None:
    res = PointerAnalysis("""
class ConvMarker: pass
class DynMarker: pass
class DefaultMarker: pass

def target(name=None, converter=None, default=DefaultMarker()):
    return converter, default

def middle(*args, **kwargs):
    return target(*args, **kwargs)

def outer(*args, **kwargs):
    return middle(*args, **kwargs)

out_conv, out_default = outer("port", converter=ConvMarker())

dyn = {}
key_name = input()
dyn[key_name] = DynMarker()
dyn_conv, dyn_default = target(**dyn)
""").run()

    assert res.complete is True
    assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    conv_pts = _points(res, "out_conv")
    default_pts = _points(res, "out_default")
    assert any("ConvMarker" in obj for obj in conv_pts)
    assert not any("ConvMarker" in obj for obj in default_pts)
    assert any("DefaultMarker" in obj for obj in default_pts)
    assert any("DynMarker" in obj for obj in _points(res, "dyn_conv"))
    assert any("DynMarker" in obj for obj in _points(res, "dyn_default"))


def test_dataclass_multi_field_default_factory_order_independent() -> None:
    """Every dataclass field keeps its own reactive default_factory callback across schedules."""
    source = """
from dataclasses import dataclass, field

class BoxTag:
    pass

def make_box():
    return [BoxTag()]

@dataclass
class Holder:
    items: list = field(default_factory=make_box)
    flag: bool = field(default=False)

h = Holder()
out_items = h.items
out_first = h.items[0]
out_flag = h.flag
"""
    results = [
        PointerAnalysis(source, k=1, worklist_policy=policy, worklist_seed=seed).run()
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 7))
    ]
    for res in results:
        assert res.complete is True
        assert any("AllocKind.LIST" in obj for obj in _points(res, "out_items"))
        assert any("BoxTag()" in obj for obj in _points(res, "out_first"))
        assert not any("False" in obj for obj in _points(res, "out_items"))
        assert any("False" in obj for obj in _points(res, "out_flag"))
        assert _points(res, "out_items") == _points(results[0], "out_items")
        assert _points(res, "out_first") == _points(results[0], "out_first")


def test_nested_global_and_nonlocal_bindings_are_worklist_order_independent() -> None:
    """Free globals and nonlocal bindings never create disconnected phantom registers."""
    source = """
class GlobalTag:
    pass

class NonlocalTag:
    pass

def outer(v):
    state = None

    def reader(x):
        return (x[:LIMIT], LATE_OBJ)

    def mutator():
        nonlocal state
        state = NonlocalTag()
        return state

    return reader(v), mutator(), state

LIMIT = 16
LATE_OBJ = GlobalTag()
"""
    results = [
        PointerAnalysis(
            source,
            k=1,
            analyze_all_scopes=True,
            worklist_policy=policy,
            worklist_seed=seed,
        ).run()
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 11))
    ]
    for res in results:
        assert any("16" in obj for obj in res.points_to("LIMIT", scope="__main__.outer.reader"))
        assert any(
            "GlobalTag()" in obj for obj in res.points_to("LATE_OBJ", scope="__main__.outer.reader")
        )
        assert any("NonlocalTag()" in obj for obj in res.points_to("state", scope="__main__.outer"))
        assert res.points_to("LIMIT", scope="__main__.outer.reader") == results[0].points_to(
            "LIMIT", scope="__main__.outer.reader"
        )
        assert res.points_to("state", scope="__main__.outer") == results[0].points_to(
            "state", scope="__main__.outer"
        )


def test_str_split_mixed_constant_and_dynamic_is_monotone_and_order_independent() -> None:
    """Non-constant receiver strings must not suppress constant split results."""
    source = """
from pathlib import Path

def pick(flag, dynamic_text):
    text = "alpha/beta" if flag else dynamic_text
    parts = text.split("/")
    return parts[0], parts[1]

a, b = pick(True, str(object()))
p_stem = Path("dir/file.txt").stem
"""
    results = [
        PointerAnalysis(source, k=1, worklist_policy=policy, worklist_seed=seed).run()
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 5))
    ]
    for res in results:
        assert any("alpha" in obj or "AllocKind.CONSTANT" in obj for obj in _points(res, "a"))
        assert any("AllocKind.STRING" in obj for obj in _points(res, "a"))
        assert _points(res, "a") == _points(results[0], "a")
        assert _points(res, "b") == _points(results[0], "b")
        assert _points(res, "p_stem") == _points(results[0], "p_stem")


def test_ssa_guard_does_not_narrow_reassigned_variable_or_shadowed_module_tuple() -> None:
    """Branch guards bind to the SSA version tested, and skip locally shadowed module tuples."""
    source = """
class Sentinel:
    pass

class OuterA:
    pass

class OuterB:
    pass

TYPES = (OuterA, OuterB)

def check_reassigned():
    x = Sentinel()
    ok = x is not None
    x = None
    if ok:
        return x
    return Sentinel()

def check_reassigned_isinstance():
    x = OuterA()
    ok = isinstance(x, OuterA)
    x = OuterB()
    if ok:
        return x
    return OuterA()

def check_shadowed_tuple(val):
    class OuterA:
        pass
    if isinstance(val, TYPES):
        return val
    return 0

r_none = check_reassigned()
r_reinst = check_reassigned_isinstance()
r_shadow = check_shadowed_tuple(OuterA())
"""
    res = PointerAnalysis(source, k=1).run()
    assert any("None" in obj for obj in _points(res, "r_none"))
    assert any("OuterB()" in obj for obj in _points(res, "r_reinst"))
    assert any("OuterA()" in obj for obj in _points(res, "r_shadow"))


def test_isinstance_collections_abc_and_guard_order_invariance() -> None:
    """collections.abc virtual ABCs preserve built-in containers and stay order-invariant."""
    source = """
from collections.abc import Iterable, Mapping, Sequence

class ValueTag:
    pass

tag = ValueTag()
d = {"k": tag}
xs = [tag]
s = "hello"

res_map = None
if isinstance(d, Mapping):
    res_map = d["k"]

res_seq = None
if isinstance(xs, Sequence):
    res_seq = xs[0]

res_iter = None
if isinstance(s, Iterable):
    res_iter = s
"""
    results = [
        PointerAnalysis(source, k=1, worklist_policy=policy, worklist_seed=seed).run()
        for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 3))
    ]
    for res in results:
        assert any("ValueTag()" in obj for obj in _points(res, "res_map"))
        assert any("ValueTag()" in obj for obj in _points(res, "res_seq"))
        assert any("'hello'" in obj for obj in _points(res, "res_iter"))
        assert _points(res, "res_map") == _points(results[0], "res_map")
        assert _points(res, "res_seq") == _points(results[0], "res_seq")
        assert _points(res, "res_iter") == _points(results[0], "res_iter")


def test_list_length_mutations_and_dynamic_bytes_indexing_are_sound() -> None:
    """append/extend/pop invalidate literal negative offsets, and bytes[i] yields int."""
    source = """
class TagA: pass
class TagB: pass
class TagC: pass

a = TagA()
b = TagB()
c = TagC()

xs_pop = [a, b]
xs_pop.pop()
r_pop_neg1 = xs_pop[-1]

xs_app = [a, b]
xs_app.append(c)
r_app_neg2 = xs_app[-2]
r_app_pos0 = xs_app[0]

xs_ext = [a, b]
xs_ext.extend([c])
r_ext_neg2 = xs_ext[-2]

raw = b"xyz"
idx = len(xs_app)
r_byte = raw[idx]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert res.complete is True
        assert any("TagA()" in obj for obj in _points(res, "r_pop_neg1"))
        assert any("TagB()" in obj for obj in _points(res, "r_app_neg2"))
        assert any("TagA()" in obj for obj in _points(res, "r_app_pos0"))
        assert not any("TagB()" in obj for obj in _points(res, "r_app_pos0"))
        assert any("TagB()" in obj for obj in _points(res, "r_ext_neg2"))
        assert any("AllocKind.INTEGER" in obj for obj in _points(res, "r_byte"))


def test_modular_summary_hydrates_ssa_guard_constraints(tmp_path) -> None:
    """Hydrated module summaries must keep SSA GuardNarrowConstraint subscriptions active."""
    helper = tmp_path / "helper.py"
    helper.write_text(
        """
def wrap(cls=None):
    def do_wrap(c):
        return c
    if cls is None:
        return do_wrap
    return do_wrap(cls)

@wrap
class HelperCls:
    pass
""",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
from helper import wrap

@wrap
class EntryCls:
    pass

inst = EntryCls()
""",
        encoding="utf-8",
    )
    for k in (0, 1):
        res_mod = PointerAnalysis.from_project(
            entry, project_path=tmp_path, k=k, modular_summaries=True
        ).run()
        res_full = PointerAnalysis.from_project(
            entry, project_path=tmp_path, k=k, modular_summaries=False
        ).run()
        assert any("EntryCls" in obj for obj in res_mod.points_to("EntryCls", scope="entry"))
        assert any("EntryCls()" in obj for obj in res_mod.points_to("inst", scope="entry"))
        assert res_mod.points_to("inst", scope="entry") == res_full.points_to("inst", scope="entry")


def test_polymorphic_dict_update_module_getattr_and_os_direntry(tmp_path) -> None:
    """Polymorphic dict.update, multi-caller PEP 562 __getattr__, and os.DirEntry work cleanly."""
    dyn_mod = tmp_path / "dyn_mod.py"
    dyn_mod.write_text(
        """
class DynVal:
    pass

def __getattr__(name):
    return DynVal()
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import os
import dyn_mod

class Base:
    def __init__(self):
        self._tag = 1

class SubDict(Base, dict):
    def __init__(self, mapping=None):
        super().__init__()
        self.update(mapping or {})

class Item1:
    def run(self):
        return 1

class Item2:
    def run(self):
        return 2

d1 = SubDict({"a": Item1()})
d2 = SubDict({"b": Item2()})
out1 = d1["a"].run()
out2 = d2["b"].run()

def f1():
    return dyn_mod.alpha

def f2():
    return dyn_mod.alpha

g1 = f1()
g2 = f2()

for ent in os.scandir("."):
    is_d = ent.is_dir(follow_symlinks=False)
    is_f = ent.is_file(follow_symlinks=False)
""",
        encoding="utf-8",
    )
    for k in (0, 1):
        res = PointerAnalysis.from_project(entry, project_path=tmp_path, k=k).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert any("1" in obj for obj in res.points_to("out1", scope="main"))
        assert any("2" in obj for obj in res.points_to("out2", scope="main"))
        assert any("DynVal()" in obj for obj in res.points_to("g1", scope="main"))
        assert any("DynVal()" in obj for obj in res.points_to("g2", scope="main"))


def test_vars_reactive_no_mro_method_leak_and_order_invariant() -> None:
    """vars(inst) must expose own instance attributes reactively without leaking class methods."""
    source = """
class Box:
    def __init__(self, x, **extra):
        self.x = x
        vars(self).update(extra)

    def helper_method(self):
        return 1

    def dump(self):
        d = vars(self)
        keys = []
        vals = []
        for k, v in d.items():
            keys.append(k)
            vals.append(v)
        return keys, vals

class Marker:
    pass

class ExtraVal:
    pass

b = Box(Marker(), extra=ExtraVal())
b.later = ExtraVal()
ks, vs = b.dump()
k_elem = ks[0]
v_elem = vs[0]
extra_attr = b.extra
"""
    results = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        v_pts = res.points_to("v_elem")
        k_pts = res.points_to("k_elem")
        extra_pts = res.points_to("extra_attr")
        assert any("Marker()" in o for o in v_pts)
        assert any("ExtraVal()" in o for o in v_pts)
        assert any("ExtraVal()" in o for o in extra_pts)
        assert not any("__init__" in o or "helper_method" in o for o in v_pts)
        assert not any("__init__" in o or "helper_method" in o for o in k_pts)
        results[policy] = (k_pts, v_pts, extra_pts)
    assert results["fifo"] == results["lifo"]


def test_dir_reactive_object_fields_and_no_unknown_name_order_invariant() -> None:
    """dir(inst) must react to late attribute writes and never emit '<unknown>'."""
    source = """
class Item:
    pass

def inspect(x, dyn_name):
    names = dir(x)
    setattr(x, dyn_name, 1)
    x.late_attr = 2
    return names[0]

def unknown_str():
    return "dyn" if True else str(1)

item = Item()
item.early_attr = 0
out = inspect(item, unknown_str())
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        pts = res.points_to("out")
        assert any("late_attr" in o for o in pts)
        assert any("early_attr" in o for o in pts)
        assert not any("<unknown>" in o for o in pts)
        pts_by_policy[policy] = pts
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]


def test_namedtuple_fields_and_init_reactive_order_invariant() -> None:
    """namedtuple field specs and instance initialization must be worklist-order invariant."""
    source = """
from collections import namedtuple

Category = namedtuple("Category", ["name", "items"])

class Payload:
    pass

def build():
    c = Category(name="tags", items=[Payload()])
    return c.items[0], list(c._asdict().keys())[0]

item_out, key_out = build()
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        item_pts = res.points_to("item_out")
        key_pts = res.points_to("key_out")
        assert any("Payload()" in o for o in item_pts)
        assert any("name" in o or "items" in o for o in key_pts)
        pts_by_policy[policy] = (item_pts, key_pts)
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]


def test_dynamic_type_name_reactive_order_invariant() -> None:
    """3-arg type(name, bases, ns) must resolve dynamic names identically under FIFO and LIFO."""
    source = """
class Base:
    pass

class Tag:
    pass

_SENTINEL = type("_Sentinel", (Base,), {"tag": Tag()})
inst = _SENTINEL()
out = inst.tag
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        cls_pts = res.points_to("_SENTINEL")
        out_pts = res.points_to("out")
        assert any("_Sentinel" in o for o in cls_pts)
        assert not any("<dynamic_type>" in o for o in cls_pts)
        assert any("Tag()" in o for o in out_pts)
        pts_by_policy[policy] = (cls_pts, out_pts)
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]


def test_pending_class_call_multi_context_enum_order_invariant() -> None:
    """Pending class-call subscriptions must be scoped by (scope, context) across call sites."""
    source = """
from enum import Enum

class Status(str, Enum):
    READY = "ready"
    FAILED = "failed"

def parse_status(raw):
    return Status(raw)

def c1():
    return parse_status("ready")

def c2():
    return parse_status("failed")

def c3():
    return parse_status("ready")

r1 = c1()
r2 = c2()
r3 = c3()
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, analyze_all_scopes=True, worklist_policy=policy).run()
        pts_by_policy[policy] = (
            res.points_to("r1"),
            res.points_to("r2"),
            res.points_to("r3"),
        )
        for pts in pts_by_policy[policy]:
            assert pts
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]


def test_super_class_cell_isolated_across_sibling_classes_audit_mode() -> None:
    """Implicit __class__ cell must stay per defining class and never leak via module globals."""
    source = """
from nonexistent_external_pkg import BaseLayer

class Linear(BaseLayer):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

class ColumnLinear(Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features)

class Norm(BaseLayer):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

x = ColumnLinear(4, 8)
y = Norm(4)
"""
    res = PointerAnalysis(source, k=1, analyze_all_scopes=True).run()
    invalid = [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
    assert not invalid


@pytest.mark.parametrize("policy", ["fifo", "lifo", "random"])
def test_dynamic_lookup_uses_class_mro_and_descriptor_binding(policy):
    result = PointerAnalysis(
        """
class Marker: pass
plain = Marker()
computed = Marker()
late = Marker()
class Base:
    field = plain
    @property
    def prop(self):
        return computed
    def method(self):
        return self
class Derived(Base): pass
obj = Derived()
name = input()
candidate = getattr(obj, name)
class_candidate = getattr(Derived, name)
selected = candidate()
Base.added = late
exact = obj.field
""",
        worklist_policy=policy,
    ).run()
    plain, computed, late = (_points(result, n) for n in ("plain", "computed", "late"))
    assert plain and computed and late
    assert plain | computed | late <= _points(result, "candidate")
    assert plain | late <= _points(result, "class_candidate")
    assert _points(result, "obj") <= _points(result, "selected")
    assert _points(result, "exact") == plain


def test_inherited_and_unbound_attribute_protocol_methods():
    result = PointerAnalysis("""
class Marker: pass
class Box: pass
marker = Marker()
box = Box()
box.__setattr__("first", marker)
bound = box.__getattribute__("first")
Box.__setattr__(box, "second", marker)
unbound = Box.__getattribute__(box, "second")
type.__setattr__(Box, "shared", marker)
on_type = type.__getattribute__(Box, "shared")
inherited = box.shared
""").run()
    marker = _points(result, "marker")
    assert marker
    for name in ("bound", "unbound", "on_type", "inherited"):
        assert marker <= _points(result, name)
    assert not result.unknown_details()


def test_unknown_attribute_writes_reach_subclasses_and_slots():
    result = PointerAnalysis("""
class Marker: pass
class Base: pass
class Derived(Base): pass
class Slotted:
    __slots__ = ("item",)
marker = Marker()
name = input()
setattr(Base, name, marker)
via_class = Derived.item
via_instance = Derived().item
obj = Slotted()
setattr(obj, name, marker)
via_slot = obj.item
""").run()
    marker = _points(result, "marker")
    assert marker
    for name in ("via_class", "via_instance", "via_slot"):
        assert marker <= _points(result, name)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_explicit_iterator_protocol_and_reverse_identity(policy):
    result = PointerAnalysis(
        """
class Marker: pass
marker = Marker()
it = iter([marker])
again = iter(it)
class Backwards:
    def __reversed__(self):
        return it
back = reversed(Backwards())
item = it.__next__()
mapped = map(lambda x: x, [marker]).__next__()
filtered = filter(None, [marker]).__next__()
counted = enumerate([marker]).__next__()[1]
zipped = zip([marker]).__next__()[0]
reverse_item = reversed([marker]).__next__()
sentinel_item = iter(lambda: marker, None).__next__()
explicit = [marker].__iter__().__next__()
""",
        worklist_policy=policy,
    ).run()
    it = _points(result, "it")
    assert it and it <= _points(result, "again") and it <= _points(result, "back")
    marker = _points(result, "marker")
    assert marker
    for name in (
        "item",
        "mapped",
        "filtered",
        "counted",
        "zipped",
        "reverse_item",
        "sentinel_item",
        "explicit",
    ):
        assert marker <= _points(result, name), name
    assert not result.unknown_details()


def test_dataclass_factories_use_bound_methods_and_resolved_names():
    result = PointerAnalysis("""
from dataclasses import dataclass, field
class Marker: pass
left = Marker()
right = Marker()
values = [left]
iterator = iter([right])
def list():
    return right
@dataclass
class Record:
    popped: object = field(default_factory=values.pop)
    advanced: object = field(default_factory=iterator.__next__)
    shadowed: object = field(default_factory=list)
    frozen: object = field(default_factory=frozenset)
record = Record()
popped_result = record.popped
advanced_result = record.advanced
shadowed_result = record.shadowed
factory_type = type(record.frozen)
expected_type = frozenset
""").run()
    assert _points(result, "left") == _points(result, "popped_result")
    assert _points(result, "right") == _points(result, "advanced_result")
    assert _points(result, "right") == _points(result, "shadowed_result")
    assert result.alias_status("factory_type", "expected_type") is AliasStatus.ALIASES


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_bound_builtin_keeps_its_receiver_after_escaping(policy):
    result = PointerAnalysis(
        """
from atexit import register
class Marker: pass
marker = Marker()
def make():
    items = []
    return items, items.append
def invoke(fn, key):
    data = {}
    return fn(key)
def lookup():
    data = {"key": marker}
    return invoke(data.get, "key")
items, callback = make()
owner = callback.__self__
callback.__call__(marker)
appended = items[0]
read = lookup()
events = []
register(events.append, marker)
registered = events[0]
""",
        worklist_policy=policy,
    ).run()
    marker = _points(result, "marker")
    assert marker and marker <= _points(result, "appended")
    assert marker <= _points(result, "read")
    assert marker <= _points(result, "registered")
    assert _points(result, "items") == _points(result, "owner")


@pytest.mark.parametrize("lazy", [True, False])
def test_star_import_explicit_private_export_and_builtin_stub(tmp_path, lazy):
    (tmp_path / "source.py").write_text(
        'def _identity(value): return value\n__all__ = []\n__all__.append("_identity")\n',
        encoding="utf8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        """
from source import *
from itertools import *
from itertools import repeat as repeat_one
class Marker: pass
marker = Marker()
private = _identity(marker)
first = next(accumulate([marker]))
repeated = next(repeat_one(marker, 1))
""",
        encoding="utf8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, lazy_ir_construction=lazy
    ).run()
    marker = _points(result, "marker")
    assert marker
    for name in ("private", "first", "repeated"):
        assert marker <= _points(result, name), name


def test_namespace_view_constant_reads_keep_dynamic_writes_but_exclude_other_fields():
    result = PointerAnalysis("""
class Marker: pass
obj = Marker()
exact = Marker()
dynamic = Marker()
other = Marker()
namespace = vars(obj)
obj.first = exact
obj.second = other
namespace[input()] = dynamic
selected = obj.__dict__["first"]
""").run()
    selected = _points(result, "selected")
    assert _points(result, "exact") | _points(result, "dynamic") <= selected
    assert _points(result, "other").isdisjoint(selected)


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_live_dict_view_proxies_and_chainmap_child_keywords(policy):
    result = PointerAnalysis(
        """
from collections import ChainMap
class Marker: pass
marker = Marker()
data = {}
keys_proxy = data.keys().mapping
items_proxy = data.items().mapping
values_proxy = data.values().mapping
data["late"] = marker
from_keys = keys_proxy["late"]
from_items = items_proxy.get("late")
from_values = next(iter(values_proxy.values()))
child = ChainMap({}).new_child(item=marker)
from_child = child["item"]
""",
        worklist_policy=policy,
    ).run()
    marker = _points(result, "marker")
    assert marker
    for name in ("from_keys", "from_items", "from_values", "from_child"):
        assert marker <= _points(result, name)
    assert _points(result, "data").isdisjoint(_points(result, "items_proxy"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_namedtuple_metadata_and_field_preserving_replacement(policy):
    result = PointerAnalysis(
        """
from typing import NamedTuple
class Marker: pass
first = Marker()
second = Marker()
replacement = Marker()
class Pair(NamedTuple):
    x: object
    y: object = second
default_y = Pair._field_defaults["y"]
field = Pair._fields[1]
original = Pair(first)
as_dict = original._asdict()
from_dict = as_dict["x"]
updated = original._replace(x=replacement)
kept = updated.y
changed = updated.x
""",
        worklist_policy=policy,
    ).run()
    assert _points(result, "default_y") == _points(result, "second")
    assert any("'y'" in obj for obj in _points(result, "field"))
    assert _points(result, "first") == _points(result, "from_dict")
    assert _points(result, "second") == _points(result, "kept")
    assert _points(result, "replacement") == _points(result, "changed")
    assert _points(result, "updated").isdisjoint(_points(result, "original"))
    assert not result.unknown_details()


@pytest.mark.parametrize("module", ["typing", "typing_extensions"])
def test_functional_namedtuple_projects_names_from_typed_pairs(module):
    result = PointerAnalysis(f"""
from {module} import NamedTuple
class Marker: pass
left = Marker()
right = Marker()
Pair = NamedTuple("Pair", [("x", object), ("y", object)])
pair = Pair(left, right)
value = pair.y
field = Pair._fields[0]
""").run()
    assert _points(result, "right") and _points(result, "right") == _points(result, "value")
    assert any("'x'" in obj for obj in _points(result, "field"))
    assert not result.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_dataclass_initvar_and_namedtuple_starred_sources(policy):
    result = PointerAnalysis(
        """
from dataclasses import dataclass, InitVar
from typing import NamedTuple
class A: pass
class B: pass
left = A()
right = B()
@dataclass
class Record:
    first: object
    second: InitVar[object]
    def __post_init__(self, second):
        self.value = second
class Options:
    def keys(self): return ["second"]
    def __getitem__(self, name): return right
class Pair(NamedTuple):
    x: object
    y: object
fixed = Record(*(right, left)).value
dynamic = Record(*[left], right).value
named = Record(left, **{"second": right}).value
custom = Record(left, **Options()).value
pair = Pair(*[left], right)
attr_value = pair.y
indexed = pair[1]
""",
        k=1,
        worklist_policy=policy,
    ).run()
    left, right = _points(result, "left"), _points(result, "right")
    assert left and right and left.isdisjoint(right)
    assert _points(result, "fixed") == left
    for name in ("dynamic", "named", "custom", "attr_value", "indexed"):
        assert right <= _points(result, name), name


def test_dataclass_replace_replays_post_init_side_effects():
    result = PointerAnalysis("""
from dataclasses import dataclass, replace
class Marker: pass
marker = Marker()
seen = []
@dataclass
class Record:
    item: object
    def __post_init__(self):
        seen.append(self.item)
source = Record(None)
clone = replace(source, item=marker)
observed = seen[-1]
""").run()
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "observed")
    assert _points(result, "clone") and _points(result, "clone").isdisjoint(
        _points(result, "source")
    )


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_starred_arguments_reach_builtin_functions_methods_and_callbacks(policy):
    result = PointerAnalysis(
        """
class Box: pass
class Marker: pass
box = Box()
marker = Marker()
def identity(value):
    return value
setattr(*(box, "item", marker))
reflected = getattr(*(box, "item"))
copied = list(*([marker],))[0]
filtered = next(filter(*(identity, [marker])))
mapped = next(map(*[identity, [marker]]))
fallback = next(iter(()), *[marker])
mapping = {}
mapping.setdefault(*("key", marker))
stored = mapping.get(*("key",))
exception_item = ValueError(*[marker]).args[0]
""",
        worklist_policy=policy,
    ).run()
    marker = _points(result, "marker")
    assert marker
    for name in (
        "reflected",
        "copied",
        "filtered",
        "mapped",
        "fallback",
        "stored",
        "exception_item",
    ):
        assert marker <= _points(result, name), name
    assert _points(result, "box").isdisjoint(_points(result, "reflected"))


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_late_starred_builtin_source_rebinds_all_possible_arities(policy):
    result = PointerAnalysis(
        """
class Marker: pass
left = Marker()
right = Marker()
def choose(flag):
    if flag:
        return (iter([left]),)
    return (iter(()), right)
args = choose(False)
value = next(*args)
""",
        worklist_policy=policy,
    ).run()
    expected = _points(result, "left") | _points(result, "right")
    assert len(expected) == 2 and expected <= _points(result, "value")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_starred_prefix_shifts_suffix_and_leaves_defaults_and_keywords_possible(policy):
    result = PointerAnalysis(
        """
class A: pass
class B: pass
class D: pass
a = A()
b = B()
d = D()
def bind(first, second=d, /):
    return first, second
def keyword(value):
    return value
def run(flag):
    prefix = (a,) if flag else ()
    pair = bind(*prefix, *(b,))
    return pair
out = run(False)
first_out = out[0]
second_out = out[1]
options = (a,) if first_out is a else ()
kw_out = keyword(*options, value=b)
""",
        k=1,
        worklist_policy=policy,
    ).run()

    a, b, d = (_points(result, name) for name in "abd")
    assert a and b and d
    assert _points(result, "first_out") == a | b
    assert _points(result, "second_out") == b | d
    assert b <= _points(result, "kw_out")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_unknown_star_before_fixed_tuple_reaches_method_and_varargs(policy):
    result = PointerAnalysis(
        """
class Target:
    def bind(self, head, *tail):
        return head, tail[0]
class A: pass
class B: pass
a = A()
b = B()
prefix = []
pair = Target().bind(*prefix, *(a, b))
first_out = pair[0]
tail_out = pair[1]
""",
        k=1,
        worklist_policy=policy,
    ).run()

    assert _points(result, "a") == _points(result, "first_out")
    assert _points(result, "b") <= _points(result, "tail_out")
    assert _points(result, "a") and _points(result, "b")


def test_required_slots_anchor_fixed_suffix_after_unknown_star():
    result = PointerAnalysis("""
class A: pass
class B: pass
a = A()
b = B()
def coordinates(x, y, u, v):
    return u, v
dest = coordinates(*[1, 2], *(a, b))
latitude = dest[0]
longitude = dest[1]
""").run()
    assert _points(result, "a") and _points(result, "b")
    assert _points(result, "latitude") == _points(result, "a")
    assert _points(result, "longitude") == _points(result, "b")


def test_starred_tuple_slice_and_polymorphic_star_args_preserve_call_edges() -> None:
    """Tuple slices must not be treated as 0-length literals, and polymorphic *args must retry."""
    source = """
class Token:
    pass

def target_impl(url, a, b):
    return b

def dispatch_slice(pattern):
    return target_impl("u", *pattern[1:])

row = ("re", "alpha", Token())
out_slice = dispatch_slice(row)

def poly_target(x, y, z):
    return z

def dispatch_poly(flag):
    args = (1,)
    if flag:
        args = (1, 2, Token())
    return poly_target(*args)

out_poly = dispatch_poly(True)
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("Token()" in o for o in res.points_to("out_slice"))
        assert any("Token()" in o for o in res.points_to("out_poly"))
        slice_invalids = [
            u
            for u in res.unknown_details()
            if u.get("kind") == "invalid_call" and u.get("context", "").endswith("target_impl")
        ]
        assert not slice_invalids


def test_polymorphic_list_demote_order_invariant_and_codecs_info_kwargs() -> None:
    """List positional demotion must keep elem_only <= elem, and codecs.CodecInfo accepts stdlib kwargs."""
    source = """
import codecs

class Val:
    pass

def helper(flag):
    container = {"k": 1} if flag else [Val(), 2]
    if not flag:
        container.pop(0)
    return container.get("missing", 0) if flag else container[0]

a = helper(True)
b = helper(False)

def enc(x):
    return (b"", 0)

def dec(x):
    return ("", 0)

info = codecs.CodecInfo(
    name="cp424",
    encode=enc,
    decode=dec,
    incrementalencoder=None,
    incrementaldecoder=None,
    streamreader=None,
    streamwriter=None,
)
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        pts_by_policy[policy] = (res.points_to("a"), res.points_to("b"))
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]
    assert any("Val()" in o for o in pts_by_policy["fifo"][1])


def test_enum_call_lookup_and_temp_skip_soundness() -> None:
    """Calling Enum(val) must return installed members without creating $tmp enum members."""
    source = """
from enum import Enum

class TagPayload:
    pass

class TagSecond:
    pass

class Code(Enum):
    OK = (200, TagPayload())
    ERR = (500, TagSecond())

    def __init__(self, num, payload):
        self.num = num
        self.payload = payload

m1 = Code["OK"]
out_by_name = m1.payload
m2 = Code((500, Code.ERR.payload))
out_by_call = m2.payload
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert any("TagPayload()" in o for o in res.points_to("out_by_name"))
        assert any("TagSecond()" in o for o in res.points_to("out_by_call"))
        assert not any("$tmp_" in o for o in res.points_to("m2"))


def test_super_property_invokes_parent_getter_soundness() -> None:
    """super().prop must invoke the parent @property getter rather than returning MethodObject."""
    source = """
class TagBaseProp:
    pass

class TagSubProp:
    pass

class Base:
    def __init__(self):
        self._x = TagBaseProp()

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, val):
        self._x = val

class Sub(Base):
    @property
    def x(self):
        return (super().x, TagSubProp())

s = Sub()
out_base, out_sub = s.x
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        q = res.points_to_query("out_base")
        assert q.complete
        assert any("TagBaseProp()" in o for o in q.objects)
        assert not any("fn [property]" in o or "fn [x.setter]" in o for o in q.objects)
        assert any("TagSubProp()" in o for o in res.points_to("out_sub"))


def test_base_hierarchy_mro_propagation_order_invariant() -> None:
    """Derived classes must subscribe to base class variants so inherited MRO is order-invariant."""
    source = """
from enum import IntFlag, auto

class Perm(IntFlag):
    R = auto()
    W = auto()

class TagR:
    pass

class TagW:
    pass

def check(p):
    if p == Perm.R:
        return TagR()
    return TagW()

combined = Perm.R | Perm.W
out = check(combined)
"""
    edges = {}
    pts = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        # Strip random temp filename from module scope string
        edges[policy] = {(cs.split("]:", 1)[-1], ce) for cs, ce in res.call_edges()}
        pts[policy] = (res.points_to("combined"), res.points_to("out"))
        assert any("fn __or__(" in ce for _, ce in res.call_edges())
        assert res.points_to("combined")
    assert edges["fifo"] == edges["lifo"]
    assert pts["fifo"] == pts["lifo"]


def test_namedtuple_defaults_and_super_descriptor_soundness() -> None:
    """namedtuple defaults= must populate trailing fields and super().desc must invoke __get__."""
    source = """
from collections import namedtuple
from functools import cached_property

class TagX:
    pass

class TagDef:
    pass

class TagDesc:
    pass

class TagCP:
    pass

Pair = namedtuple("Pair", ["a", "b"], defaults=[TagDef()])
p = Pair(TagX())
out_a = p.a
out_def = p.b

class MyDesc:
    def __get__(self, inst, owner=None):
        return TagDesc()

class Base:
    d = MyDesc()

    @cached_property
    def cp(self):
        return TagCP()

class Sub(Base):
    def get_d(self):
        return super().d

    def get_cp(self):
        return super().cp

s = Sub()
out_super_desc = s.get_d()
out_super_cp = s.get_cp()
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagX()" in o for o in res.points_to("out_a"))
        assert any("TagDef()" in o for o in res.points_to("out_def"))
        assert any("TagDesc()" in o for o in res.points_to("out_super_desc"))
        assert any("TagCP()" in o for o in res.points_to("out_super_cp"))


def test_itertools_chain_from_iterable_and_sum_list_flattening() -> None:
    """itertools.chain.from_iterable and sum(lists, []) must preserve flattened element points-to."""
    source = """
import itertools

class TagA:
    pass

class TagB:
    pass

nested_chain = [[TagA()], [TagB()]]
chained = list(itertools.chain.from_iterable(nested_chain))
out_chain = chained[0]

nested_sum = [[TagA()], [TagB()]]
flat_sum = sum(nested_sum, [])
out_sum = flat_sum[0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        chain_pts = res.points_to("out_chain")
        sum_pts = res.points_to("out_sum")
        assert any("TagA()" in o for o in chain_pts)
        assert any("TagB()" in o for o in chain_pts)
        assert any("TagA()" in o for o in sum_pts)
        assert any("TagB()" in o for o in sum_pts)


def test_contextlib_closing_and_contextmanager_exception_throw() -> None:
    """contextlib.closing must call .close(), and @contextmanager must throw exceptions into the generator."""
    source = """
import contextlib

class TagClosed:
    pass

class TagHandled:
    pass

class Boom(Exception):
    pass

class Resource:
    def close(self):
        return TagClosed()

with contextlib.closing(Resource()) as r:
    pass

handled = []

@contextlib.contextmanager
def catcher():
    try:
        yield r
    except Boom as exc:
        handled.append(TagHandled())

try:
    with catcher():
        raise Boom()
except Boom:
    pass

out_handled = handled[0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("fn close(" in ce for _, ce in res.call_edges())
        assert any("TagHandled()" in o for o in res.points_to("out_handled"))


def test_generator_throw_routes_exception_and_yield_value() -> None:
    """generator.throw(exc) must propagate exc into except clauses and return the next yielded value."""
    source = """
class CustomErr(Exception):
    pass

class TagRecovered:
    pass

caught_box = []

def gen():
    try:
        yield 1
    except CustomErr as exc:
        caught_box.append(exc)
        yield TagRecovered()

g = gen()
first = next(g)
out_yielded = g.throw(CustomErr())
out_caught = caught_box[0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagRecovered()" in o for o in res.points_to("out_yielded"))
        assert any("CustomErr()" in o for o in res.points_to("out_caught"))


def test_isinstance_invokes_metaclass_instancecheck_and_subclasshook() -> None:
    """isinstance(x, C) must invoke user-defined __instancecheck__ and __subclasshook__ hooks."""
    source = """
from abc import ABC

class TagCheck:
    pass

class TagHook:
    pass

seen_ic = []
seen_sh = []

class Meta(type):
    def __instancecheck__(cls, inst):
        seen_ic.append(TagCheck())
        return True

class VirtualBase(metaclass=Meta):
    pass

class HookBase(ABC):
    @classmethod
    def __subclasshook__(cls, sub):
        seen_sh.append(TagHook())
        return True

class Sample:
    pass

s = Sample()
r1 = isinstance(s, VirtualBase)
r2 = isinstance(s, HookBase)
out_ic = seen_ic[0]
out_sh = seen_sh[0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        callees = {ce for _, ce in res.call_edges()}
        assert any("__instancecheck__(" in ce for ce in callees)
        assert any("__subclasshook__(" in ce for ce in callees)
        assert any("TagCheck()" in o for o in res.points_to("out_ic"))
        assert any("TagHook()" in o for o in res.points_to("out_sh"))


def test_metaclass_descriptor_and_property_invoke_get_on_class() -> None:
    """Accessing a descriptor or @property defined on a metaclass via C.attr must invoke __get__."""
    source = """
class TagDescVal:
    pass

class TagPropVal:
    pass

class MetaDesc:
    def __get__(self, inst, owner=None):
        return TagDescVal()

class Meta(type):
    d = MetaDesc()

    @property
    def p(cls):
        return TagPropVal()

class Target(metaclass=Meta):
    pass

out_desc = Target.d
out_prop = Target.p
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagDescVal()" in o for o in res.points_to("out_desc"))
        assert any("TagPropVal()" in o for o in res.points_to("out_prop"))


def test_enum_alias_member_preserves_member_value() -> None:
    """Enum alias assignments (ALIAS = MEMBER) must preserve the aliased member and its .value."""
    source = """
from enum import Enum

class TagAlpha:
    pass

class Kind(Enum):
    ALPHA = TagAlpha()
    ALIAS = ALPHA

out_val = Kind.ALIAS.value
out_item = Kind["ALIAS"].value
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagAlpha()" in o for o in res.points_to("out_val"))
        assert any("TagAlpha()" in o for o in res.points_to("out_item"))


def test_lru_cache_attribute_arg_and_polymorphic_star_args_no_stale_invalid_call() -> None:
    """@lru_cache(obj.LIMIT) must not hang or lose calls, and polymorphic *args must not emit stale invalid_call."""
    source = """
import functools

class TagCached:
    pass

class TagPoly:
    pass

class Config:
    LIMIT = 32

cfg = Config()

@functools.lru_cache(cfg.LIMIT)
def compute(x):
    return TagCached()

out_cached = compute(1)

def poly_fn(a, b, c):
    return c

def run_poly(flag):
    t = (1,)
    if flag:
        t = (1, 2, TagPoly())
    return poly_fn(*t)

out_poly = run_poly(True)
"""
    pts_by_policy = {}
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        out_cached = res.points_to("out_cached")
        out_poly = res.points_to("out_poly")
        assert any("TagCached()" in o for o in out_cached)
        assert any("TagPoly()" in o for o in out_poly)
        pts_by_policy[policy] = (out_cached, out_poly)
    assert pts_by_policy["fifo"] == pts_by_policy["lifo"]


def test_comprehension_target_does_not_shadow_outer_closure_cell() -> None:
    """Python 3 comprehension targets must be isolated and must not clobber outer closure cells."""
    source = """
class TagOuter:
    pass

class TagOther:
    pass

def make_hop(x):
    def hop():
        v = x
        items = [x for x in [v] if x is not None]
        return items[0]
    return hop

out_closure = make_hop(TagOuter())()

x = TagOuter()
_ = [x for x in [TagOther()]]
out_preserved = x
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagOuter()" in o for o in res.points_to("out_closure"))
        assert any("TagOuter()" in o for o in res.points_to("out_preserved"))
        assert not any("TagOther()" in o for o in res.points_to("out_preserved"))


def test_three_level_nested_nonlocal_write_reaches_outer_binder() -> None:
    """A nonlocal write two scopes deep must update the actual enclosing binder, not an intermediate scope."""
    source = """
class TagWritten:
    pass

def level1():
    v = None
    def level2():
        def level3():
            nonlocal v
            v = TagWritten()
        level3()
    level2()
    return v

out = level1()
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagWritten()" in o for o in res.points_to("out"))


def test_nested_descriptor_class_set_name_no_false_invalid_call() -> None:
    """__set_name__ must only fire on descriptor instances, not unbound methods of nested classes."""
    source = """
class TagDesc:
    pass

seen = []

class Host:
    class Desc:
        def __set_name__(self, owner, name):
            seen.append(name)

        def __get__(self, inst, owner=None):
            return TagDesc()

    attr = Desc()

out = Host().attr
out_name = seen[0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert any("TagDesc()" in o for o in res.points_to("out"))
        assert any("attr" in o for o in res.points_to("out_name"))


def test_globals_write_and_getitem_iter_fallback_and_itertools_pairwise_batched() -> None:
    """globals()[k]=v, legacy __getitem__ iteration, and itertools.pairwise/batched must be sound."""
    source = """
import itertools

class TagGlob:
    pass

class TagSeq:
    pass

class TagPair:
    pass

class TagBatch:
    pass

globals()["_DYN_G"] = TagGlob()
out_glob = _DYN_G

class LegacySeq:
    def __getitem__(self, i):
        if i == 0:
            return TagSeq()
        raise IndexError

out_seq = list(LegacySeq())[0]
out_pair = list(itertools.pairwise([1, TagPair()]))[0][1]
out_batch = list(itertools.batched([TagBatch(), 1], 2))[0][0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagGlob()" in o for o in res.points_to("out_glob"))
        assert any("TagSeq()" in o for o in res.points_to("out_seq"))
        assert any("TagPair()" in o for o in res.points_to("out_pair"))
        assert any("TagBatch()" in o for o in res.points_to("out_batch"))


def test_metaclass_protocols_issubclass_index_hash_and_namedtuple_make_slice() -> None:
    """Metaclass __iter__/__getattr__/__setattr__/__subclasscheck__, __index__/__hash__, and NamedTuple._make/slice."""
    source = """
import collections
import typing

class TagIter:
    pass

class TagAttr:
    pass

class TagSet:
    pass

class TagNT:
    pass

seen = []

class Meta(type):
    def __iter__(cls):
        return iter([TagIter()])

    def __getattr__(cls, name):
        return TagAttr()

    def __setattr__(cls, name, val):
        seen.append(val)
        super().__setattr__(name, val)

    def __subclasscheck__(cls, sub):
        seen.append(sub)
        return True

class Cls(metaclass=Meta):
    pass

Cls.dyn_written = TagSet()
out_meta_iter = list(Cls)[0]
out_meta_getattr = Cls.missing_attr
_ = issubclass(TagSet, Cls)

class IdxKey:
    def __index__(self):
        return 0

    def __hash__(self):
        return 42

ik = IdxKey()
d = {ik: TagNT()}
xs = [TagNT()]
out_idx = xs[ik]

NT1 = collections.namedtuple("NT1", ["a", "b"])
out_nt1_make = NT1._make([TagNT(), 1]).a
out_nt1_slice = NT1(1, TagNT())[1:][0]

class NT2(typing.NamedTuple):
    a: object
    b: object

out_nt2_make = NT2._make([TagNT(), 1]).a
out_nt2_slice = NT2(1, TagNT())[1:][0]
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        callees = {ce for _, ce in res.call_edges()}
        assert any("__iter__(" in ce for ce in callees)
        assert any("__getattr__(" in ce for ce in callees)
        assert any("__setattr__(" in ce for ce in callees)
        assert any("__subclasscheck__(" in ce for ce in callees)
        assert any("__index__(" in ce for ce in callees)
        assert any("__hash__(" in ce for ce in callees)
        assert any("TagIter()" in o for o in res.points_to("out_meta_iter"))
        assert any("TagAttr()" in o for o in res.points_to("out_meta_getattr"))
        assert any("TagNT()" in o for o in res.points_to("out_idx"))
        assert any("TagNT()" in o for o in res.points_to("out_nt1_make"))
        assert any("TagNT()" in o for o in res.points_to("out_nt1_slice"))
        assert any("TagNT()" in o for o in res.points_to("out_nt2_make"))
        assert any("TagNT()" in o for o in res.points_to("out_nt2_slice"))


def test_bound_method_self_func_reflected_mul_and_partial_keywords() -> None:
    """Bound method __self__/__func__, reflected sequence __rmul__, and partial.keywords must be sound."""
    source = """
import functools

class TagSelf:
    pass

class TagFunc:
    pass

class TagMul:
    pass

class TagKw:
    pass

class Host:
    def __init__(self):
        self.v = TagSelf()

    def get_tag(self):
        return TagFunc()

h = Host()
bm = h.get_tag
out_self = bm.__self__.v
out_func = bm.__func__(h)

out_list_rmul = (2 * [TagMul()])[1]
out_tuple_rmul = (2 * (TagMul(),))[1]

def kw_fn(x=None):
    return x

p = functools.partial(kw_fn, x=TagKw())
out_partial_kw = p.func(**p.keywords)
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert any("TagSelf()" in o for o in res.points_to("out_self"))
        assert any("TagFunc()" in o for o in res.points_to("out_func"))
        assert any("TagMul()" in o for o in res.points_to("out_list_rmul"))
        assert any("TagMul()" in o for o in res.points_to("out_tuple_rmul"))
        assert any("TagKw()" in o for o in res.points_to("out_partial_kw"))


def test_genexp_walrus_in_method_make_dataclass_total_ordering_and_functional_enum() -> None:
    """Genexp walrus in methods, make_dataclass, @total_ordering, and functional Enum API must be sound."""
    source = """
import dataclasses
import enum
import functools

class TagWalrus:
    pass

class TagDC:
    pass

class TagEnum:
    pass

class Runner:
    def go(self):
        _ = list((last := x) for x in [TagWalrus()])
        return last

out_walrus = Runner().go()

DynDC = dataclasses.make_dataclass(
    "DynDC", [("x", object, dataclasses.field(default_factory=TagDC))]
)
out_dc = DynDC().x

@functools.total_ordering
class Box:
    def __init__(self, n):
        self.n = n

    def __eq__(self, other):
        return self.n == other.n

    def __lt__(self, other):
        return self.n < other.n

_cmp = Box(2) > Box(1)

DynEnum = enum.Enum("DynEnum", [("A", TagEnum())])
out_enum = DynEnum.A.value
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert any("TagWalrus()" in o for o in res.points_to("out_walrus"))
        assert any("TagEnum()" in o for o in res.points_to("out_enum"))
        assert res.points_to("out_dc")
        callees = {ce for _, ce in res.call_edges()}
        assert any("__eq__(" in ce for ce in callees)
        assert any("__lt__(" in ce for ce in callees)


def test_class_dunder_dict_builtin_subclass_slice_super_and_unbound_methods() -> None:
    """Class __dict__, builtin-subclass slice/super, unbound container methods, and type.__call__/__new__."""
    source = """
class TagDict:
    pass

class TagSlice:
    pass

class TagSuperList:
    pass

class TagSuperDict:
    pass

class TagUnboundList:
    pass

class TagUnboundPop:
    pass

class TagUnboundDict:
    pass

class TagUnboundSet:
    pass

class TagTypeCall:
    pass

class TagTypeNew:
    pass

class TagManualNew:
    pass

class Holder:
    v = TagDict()

out_cls_dict = Holder.__dict__["v"]

class MyList(list):
    def push(self, v):
        super().append(v)

ml_slice = MyList([1, TagSlice()])
out_sub_slice = ml_slice[1:][0]

ml_super = MyList()
ml_super.push(TagSuperList())
out_sub_super_list = ml_super[0]

class MyDict(dict):
    def put(self, k, v):
        super().__setitem__(k, v)

md = MyDict()
md.put("k", TagSuperDict())
out_sub_super_dict = md["k"]

xs_u = []
list.append(xs_u, TagUnboundList())
out_unbound_list_append = xs_u[0]
out_unbound_list_pop = list.pop([TagUnboundPop()])
out_unbound_dict_get = dict.get({"k": TagUnboundDict()}, "k")
s_u = set()
set.add(s_u, TagUnboundSet())
out_unbound_set_add = next(iter(s_u))

class Box:
    def __init__(self, v):
        self.v = v

out_type_call = type.__call__(Box, TagTypeCall()).v
Dyn = type.__new__(type, "Dyn", (), {"v": TagTypeNew()})
out_type_new = Dyn().v
manual_inst = Box.__new__(Box)
Box.__init__(manual_inst, TagManualNew())
out_manual_new = manual_inst.v
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_cls_dict": "TagDict()",
        "out_sub_slice": "TagSlice()",
        "out_sub_super_list": "TagSuperList()",
        "out_sub_super_dict": "TagSuperDict()",
        "out_unbound_list_append": "TagUnboundList()",
        "out_unbound_list_pop": "TagUnboundPop()",
        "out_unbound_dict_get": "TagUnboundDict()",
        "out_unbound_set_add": "TagUnboundSet()",
        "out_type_call": "TagTypeCall()",
        "out_type_new": "TagTypeNew()",
        "out_manual_new": "TagManualNew()",
    }
    for policy, res in results.items():
        assert res.complete, f"expected complete analysis under {policy}"
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        assert any("__init__(" in ce for ce in callees)
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)


def test_pep604_union_type_checks_math_fspath_and_str_format_attr_paths() -> None:
    """PEP 604 union isinstance/issubclass, math/os protocol dunders, and str.format attr chains."""
    source = """
import math
import os

class MetaCheck(type):
    def __instancecheck__(cls, inst):
        return True

    def __subclasscheck__(cls, sub):
        return True

class UnionMember(metaclass=MetaCheck):
    pass

class Target:
    pass

_ok_inst = isinstance(Target(), int | UnionMember)
_ok_sub = issubclass(Target, int | str | UnionMember)

class NumHooks:
    def __floor__(self):
        return 1

    def __ceil__(self):
        return 2

    def __trunc__(self):
        return 3

_n = NumHooks()
_f = math.floor(_n)
_c = math.ceil(_n)
_t = math.trunc(_n)

class PathLike:
    def __fspath__(self):
        return "/tmp/demo"

_p = os.fspath(PathLike())

class FmtHost:
    @property
    def label(self):
        return "ok"

_s1 = "{0.label}".format(FmtHost())
_s2 = "{x.label}".format(x=FmtHost())
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "__instancecheck__(",
            "__subclasscheck__(",
            "__floor__(",
            "__ceil__(",
            "__trunc__(",
            "__fspath__(",
            "label(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))


def test_enum_closure_value_order_invariance_star_deque_and_partialmethod() -> None:
    """Enum closure values (FIFO==LIFO), *deque/*custom_iterable unpacking, and partialmethod."""
    source = """
import collections
import enum
import functools

class TagEnum:
    pass

class TagDeque:
    pass

class TagIter:
    pass

class TagPartial:
    pass

def make_enum_val():
    payload = TagEnum()

    class Color(enum.Enum):
        RED = payload

    return Color["RED"].value

out_enum = make_enum_val()

def first_vararg(*args):
    return args[0]

dq = collections.deque([TagDeque()])
out_deque = first_vararg(*dq)

class CustomIter:
    def __iter__(self):
        return iter([TagIter()])

out_custom_iter = first_vararg(*CustomIter())

class Service:
    def pick(self, v):
        return v

    pick_default = functools.partialmethod(pick, TagPartial())

out_partial = Service().pick_default()
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_enum": "TagEnum()",
        "out_deque": "TagDeque()",
        "out_custom_iter": "TagIter()",
        "out_partial": "TagPartial()",
    }
    for policy, res in results.items():
        assert res.complete, f"expected complete analysis under {policy}"
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)

    res_k0 = PointerAnalysis(source, k=0, worklist_policy="fifo").run()
    assert res_k0.complete
    assert any("TagEnum()" in o for o in res_k0.points_to("out_enum"))


def test_sum_add_dir_reversed_len_and_cmp_to_key_protocol_hooks() -> None:
    """sum(__add__), dir(__dir__), reversed(__len__ fallback), and sorted(key=cmp_to_key)."""
    source = """
import functools

class TagSum:
    pass

class SumBox:
    def __init__(self, v):
        self.v = v

    def __add__(self, other):
        return SumBox(other.v)

out_sum = sum([SumBox(TagSum())], SumBox(None)).v

class CustomDir:
    def __dir__(self):
        return ["x"]

_d = dir(CustomDir())

class CustomRev:
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return TagSum()

out_rev = next(reversed(CustomRev()))

def my_cmp(a, b):
    return 0

_sorted = sorted([TagSum(), TagSum()], key=functools.cmp_to_key(my_cmp))
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert res.complete
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert any("TagSum()" in o for o in res.points_to("out_sum"))
        assert any("TagSum()" in o for o in res.points_to("out_rev"))
        callees = {ce for _, ce in res.call_edges()}
        for hook in ("__add__(", "__dir__(", "__len__(", "__getitem__(", "my_cmp("):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))


def test_function_introspection_literal_star_deque_super_get_and_singledispatch_2arg() -> None:
    """fn.__defaults__/__kwdefaults__/__closure__, (*deque,), unbound super.__get__, and 2-arg register."""
    source = """
import collections
import functools

class TagDef:
    pass

class TagKwDef:
    pass

class TagCell:
    pass

class TagStar:
    pass

class TagSuper:
    pass

class TagSD:
    pass

def with_defaults(x=TagDef(), *, k=TagKwDef()):
    return x

out_default = with_defaults.__defaults__[0]
out_kwdefault = with_defaults.__kwdefaults__["k"]

def make_closure(v):
    def inner():
        return v

    return inner

out_closure = make_closure(TagCell()).__closure__[0].cell_contents

dq = collections.deque([TagStar()])
tup = (None, *dq)
out_star_deque = tup[1]

class Base:
    def get(self):
        return TagSuper()

class Sub(Base):
    def get(self):
        return None

bound_sup = super(Sub).__get__(Sub(), Sub)
out_super = bound_sup.get()

@functools.singledispatch
def handle(x):
    return None

def handle_sd(x):
    return x

handle.register(TagSD, handle_sd)
out_sd = handle(TagSD())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_default": "TagDef()",
        "out_kwdefault": "TagKwDef()",
        "out_closure": "TagCell()",
        "out_star_deque": "TagStar()",
        "out_super": "TagSuper()",
        "out_sd": "TagSD()",
    }
    for policy, res in results.items():
        assert res.complete, f"expected complete analysis under {policy}"
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)


def test_contains_iter_fallback_length_hint_list_eq_and_index_protocol_hooks() -> None:
    """in/__iter__ fallback, operator.length_hint, list.remove/index/count __eq__, and slice/range/mul __index__."""
    source = """
import operator

class IterContainer:
    def __iter__(self):
        return iter([1])

_in_ok = 1 in IterContainer()

class HintObj:
    def __length_hint__(self):
        return 5

_hint = operator.length_hint(HintObj())

class EqItem:
    def __eq__(self, other):
        return True

_xs = [EqItem()]
_cnt = _xs.count(1)
_idx = _xs.index(1)
_xs.remove(1)

def hit_slice():
    return 1

def hit_mul():
    return 2

def hit_range():
    return 3

class SliceIdx:
    def __index__(self):
        return hit_slice()

class MulIdx:
    def __index__(self):
        return hit_mul()

class RangeIdx:
    def __index__(self):
        return hit_range()

_s = [0, 1][SliceIdx() :]
_m = [0] * MulIdx()
_r = list(range(RangeIdx()))
"""
    for policy in ("fifo", "lifo"):
        res = PointerAnalysis(source, k=1, worklist_policy=policy).run()
        assert res.complete
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "__iter__(",
            "__length_hint__(",
            "__eq__(",
            "hit_slice(",
            "hit_mul(",
            "hit_range(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))


def test_inherited_hash_and_index_hooks_are_worklist_order_invariant() -> None:
    """Inherited __hash__ (dict key) and __index__ (subscript) dispatch identically under FIFO and LIFO."""
    source = """
from enum import Enum

class KeyEnum(str, Enum):
    ALPHA = "alpha"

class BaseIdx:
    def __index__(self):
        return 0

class SubIdx(BaseIdx):
    pass

def use_all(xs):
    mapping = {KeyEnum.ALPHA: xs[SubIdx()]}
    return mapping[KeyEnum.ALPHA]

class Payload:
    pass

out = use_all([Payload()])
"""
    res_fifo = PointerAnalysis(source, k=1, worklist_policy="fifo").run()
    res_lifo = PointerAnalysis(source, k=1, worklist_policy="lifo").run()
    assert res_fifo.complete and res_lifo.complete
    assert _points(res_fifo, "out") == _points(res_lifo, "out")
    fifo_callees = {ce for _, ce in res_fifo.call_edges()}
    lifo_callees = {ce for _, ce in res_lifo.call_edges()}
    assert fifo_callees == lifo_callees
    assert any("__hash__(" in ce for ce in fifo_callees)
    assert any("__index__(" in ce for ce in fifo_callees)


def test_isinstance_cyclic_tuple_does_not_recurse_infinitely() -> None:
    """Cyclic tuple/union classinfo graphs in isinstance/issubclass must terminate cleanly."""
    source = """
class Meta(type):
    def __instancecheck__(cls, inst):
        return True

class Custom(metaclass=Meta):
    pass

def build(flag):
    t = (Custom,)
    for _ in range(2):
        t = (t, int) if flag else (str, t)
    return t

clsinfo = build(True)
ok = isinstance(1, clsinfo)
"""
    res = PointerAnalysis(source, k=1).run()
    assert res.complete
    callees = {ce for _, ce in res.call_edges()}
    assert any("__instancecheck__(" in ce for ce in callees)


def test_generator_exception_propagation_nested_asdict_typing_union_and_meta_protocols() -> None:
    """Generator raised exceptions, recursive dataclasses.asdict, itertools comb_with_replacement, typing.Union, and metaclass __bool__/__len__."""
    source = """
import dataclasses
import itertools
import typing

class TagGenExc:
    pass

class TagNestedDC:
    pass

class TagComb:
    pass

def raising_gen():
    raise ValueError(TagGenExc())
    yield None

try:
    next(raising_gen())
except ValueError as err:
    out_gen_exc = err.args[0]

@dataclasses.dataclass
class Inner:
    v: object

@dataclasses.dataclass
class Outer:
    inner: Inner

out_nested_asdict = dataclasses.asdict(Outer(Inner(TagNestedDC())))["inner"]["v"]
out_comb = list(itertools.combinations_with_replacement([TagComb()], 2))[0][1]

class MetaHooks(type):
    def __bool__(cls):
        return True

    def __len__(cls):
        return 1

    def __instancecheck__(cls, inst):
        return True

class UnionTarget(metaclass=MetaHooks):
    pass

_b = bool(UnionTarget)
_n = len(UnionTarget)
_ok = isinstance(TagComb(), typing.Union[int, UnionTarget])
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_gen_exc": "TagGenExc()",
        "out_nested_asdict": "TagNestedDC()",
        "out_comb": "TagComb()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in ("__bool__(", "__len__(", "__instancecheck__("):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)


def test_wave10_dunder_call_fromkeys_hash_hooks_and_starred_sequence_protocol() -> None:
    """Callable __call__, dict-subclass fromkeys, dict/set __hash__ hooks, and [*seq] __getitem__ fallback."""
    source = """
import collections
import operator

class TagFn:
    pass

class TagMethod:
    pass

class TagList:
    pass

class TagCls:
    pass

class TagMC:
    pass

class TagOD:
    pass

class TagSubDict:
    pass

class TagStar:
    pass

class TagSubIter:
    pass

class TagMeta:
    pass

class NewOnlyMeta(type):
    def __new__(mcls, name, bases, namespace):
        return super().__new__(mcls, name, bases, namespace)

class MetaInst(metaclass=NewOnlyMeta):
    def __init__(self, v):
        self.v = v

def fn_id(x):
    return x

class Holder:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v

class MyDict(dict):
    pass

class MyList(list):
    def __iter__(self):
        yield TagSubIter()

class BaseSeq:
    def __getitem__(self, i):
        if i == 0:
            return TagStar()
        raise IndexError

class ChildSeq(BaseSeq):
    pass

def mark_in():
    return 1

def mark_discard():
    return 2

def mark_lookup():
    return 3

class BaseKey:
    def __hash__(self):
        return mark_in()

class ChildKey(BaseKey):
    pass

class DiscardKey:
    def __hash__(self):
        return mark_discard()

class LookupKey:
    def __hash__(self):
        return mark_lookup()

out_fn = fn_id.__call__(TagFn())
out_method = Holder(TagMethod()).get.__call__()
out_list = list.__call__([TagList()])[0]
out_cls = Holder.__call__(TagCls()).v
out_meta = MetaInst(TagMeta()).v
out_meta_call = MetaInst.__call__(TagMeta()).v
out_mc = operator.methodcaller("__call__", TagMC())(fn_id)

od = collections.OrderedDict.fromkeys(["k"], TagOD())
out_od = od["k"]

sd = MyDict.fromkeys(["k"], TagSubDict())
out_sub_dict = sd["k"]

out_star = [*ChildSeq()][0]
out_sub_iter = [*MyList()][0]

d_in = {}
_in_ok = ChildKey() in d_in
_s_disc = set()
_s_disc.discard(DiscardKey())
_lookup_d = {}
_lookup_d.get(LookupKey())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_fn": "TagFn()",
        "out_method": "TagMethod()",
        "out_list": "TagList()",
        "out_cls": "TagCls()",
        "out_meta": "TagMeta()",
        "out_meta_call": "TagMeta()",
        "out_mc": "TagMC()",
        "out_od": "TagOD()",
        "out_sub_dict": "TagSubDict()",
        "out_star": "TagStar()",
        "out_sub_iter": "TagSubIter()",
    }
    for policy, res in results.items():
        assert res.complete, f"{policy}: expected complete analysis"
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in ("fn mark_in(", "fn mark_discard(", "fn mark_lookup("):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave11_descriptor_dunder_func_property_slots_format_map_eg_split_and_coro_send() -> None:
    """staticmethod/classmethod __func__, property fget/fset, __slots__ descriptors, str.format_map, ExceptionGroup.split, and coroutine.send."""
    source = """
import collections

class TagStatic:
    pass

class TagClsMethod:
    pass

class TagProp:
    pass

class TagSlot:
    pass

class TagEG:
    pass

class TagCoro:
    pass

class TagFmtMap:
    pass

class TagUD:
    pass

def mark_fmt_getitem():
    return "ok"

class DescHost:
    cls_val = TagClsMethod()

    @staticmethod
    def sm(x):
        return x

    @classmethod
    def cm(cls):
        return cls.cls_val

    @property
    def prop(self):
        return self._prop

    @prop.setter
    def prop(self, v):
        self._prop = v

class Slotted:
    __slots__ = ("val",)

class FmtMap:
    def __getitem__(self, k):
        mark_fmt_getitem()
        return "ok"

out_sm = DescHost.__dict__["sm"].__func__(TagStatic())
out_cm = DescHost.__dict__["cm"].__func__(DescHost)

dh = DescHost()
DescHost.prop.fset(dh, TagProp())
out_prop = DescHost.prop.fget(dh)

sl = Slotted()
Slotted.val.__set__(sl, TagSlot())
out_slot = Slotted.val.__get__(sl, Slotted)

_s = "{a}".format_map(FmtMap())
out_fmt = TagFmtMap()

try:
    raise ExceptionGroup("eg", [ValueError(TagEG()), TypeError()])
except ExceptionGroup as eg:
    matched, rest = eg.split(ValueError)
    out_eg = matched.exceptions[0].args[0]

async def coro_fn():
    return TagCoro()

c = coro_fn()
try:
    c.send(None)
except StopIteration as si:
    out_coro = si.value

out_ud = collections.UserDict({"k": TagUD()}).get("k")
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_sm": "TagStatic()",
        "out_cm": "TagClsMethod()",
        "out_prop": "TagProp()",
        "out_slot": "TagSlot()",
        "out_fmt": "TagFmtMap()",
        "out_eg": "TagEG()",
        "out_coro": "TagCoro()",
        "out_ud": "TagUD()",
    }
    for policy, res in results.items():
        assert not res.unknown_details(), (policy, res.unknown_details())
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        assert any("fn mark_fmt_getitem(" in ce for ce in callees), (policy, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave12_annotations_class_reassign_yield_from_throw_set_update_and_protocol_hooks() -> None:
    """fn/cls __annotations__, inst.__class__ reassignment, yield-from throw, set.update(*iters), namedtuple match, != -> __eq__, bin/__index__, and asdict dict_factory."""
    source = """
import collections
import dataclasses

class TagFnAnn:
    pass

class TagClsAnn:
    pass

class TagReassign:
    pass

class TagYFThrow:
    pass

class TagSetUpd:
    pass

class TagNTMatch:
    pass

class TagDF:
    pass

def mark_ne_eq():
    return True

def mark_bin_index():
    return 65

def mark_dict_factory(pairs):
    return dict(pairs)

ann_fn_val = TagFnAnn()
def annotated_fn(x: ann_fn_val):
    return x
out_fn_ann = annotated_fn.__annotations__["x"]

ann_cls_val = TagClsAnn()
class AnnotatedCls:
    x: ann_cls_val
out_cls_ann = AnnotatedCls.__annotations__["x"]

class OldCls:
    def get(self):
        return None

class NewCls:
    def get(self):
        return self.v

inst = OldCls()
inst.v = TagReassign()
inst.__class__ = NewCls
out_reassign = inst.get()

def sub_gen():
    try:
        yield None
    except ValueError as err:
        yield err.args[0]

def outer_gen():
    yield from sub_gen()

it = outer_gen()
next(it)
out_yf_throw = it.throw(ValueError(TagYFThrow()))

s = set()
s.update([None], [TagSetUpd()])
out_set_upd = next(iter(s))

NT = collections.namedtuple("NT", ["a", "b"])
match NT(None, TagNTMatch()):
    case NT(_, out_nt_match):
        pass

class EqOnly:
    def __eq__(self, other):
        return mark_ne_eq()

_ne_ok = EqOnly() != EqOnly()

class IdxObj:
    def __index__(self):
        return mark_bin_index()

_bin_s = bin(IdxObj()) + oct(IdxObj()) + hex(IdxObj()) + chr(IdxObj())

@dataclasses.dataclass
class Rec:
    v: object

out_df = dataclasses.asdict(Rec(TagDF()), dict_factory=mark_dict_factory)["v"]
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_fn_ann": "TagFnAnn()",
        "out_cls_ann": "TagClsAnn()",
        "out_reassign": "TagReassign()",
        "out_yf_throw": "TagYFThrow()",
        "out_set_upd": "TagSetUpd()",
        "out_nt_match": "TagNTMatch()",
        "out_df": "TagDF()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in ("fn mark_ne_eq(", "fn mark_bin_index(", "fn mark_dict_factory("):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave13_super_classmethod_property_extend_slice_store_counter_and_protocol_hooks() -> None:
    """super() in @classmethod & class-bound super property, list.extend/slice-assign custom seq, Counter add, max __gt__, % mapping, print __str__, and str*/del __index__."""
    source = """
import collections
import io

class TagSuperCM:
    pass

class TagSuperProp:
    pass

class TagExtend:
    pass

class TagSliceStore:
    pass

class TagCounter:
    pass

def mark_gt():
    return True

def mark_pct_getitem():
    return "ok"

def mark_print_str():
    return "ok"

def mark_str_mul_idx():
    return 2

def mark_del_idx():
    return 0

class BaseCM:
    @classmethod
    def make(cls):
        return cls.tag

class SubCM(BaseCM):
    tag = TagSuperCM()

    @classmethod
    def make(cls):
        return super().make()

out_super_cm = SubCM.make()

class BaseProp:
    @property
    def val(self):
        return self._val

    @val.setter
    def val(self, v):
        self._val = v

class SubProp(BaseProp):
    @property
    def val(self):
        return super().val

    @val.setter
    def val(self, v):
        super(SubProp, SubProp).val.fset(self, v)

sp = SubProp()
sp.val = TagSuperProp()
out_super_prop = sp.val

class ExtSeq:
    def __getitem__(self, i):
        if i == 0:
            return TagExtend()
        raise IndexError

ext_xs = []
ext_xs.extend(ExtSeq())
out_extend = ext_xs[0]
out_set_union = next(iter(set().union(ExtSeq())))

class SliceSeq:
    def __getitem__(self, i):
        if i == 0:
            return TagSliceStore()
        raise IndexError

sl_xs = [None]
sl_xs[0:1] = SliceSeq()
out_slice_store = sl_xs[0]

c_sum = collections.Counter([TagCounter()]) + collections.Counter()
out_counter = next(c_sum.elements())

class GtKey:
    def __gt__(self, other):
        return mark_gt()

_mx = max(GtKey(), GtKey())

class PctMap:
    def __getitem__(self, k):
        return mark_pct_getitem()

_pct = "%(a)s" % PctMap()

class Printable:
    def __str__(self):
        return mark_print_str()

print(Printable(), file=io.StringIO())

class MulIdx:
    def __index__(self):
        return mark_str_mul_idx()

_mul_s = "a" * MulIdx()

class DelIdx:
    def __index__(self):
        return mark_del_idx()

_del_xs = [None, None]
del _del_xs[DelIdx()]
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_super_cm": "TagSuperCM()",
        "out_super_prop": "TagSuperProp()",
        "out_extend": "TagExtend()",
        "out_set_union": "TagExtend()",
        "out_slice_store": "TagSliceStore()",
        "out_counter": "TagCounter()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "fn mark_gt(",
            "fn mark_pct_getitem(",
            "fn mark_print_str(",
            "fn mark_str_mul_idx(",
            "fn mark_del_idx(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave14_custom_mappings_dstar_builtins_decorators_and_metaclass_hooks() -> None:
    """Wave-14: custom mapping protocol, decorated classmethods, list += seq, **kwargs builtins,
    in-op __getitem__ fallback, seq __index__, str.join/set predicates, and metaclass write/delete.
    """
    source = """
class TagMapUpd: pass
class TagMapCtor: pass
class TagMapLit: pass
class TagMapCall: pass
class TagListIAdd: pass
class TagMinDef: pass
class TagSumStart: pass
class TagClsDec: pass
class TagMetaProp: pass
class TagMetaDesc: pass

def mark_map_keys(): pass
def mark_map_getitem(): pass
def mark_in_getitem(): pass
def mark_insert_idx(): pass
def mark_list_idx(): pass
def mark_tuple_idx(): pass
def mark_join_iter(): pass
def mark_subset_iter(): pass
def mark_disjoint_iter(): pass
def mark_sorted_key(): pass
def mark_meta_prop_get(): pass
def mark_meta_prop_set(): pass
def mark_meta_desc_get(): pass
def mark_meta_desc_set(): pass
def mark_meta_delattr(): pass

class CustomMap:
    def __init__(self, v):
        self._v = v
    def keys(self):
        mark_map_keys()
        return ["k"]
    def __getitem__(self, k):
        mark_map_getitem()
        return self._v

d_upd = {}
d_upd.update(CustomMap(TagMapUpd()))
out_map_upd = d_upd["k"]

d_ctor = dict(CustomMap(TagMapCtor()))
out_map_ctor = d_ctor["k"]

d_lit = {**CustomMap(TagMapLit())}
out_map_lit = d_lit["k"]

def recv_kw(k=None):
    return k
out_map_call = recv_kw(**CustomMap(TagMapCall()))

class LegacySeq:
    def __getitem__(self, i):
        if i == 0:
            return TagListIAdd()
        raise IndexError

xs_iadd = []
xs_iadd += LegacySeq()
out_list_iadd = xs_iadd[0]

class InSeq:
    def __getitem__(self, i):
        if i == 0:
            mark_in_getitem()
            return 1
        raise IndexError

_in_ok = 2 in InSeq()

class InsIdx:
    def __index__(self):
        mark_insert_idx()
        return 0

class ListIdx:
    def __index__(self):
        mark_list_idx()
        return 0

class TupIdx:
    def __index__(self):
        mark_tuple_idx()
        return 0

_l1 = [1]
_l1.insert(InsIdx(), 2)
_p1 = _l1.index(1, ListIdx())
_p2 = (1,).index(1, TupIdx())

class JoinIt:
    def __iter__(self):
        mark_join_iter()
        yield "a"

class SubIt:
    def __iter__(self):
        mark_subset_iter()
        yield 1

class DisjIt:
    def __iter__(self):
        mark_disjoint_iter()
        yield 2

_joined = ",".join(JoinIt())
_sub = {1}.issubset(SubIt())
_disj = {1}.isdisjoint(DisjIt())

def sort_key_fn(x):
    mark_sorted_key()
    return 0

_sorted = sorted([TagMapUpd()], **{"key": sort_key_fn})
out_min_def = min([], **{"default": TagMinDef()})

class Acc:
    def __init__(self, v):
        self.v = v
    def __add__(self, other):
        return Acc(other)

out_sum_start = sum([TagSumStart()], **{"start": Acc(None)}).v

def wrap_id(fn):
    return lambda cls: fn(cls)

class DecoratedCls:
    v = TagClsDec()
    @classmethod
    @wrap_id
    def make(cls):
        return cls.v

out_cls_dec = DecoratedCls.make()

class MetaDesc:
    def __get__(self, inst, owner=None):
        mark_meta_desc_get()
        return inst._dv
    def __set__(self, inst, val):
        mark_meta_desc_set()
        inst._dv = val

class Meta(type):
    d = MetaDesc()
    @property
    def p(cls):
        mark_meta_prop_get()
        return cls._pv
    @p.setter
    def p(cls, val):
        mark_meta_prop_set()
        cls._pv = val
    def __delattr__(cls, name):
        mark_meta_delattr()

class Target(metaclass=Meta):
    pass

Target.p = TagMetaProp()
out_meta_prop = Target.p
Target.d = TagMetaDesc()
out_meta_desc = Target.d
del Target.foo
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_map_upd": "TagMapUpd()",
        "out_map_ctor": "TagMapCtor()",
        "out_map_lit": "TagMapLit()",
        "out_map_call": "TagMapCall()",
        "out_list_iadd": "TagListIAdd()",
        "out_min_def": "TagMinDef()",
        "out_sum_start": "TagSumStart()",
        "out_cls_dec": "TagClsDec()",
        "out_meta_prop": "TagMetaProp()",
        "out_meta_desc": "TagMetaDesc()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "fn mark_map_keys(",
            "fn mark_map_getitem(",
            "fn mark_in_getitem(",
            "fn mark_insert_idx(",
            "fn mark_list_idx(",
            "fn mark_tuple_idx(",
            "fn mark_join_iter(",
            "fn mark_subset_iter(",
            "fn mark_disjoint_iter(",
            "fn mark_sorted_key(",
            "fn mark_meta_prop_get(",
            "fn mark_meta_prop_set(",
            "fn mark_meta_desc_get(",
            "fn mark_meta_desc_set(",
            "fn mark_meta_delattr(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave15_descriptor_get_dict_ior_dict_keys_metaclass_type_and_builtin_hooks() -> None:
    """Wave-15: function/classmethod/staticmethod __get__, dict |= mapping/pairs, dict_keys set
    ops, metaclass 3-arg dynamic class, sorted(*args, **kw), set intersection/difference custom
    iter, str.translate, and remaining builtin __index__/__float__ hooks."""
    source = """
class TagFnGet: pass
class TagCmGet: pass
class TagSmGet: pass
class TagDiorMap: pass
class TagDiorPair: pass
class TagDictKeys: pass
class TagMetaDyn: pass
class TagSortedStar: pass

def mark_map_keys(): pass
def mark_map_getitem(): pass
def mark_dk_iter(): pass
def mark_set_inter_iter(): pass
def mark_set_diff_iter(): pass
def mark_translate_gi(): pass
def mark_enum_idx(): pass
def mark_int_base_idx(): pass
def mark_round_idx(): pass
def mark_complex_float(): pass
def mark_bytes_idx(): pass
def mark_str_find_idx(): pass
def mark_str_sw_idx(): pass
def mark_str_split_idx(): pass
def mark_str_rep_idx(): pass

def raw_fn(self):
    return self.v

class Holder:
    def __init__(self, v):
        self.v = v

out_fn_get = raw_fn.__get__(Holder(TagFnGet()), Holder)()

class BaseCM:
    v = TagFnGet()
    @classmethod
    def make(cls):
        return cls.v
    @staticmethod
    def echo(x):
        return x

class SubCM(BaseCM):
    v = TagCmGet()

out_cm_get = BaseCM.__dict__["make"].__get__(None, SubCM)()
out_sm_get = BaseCM.__dict__["echo"].__get__(None, BaseCM)(TagSmGet())

class CMap:
    def keys(self):
        mark_map_keys()
        return ["k"]
    def __getitem__(self, k):
        mark_map_getitem()
        return TagDiorMap()

d_ior_map = {}
d_ior_map |= CMap()
out_dior_map = d_ior_map["k"]

d_ior_pair = {}
d_ior_pair |= [("k", TagDiorPair())]
out_dior_pair = d_ior_pair["k"]

class DKIter:
    def __iter__(self):
        mark_dk_iter()
        yield TagDictKeys()

out_dk_or = next(iter({}.keys() | DKIter()))

class DynMeta(type):
    def get_v(cls):
        return cls.v

DynCls = DynMeta("DynCls", (), {"v": TagMetaDyn()})
out_meta_dyn = DynCls.get_v()

star_args = ([TagSortedStar()],)
out_sorted_star = sorted(*star_args, **{"key": lambda x: 0})[0]

class InterIt:
    def __iter__(self):
        mark_set_inter_iter()
        yield 1

class DiffIt:
    def __iter__(self):
        mark_set_diff_iter()
        yield 2

_s_inter = {1, 2}.intersection(InterIt())
_s_diff = {1, 2}.difference(DiffIt())

class TransTbl:
    def __getitem__(self, k):
        mark_translate_gi()
        return "b"

_tr = "a".translate(TransTbl())

class EnumIdx:
    def __index__(self):
        mark_enum_idx()
        return 1

class BaseIdx:
    def __index__(self):
        mark_int_base_idx()
        return 10

class RoundIdx:
    def __index__(self):
        mark_round_idx()
        return 1

class ImFloat:
    def __float__(self):
        mark_complex_float()
        return 2.0

class ByteIdx:
    def __index__(self):
        mark_bytes_idx()
        return 65

class FindIdx:
    def __index__(self):
        mark_str_find_idx()
        return 0

class SwIdx:
    def __index__(self):
        mark_str_sw_idx()
        return 0

class SplitIdx:
    def __index__(self):
        mark_str_split_idx()
        return 1

class RepIdx:
    def __index__(self):
        mark_str_rep_idx()
        return 1

_en = list(enumerate([1], EnumIdx()))
_ni = int("42", BaseIdx())
_rn = round(1.25, RoundIdx())
_cx = complex(1.0, ImFloat())
_bs = bytes([ByteIdx()])
_fi = "abc".find("a", FindIdx())
_sw = "abc".startswith("a", SwIdx())
_sp = "a,b,c".split(",", SplitIdx())
_rp = "aaa".replace("a", "b", RepIdx())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_fn_get": "TagFnGet()",
        "out_cm_get": "TagCmGet()",
        "out_sm_get": "TagSmGet()",
        "out_dior_map": "TagDiorMap()",
        "out_dior_pair": "TagDiorPair()",
        "out_dk_or": "TagDictKeys()",
        "out_meta_dyn": "TagMetaDyn()",
        "out_sorted_star": "TagSortedStar()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "fn mark_map_keys(",
            "fn mark_map_getitem(",
            "fn mark_dk_iter(",
            "fn mark_set_inter_iter(",
            "fn mark_set_diff_iter(",
            "fn mark_translate_gi(",
            "fn mark_enum_idx(",
            "fn mark_int_base_idx(",
            "fn mark_round_idx(",
            "fn mark_complex_float(",
            "fn mark_bytes_idx(",
            "fn mark_str_find_idx(",
            "fn mark_str_sw_idx(",
            "fn mark_str_split_idx(",
            "fn mark_str_rep_idx(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave16_decorator_factory_calls_bytearray_bytes_pct_dict_values_iter_sentinel_and_finalize() -> (
    None
):
    """Wave-16: call/container args in decorator factories, bytearray.append/extend/insert
    __index__, bytes % mapping __getitem__, dict.values() __contains__ __eq__,
    iter(callable, sentinel) __eq__, and weakref.finalize return value."""
    source = """
import weakref

class TagDecFac: pass
class TagFinalize: pass

def mark_dec_fn(): pass
def mark_ba_append_idx(): pass
def mark_ba_extend_idx(): pass
def mark_ba_insert_idx(): pass
def mark_bytes_pct_gi(): pass
def mark_dv_eq(): pass
def mark_sentinel_eq(): pass
def mark_finalize_cb(): pass

def fdec(val=None):
    def inner(fn):
        def wrap():
            fn()
            return val
        return wrap
    return inner

def cdec(tag=None):
    def inner(cls):
        cls.tag = tag
        return cls
    return inner

@fdec(val=TagDecFac())
def target_fn():
    mark_dec_fn()

@cdec(tag=target_fn())
class DecoratedCls:
    pass

out_dec_fac = DecoratedCls.tag

class BaAppIdx:
    def __index__(self):
        mark_ba_append_idx()
        return 65

class BaExtIdx:
    def __index__(self):
        mark_ba_extend_idx()
        return 66

class BaInsIdx:
    def __index__(self):
        mark_ba_insert_idx()
        return 67

ba = bytearray(b"x")
ba.append(BaAppIdx())
ba.extend([BaExtIdx()])
ba.insert(0, BaInsIdx())

class BytesMap:
    def __getitem__(self, k):
        mark_bytes_pct_gi()
        return b"ok"

_bpct = b"%(k)s" % BytesMap()

class ValEq:
    def __eq__(self, other):
        mark_dv_eq()
        return True

_dv_in = 1 in {"k": ValEq()}.values()

class Sentinel:
    def __eq__(self, other):
        mark_sentinel_eq()
        return other is None

_seq = [1]
_it_res = list(iter(lambda: _seq.pop() if _seq else None, Sentinel()))

class WeakTarget:
    pass

def fin_cb(v):
    mark_finalize_cb()
    return v

_wt = WeakTarget()
_fin = weakref.finalize(_wt, fin_cb, TagFinalize())
out_finalize = _fin()
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_dec_fac": "TagDecFac()",
        "out_finalize": "TagFinalize()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        callees = {ce for _, ce in res.call_edges()}
        for hook in (
            "fn mark_dec_fn(",
            "fn mark_ba_append_idx(",
            "fn mark_ba_extend_idx(",
            "fn mark_ba_insert_idx(",
            "fn mark_bytes_pct_gi(",
            "fn mark_dv_eq(",
            "fn mark_sentinel_eq(",
            "fn mark_finalize_cb(",
        ):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave17_copy_dstar_order_invariance_dataclass_multi_dec_stdlib_tuples_fstr_iter_gen() -> (
    None
):
    """Wave-17: copy/pickle context-keyed protocol, **kwargs key order invariance & non-precise dict,
    @other+@dataclass isolation, variable-length stdlib tuple returns, f-string str methods,
    iter(gen) identity, and metaclass __getitem__ iteration."""
    source = """
import codecs
import copy
from dataclasses import dataclass
from http import HTTPStatus
import os
import re
import sqlite3
import struct

class TagCopy: pass
class TagKw: pass
class TagGenYield: pass
class TagGenRet: pass
class TagMetaIter: pass
class TagRegex: pass
class TagStruct: pass

def mark_copy(): pass
def mark_meta_gi(): pass
def mark_re_cb(): pass
def mark_struct_cb(): pass

class Box:
    def __copy__(self):
        mark_copy()
        return TagCopy()

def helper_or(x):
    return copy.copy(x)

def caller1():
    b = Box()
    return helper_or(b)

def caller2():
    b = Box()
    return helper_or(b)

out_copy1 = caller1()
out_copy2 = caller2()

def collect_kw(**kwargs):
    out = []
    for k in kwargs:
        out.append(k)
    return kwargs["x"]

d_lit = {"": 1, "x": TagKw()}
d_lit[""] = 2
out_kw_lit = collect_kw(**d_lit)

d_dyn = dict(x=TagKw())
d_dyn["k2"] = TagKw()
out_kw_dyn = collect_kw(**d_dyn)

def identity_dec(cls):
    return cls

@identity_dec
@dataclass
class DcA:
    a: int = 1

@identity_dec
@dataclass
class DcB:
    b: str = "s"

inst_a = DcA(a=1)

def takes_two(a, b):
    mark_re_cb()
    return TagRegex()

m = re.search("(.*)", "abc")
out_re = takes_two(*m.groups())

def takes_three(a, b, c):
    mark_struct_cb()
    return TagStruct()

out_struct = takes_three(*struct.unpack("iii", b"123456789012"))

conn = sqlite3.connect(":memory:")
cur = conn.cursor()
out_sql = cur.fetchone()

status_obj = HTTPStatus(200)
_fd = os.open("x", 0, dir_fd=None)
os.utime("x", ns=(0, 0))
_ci = codecs.CodecInfo(lambda x: (b"", 0), lambda x: ("", 0), _expat_decoding_table=None)

s_f = f"a/{'b'}"
out_fstr_parts = s_f.split("/")

def gen_fn():
    yield TagGenYield()
    return TagGenRet()

it_gen = iter(gen_fn())
out_gen_yield = next(it_gen)
out_gen_send = it_gen.send(None)

class IterMeta(type):
    def __getitem__(cls, idx):
        mark_meta_gi()
        return TagMetaIter()

class MetaSeq(metaclass=IterMeta):
    pass

out_meta_list = list(MetaSeq)
out_meta_elem = out_meta_list[0]
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected = {
        "out_copy1": "TagCopy()",
        "out_copy2": "TagCopy()",
        "out_kw_lit": "TagKw()",
        "out_kw_dyn": "TagKw()",
        "out_re": "TagRegex()",
        "out_struct": "TagStruct()",
        "out_gen_yield": "TagGenYield()",
        "out_meta_elem": "TagMetaIter()",
    }
    for policy, res in results.items():
        assert not [u for u in res.unknown_details() if u.get("kind") == "invalid_call"], (
            policy,
            res.unknown_details(),
        )
        for var, tag in expected.items():
            assert any(tag in o for o in res.points_to(var)), f"{policy}: {var} missing {tag}"
        dca_pts = res.points_to("DcA")
        assert any("class [identity_dec, dataclass] DcA" in o for o in dca_pts), dca_pts
        assert not any("DcB" in o or "wrap(" in o for o in dca_pts), dca_pts
        assert any("AllocKind.LIST" in o for o in res.points_to("out_fstr_parts")), res.points_to(
            "out_fstr_parts"
        )
        callees = {ce for _, ce in res.call_edges()}
        for hook in ("fn mark_copy(", "fn mark_meta_gi(", "fn mark_re_cb(", "fn mark_struct_cb("):
            assert any(hook in ce for ce in callees), (policy, hook, sorted(callees))
    assert results["fifo"].complete == results["lifo"].complete
    for var in expected:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_str_join_delayed_element_order_invariant() -> None:
    """str.join constant synthesis must stay FIFO/LIFO invariant when elements arrive late."""
    source = """
def make_name():
    return "item"

class TagJoin:
    pass

def build(flag):
    parts = [make_name() if flag else "other", "suffix"]
    return ":".join(parts)

out_join = build(True)
"""
    r_fifo = PointerAnalysis(source, k=1, worklist_policy="fifo").run()
    r_lifo = PointerAnalysis(source, k=1, worklist_policy="lifo").run()
    assert _points(r_fifo, "out_join") == _points(r_lifo, "out_join")
    assert any("item:suffix" in o for o in r_fifo.points_to("out_join"))


def test_wave18_complete_repo_soundness_and_order_invariance() -> None:
    """Wave-18 regressions from complete-repository top100 sweeps:

    1. Multiple CallConstraints at the same (call_site, callee.name) (e.g. await +
       next_dunder inside custom __await__) must not collide on $call_lazy.
    2. sys.modules[name] = mod subscriptions must remain order-invariant even when
       the import runs before ``sys`` is allocated in _module_objects.
    3. Positional sequence copies (list(pair) in tuple unpacking) shared across
       distinct nested-function Scopes at the same k=1 context must retain every
       Scope's source elements.
    4. Coroutine/generator calls with *args must defer until unpack sources are
       populated, and uncertain *args must not spill onto earlier plain params.
    5. Multi-variant class bases must compute per-variant C3 MROs cleanly so
       super() lookup never drops a valid base alternative across PYTHONHASHSEEDs.
    6. ``from mod import sym`` must use a synthetic module temp rather than
       polluting/reading a global variable named ``mod`` (e.g. datetime.datetime.date).
    7. ``@dataclass(frozen=True)`` must not execute ``wrap(None)`` or merge
       unrelated dataclasses' signatures into ``INVALID_CALL`` diagnostics.
    8. ``time.strptime(ts)`` (omitted format) and ``shutil.copystat(..., follow_symlinks=...)``
       must accept valid stdlib optional args without false INVALID_CALLs.
    """
    source = """
import asyncio
import json
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from types import ModuleType

class TagAwaitRes:
    pass

class TagSeqA:
    pass

class TagSeqB:
    pass

class TagBaseA:
    pass

class TagBaseB:
    pass

class TagCoro:
    pass

class TagHook:
    pass

# 1. Await protocol + Mock-like __getattr__/__call__ chaining at same await site
class DynAwaitable:
    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return DynAwaitable(self._target)

    def __call__(self, *args, **kwargs):
        return self._target

async def run_await():
    a = DynAwaitable(TagAwaitRes())
    return await a

out_await = asyncio.run(run_await())

# 2. Import before sys allocation / sys.modules override
try:
    import nonexistent_alias_pkg
except ImportError:
    fake_mod = ModuleType("nonexistent_alias_pkg")
    fake_mod.hook_tag = TagHook()
    sys.modules["nonexistent_alias_pkg"] = fake_mod
    out_sysmod_hook = nonexistent_alias_pkg

# 3. Multiple enclosing Scopes of a nested function unpacking tuples at same k=1 site
def make_unpacker(tag):
    items = [(tag, 1)]
    def unpack(idx):
        first, _second = items[idx]
        return first
    return unpack

def dispatch_unpack(fn):
    return fn(0)

out_unpack_a = dispatch_unpack(make_unpacker(TagSeqA()))
out_unpack_b = dispatch_unpack(make_unpacker(TagSeqB()))

# 4. Async coroutine call with *args (no spillover onto earlier plain parameter)
async def coro_target(cb, /, *args):
    return cb

def coro_cb():
    return TagCoro()

def coro_arg():
    return TagHook()

async def call_coro():
    bundle = (coro_arg(),)
    return await coro_target(coro_cb, *bundle)

def coro_worker(arg):
    return arg

async def call_to_thread():
    bundle = (coro_arg(),)
    return await asyncio.to_thread(coro_worker, *bundle)

out_coro_res = asyncio.run(call_coro())
out_thread_res = asyncio.run(call_to_thread())

# 5. Multi-variant parent class + super() dispatch
if time.time() > 0:
    class PolyBase:
        @classmethod
        def build(cls):
            return TagBaseA()
else:
    class PolyBase:
        @classmethod
        def build(cls):
            return TagBaseB()

class MidBase(PolyBase):
    @classmethod
    def build(cls):
        if hasattr(super(), "build"):
            return super().build()
        return None

class LeafModel(MidBase):
    pass

out_super_leaf = LeafModel.build()

# 6. `from datetime import date` inside function when global `datetime` is class
def parse_day():
    from datetime import date
    return date(2024, 1, 2)

out_date = parse_day()

# 7. Multiple @dataclass(frozen=True) with distinct constructors (autogen regression)
@dataclass(frozen=True)
class DcAlias:
    name: str
    alias: str

@dataclass(frozen=True)
class DcImport:
    module: str
    imports: tuple

    def __init__(self, module: str, imports: tuple):
        self.module = module
        self.imports = imports

out_dc_alias = DcAlias("n", "a")
out_dc_import = DcImport("m", ("x",))

# 8. Stdlib time.strptime optional format & shutil.copystat follow_symlinks
out_time = time.strptime("2024-01-01")
shutil.copystat("a", "b", follow_symlinks=False)
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        invs = [u for u in res.unknown_details() if u.get("kind") == "invalid_call"]
        assert not invs, (policy, invs)
        assert any("TagAwaitRes()" in o for o in res.points_to("out_await")), (
            policy,
            res.points_to("out_await"),
        )
        unpack_combined = res.points_to("out_unpack_a") | res.points_to("out_unpack_b")
        assert any("TagSeqA()" in o for o in unpack_combined), (policy, unpack_combined)
        assert any("TagSeqB()" in o for o in unpack_combined), (policy, unpack_combined)
        assert any("TagBaseA()" in o for o in res.points_to("out_super_leaf")), (
            policy,
            res.points_to("out_super_leaf"),
        )
        assert any("TagBaseB()" in o for o in res.points_to("out_super_leaf")), (
            policy,
            res.points_to("out_super_leaf"),
        )
        assert any("fn coro_cb(" in o for o in res.points_to("out_coro_res")), (
            policy,
            res.points_to("out_coro_res"),
        )
        assert not any(
            "fn coro_arg(" in o or "TagHook()" in o for o in res.points_to("out_coro_res")
        ), (
            policy,
            res.points_to("out_coro_res"),
        )
        assert any("TagHook()" in o for o in res.points_to("out_thread_res")), (
            policy,
            res.points_to("out_thread_res"),
        )
        assert not any("fn coro_worker(" in o for o in res.points_to("out_thread_res")), (
            policy,
            res.points_to("out_thread_res"),
        )
        assert any("class [dataclass(frozen=True)] DcAlias" in o for o in res.points_to("DcAlias"))
        assert not any("DcImport" in o or "wrap(" in o for o in res.points_to("DcAlias"))

    assert results["fifo"].complete == results["lifo"].complete
    for var in (
        "out_await",
        "out_unpack_a",
        "out_unpack_b",
        "out_coro_res",
        "out_thread_res",
        "out_super_leaf",
        "out_date",
        "out_dc_alias",
        "out_dc_import",
    ):
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave19_guard_pruned_calls_negative_isinstance_and_noncallable_builtin_instance() -> None:
    """Verify guard-pruned calls, negative isinstance narrowing, and non-callable builtin instances."""
    source = """
from abc import ABCMeta
from functools import partial
from pathlib import Path

def _do_replace(cls, *, flag=False):
    cls._flag = flag
    return cls

def auto(cls=None, *, flag=False):
    if cls is None:
        return partial(_do_replace, flag=flag)
    else:
        return _do_replace(cls, flag=flag)

def dual_deco(cls=None, *, flag=False):
    if cls is None:
        return auto(flag=flag)
    else:
        return auto(cls)

@dual_deco
class Styled:
    def __init__(self, a, b, c):
        pass

@dual_deco()
class Seg:
    pass

seg_inst = Seg()

def uncalled_sink(arg):
    return arg

def uncalled_guarded(arg):
    if arg is not None:
        return uncalled_sink(arg)
    return None

def read_prompt(prompt):
    if isinstance(prompt, Path):
        text = prompt.read_text()
    else:
        text = prompt
    return text.replace("\\r\\n", "\\n")

out_prompt_str = read_prompt("hello\\r\\nworld")
out_prompt_path = read_prompt(Path("spec.md"))

class BoxA:
    pass

class BoxB:
    pass

class BoxC:
    pass

def reject_pair(val):
    if isinstance(val, (BoxA, BoxB)):
        return None
    return val

def reject_not(val):
    if not isinstance(val, BoxA):
        return val
    return None

box_mix = BoxA()
if __name__:
    box_mix = BoxB()
if __name__:
    box_mix = BoxC()

out_pair = reject_pair(box_mix)
out_not = reject_not(box_mix)

class DynABC(metaclass=ABCMeta):
    pass

class DynImpl:
    pass

DynABC.register(DynImpl)

def reject_abc(val):
    if isinstance(val, DynABC):
        return None
    return val

out_abc = reject_abc(DynImpl())

def call_str_instance():
    xs = list("abc")
    for ch in xs:
        return ch()

out_noncall = call_str_instance()
"""

    results = {
        policy: PointerAnalysis(source, k=1, analyze_all_scopes=True, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        unknowns = res.unknown_details()
        assert not [u for u in unknowns if u.get("kind") == "invalid_call"], (policy, unknowns)
        assert not [u for u in unknowns if u.get("kind") == "unknown_builtin"], (policy, unknowns)
        assert any(u.get("kind") == "callee_non_callable" for u in unknowns), (policy, unknowns)

        seg_pts = res.points_to("Seg")
        assert any("class [dual_deco()] Seg" in o for o in seg_pts), (policy, seg_pts)
        assert not any("class [dual_deco] Styled" in o for o in seg_pts), (policy, seg_pts)

        # Uncalled scope with empty source should still keep the call graph edge under analyze_all_scopes
        assert any("uncalled_sink" in str(edge[1]) for edge in res.call_edges()), policy

        pair_pts = res.points_to("out_pair")
        assert any("BoxC()" in o for o in pair_pts), (policy, pair_pts)
        assert not any("BoxA()" in o or "BoxB()" in o for o in pair_pts), (policy, pair_pts)

        not_pts = res.points_to("out_not")
        assert any("BoxB()" in o for o in not_pts) and any("BoxC()" in o for o in not_pts), (
            policy,
            not_pts,
        )
        assert not any("BoxA()" in o for o in not_pts), (policy, not_pts)

        # Dynamic ABC metaclasses stay conservative on the else branch
        assert any("DynImpl()" in o for o in res.points_to("out_abc")), policy

    assert results["fifo"].complete == results["lifo"].complete
    for var in (
        "Seg",
        "seg_inst",
        "out_prompt_str",
        "out_prompt_path",
        "out_pair",
        "out_not",
        "out_abc",
    ):
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave20_decorator_chains_and_vararg_callee_isolation() -> None:
    """Verify multi-hop decorator context isolation and per-callee vararg/kwarg allocation."""
    source = """
from functools import lru_cache, partial

def _do_replace(cls, *, angular=None):
    cls._angular = angular
    return cls

def auto(cls=None, *, angular=None):
    if cls is None:
        return partial(_do_replace, angular=angular)
    return _do_replace(cls, angular=angular)

def rich_repr(cls=None, *, angular=False):
    if cls is None:
        return auto(angular=angular)
    return auto(cls)

@rich_repr
class Color:
    def __init__(self, name, type=1):
        self.name = name
        self.type = type

    @classmethod
    @lru_cache(maxsize=1024)
    def parse(cls, color):
        return cls(color, type=2)

@rich_repr
class Style:
    def __init__(self, defn):
        self.defn = defn

    @classmethod
    @lru_cache(maxsize=4096)
    def parse(cls, defn):
        return cls(defn)

@rich_repr()
class SegmentA:
    def __init__(self, text):
        self.text = text

@rich_repr()
class SegmentB:
    def __init__(self, a, b):
        self.a = a
        self.b = b

class AlphaArgTag:
    pass

class AlphaKwTag:
    pass

class BetaArgTag:
    pass

class BetaKwTag:
    pass

def recv_a(*args, **kwargs):
    return args[0], kwargs["tag"]

def recv_b(*args, **kwargs):
    return args[0], kwargs["tag"]

def poly_forward(fn, x, *, tag=None):
    return fn(x, tag=tag)

out_color = Color.parse("red")
out_style = Style.parse("bold")
out_seg_a = SegmentA("x")
out_seg_b = SegmentB("x", "y")
out_fwd_arg_a, out_fwd_kw_a = poly_forward(recv_a, AlphaArgTag(), tag=AlphaKwTag())
out_fwd_arg_b, out_fwd_kw_b = poly_forward(recv_b, BetaArgTag(), tag=BetaKwTag())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        unknowns = res.unknown_details()
        assert not [u for u in unknowns if u.get("kind") == "invalid_call"], (policy, unknowns)
        assert any("class [rich_repr] Color" in o for o in res.points_to("Color"))
        assert not any("Style" in o for o in res.points_to("Color"))
        assert any("class [rich_repr] Style" in o for o in res.points_to("Style"))
        assert not any("Color" in o for o in res.points_to("Style"))
        assert any("class [rich_repr()] SegmentA" in o for o in res.points_to("SegmentA"))
        assert not any("SegmentB" in o for o in res.points_to("SegmentA"))
        assert any("AlphaArgTag()" in o for o in res.points_to("out_fwd_arg_a"))
        assert any("AlphaKwTag()" in o for o in res.points_to("out_fwd_kw_a"))
        assert not any("Beta" in o for o in res.points_to("out_fwd_arg_a"))
        assert not any("Beta" in o for o in res.points_to("out_fwd_kw_a"))
        assert any("BetaArgTag()" in o for o in res.points_to("out_fwd_arg_b"))
        assert any("BetaKwTag()" in o for o in res.points_to("out_fwd_kw_b"))
        assert not any("Alpha" in o for o in res.points_to("out_fwd_arg_b"))
        assert not any("Alpha" in o for o in res.points_to("out_fwd_kw_b"))

    assert results["fifo"].complete == results["lifo"].complete
    for var in (
        "Color",
        "Style",
        "SegmentA",
        "SegmentB",
        "out_color",
        "out_style",
        "out_seg_a",
        "out_seg_b",
        "out_fwd_arg_a",
        "out_fwd_kw_a",
        "out_fwd_arg_b",
        "out_fwd_kw_b",
    ):
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave21_polymorphic_dstar_and_dynamic_attr_order_invariance() -> None:
    """Verify polymorphic **kwargs forwarders, dynamic **dict keys, and deferred attr name hooks."""
    source = """
class DevTag:
    pass

class ApiTag:
    pass

class DynValTag:
    pass

class SecretTag:
    pass

class PublicTag:
    pass

def make_local(**kwargs):
    return kwargs.get("device")

def make_remote(**kwargs):
    return kwargs.get("api_key")

_REG = {
    "local": make_local,
    "remote": make_remote,
}

def factory_create(mode, **kwargs):
    fn = _REG[mode]
    return fn(**kwargs)

out_local = factory_create("local", device=DevTag())
out_remote = factory_create("remote", api_key=ApiTag())

def dyn_kw_target(alpha=None):
    return alpha

dyn_dict = {"alpha": PublicTag()}
dyn_key = str("alpha")
if __name__:
    dyn_dict[dyn_key] = DynValTag()
out_dyn_kw = dyn_kw_target(**dyn_dict)

class Holder:
    def __init__(self):
        self.pub = PublicTag()
        self.secret = SecretTag()

def late_name():
    return "pub"

def read_holder(h):
    name = late_name()
    return object.__getattribute__(h, name)

out_holder = read_holder(Holder())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        assert any("DevTag()" in o for o in res.points_to("out_local")), policy
        assert any("ApiTag()" in o for o in res.points_to("out_remote")), policy
        assert any("PublicTag()" in o for o in res.points_to("out_dyn_kw")), policy
        assert any("DynValTag()" in o for o in res.points_to("out_dyn_kw")), policy
        assert any("PublicTag()" in o for o in res.points_to("out_holder")), policy
        assert not any("SecretTag()" in o for o in res.points_to("out_holder")), (
            policy,
            res.points_to("out_holder"),
        )

    assert results["fifo"].complete == results["lifo"].complete
    for var in ("out_local", "out_remote", "out_dyn_kw", "out_holder"):
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave22_dictview_copy_replace_singledispatchmethod_and_class_closure():
    """Wave-22 soundness: dict/update on __dict__, copy.replace, singledispatchmethod classmethod, and nested class closures."""
    source = """
import copy
import dataclasses
import functools

class TagA: pass
class TagB: pass
class Box: pass

obj = Box()
obj.x = TagA()
dict_from_view = dict(obj.__dict__)
out_dv_ctor = dict_from_view["x"]

dict_updated = {}
dict_updated.update(obj.__dict__)
out_dv_update = dict_updated["x"]

@dataclasses.dataclass(frozen=True)
class FrozenDC:
    x: object
    y: object

@dataclasses.dataclass
class PlainDC:
    x: object

out_dc_replace = copy.replace(FrozenDC(TagB(), TagB()), x=TagA()).x
out_dc_plain_replace = copy.replace(PlainDC(TagB()), x=TagA()).x

class Handler:
    tag = TagA()

    @functools.singledispatchmethod
    @classmethod
    def handle(cls, arg):
        return TagB()

    @handle.register
    @classmethod
    def _handle_int(cls, arg: int):
        return cls.tag

out_sdm_cls = Handler.handle(1)

def run_closure(p):
    class Holder:
        class Inner:
            @functools.singledispatchmethod
            def h(self, a):
                return TagB()

            @h.register
            def _hi(self, a: int):
                return p

    return Holder.Inner().h(1)

out_class_closure = run_closure(TagA())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected_vars = (
        "out_dv_ctor",
        "out_dv_update",
        "out_dc_replace",
        "out_dc_plain_replace",
        "out_sdm_cls",
        "out_class_closure",
    )
    for policy, res in results.items():
        assert res.complete, policy
        for var in expected_vars:
            assert any("TagA()" in o for o in res.points_to(var)), (policy, var, res.points_to(var))

    assert results["fifo"].complete == results["lifo"].complete
    for var in expected_vars:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave23_generic_alias_async_gen_anext_and_sys_exc_info():
    """Wave-23 soundness: types.GenericAlias instantiation, async gen __anext__().send(), and sys.exc_info()/exception()."""
    source = """
import sys
import types

class TagA: pass
class TagB: pass

class Box:
    class_attr = TagA()
    def __init__(self, v):
        self.v = v

Alias = types.GenericAlias(Box, (int,))
out_alias_call = Alias(TagA()).v
out_alias_attr = Alias(TagB()).class_attr

async def agen(x):
    yield x

ag = agen(TagA())
c = ag.__anext__()
try:
    c.send(None)
except StopIteration as si:
    out_anext = si.value

def read_exc_pair():
    tp, val, _tb = sys.exc_info()
    exc = sys.exception()
    return val.args[0], exc.args[0]

try:
    raise LookupError(TagA())
except LookupError:
    out_exc_info, out_exc_obj = read_exc_pair()
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected_vars = (
        "out_alias_call",
        "out_alias_attr",
        "out_anext",
        "out_exc_info",
        "out_exc_obj",
    )
    for policy, res in results.items():
        for var in expected_vars:
            assert any("TagA" in o for o in res.points_to(var)), (policy, var, res.points_to(var))

    assert results["fifo"].complete == results["lifo"].complete
    for var in expected_vars:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave24_sequence_getitem_fallback_iteration_and_reversed():
    """Wave-24 soundness: iter()/list()/reversed() over __getitem__-only sequences must cover non-zero indices."""
    source = """
class TagA: pass
class TagB: pass

class Seq:
    def __init__(self, items):
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]

seq = Seq([TagA(), TagB()])
out_rev = next(reversed(seq))
out_list_second = list(seq)[1]
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        assert res.complete, policy
        for var in ("out_rev", "out_list_second"):
            pts = res.points_to(var)
            assert any("TagA()" in o for o in pts), (policy, var, pts)
            assert any("TagB()" in o for o in pts), (policy, var, pts)

    assert results["fifo"].complete == results["lifo"].complete
    for var in ("out_rev", "out_list_second"):
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave25_dunder_dict_assign_property_get_metaclass_super_and_pep695_base():
    """Wave-25 soundness: __dict__ reassignment, property.__get__, metaclass super setattr/delattr, and PEP 695 base aliases."""
    source = """
class TagA: pass
class TagB: pass

class DictAssignBox:
    def __init__(self):
        self.x = TagB()

dab = DictAssignBox()
dab.__dict__ = {"x": TagA()}
out_dict_assign = dab.x

class PropHolder:
    def __init__(self, v):
        self._v = v

    @property
    def val(self):
        return self._v

out_prop_get = PropHolder.val.__get__(PropHolder(TagA()), PropHolder)

class Meta(type):
    def __setattr__(cls, name, val):
        super().__setattr__("stored", val)

    def __delattr__(cls, name):
        super().__setattr__("cleared", TagA())

class Target(metaclass=Meta):
    cleared = TagB()

Target.dyn = TagA()
out_meta_setattr = Target.stored
del Target.cleared
out_meta_delattr = Target.cleared

class GenericBox[T]:
    def __init__(self, v: T):
        self.v = v

type IntBox = GenericBox[int]
AliasBase = IntBox.__value__

class SubBox(AliasBase):
    pass

out_pep695_sub = SubBox(TagA()).v
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected_vars = (
        "out_dict_assign",
        "out_prop_get",
        "out_meta_setattr",
        "out_meta_delattr",
        "out_pep695_sub",
    )
    for policy, res in results.items():
        for var in expected_vars:
            assert any("TagA()" in o for o in res.points_to(var)), (policy, var, res.points_to(var))

    assert results["fifo"].complete == results["lifo"].complete
    for var in expected_vars:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave26_enum_mro_new_order_invariance_inspect_signature_and_metaclass_new_ns():
    """Wave-26 soundness: enum __new__ MRO order invariance, inspect.signature defaults, and metaclass __new__ custom dict."""
    source = """
import enum
import inspect

class TagA: pass
class TagB: pass

class Code(enum.IntEnum):
    OK = 1

def fn(x=TagA(), *, kw=TagA()):
    return x

sig = inspect.signature(fn)
out_sig_pos = sig.parameters["x"].default
out_sig_kw = sig.parameters["kw"].default

class Meta(type):
    def __new__(mcs, name, bases, ns):
        copied = dict(ns)
        copied["injected"] = TagA()
        return super().__new__(mcs, name, bases, copied)

class Built(metaclass=Meta):
    pass

out_meta_new = Built.injected
out_enum_code = TagA() if Code(1) == 1 else TagB()
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected_vars = ("out_sig_pos", "out_sig_kw", "out_meta_new", "out_enum_code")
    for policy, res in results.items():
        for var in expected_vars:
            assert any("TagA()" in o for o in res.points_to(var)), (policy, var, res.points_to(var))

    assert results["fifo"].complete == results["lifo"].complete
    for var in expected_vars:
        assert _points(results["fifo"], var) == _points(results["lifo"], var)
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


def test_wave27_chained_assign_wraps_signature_and_coroutine_await_exc():
    """Baseline regressions: chained/walrus aliases, transitive @wraps signature, and coroutine await exceptions."""
    source = """
import asyncio
import functools
import inspect

class TagA:
    pass

class TagB:
    pass

_a = _b = []
_a.append(TagA())
out_chain_list = _b[0]

_wa = (_wb := [])
_wb.append(TagA())
out_walrus_list = _wa[0]

def _orig(val=TagA()):
    return val

@functools.wraps(_orig)
def _wrapped_once(val=TagB()):
    return val

@functools.wraps(_wrapped_once)
def _wrapped_twice(*args, **kwargs):
    return args

out_sig_wraps_once = inspect.signature(_wrapped_once).parameters["val"].default
out_sig_wraps_twice = inspect.signature(_wrapped_twice).parameters["val"].default

async def _boom(v):
    raise ValueError(v)

async def _mid(v):
    return await _boom(v)

async def _handler(v):
    try:
        return await _mid(v)
    except ValueError as err:
        return err.args[0]

out_coro_await_exc = asyncio.run(_handler(TagA()))

try:
    asyncio.run(_boom(TagA()))
except ValueError as direct_err:
    out_asyncio_run_exc = direct_err.args[0]
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    expected_vars = (
        "out_chain_list",
        "out_walrus_list",
        "out_sig_wraps_once",
        "out_sig_wraps_twice",
        "out_coro_await_exc",
        "out_asyncio_run_exc",
    )
    for policy, res in results.items():
        for var in expected_vars:
            assert any("TagA()" in o for o in res.points_to(var)), (policy, var, res.points_to(var))

    assert results["fifo"].complete == results["lifo"].complete
    for var in expected_vars:
        assert _points(results["fifo"], var) == _points(results["lifo"], var), var
    assert {ce for _, ce in results["fifo"].call_edges()} == {
        ce for _, ce in results["lifo"].call_edges()
    }


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_formatting_forwards_subclass_results_and_print_callbacks(policy):
    result = PointerAnalysis(
        """
class Text(str):
    def __format__(self, spec):
        return converted
class Wrapper:
    def __str__(self): return text
    def __repr__(self): return text
    def __format__(self, spec): return text
text = Text("text")
converted = Text("converted")
wrapped = Wrapper()
string = str(wrapped)
representation = repr(wrapped)
formatted = format(wrapped)
interpolated = f"{wrapped}"
after_conversion = f"{wrapped!s}"
multiple = f"prefix {wrapped}"
percent = "%s" % wrapped
mapped = "{name}".format_map({"name": wrapped})
starred = "{0[0]}".format(*[], [wrapped])
written = []
flushed = []
class Stream:
    def write(self, value): written.append(value)
    def flush(self): flushed.append(self)
stream = Stream()
print(wrapped, file=stream, flush=True)
output = written[0]
drained = flushed[0]
""",
        worklist_policy=policy,
    ).run()
    text = _points(result, "text")
    assert text
    for name in (
        "string",
        "representation",
        "formatted",
        "interpolated",
        "percent",
        "mapped",
        "starred",
        "output",
    ):
        assert text <= _points(result, name), name
    assert _points(result, "multiple").isdisjoint(text)
    assert _points(result, "converted") <= _points(result, "after_conversion")
    assert _points(result, "stream") == _points(result, "drained")


@pytest.mark.parametrize(
    "expression",
    [
        'json.loads("1", parse_int=hook)',
        """json.loads('{"k": [{"x": 1}]}', parse_int=hook)["k"][0].get("x")""",
        'json.loads("[{}]", object_hook=hook)[0]',
        """json.loads('{"k": 1}', parse_int=hook, object_pairs_hook=lambda p: p[0][1])""",
        'json.JSONDecoder(parse_float=hook).raw_decode("1.5")[0]',
    ],
)
def test_json_parse_callbacks_reach_nested_values(expression):
    result = PointerAnalysis(f"""
import json
class Marker: pass
marker = Marker()
def hook(value):
    return marker
out = {expression}
""").run()
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "out")
    assert not result.unknown_details()


def test_json_encoder_calls_default_for_nested_objects():
    result = PointerAnalysis("""
import json
class Marker: pass
marker = Marker()
seen = []
def encode(value):
    seen.append(value)
    return "ok"
encoded = json.dumps({"key": [marker]}, default=encode)
item = seen[0]
""").run()
    marker = _points(result, "marker")
    assert marker and marker <= _points(result, "item")
    assert marker.isdisjoint(_points(result, "encoded"))


def test_regex_named_and_unmatched_groups_preserve_values():
    result = PointerAnalysis("""
import re
class Missing: pass
missing = Missing()
text = "ab"
match = re.match(r"(?P<a>a)(?P<b>b)(?P<c>c)?", text)
first = match["a"].strip()
named = match.groupdict(missing)["c"]
positional = match.groups(missing)[2]
multi = re.findall("(a)(b)", text)[0][1]
""").run()
    missing = _points(result, "missing")
    assert missing and missing <= _points(result, "named")
    assert missing <= _points(result, "positional")
    assert _points(result, "first") and _points(result, "multi")
    assert not result.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_binary_conversions_preserve_identity_and_method_results(policy):
    result = PointerAnalysis(
        """
payload = b"abc"
class Source:
    def __bytes__(self):
        return payload
converted = bytes(Source())
unchanged = bytes(payload)
decoded = bytes([97]).decode().strip()
hexed = "abc".encode().upper().split()[0].hex()
formatted = (b"%s" % payload).hex()
parsed = bytes.fromhex("61").decode()
encoded_byte = "a".encode()[0]
""",
        worklist_policy=policy,
    ).run()
    payload = _points(result, "payload")
    assert payload and payload <= _points(result, "converted")
    assert payload <= _points(result, "unchanged")
    for name in ("decoded", "hexed", "formatted", "parsed"):
        assert any("AllocKind.STRING" in item for item in _points(result, name))
    assert any("AllocKind.INTEGER" in item for item in _points(result, "encoded_byte"))
    assert not result.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_memoryview_slices_retain_exporter_and_share_writes(policy):
    result = PointerAnalysis(
        """
buf = bytearray(4)
view = memoryview(buf)
part = view[1:]
owner = part.obj
nested_owner = memoryview(part).obj
value = 87
part[0] = value
stored = buf[1]
decoded = (buf[:2] + b"a").decode()
read = part.tobytes().decode()
byte = memoryview(b"abc").tolist()[0]
""",
        worklist_policy=policy,
    ).run()
    buf = _points(result, "buf")
    assert buf and buf == _points(result, "owner") == _points(result, "nested_owner")
    value = _points(result, "value")
    assert value and value <= _points(result, "stored")
    assert _points(result, "part").isdisjoint(_points(result, "view"))
    assert _points(result, "decoded") and _points(result, "read") and _points(result, "byte")
    assert not result.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_file_contents_and_open_callbacks(policy):
    result = PointerAnalysis(
        """
class Marker: pass
marker = Marker()
path = "data.txt"
paths = []
calls = []
class Path:
    def __fspath__(self):
        calls.append(marker)
        return path
def opener(name, flags):
    paths.append(name)
    return 10
open(Path(), **{"opener": opener})
converted = paths[0]
seen = calls[0]
first = open(path, encoding="utf8").read().splitlines()[0].strip()
with open(path, mode="rb") as stream:
    decoded = stream.readlines()[1].decode()
    line = next(stream).decode()
    single = stream.readline().decode()
""",
        worklist_policy=policy,
    ).run()
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "seen")
    assert _points(result, "path") and _points(result, "path") <= _points(result, "converted")
    for name in ("first", "decoded", "line", "single"):
        assert _points(result, name)
    assert not result.unknown_details()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_ensure_future_and_task_exception(policy):
    result = PointerAnalysis(
        """
import asyncio
class Marker: pass
marker = Marker()
async def success():
    return marker
async def fail():
    raise ValueError(marker)
async def main():
    success_task = asyncio.ensure_future(success())
    failure = asyncio.create_task(fail())
    await asyncio.wait([success_task, failure])
    obtained = success_task.result()
    caught = failure.exception().args[0]
    existing = asyncio.Future()
    preserved = asyncio.ensure_future(existing)
asyncio.run(main())
""",
        worklist_policy=policy,
    ).run()
    marker = _points(result, "marker")
    assert marker and marker <= _points(result, "obtained")
    assert marker <= _points(result, "caught")
    existing = _points(result, "existing")
    assert existing and existing <= _points(result, "preserved")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_asyncio_task_wait_preserves_task_identity_and_result(policy):
    result = PointerAnalysis(
        """
import asyncio
class Marker: pass
marker = Marker()
async def work():
    return marker
async def main():
    coro = work()
    task = asyncio.create_task(coro)
    done, pending = await asyncio.wait({task}, timeout=0)
    pending_item = next(iter(pending), None)
    done_item = next(iter(done), None)
    awaited = await task
    return task.result()
payload = asyncio.run(main())
""",
        worklist_policy=policy,
    ).run()
    task = _points(result, "task")
    assert task and task.isdisjoint(_points(result, "coro"))
    assert task <= _points(result, "pending_item")
    assert task <= _points(result, "done_item")
    marker = _points(result, "marker")
    assert marker and marker <= _points(result, "awaited")
    assert marker <= _points(result, "payload")


@pytest.mark.parametrize("read", ["await task", "task.result()"])
def test_asyncio_task_propagates_exceptions(read):
    result = PointerAnalysis(f"""
import asyncio
class Marker: pass
marker = Marker()
async def fail():
    raise ValueError(marker)
async def main():
    task = asyncio.create_task(fail())
    try:
        {read}
    except ValueError as exc:
        return exc.args[0]
payload = asyncio.run(main())
""").run()
    assert _points(result, "marker")
    assert _points(result, "marker") <= _points(result, "payload")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
@pytest.mark.parametrize(
    "options, collected",
    [
        ("return_exceptions=True", True),
        ('**{"return_exceptions": True}', True),
        ("return_exceptions=False", False),
        ("", False),
    ],
)
def test_gather_exception_payload_reaches_indexed_results(policy, options, collected):
    result = PointerAnalysis(
        f"""
import asyncio
class Marker: pass
marker = Marker()
async def fail():
    raise ValueError(marker)
async def main():
    coros = [fail()]
    results = await asyncio.gather(*coros, {options})
    return results[0].args[0]
payload = asyncio.run(main())
""",
        k=1,
        worklist_policy=policy,
    ).run()
    assert _points(result, "marker")
    assert _points(result, "payload") == (_points(result, "marker") if collected else set())


def test_frame_channels_asyncio_gather_and_wait_for_exception_propagation():
    """Unified frame channels forward exceptions from asyncio.gather / wait_for coroutines."""
    source = """
import asyncio

class TagGatherExc:
    pass

class TagWaitExc:
    pass

async def _fail(v):
    raise ValueError(v)

async def _gather_catch():
    try:
        return await asyncio.gather(_fail(TagGatherExc()))
    except ValueError as err:
        return err.args[0]

async def _wait_for_catch():
    try:
        return await asyncio.wait_for(_fail(TagWaitExc()), 1.0)
    except ValueError as err:
        return err.args[0]

out_gather_exc = asyncio.run(_gather_catch())
out_wait_for_exc = asyncio.run(_wait_for_catch())
"""
    results = {
        policy: PointerAnalysis(source, k=1, worklist_policy=policy).run()
        for policy in ("fifo", "lifo")
    }
    for policy, res in results.items():
        assert any("TagGatherExc()" in o for o in res.points_to("out_gather_exc")), (
            policy,
            res.points_to("out_gather_exc"),
        )
        assert any("TagWaitExc()" in o for o in res.points_to("out_wait_for_exc")), (
            policy,
            res.points_to("out_wait_for_exc"),
        )
    assert _points(results["fifo"], "out_gather_exc") == _points(results["lifo"], "out_gather_exc")
    assert _points(results["fifo"], "out_wait_for_exc") == _points(
        results["lifo"], "out_wait_for_exc"
    )
