"""Argument and closure flows that depend on definition-time and later heap state."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_function_attribute_namespace_tracks_bound_methods_and_mapping_views(policy):
    result = PointerAnalysis(
        """
class Marker: pass
marker = Marker()
def fn(): pass
view = fn.__dict__
fn.token = marker
direct = vars(fn)["token"]
copied = dict(view)["token"]
value = next(iter(view.values()))
view["added"] = marker
added = fn.added
class C:
    def method(self): pass
bound = C().method
C.method.token = marker
read_bound = bound.token
vars(bound)["added"] = marker
read_unbound = C.method.added
""",
        worklist_policy=policy,
    ).run()
    marker = result.points_to("marker")
    assert marker
    for name in ("direct", "copied", "value", "added", "read_bound", "read_unbound"):
        assert marker <= result.points_to(name), name


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
@pytest.mark.parametrize("definition", ["def obj(): pass", "class C: pass\nobj = C()"])
@pytest.mark.parametrize("source", ["{}", "Owner().__dict__"])
def test_replacement_namespace_remains_an_alias_in_both_directions(policy, definition, source):
    result = PointerAnalysis(
        f"""
{definition}
class First: pass
class Second: pass
first = First()
second = Second()
class Owner: pass
mapping = {source}
obj.__dict__ = mapping
mapping["left"] = first
obj.right = second
via_attr = obj.left
via_mapping = mapping["right"]
via_values = next(iter(mapping.values()))
""",
        worklist_policy=policy,
    ).run()
    first, second = result.points_to("first"), result.points_to("second")
    assert first and second
    assert first <= result.points_to("via_attr")
    assert second <= result.points_to("via_mapping")
    assert first | second <= result.points_to("via_values")


@pytest.mark.parametrize("policy", ["fifo", "lifo", "random"])
def test_namespace_kwargs_forwarding_preserves_names_and_unconsumed_values(policy):
    result = PointerAnalysis(
        """
class Box: pass
class Left: pass
class Right: pass
left = Left()
right = Right()
box = Box()
attrs = box.__dict__
box.leading = left
box.suffix = right
def collect(**options):
    return options["suffix"], next(iter(options.values())), next(iter(options))
def relay(leading, **rest):
    return collect(**rest)
by_name, by_value, name = relay(**attrs)
""",
        worklist_policy=policy,
    ).run()
    right = result.points_to("right")
    assert right and result.points_to("by_name") == right
    assert result.points_to("by_value") == right
    assert any("'suffix'" in obj for obj in result.points_to("name"))
    assert not any("'leading'" in obj for obj in result.points_to("name"))


def test_kwargs_iteration_keeps_nonliteral_string_key():
    result = PointerAnalysis("""
class Key(str): pass
name = Key("token")
def collect(**options):
    return next(iter(options))
observed = collect(**{name: object()})
""").run()
    assert result.points_to("name") and result.points_to("name") <= result.points_to("observed")


@pytest.mark.parametrize("policy", ["fifo", "lifo", "random"])
def test_changed_defaults_reactivate_required_arguments_and_keep_explicit_ones(policy):
    result = PointerAnalysis(
        """
class Left: pass
class Right: pass
left = Left()
right = Right()
def target(first, second, /, third, *, named):
    return first, second, third, named
target.__defaults__ = (left, right)
target.__kwdefaults__ = {"named": right}
first_value, second_value, third_value, named_value = target(right)
_, _, explicit_third, explicit_named = target(right, right, third=left, named=left)
via_star = target(*[], *(right,))[0]
read_tuple = target.__defaults__[1]
read_mapping = target.__kwdefaults__["named"]
""",
        worklist_policy=policy,
    ).run()
    left, right = result.points_to("left"), result.points_to("right")
    assert left and right and left.isdisjoint(right)
    for name in (
        "first_value",
        "third_value",
        "named_value",
        "via_star",
        "read_tuple",
        "read_mapping",
    ):
        assert right <= result.points_to(name), name
    for name in ("second_value", "explicit_named", "explicit_third"):
        assert left == result.points_to(name), name
    assert not result.unknown_details()


def test_replacement_defaults_do_not_fill_an_unrelated_slot():
    result = PointerAnalysis("""
class Marker: pass
def two(a, b):
    return Marker()
two.__defaults__ = (Marker(),)
invalid = two()
""").run()
    assert not result.points_to("invalid")
    assert any(d["kind"] == "invalid_call" for d in result.unknown_details())


def test_mutable_kwdefaults_and_method_and_generator_default_replacements():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
def f(*, a=None, b):
    return b
f.__kwdefaults__["b"] = marker
mutated = f()
class Parent:
    def pick(self, x): return x
class Child(Parent): pass
Parent.pick.__defaults__ = (marker,)
inherited = Child().pick()
def gen(x): yield x
gen.__defaults__ = (marker,)
generated = next(gen())
""").run()
    marker = result.points_to("marker")
    assert marker
    for name in ("mutated", "inherited", "generated"):
        assert marker <= result.points_to(name), name
    assert not result.unknown_details()


def test_defaults_follow_plain_functions_bound_as_methods():
    result = PointerAnalysis("""
class C: pass
marker = C()
def f(self, x): return x
f.__defaults__ = (marker,)
C.f = f
attached = C().f()
explicit = f.__get__(C(), C)()
def g(self, *, x): return x
C.g = g
C.g.__kwdefaults__ = {"x": marker}
via_class = g(C())
class Parent:
    def pick(self, x): return x
class Child(Parent): pass
Child.pick.__defaults__ = (marker,)
via_parent = Parent().pick()
""").run()
    marker = result.points_to("marker")
    assert marker
    for name in ("attached", "explicit", "via_class", "via_parent"):
        assert marker <= result.points_to(name), name


def test_default_writes_through_dynamic_attributes():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
def f(x): return x
name = "__defaults__".strip()
setattr(f, name, (marker,))
observed = f()
read_back = f.__defaults__[0]
""").run()
    marker = result.points_to("marker")
    assert marker and marker <= result.points_to("observed")
    assert marker <= result.points_to("read_back")


def test_closures_share_explicit_cell_writes():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
def outer(captured):
    def first(): return captured
    def second(): return captured
    return first, second
first_fn, second_fn = outer(None)
cell = first_fn.__closure__[0]
second_cell = second_fn.__closure__[0]
cell.cell_contents = marker
observed = second_fn()
""").run()
    assert result.points_to("cell") == result.points_to("second_cell")
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("observed")


def test_static_method_defaults_use_enclosing_class_body():
    result = PointerAnalysis("""
class Marker: pass
def make():
    class Inner:
        token = Marker()
        @staticmethod
        def read(x=token, *, y=Marker()):
            return x, y
    return Inner
inner = make()
original = inner.token
via_name, via_call = inner.read()
""").run()
    assert result.points_to("original") and result.points_to("original") == result.points_to(
        "via_name"
    )
    assert result.points_to("via_call")
    assert result.points_to("via_call").isdisjoint(result.points_to("original"))


@pytest.mark.parametrize("view", ["keys", "values", "items"])
def test_attribute_mapping_proxies_observe_late_writes(view):
    result = PointerAnalysis(f"""
class Token: pass
marker = Token()
class Box: pass
box = Box()
proxy = box.__dict__.{view}().mapping
box.x = marker
direct = proxy["x"]
def take(x): return x
unpacked = take(**proxy)
""").run()
    marker = result.points_to("marker")
    assert marker and marker <= result.points_to("direct")
    assert marker <= result.points_to("unpacked")


def test_dunder_key_in_namespace_forwarded_without_prior_view_read():
    result = PointerAnalysis("""
class Token: pass
marker = Token()
class Box: pass
box = Box()
box.__token__ = marker
def capture(**kwargs): return kwargs["__token__"]
out = capture(**box.__dict__)
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("out")


def test_dictionary_keys_do_not_collide_with_user_data():
    result = PointerAnalysis("""
class Token: pass
marker = Token()
mapping = {"*keys*": marker}
value = mapping["*keys*"]
name = next(iter(mapping))
""").run()
    marker = result.points_to("marker")
    assert marker and marker == result.points_to("value")
    assert result.points_to("name") and marker.isdisjoint(result.points_to("name"))


@pytest.mark.parametrize("order", ["reader, writer", "writer, reader"])
def test_class_namespace_proxy_tracks_other_module_writes(tmp_path, order):
    (tmp_path / "shared.py").write_text("class Box: pass\n", encoding="utf-8")
    (tmp_path / "reader.py").write_text(
        "from shared import Box\nproxy = Box.__dict__.keys().mapping\n"
        "observed = proxy['x']\nname = next(iter(proxy))\n",
        encoding="utf-8",
    )
    (tmp_path / "writer.py").write_text(
        "from shared import Box\nclass Token: pass\nmarker = Token()\nBox.x = marker\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        f"import {order}\nfrom reader import observed, name\nfrom writer import marker\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry, project_path=tmp_path, max_import_depth=-1, modular_summaries=True
    ).run()
    marker = result.points_to("marker")
    assert marker and marker <= result.points_to("observed")
    assert any("vars-key:x" in value for value in result.points_to("name"))
