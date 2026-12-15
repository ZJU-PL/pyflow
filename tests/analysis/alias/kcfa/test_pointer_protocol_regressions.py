"""User-facing regressions: container protocol, subscripts, and callables.

These cover results that were previously empty (or wrong) while the result
still claimed ``complete=True``, which the semantic contract forbids.
"""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def _labels(result, name: str) -> set[str]:
    return {obj.split("@", 1)[0] for obj in _points(result, name)}


def _run(source: str, **kwargs) -> object:
    return PointerAnalysis(source, **kwargs).run()


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_integer_byte_conversions_reach_input_hooks_and_subclass_constructor(policy):
    result = _run(
        """
class Marker: pass
marker = Marker()
class Buffer:
    def __bytes__(self):
        self.seen = marker
        return b'x'
class Index:
    def __index__(self):
        self.seen = marker
        return 1
class Sign:
    def __bool__(self):
        self.seen = marker
        return True
class Number(int):
    def __new__(cls, value):
        instance = super().__new__(cls, value)
        instance.seen = marker
        return instance
buf = Buffer()
item = Index()
length = Index()
sign = Sign()
number = Number.from_bytes(buf, 'big')
other = int.from_bytes(bytes=[item], signed=sign)
byte = other.to_bytes(length, 'big')[0]
bits = number.bit_length()
count = int.bit_count(other)
flag = bool.from_bytes(b'x')
from_buffer = buf.seen
from_item = item.seen
from_length = length.seen
from_sign = sign.seen
from_new = number.seen
""",
        worklist_policy=policy,
    )
    marker = _points(result, "marker")
    assert marker
    for name in ("from_buffer", "from_item", "from_length", "from_sign", "from_new"):
        assert marker <= _points(result, name), name
    for name in ("byte", "bits", "count"):
        assert _points(result, name), name
    assert any("BOOLEAN" in value for value in _points(result, "flag"))
    assert not result.unknown_details()


def test_type_guard_distinguishes_user_classes_from_their_instances():
    result = _run("""
class Meta(type): pass
class Handler(metaclass=Meta): pass
instance = Handler()
def split(candidate):
    if isinstance(candidate, type):
        factory = candidate
    else:
        ready = candidate
split(Handler)
split(instance)
""")
    assert _points(result, "Handler") and _points(result, "factory") == _points(result, "Handler")
    assert _points(result, "instance") and _points(result, "ready") == _points(result, "instance")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_subscription_distinguishes_class_and_instance_protocols(policy):
    result = _run(
        """
class ClassValue: pass
class ItemValue: pass
class_value = ClassValue()
item_value = ItemValue()
class Meta(type):
    def __getitem__(cls, key): return class_value
class Container(metaclass=Meta):
    def __getitem__(self, key): return item_value
on_class = Container[0]
on_item = Container()[0]
""",
        worklist_policy=policy,
    )
    assert _points(result, "class_value") == _points(result, "on_class")
    assert _points(result, "item_value") == _points(result, "on_item")
    assert not result.unknown_details()


def test_descriptor_returned_callable_can_have_a_default_named_self():
    result = _run("""
class Token: pass
marker = Token()
class Holder: pass
holder = Holder()
class Descriptor:
    def __get__(self, obj, cls):
        def compute(self=marker):
            holder.seen = self
            return 1
        return compute
class Key:
    __hash__ = Descriptor()
hash(Key())
seen = holder.seen
""")
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "seen")
    assert not result.unknown_details()


def test_implicit_operations_skip_instance_overrides_but_explicit_reads_keep_them():
    result = _run("""
class Marker: pass
marker = Marker()
class C:
    def __call__(self): return marker
    def __add__(self, other): return marker
    def __neg__(self): return marker
c = C()
c.__eq__ = False
c.__add__ = False
c.__neg__ = False
c.__call__ = False
explicit = c.__eq__
comparison = c == c
called = c()
added = c + c
negated = -c
""")
    assert result.fixpoint_complete
    assert any("False" in obj for obj in _points(result, "explicit"))
    assert _points(result, "marker")
    for name in ("called", "added", "negated"):
        assert _points(result, "marker") <= _points(result, name)
    assert not [d for d in result.unknown_details() if d["kind"] == "callee_empty"]


@pytest.mark.parametrize(
    "implementation",
    [
        "Descriptor()",
        "property(lambda self: target)",
        "staticmethod(target)",
        "classmethod(lambda cls: marker)",
        "Wrapper()",
    ],
)
def test_implicit_call_resolves_descriptor_or_nested_callable(implementation):
    result = _run(f"""
class Marker: pass
marker = Marker()
def target(): return marker
class Descriptor:
    def __get__(self, instance, owner):
        return target
class Wrapper:
    def __call__(self):
        return marker
class Caller:
    __call__ = {implementation}
result = Caller()()
""")
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "result")
    assert result.fixpoint_complete


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_object_dispatch_reports_empty_only_if_all_alternatives_fail(policy):
    result = _run(
        """
class Target:
    def __call__(self): return self
class Other: pass
marker = Target()
candidate = marker if flag else None
success = candidate()
unresolved = Other() if flag else None
failed = unresolved()
""",
        worklist_policy=policy,
    )
    assert _points(result, "marker") and _points(result, "marker") <= _points(result, "success")
    errors = [d for d in result.unknown_details() if d["kind"] == "callee_empty"]
    assert len(errors) == 1 and "unresolved" in errors[0]["location"]


def test_recursive_call_descriptors_do_not_grow_synthetic_names():
    result = _run(
        """
class Left: pass
class Right: pass
left = Left()
right = Right()
Left.__call__ = right
Right.__call__ = left
result = left()
""",
        max_iterations=1000,
    )
    assert result.fixpoint_complete
    assert not _points(result, "result")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_constructor_and_namespace_views_expose_keys(policy):
    result = _run(
        """
class Box: pass
box = Box()
keys_view = box.__dict__.keys()
box.item = 1
via_iter = next(iter(box.__dict__))
via_keys = next(iter(keys_view))
via_items = next(iter(box.__dict__.items()))[0]
explicit = next(iter(dict(entry=1)))
expanded = next(iter(dict(**{"other": 2})))
""",
        worklist_policy=policy,
    )
    for name in ("via_iter", "via_keys", "via_items"):
        assert any("'item'" in obj for obj in _points(result, name))
    assert any("'entry'" in obj for obj in _points(result, "explicit"))
    assert any("'other'" in obj for obj in _points(result, "expanded"))


# ---------------------------------------------------------------------------
# Subscripts
# ---------------------------------------------------------------------------


def test_negative_list_index_resolves_last_element():
    result = _run("""
first = [1]
last = [2]
items = [first, last]
r = items[-1]
""")

    assert result.complete
    assert _points(result, "r") == _points(result, "last")


def test_negative_index_through_length_expression_is_not_empty():
    result = _run("""
a = [1]
b = [2]
items = [a, b]
n = len(items)
r = items[n - 1]
""")

    # ``len(items) - 1`` is not a single constant in the abstract domain, so
    # the sound answer is every element rather than the previous empty set.
    assert _points(result, "r") == _points(result, "a") | _points(result, "b")


def test_non_constant_index_reads_all_elements():
    result = _run("""
a = [1]
b = [2]
items = [a, b]
for i in range(2):
    r = items[i]
""")

    assert result.complete
    assert _points(result, "r") == _points(result, "a") | _points(result, "b")


def test_constant_index_stays_precise():
    result = _run("""
a = [1]
b = [2]
items = [a, b]
first = items[0]
second = items[1]
""")

    assert _points(result, "first") == _points(result, "a")
    assert _points(result, "second") == _points(result, "b")


def test_unknown_mapping_key_falls_back_to_values():
    result = _run("""
a = [1]
b = [2]
d = {'a': a, 'b': b}
for i in range(2):
    r = d[i]
""")

    assert result.complete
    assert _points(result, "r") == _points(result, "a") | _points(result, "b")


def test_negative_mapping_key_is_still_a_key():
    result = _run("""
value = [1]
d = {-1: value}
r = d[-1]
""")

    assert _points(result, "r") == _points(result, "value")


# ---------------------------------------------------------------------------
# Iteration protocol
# ---------------------------------------------------------------------------


def test_mapping_iteration_yields_keys_not_values():
    result = _run("""
value = [1]
d = {'k': value}
for item in d:
    got = item
""")

    assert result.complete
    assert _points(result, "got")
    assert not (_points(result, "got") & _points(result, "value"))
    assert any("'k'" in obj for obj in _points(result, "got"))


def test_mapping_iteration_does_not_create_value_call_edges():
    result = _run("""
class Handler:
    def run(self):
        return [1]
registry = {'a': Handler()}
for name in registry:
    got = name.run()
""")

    # ``name`` is the string key; ``Handler.run`` must not be reachable from
    # the loop body.
    assert any("'a'" in obj for obj in _points(result, "name"))
    assert not _points(result, "got")


def test_list_of_mapping_yields_keys():
    result = _run("""
value = [1]
d = {'k': value}
got = list(d)[0]
""")

    assert _points(result, "got")
    assert not (_points(result, "got") & _points(result, "value"))
    assert any("'k'" in obj for obj in _points(result, "got"))


def test_tuple_of_mapping_yields_keys():
    result = _run("""
value = [1]
d = {'k': value}
got = tuple(d)[0]
""")

    assert not (_points(result, "got") & _points(result, "value"))
    assert any("'k'" in obj for obj in _points(result, "got"))


def test_user_defined_iterable_dispatches_through_dunder_iter():
    result = _run("""
class Box:
    def __iter__(self):
        return iter([[1]])

for item in Box():
    got = item
""")

    assert _points(result, "got")
    assert any("__iter__" in callee for _, callee in result.call_edges())


def test_user_defined_iterator_dispatches_through_dunder_next():
    result = _run("""
marker = object()
class Iterator:
    def __iter__(self):
        return self
    def __next__(self):
        return marker
class Source:
    def __iter__(self):
        return Iterator()

for value in Source():
    result = value
""")

    assert _points(result, "marker") <= _points(result, "result")
    assert any("__next__" in callee for _, callee in result.call_edges())


def test_async_for_dispatches_through_async_iterator_protocol():
    result = _run("""
class Marker: pass
marker = Marker()
class AsyncIterator:
    def __aiter__(self):
        return self
    async def __anext__(self):
        return marker
async def consume():
    async for item in AsyncIterator():
        observed = item
        break
    return observed
coroutine = consume()
""")

    assert _points(result, "marker") <= _points(result, "observed")
    assert any("__aiter__" in callee for _, callee in result.call_edges())
    assert any("__anext__" in callee for _, callee in result.call_edges())


def test_async_for_preserves_async_generator_yielded_values():
    result = _run("""
class Marker: pass
marker = Marker()
async def source():
    yield marker
async def consume():
    async for item in source():
        observed = item
        break
coroutine = consume()
""")

    assert _points(result, "marker") <= _points(result, "observed")
    assert result.complete


def test_string_and_bytes_iteration_preserve_element_types():
    result = _run("""
text = 'ab'
for ch in text:
    got = ch
blob = b'ab'
for byte in blob:
    got_byte = byte
as_list = list(text)
list_item = as_list[0]
byte_iter = iter(blob)
iter_byte = next(byte_iter)
""")

    assert result.complete
    assert result.fixpoint_complete
    assert result.stop_reason == "fixpoint"
    assert result.points_to_query("got").complete
    assert any("builtin_instance of 'str'" in obj for obj in _points(result, "got"))
    assert result.points_to_query("got_byte").complete
    assert any("builtin_instance of 'int'" in obj for obj in _points(result, "got_byte"))
    assert any("builtin_instance of 'str'" in obj for obj in _points(result, "list_item"))
    assert any("builtin_instance of 'int'" in obj for obj in _points(result, "iter_byte"))


def test_iteration_is_schedule_independent():
    source = """
value = [1]
d = {'k': value}
for item in d:
    got = item
"""
    signatures = set()
    for policy, seed in (("fifo", 0), ("lifo", 0), ("random", 7)):
        result = _run(source, worklist_policy=policy, worklist_seed=seed)
        signatures.add(tuple(sorted(_points(result, "got"))))
    assert len(signatures) == 1


# ---------------------------------------------------------------------------
# Mapping construction
# ---------------------------------------------------------------------------


def test_dict_from_zip_maps_keys_to_values():
    result = _run("""
value = [1]
d = dict(zip(['a'], [value]))
r = d['a']
""")

    assert result.complete
    assert _points(result, "r") == _points(result, "value")


def test_dict_from_pairs_maps_keys_to_values():
    result = _run("""
value = [1]
d = dict([('a', value)])
r = d['a']
""")

    assert _points(result, "r") == _points(result, "value")


def test_dict_copy_preserves_lookup():
    result = _run("""
value = [1]
d = {'a': value}
copy = dict(d)
r = copy['a']
""")

    assert _points(result, "r") == _points(result, "value")


# ---------------------------------------------------------------------------
# Callable attribute values
# ---------------------------------------------------------------------------


def test_function_assigned_to_class_is_callable():
    result = _run("""
class A:
    pass

def m(self):
    return [1]

A.m = m
r = A().m()
""")

    assert result.complete
    assert _points(result, "r")
    assert any("fn m(" in callee for _, callee in result.call_edges())


def test_function_in_instance_dict_is_not_bound():
    # Python only binds functions found on the *class*; ``obj.m = f`` stores a
    # plain callable in the instance ``__dict__`` and ``obj.m()`` raises.
    result = _run("""
class A:
    pass

def m(self):
    return [1]

a = A()
a.m = m
attr = a.m
r = a.m()
""")

    assert "fn m(" in " ".join(_points(result, "attr"))
    assert not _points(result, "r")
    assert any(detail.get("kind") == "invalid_call" for detail in result.unknown_details())


def test_rebound_class_method_keeps_both_possibilities():
    result = _run("""
class A:
    def m(self):
        return [1]

def replacement(self):
    return [2]

A.m = replacement
r = A().m()
""")

    # Flow-insensitive may-analysis: both bindings are feasible.
    assert len(_points(result, "r")) == 2


def test_class_level_function_call_passes_receiver_explicitly():
    result = _run("""
class A:
    pass

def identify(self):
    return self

A.identify = identify
r = A.identify(A())
""")

    assert _points(result, "r")
    assert any("fn identify(" in callee for _, callee in result.call_edges())


@pytest.mark.parametrize("dataclass_expr", ["class A:\n    def m(self): return [1]\nr = A().m()"])
def test_plain_methods_still_resolve(dataclass_expr):
    result = _run(dataclass_expr)
    assert result.complete
    assert _points(result, "r")


# ---------------------------------------------------------------------------
# Fail-visible modelling gaps
# ---------------------------------------------------------------------------


def test_custom_metaclass_call_delegating_to_super_resolves_instance():
    result = _run("""
class Meta(type):
    def __call__(cls, *args, **kwargs):
        return super().__call__(*args, **kwargs)

class A(metaclass=Meta):
    def __init__(self):
        self.v = [1]

r = A().v
""")

    assert result.complete
    assert _points(result, "r")
    assert any("__call__" in callee for _, callee in result.call_edges())


def test_custom_metaclass_call_controls_result_without_default_instance():
    result = _run("""
sentinel = object()

class Meta(type):
    def __call__(cls):
        return sentinel

class A(metaclass=Meta):
    pass

r = A()
""")

    assert result.complete
    assert _points(result, "r") == _points(result, "sentinel")
    assert all("AllocKind.INSTANCE" not in obj for obj in _points(result, "r"))


def test_plain_metaclass_instantiation_still_complete():
    result = _run("""
class Meta(type):
    pass

class A(metaclass=Meta):
    def __init__(self):
        self.v = [1]

r = A().v
""")

    assert result.complete
    assert _points(result, "r")


# ---------------------------------------------------------------------------
# Dynamic imports
# ---------------------------------------------------------------------------


def test_importlib_import_module_resolves_statically_loaded_module():
    result = _run("""
import importlib
import os

module = importlib.import_module("os")
r = module.path
""")

    assert result.complete
    assert _points(result, "r")


def test_importlib_import_module_loads_module_on_demand():
    result = _run("""
import importlib

module = importlib.import_module("json")
r = module.loads
""")

    assert result.complete
    assert any("loads" in obj for obj in _points(result, "r"))


def test_importlib_import_module_unknown_module_is_incomplete():
    result = _run("""
import importlib

module = importlib.import_module("pyflow_missing_module_xyz")
r = module.thing
""")

    assert not result.complete
    assert result.fixpoint_complete
    assert result.stop_reason == "fixpoint"
    assert result.incomplete_reason == "semantic_incomplete"


def test_pkgutil_iter_modules_dir_getattr_plugin_discovery(tmp_path):
    pkg = tmp_path / "plugpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "alpha.py").write_text(
        "def run_alpha():\n    return 'alpha'\nrun_alpha._checks = True\n",
        encoding="utf-8",
    )
    (pkg / "beta.py").write_text(
        "def run_beta():\n    return 'beta'\nrun_beta._checks = True\n",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import importlib
import pkgutil

pkg = importlib.import_module("plugpkg")
found = []
for _imp, modname, _ispkg in pkgutil.iter_modules(pkg.__path__, "plugpkg."):
    mod = importlib.import_module(modname)
    for name in dir(mod):
        obj = getattr(mod, name)
        if callable(obj) and hasattr(obj, "_checks"):
            found.append(obj)

out = found[0]()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(entry, project_path=tmp_path, k=1).run()
    callees = {callee for _, callee in result.call_edges()}
    assert any("run_alpha" in c for c in callees)
    assert any("run_beta" in c for c in callees)
    assert result.points_to("out")


def test_reactive_str_join_dynamic_import_star_reexport_and_dunder_import(tmp_path):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "__init__.py").write_text("from .sub import *\n", encoding="utf-8")
    sub = ext / "sub"
    sub.mkdir()
    (sub / "__init__.py").write_text("from .leaf import *\n", encoding="utf-8")
    (sub / "leaf.py").write_text("def leaf_fn(x):\n    return x\n", encoding="utf-8")
    (ext / "dep_deep.py").write_text("def deep_helper():\n    return 'deep'\n", encoding="utf-8")
    (ext / "dep_mid.py").write_text(
        "from .dep_deep import deep_helper\ndef mid_helper():\n    return deep_helper()\n",
        encoding="utf-8",
    )
    (ext / "bil.py").write_text(
        "from .dep_mid import mid_helper\ndef dl_bil():\n    return mid_helper()\n",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        """
import importlib
from ext import *

SITES = {"b": "bil"}
def dispatch(k):
    mod = importlib.import_module(".".join(["ext", SITES[k]]))
    return mod.dl_bil()

r1 = leaf_fn("ok")
r2 = dispatch("b")
mod2 = __import__("ext.bil", fromlist=["dl_bil"])
r3 = mod2.dl_bil()
""",
        encoding="utf-8",
    )

    result = PointerAnalysis.from_project(entry, project_path=tmp_path, k=1).run()
    callees = {callee for _, callee in result.call_edges()}
    assert any("leaf_fn" in c for c in callees)
    assert any("dl_bil" in c for c in callees)
    assert any("deep_helper" in c for c in callees)
    assert result.points_to("r2")
    assert result.points_to("r3")


def test_class_body_lambda_is_function_and_method_labels_preserve_qualname() -> None:
    result = PointerAnalysis(
        """
class Holder:
    def __init__(self, fn):
        self.fn = fn

class A:
    h = Holder(lambda x: x)
    def __init__(self):
        pass
    def ping(self):
        return 'a'

class B:
    def __init__(self):
        pass
    def ping(self):
        return 'b'

val_fn = A.h.fn
out_a = val_fn('only_a')
a_init = A.__init__
b_init = B.__init__
""",
        k=1,
    ).run()

    assert result.complete
    fn_pts = result.points_to("val_fn")
    assert len(fn_pts) == 1
    fn_obj = next(iter(fn_pts))
    assert "AllocKind.FUNCTION" in fn_obj
    assert "AllocKind.METHOD" not in fn_obj
    out_a = result.points_to("out_a")
    assert len(out_a) == 1
    assert any("only_a" in pts and "AllocKind.CONSTANT" in pts for pts in out_a)
    assert result.points_to("a_init") != result.points_to("b_init")
    assert any("A.__init__" in obj for obj in result.points_to("a_init"))
    assert any("B.__init__" in obj for obj in result.points_to("b_init"))


def test_dict_view_known_key_write_does_not_pollute_unrelated_attributes() -> None:
    result = PointerAnalysis(
        """
class Box:
    def __init__(self):
        self.y = 'initial_y'

box = Box()
box.__dict__['x'] = 'written_x'
out_x = box.x
out_y = box.y

dyn = str(1)
box2 = Box()
box2.__dict__[dyn] = 'from_dyn'
out_box2_y = box2.y
""",
        k=1,
    ).run()

    assert result.complete
    assert any("written_x" in obj for obj in result.points_to("out_x"))
    assert any("initial_y" in obj for obj in result.points_to("out_y"))
    assert not any("written_x" in obj for obj in result.points_to("out_y"))
    assert any("from_dyn" in obj for obj in result.points_to("out_box2_y"))


def test_bare_property_decorator_does_not_inject_property_global_into_module() -> None:
    result = PointerAnalysis(
        """
class Temp:
    def __init__(self, c):
        self._c = c

    @property
    def c(self):
        return self._c

t = Temp('warm')
out = t.c
""",
        k=1,
    ).run()

    assert result.complete
    assert any("warm" in obj for obj in result.points_to("out"))
    assert not result.points_to_name_union("property", include_stubs=False)
