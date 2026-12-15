"""Bounded index precision and Python's indexing protocols."""

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_positions_beyond_prefix_keep_read_write_and_copy_flows(policy):
    padding = "None, " * 31
    result = PointerAnalysis(
        f"""
class Early: pass
class Late: pass
class Written: pass
early = Early()
late = Late()
written = Written()
items = [{padding}early, late]
last_exact = items[31]
tail = items[32]
negative = items[-1]
copied = tuple(list(items))[32]
items[32] = written
after = items[32]
mapping = {{31: early, 32: late, 33: written}}
mapped = mapping[32]
""",
        worklist_policy=policy,
    ).run()
    assert result.fixpoint_complete
    early = result.points_to("early")
    late = result.points_to("late")
    written = result.points_to("written")
    assert early and late and written
    assert result.points_to("last_exact") == early
    for name in ("tail", "negative", "copied"):
        assert late <= result.points_to(name), name
    assert late | written <= result.points_to("after")
    assert result.points_to("mapped") == late


def test_large_tuple_tail_reaches_starred_arguments_and_negative_offsets():
    params = ", ".join(f"x{i}" for i in range(40))
    padding = "None, " * 39
    result = PointerAnalysis(f"""
class Token: pass
marker = Token()
args = ({padding}marker,)
def pick({params}): return x39
def variadic(*items): return items[-1]
passed = pick(*args)
last = variadic(*args)
""").run()
    marker = result.points_to("marker")
    assert marker and marker <= result.points_to("passed")
    assert marker <= result.points_to("last")


def test_slice_attributes_survive_construction_and_subscript_syntax():
    result = PointerAnalysis("""
class Token: pass
marker = Token()
class Receiver:
    def __getitem__(self, index): return index.start
    def __setitem__(self, index, value): self.stop = index.stop
    def __delitem__(self, index): self.step = index.step
obj = Receiver()
start = obj[marker:]
obj[:marker] = []
stop = obj.stop
del obj[::marker]
step = obj.step
single = slice(marker).stop
unpacked = slice(*(None, None, marker)).step
constant = obj[4:]
omitted = obj[:]
""").run()
    marker = result.points_to("marker")
    for name in ("start", "stop", "step", "single", "unpacked"):
        assert marker and marker <= result.points_to(name), name
    assert any("<const:4:" in item for item in result.points_to("constant"))
    assert any("<const:None:" in item for item in result.points_to("omitted"))


def test_equal_numeric_mapping_keys_share_their_value():
    result = PointerAnalysis("""
class Marker: pass
marker = Marker()
via_int = {1.0: marker}[1]
via_float = {1: marker}[1.0]
""").run()
    marker = result.points_to("marker")
    assert marker and marker <= result.points_to("via_int")
    assert marker <= result.points_to("via_float")


@pytest.mark.parametrize(
    "operation",
    [
        "items[i] = 0",
        "range(3)[i]",
        "memoryview(buf)[i] = 0",
        "buf[0] = i",
        "buf[:1] = [i]",
        "slice(3).indices(i)",
        "buf.find(i)",
        "buf.count(1, i)",
        "i in buf",
    ],
)
def test_index_hook_side_effects(operation):
    result = PointerAnalysis(f"""
class Token: pass
marker = Token()
class Index:
    def __index__(self):
        self.seen = marker
        return 1
i = Index()
items = [0, 0]
buf = bytearray(b'xy')
{operation}
observed = i.seen
""").run()
    assert result.points_to("marker") and result.points_to("marker") <= result.points_to("observed")


def test_mapping_key_does_not_invoke_sequence_index_conversion():
    result = PointerAnalysis("""
class Key:
    def __index__(self):
        self.converted = self
        return 0
key = Key()
mapping = {key: key}
value = mapping[key]
converted = key.converted
""").run()
    assert result.points_to("key") and result.points_to("key") <= result.points_to("value")
    assert not result.points_to("converted")


@pytest.mark.parametrize("policy", ["fifo", "lifo"])
def test_hash_lookup_in_another_module_reaches_stored_key_equality(tmp_path, policy):
    (tmp_path / "keys.py").write_text(
        """
class Box: pass
box = Box()
class Key:
    def __hash__(self): return 1
    def __eq__(self, other):
        box.seen = other
        return True
key = Key()
mapping = {key: key}
""",
        encoding="utf-8",
    )
    entry = tmp_path / "main.py"
    entry.write_text(
        "from keys import mapping, box\nprobe = 1\nvalue = mapping.get(probe)\nseen = box.seen\n",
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
    assert result.points_to("probe") and result.points_to("probe") <= result.points_to("seen")


def test_set_intersection_retains_equal_but_distinct_right_element():
    result = PointerAnalysis("""
class Key:
    def __hash__(self): return 0
    def __eq__(self, other): return True
a = Key()
b = Key()
left = {a}
right = {b}
operator_value = next(iter(left & right))
method_value = next(iter(left.intersection([b])))
left.intersection_update(right)
updated_value = next(iter(left))
""").run()
    rhs = result.points_to("b")
    assert rhs and rhs.isdisjoint(result.points_to("a"))
    for name in ("operator_value", "method_value", "updated_value"):
        assert rhs <= result.points_to(name), name
