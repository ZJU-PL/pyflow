#!/usr/bin/env python3
"""CPython-grounded differential soundness fuzzer & microbenchmark runner for PyFlow k-CFA.

Generates executable Python programs across two complementary modes:
  1. Structured combinatorial suites (205,860 distinct programs across 5 tiers):
     - ``corners``     (1,860): 93 adversarial Python corners x 20 scope/CF wrappers
     - ``containers`` (54,000): Builtin-subclass super/unbound methods/dict views/slicing
     - ``objects``    (54,000): Class/descriptor/metaclass/pattern-matching/operators
     - ``controlflow``(48,000): Control-flow/exception/generator/closure/introspection
     - ``pipelines``  (48,000): Functional/iterator/comprehension/star-unpacking pipelines
  2. Random multi-step chain fuzzer (``--fuzz N --seed S``):
     Composes arbitrary-depth chains ``producer -> step_1 -> ... -> step_k -> consumer``
     wrapped in random scope/control-flow contexts with unique per-step identifiers.

For every program, CPython executes the program to obtain runtime ground truth
(the ``Tag*`` reaching ``OUT_val`` and all executed ``__mark__`` targets), then
PyFlow k-CFA is checked for:
  - Points-to soundness (``SOUND_PTS_UNSOUND_COMPLETE`` / ``SOUND_PTS_INCOMPLETE``)
  - Call-graph soundness (``SOUND_CALL_UNSOUND_COMPLETE`` / ``SOUND_CALL_INCOMPLETE``)
  - Worklist order invariance (FIFO vs LIFO: ``ORDER_INV_PTS`` / ``ORDER_INV_COMPLETE``)
  - Precision/soundness monotonicity (``K0_UNSOUND_COMPLETE``)
  - False ``invalid_call`` diagnostics on valid CPython programs (``FALSE_INVALID_CALL``)

Examples:
    # Fast default check (~10s): 1,860 adversarial corners
    python tools/kcfa_soundness_fuzzer.py --fail-on-issues

    # Random multi-step fuzzing (5,000 programs, reproducible seed)
    python tools/kcfa_soundness_fuzzer.py --tiers none --fuzz 5000 --seed 42 --fail-on-issues

    # Sample 3,000 programs across all 205,860 matrix cases
    python tools/kcfa_soundness_fuzzer.py --tiers all --sample 3000 --seed 7 --fail-on-issues

    # Full 205,860-case combinatorial sweep with JSON report
    python tools/kcfa_soundness_fuzzer.py --tiers all --output /tmp/kcfa_fuzz.json --fail-on-issues
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PREAMBLE = """\
class TagA:
    def fire(self):
        __mark__('TagA.fire')
        return self

class TagB:
    def fire(self):
        __mark__('TagB.fire')
        return self

class TagC:
    def fire(self):
        __mark__('TagC.fire')
        return self

class TagD:
    def fire(self):
        __mark__('TagD.fire')
        return self

__MARKS__ = []
def __mark__(name):
    __MARKS__.append(name)
"""

TAG_NAMES = ("TagA", "TagB", "TagC", "TagD")


def _indent(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join((pad + ln if ln.strip() else ln) for ln in code.splitlines())


# ============================================================================
# TIER 27: 95+ Brand-New Wave-10 Adversarial Python Corners x 20 Wrappers
# ============================================================================

T27_CORNERS: List[Tuple[str, str, str]] = [
    # --- 1. Builtin-subclass super() methods ---
    (
        "sub_dict_super_getitem",
        "",
        """\
class _MD(dict):
    def fetch(self, k): return super().__getitem__(k)
_d = _MD({'k': TagA()})
OUT_val = _d.fetch('k')""",
    ),
    (
        "sub_list_super_getitem",
        "",
        """\
class _ML(list):
    def fetch(self, i): return super().__getitem__(i)
_xs = _ML([TagA()])
OUT_val = _xs.fetch(0)""",
    ),
    (
        "sub_list_super_pop",
        "",
        """\
class _ML(list):
    def take(self): return super().pop()
_xs = _ML([TagA()])
OUT_val = _xs.take()""",
    ),
    (
        "sub_list_super_extend",
        "",
        """\
class _ML(list):
    def add_all(self, it): super().extend(it)
_xs = _ML()
_xs.add_all([TagA()])
OUT_val = _xs[0]""",
    ),
    (
        "sub_list_super_insert",
        "",
        """\
class _ML(list):
    def put0(self, v): super().insert(0, v)
_xs = _ML()
_xs.put0(TagA())
OUT_val = _xs[0]""",
    ),
    (
        "sub_dict_super_get",
        "",
        """\
class _MD(dict):
    def fetch(self, k): return super().get(k)
_d = _MD({'k': TagA()})
OUT_val = _d.fetch('k')""",
    ),
    (
        "sub_dict_super_setdefault",
        "",
        """\
class _MD(dict):
    def ensure(self, k, v): return super().setdefault(k, v)
_d = _MD()
OUT_val = _d.ensure('k', TagA())""",
    ),
    (
        "sub_dict_super_pop",
        "",
        """\
class _MD(dict):
    def take(self, k): return super().pop(k)
_d = _MD({'k': TagA()})
OUT_val = _d.take('k')""",
    ),
    (
        "sub_dict_super_update",
        "",
        """\
class _MD(dict):
    def merge(self, other): super().update(other)
_d = _MD()
_d.merge({'k': TagA()})
OUT_val = _d['k']""",
    ),
    (
        "sub_set_super_update",
        "",
        """\
class _MS(set):
    def add_all(self, it): super().update(it)
_s = _MS()
_s.add_all([TagA()])
OUT_val = next(iter(_s))""",
    ),
    # --- 2. Unbound builtin methods ---
    (
        "unbound_dict_values",
        "",
        """\
OUT_val = next(iter(dict.values({'k': TagA()})))""",
    ),
    (
        "unbound_dict_keys",
        "",
        """\
OUT_val = next(iter(dict.keys({TagA(): 1})))""",
    ),
    (
        "unbound_dict_items",
        "",
        """\
_k, _v = next(iter(dict.items({'k': TagA()})))
OUT_val = _v""",
    ),
    (
        "unbound_dict_copy",
        "",
        """\
OUT_val = dict.copy({'k': TagA()})['k']""",
    ),
    (
        "unbound_list_getitem",
        "",
        """\
OUT_val = list.__getitem__([TagA()], 0)""",
    ),
    (
        "unbound_list_setitem",
        "",
        """\
_xs = [TagB()]
list.__setitem__(_xs, 0, TagA())
OUT_val = _xs[0]""",
    ),
    (
        "unbound_dict_getitem",
        "",
        """\
OUT_val = dict.__getitem__({'k': TagA()}, 'k')""",
    ),
    (
        "unbound_set_pop",
        "",
        """\
OUT_val = set.pop({TagA()})""",
    ),
    (
        "unbound_set_copy",
        "",
        """\
OUT_val = next(iter(set.copy({TagA()})))""",
    ),
    (
        "unbound_str_join_const",
        "",
        """\
_k = str.join(',', ['a', 'b'])
_d = {'a,b': TagA()}
OUT_val = _d[_k]""",
    ),
    (
        "unbound_str_split_const",
        "",
        """\
_k = str.split('a,b', ',')[1]
_d = {'b': TagA()}
OUT_val = _d[_k]""",
    ),
    # --- 3. Dict views, reversed views, negative slicing ---
    (
        "reversed_dict_keys",
        "",
        """\
_d = {TagB(): 1, TagA(): 2}
OUT_val = next(reversed(_d))""",
    ),
    (
        "reversed_dict_values",
        "",
        """\
_d = {'a': TagB(), 'b': TagA()}
OUT_val = next(reversed(_d.values()))""",
    ),
    (
        "reversed_dict_items",
        "",
        """\
_d = {'a': TagB(), 'b': TagA()}
_k, _v = next(reversed(_d.items()))
OUT_val = _v""",
    ),
    (
        "dict_items_set_union",
        "",
        """\
_d1 = {'a': TagB()}; _d2 = {'b': TagA()}
_items = _d1.items() | _d2.items()
OUT_val = [v for k, v in _items if k == 'b'][0]""",
    ),
    (
        "list_negative_slice_step",
        "",
        """\
_xs = [TagA(), TagB(), TagC()]
OUT_val = _xs[::-1][-1]""",
    ),
    (
        "tuple_slice_step2",
        "",
        """\
_t = (TagB(), TagC(), TagA())
OUT_val = _t[0:3:2][1]""",
    ),
    # --- 4. Formatting edge cases ---
    (
        "fstring_debug_equals_repr",
        "",
        """\
class _R:
    def __repr__(self):
        __mark__('_R.__repr__')
        return 'r'
_o = _R()
_s = f'{_o=}'
OUT_val = TagA()""",
    ),
    (
        "fstring_nested_format_spec",
        "",
        """\
class _Spec:
    def __str__(self):
        __mark__('_Spec.__str__')
        return ''
class _Val:
    def __format__(self, spec):
        __mark__('_Val.__format__')
        return 'ok'
_sp = _Spec(); _v = _Val()
_s = f'{_v:{_sp}}'
OUT_val = TagA()""",
    ),
    (
        "str_format_auto_numbered_attr",
        "",
        """\
class _F:
    @property
    def a(self):
        __mark__('_F.a')
        return 'ok'
_s = '{.a}'.format(_F())
OUT_val = TagA()""",
    ),
    (
        "str_format_conversion_repr",
        "",
        """\
class _R:
    def __repr__(self):
        __mark__('_R.__repr__')
        return 'r'
_s = '{0!r}'.format(_R())
OUT_val = TagA()""",
    ),
    (
        "str_format_nested_spec_attr",
        "",
        """\
class _W:
    @property
    def w(self):
        __mark__('_W.w')
        return ''
_s = '{0:{1.w}}'.format('hi', _W())
OUT_val = TagA()""",
    ),
    # --- 5. Direct .__call__ on functions, methods, partials, classes ---
    (
        "func_dunder_call",
        "",
        """\
def _f(x):
    __mark__('_f')
    return x
OUT_val = _f.__call__(TagA())""",
    ),
    (
        "bound_method_dunder_call",
        "",
        """\
class _H:
    def __init__(self, v): self.v = v
    def get(self):
        __mark__('_H.get')
        return self.v
OUT_val = _H(TagA()).get.__call__()""",
    ),
    (
        "partial_dunder_call",
        "import functools",
        """\
def _f(x):
    __mark__('_f')
    return x
OUT_val = functools.partial(_f, TagA()).__call__()""",
    ),
    (
        "builtin_list_dunder_call",
        "",
        """\
OUT_val = list.__call__([TagA()])[0]""",
    ),
    # --- 6. Descriptors on class, 2-level __init_subclass__, metaclass hooks ---
    (
        "descriptor_read_on_class",
        "",
        """\
class _D:
    def __get__(self, inst, owner=None):
        __mark__('_D.__get__')
        return TagA() if inst is None else TagB()
class _C:
    x = _D()
OUT_val = _C.x""",
    ),
    (
        "init_subclass_two_levels",
        "",
        """\
class _A:
    def __init_subclass__(cls, val=None, **kw):
        __mark__('_A.__init_subclass__')
        cls.v = val
class _B(_A, val=TagB()): pass
class _C(_B, val=TagA()): pass
OUT_val = _C.v""",
    ),
    (
        "delattr_super_delegate",
        "",
        """\
class _C:
    def __delattr__(self, name):
        __mark__('_C.__delattr__')
        super().__delattr__(name)
_o = _C()
_o.x = TagB()
del _o.x
OUT_val = TagA()""",
    ),
    (
        "meta_dunder_ror_override",
        "",
        """\
class _M(type):
    def __ror__(cls, other):
        __mark__('_M.__ror__')
        return TagA()
class _C(metaclass=_M): pass
OUT_val = int | _C""",
    ),
    (
        "meta_dunder_iter_star_unpack",
        "",
        """\
class _M(type):
    def __iter__(cls):
        __mark__('_M.__iter__')
        return iter([TagA()])
class _C(metaclass=_M): pass
_xs = [*_C]
OUT_val = _xs[0]""",
    ),
    (
        "meta_dunder_call_foreign",
        "",
        """\
class _M(type):
    def __call__(cls, *a, **kw):
        __mark__('_M.__call__')
        return TagA()
class _C(metaclass=_M): pass
OUT_val = _C()""",
    ),
    (
        "meta_dunder_eq",
        "",
        """\
class _M(type):
    def __eq__(cls, other):
        __mark__('_M.__eq__')
        return True
class _C(metaclass=_M): pass
_ok = (_C == 1)
OUT_val = TagA()""",
    ),
    # --- 7. Union types in isinstance / issubclass ---
    (
        "issubclass_typing_union",
        "import typing",
        """\
class _M(type):
    def __subclasscheck__(cls, sub):
        __mark__('_M.__subclasscheck__')
        return True
class _U(metaclass=_M): pass
_ok = issubclass(TagA, typing.Union[int, _U])
OUT_val = TagA()""",
    ),
    (
        "isinstance_typing_optional",
        "import typing",
        """\
class _M(type):
    def __instancecheck__(cls, inst):
        __mark__('_M.__instancecheck__')
        return True
class _U(metaclass=_M): pass
_ok = isinstance(TagA(), typing.Optional[_U])
OUT_val = TagA()""",
    ),
    (
        "isinstance_pep604_none_union",
        "",
        """\
class _M(type):
    def __instancecheck__(cls, inst):
        __mark__('_M.__instancecheck__')
        return True
class _U(metaclass=_M): pass
_ok = isinstance(TagA(), _U | None)
OUT_val = TagA()""",
    ),
    (
        "issubclass_pep604_none_union",
        "",
        """\
class _M(type):
    def __subclasscheck__(cls, sub):
        __mark__('_M.__subclasscheck__')
        return True
class _U(metaclass=_M): pass
_ok = issubclass(TagA, _U | None)
OUT_val = TagA()""",
    ),
    # --- 8. Async builtins (aiter, 2-arg anext, multi async with, async for else) ---
    (
        "async_aiter_and_anext_default",
        "import asyncio",
        """\
class _AI:
    def __aiter__(self):
        __mark__('_AI.__aiter__')
        return self
    async def __anext__(self):
        __mark__('_AI.__anext__')
        raise StopAsyncIteration
async def _main():
    _it = aiter(_AI())
    return await anext(_it, TagA())
OUT_val = asyncio.run(_main())""",
    ),
    (
        "async_multi_with",
        "import asyncio",
        """\
class _ACM:
    def __init__(self, v): self.v = v
    async def __aenter__(self): return self.v
    async def __aexit__(self, *a): return False
async def _main():
    async with (_ACM(TagB()) as _a, _ACM(TagA()) as _b):
        return _b
OUT_val = asyncio.run(_main())""",
    ),
    (
        "async_gen_try_finally",
        "import asyncio",
        """\
async def _ag():
    try:
        yield TagA()
    finally:
        pass
async def _main():
    _r = TagB()
    async for _x in _ag():
        _r = _x
    return _r
OUT_val = asyncio.run(_main())""",
    ),
    (
        "gen_with_cm_inside",
        "",
        """\
class _CM:
    def __enter__(self): return TagA()
    def __exit__(self, *a): return False
def _g():
    with _CM() as _v:
        yield _v
OUT_val = next(_g())""",
    ),
    (
        "except_star_multi_types",
        "",
        """\
try:
    raise ExceptionGroup('g', [KeyError(TagA())])
except* (ValueError, KeyError) as _eg:
    OUT_val = _eg.exceptions[0].args[0]""",
    ),
    # --- 9. Match patterns (dataclass, NamedTuple, value pattern, pos+kw, guard method) ---
    (
        "match_dataclass_positional",
        "import dataclasses",
        """\
@dataclasses.dataclass
class _DC:
    a: object
    b: object
match _DC(TagB(), TagA()):
    case _DC(_, _v):
        OUT_val = _v""",
    ),
    (
        "match_namedtuple_positional",
        "import typing",
        """\
class _NT(typing.NamedTuple):
    a: object
    b: object
match _NT(TagB(), TagA()):
    case _NT(_, _v):
        OUT_val = _v""",
    ),
    (
        "match_value_pattern_attr",
        "",
        """\
class _NS:
    K = 'yes'
match 'yes':
    case _NS.K:
        OUT_val = TagA()
    case _:
        OUT_val = TagB()""",
    ),
    (
        "match_pos_and_kw_class",
        "",
        """\
class _P:
    __match_args__ = ('a',)
    def __init__(self, a, b): self.a = a; self.b = b
match _P(TagB(), TagA()):
    case _P(_x, b=_y):
        OUT_val = _y""",
    ),
    (
        "match_guard_method_call",
        "",
        """\
class _G:
    def __init__(self, v): self.v = v
    def check(self):
        __mark__('_G.check')
        return True
match _G(TagA()):
    case _obj if _obj.check():
        OUT_val = _obj.v""",
    ),
    (
        "match_mapping_nested_seq_rest",
        "",
        """\
_m = {'a': (TagB(), TagA()), 'c': TagC()}
match _m:
    case {'a': (_, _v), **_rest}:
        OUT_val = _v""",
    ),
    # --- 10. Closures & defaults introspection edge cases ---
    (
        "lambda_closure_cell_contents",
        "",
        """\
_fn = (lambda v: (lambda: v))(TagA())
OUT_val = _fn.__closure__[0].cell_contents""",
    ),
    (
        "nonlocal_late_rebind_closure_cell",
        "",
        """\
def _mk():
    _c = TagB()
    def _g(): return _c
    _c = TagA()
    return _g
OUT_val = _mk().__closure__[0].cell_contents""",
    ),
    (
        "func_posonly_defaults_and_kwdefaults",
        "",
        """\
def _f(a, /, b=TagB(), *args, c=TagA(), **kw):
    return c
_d0 = _f.__defaults__[0]
OUT_val = _f.__kwdefaults__['c']""",
    ),
    # --- 11. Stdlib deeper corners ---
    (
        "dataclasses_nested_astuple",
        "import dataclasses",
        """\
@dataclasses.dataclass
class _Inner:
    v: object
@dataclasses.dataclass
class _Outer:
    inner: _Inner
OUT_val = dataclasses.astuple(_Outer(_Inner(TagA())))[0][0]""",
    ),
    (
        "dataclasses_frozen_slots",
        "import dataclasses",
        """\
@dataclasses.dataclass(frozen=True, slots=True)
class _D:
    v: object
OUT_val = _D(TagA()).v""",
    ),
    (
        "dataclasses_replace_subclass",
        "import dataclasses",
        """\
@dataclasses.dataclass
class _Base:
    a: object
@dataclasses.dataclass
class _Sub(_Base):
    b: object
_s2 = dataclasses.replace(_Sub(TagB(), TagC()), a=TagA())
OUT_val = _s2.a""",
    ),
    (
        "functools_wraps_two_layers_unwrap",
        "import functools, inspect",
        """\
def _orig(x):
    __mark__('_orig')
    return x
@functools.wraps(_orig)
def _w1(x): return TagB()
@functools.wraps(_w1)
def _w2(x): return TagC()
OUT_val = inspect.unwrap(_w2)(TagA())""",
    ),
    (
        "functools_total_ordering_generated_ops",
        "import functools",
        """\
@functools.total_ordering
class _Ord:
    def __init__(self, v): self.v = v
    def __eq__(self, o): __mark__('_Ord.__eq__'); return False
    def __lt__(self, o): __mark__('_Ord.__lt__'); return True
_a = _Ord(1); _b = _Ord(2)
_ok = (_a <= _b) and (_b > _a) and (_b >= _a)
OUT_val = TagA()""",
    ),
    (
        "collections_counter_elements",
        "import collections",
        """\
_c = collections.Counter({TagA(): 2})
OUT_val = list(_c.elements())[0]""",
    ),
    (
        "collections_chainmap_maps_mutation",
        "import collections",
        """\
_cm = collections.ChainMap({'a': TagB()})
_cm['b'] = TagA()
OUT_val = _cm.maps[0]['b']""",
    ),
    (
        "collections_ordereddict_fromkeys",
        "import collections",
        """\
_od = collections.OrderedDict.fromkeys(['k'], TagA())
OUT_val = _od['k']""",
    ),
    (
        "collections_defaultdict_lambda_list",
        "import collections",
        """\
_dd = collections.defaultdict(lambda: [TagA()])
OUT_val = _dd['missing'][0]""",
    ),
    (
        "itertools_accumulate_default_add",
        "import itertools",
        """\
class _Box:
    def __init__(self, v): self.v = v
    def __add__(self, o):
        __mark__('_Box.__add__')
        return _Box(o.v)
_res = list(itertools.accumulate([_Box(TagB()), _Box(TagA())]))
OUT_val = _res[1].v""",
    ),
    (
        "itertools_tee_three",
        "import itertools",
        """\
_a, _b, _c = itertools.tee([TagA()], 3)
OUT_val = next(_c)""",
    ),
    (
        "heapq_nsmallest_key",
        "import heapq",
        """\
def _k(x):
    __mark__('_k')
    return 0
OUT_val = heapq.nsmallest(1, [TagA()], key=_k)[0]""",
    ),
    (
        "heapq_heapify_preserves",
        "import heapq",
        """\
_xs = [(2, TagB()), (1, TagA())]
heapq.heapify(_xs)
OUT_val = _xs[0][1]""",
    ),
    (
        "bisect_insort_left_right",
        "import bisect",
        """\
_xs = []
bisect.insort_left(_xs, (1, TagA()))
bisect.insort_right(_xs, (2, TagB()))
OUT_val = _xs[0][1]""",
    ),
    (
        "random_shuffle_preserves",
        "import random",
        """\
_xs = [TagA()]
random.shuffle(_xs)
OUT_val = _xs[0]""",
    ),
    (
        "weakref_init_from_containers",
        "import weakref",
        """\
_a = TagA()
_wvd = weakref.WeakValueDictionary({'k': _a})
_ws = weakref.WeakSet([_wvd['k']])
OUT_val = next(iter(_ws))""",
    ),
    (
        "contextlib_exitstack_push",
        "import contextlib",
        """\
class _CM:
    def __enter__(self): return TagB()
    def __exit__(self, *a):
        __mark__('_CM.__exit__')
        return False
with contextlib.ExitStack() as _st:
    _st.push(_CM())
OUT_val = TagA()""",
    ),
    (
        "types_simplenamespace_dstar",
        "import types",
        """\
_ns = types.SimpleNamespace(**{'v': TagA()})
OUT_val = _ns.v""",
    ),
    (
        "types_mappingproxy_live_view",
        "import types",
        """\
_raw = {}
_mp = types.MappingProxyType(_raw)
_raw['k'] = TagA()
OUT_val = _mp['k']""",
    ),
    (
        "enum_flag_bitwise_or",
        "import enum",
        """\
class _F(enum.Flag):
    A = enum.auto()
    B = enum.auto()
_c = _F.A | _F.B
OUT_val = TagA()""",
    ),
    (
        "operator_methodcaller_dunder_call",
        "import operator",
        """\
def _f(x):
    __mark__('_f')
    return x
OUT_val = operator.methodcaller('__call__', TagA())(_f)""",
    ),
    (
        "operator_attr_then_itemgetter",
        "import operator",
        """\
class _H:
    def __init__(self, d): self.d = d
_d = operator.attrgetter('d')(_H({'k': TagA()}))
OUT_val = operator.itemgetter('k')(_d)""",
    ),
    # --- 12. Higher-order builtins edge cases ---
    (
        "map_three_iterables",
        "",
        """\
def _f(a, b, c):
    __mark__('_f')
    return c
OUT_val = list(map(_f, [TagB()], [TagC()], [TagA()]))[0]""",
    ),
    (
        "filter_over_generator",
        "",
        """\
def _g(): yield TagA()
def _p(x):
    __mark__('_p')
    return True
OUT_val = list(filter(_p, _g()))[0]""",
    ),
    (
        "min_starred_args",
        "",
        """\
OUT_val = min(*[TagA(), TagB()], key=lambda x: 0)""",
    ),
    (
        "sum_list_flatten_pos",
        "",
        """\
OUT_val = sum([[TagB()], [TagA()]], [])[1]""",
    ),
    (
        "sum_list_flatten_kw_start",
        "",
        """\
OUT_val = sum([[TagA()]], start=[])[0]""",
    ),
    (
        "zip_strict_true",
        "",
        """\
OUT_val = list(zip([TagB()], [TagA()], strict=True))[0][1]""",
    ),
    (
        "sorted_reverse_true",
        "",
        """\
OUT_val = sorted([TagA(), TagB()], key=lambda x: 0, reverse=True)[0]""",
    ),
    (
        "any_genexp_method_call",
        "",
        """\
class _B:
    def check(self):
        __mark__('_B.check')
        return True
_ok = any(x.check() for x in [_B()])
OUT_val = TagA()""",
    ),
    (
        "dict_in_triggers_hash",
        "",
        """\
class _K:
    def __hash__(self):
        __mark__('_K.__hash__')
        return 1
_d = {}
_ok = _K() in _d
OUT_val = TagA()""",
    ),
    (
        "set_discard_triggers_hash",
        "",
        """\
class _K:
    def __hash__(self):
        __mark__('_K.__hash__')
        return 1
_s = set()
_s.discard(_K())
OUT_val = TagA()""",
    ),
]


def _wrap_t27(wrap_name: str, imports: str, body: str) -> str:
    imp_block = (imports.strip() + "\n") if imports.strip() else ""
    if wrap_name == "top":
        return f"{imp_block}{body}\n"
    if wrap_name == "fn":
        return f"{imp_block}def _run():\n{_indent(body)}\n    return OUT_val\nOUT_val = _run()\n"
    if wrap_name == "nested_fn":
        return (
            f"{imp_block}def _outer():\n"
            f"    def _inner():\n{_indent(body, 8)}\n        return OUT_val\n"
            f"    return _inner()\nOUT_val = _outer()\n"
        )
    if wrap_name == "method":
        return (
            f"{imp_block}class _Runner:\n"
            f"    def go(self):\n{_indent(body, 8)}\n        return OUT_val\n"
            f"OUT_val = _Runner().go()\n"
        )
    if wrap_name == "classmethod":
        return (
            f"{imp_block}class _Runner:\n"
            f"    @classmethod\n    def go(cls):\n{_indent(body, 8)}\n        return OUT_val\n"
            f"OUT_val = _Runner.go()\n"
        )
    if wrap_name == "staticmethod":
        return (
            f"{imp_block}class _Runner:\n"
            f"    @staticmethod\n    def go():\n{_indent(body, 8)}\n        return OUT_val\n"
            f"OUT_val = _Runner.go()\n"
        )
    if wrap_name == "closure":
        return (
            f"{imp_block}def _mk():\n    def _f():\n{_indent(body, 8)}\n        return OUT_val\n"
            f"    return _f\nOUT_val = _mk()()\n"
        )
    if wrap_name == "in_loop":
        return f"{imp_block}for _i in range(1):\n{_indent(body)}\n"
    if wrap_name == "in_try":
        return f"{imp_block}try:\n{_indent(body)}\nexcept Exception:\n    OUT_val = TagD()\n"
    if wrap_name == "in_finally":
        return f"{imp_block}try:\n    pass\nfinally:\n{_indent(body)}\n"
    if wrap_name == "poly_if":
        return (
            f"{imp_block}_flag = True\n"
            f"if _flag:\n{_indent(body)}\n"
            f"else:\n    OUT_val = TagD()\n"
        )
    if wrap_name == "gen_yield":
        return (
            f"{imp_block}def _gen():\n{_indent(body)}\n    yield OUT_val\n"
            f"OUT_val = next(_gen())\n"
        )
    if wrap_name == "list_carry":
        return (
            f"{imp_block}def _run():\n{_indent(body)}\n    return [OUT_val]\nOUT_val = _run()[0]\n"
        )
    if wrap_name == "dict_carry":
        return (
            f"{imp_block}def _run():\n{_indent(body)}\n    return {{'r': OUT_val}}\n"
            f"OUT_val = _run()['r']\n"
        )
    if wrap_name == "attr_carry":
        return (
            f"{imp_block}class _Box: pass\n"
            f"def _run(b):\n{_indent(body)}\n    b.v = OUT_val\n"
            f"_b = _Box()\n_run(_b)\nOUT_val = _b.v\n"
        )
    if wrap_name == "exc_carry":
        return (
            f"{imp_block}def _run():\n{_indent(body)}\n    raise LookupError(OUT_val)\n"
            f"try:\n    _run()\nexcept LookupError as _e:\n    OUT_val = _e.args[0]\n"
        )
    if wrap_name == "two_calls":
        return (
            f"{imp_block}def _run():\n{_indent(body)}\n    return OUT_val\n"
            f"_r1 = _run()\nOUT_val = _run()\n"
        )
    if wrap_name == "lambda_hof":
        return (
            f"{imp_block}def _run():\n{_indent(body)}\n    return OUT_val\n"
            f"_apply = lambda f: f()\nOUT_val = _apply(_run)\n"
        )
    if wrap_name == "property_wrap":
        return (
            f"{imp_block}class _W:\n"
            f"    @property\n    def val(self):\n{_indent(body, 8)}\n        return OUT_val\n"
            f"OUT_val = _W().val\n"
        )
    if wrap_name == "fire_after":
        return f"{imp_block}{body}\nOUT_val = OUT_val.fire()\n"
    raise ValueError(wrap_name)


T27_WRAPS = (
    "top",
    "fn",
    "nested_fn",
    "method",
    "classmethod",
    "staticmethod",
    "closure",
    "in_loop",
    "in_try",
    "in_finally",
    "poly_if",
    "gen_yield",
    "list_carry",
    "dict_carry",
    "attr_carry",
    "exc_carry",
    "two_calls",
    "lambda_hof",
    "property_wrap",
    "fire_after",
)


# ============================================================================
# TIER 28: Builtin Subclass / Unbound / Views / Slicing (25 x 24 x 15 x 6 = 54,000)
# ============================================================================

T28_PRODUCERS: List[Tuple[str, str]] = [
    (
        "subl_app",
        "class _L(list):\n    def p(self, v): super().append(v)\n_a = _L(); _a.p(TagA()); _x0 = _a[0]",
    ),
    (
        "subl_ext",
        "class _L(list):\n    def p(self, it): super().extend(it)\n_a = _L(); _a.p([TagA()]); _x0 = _a[0]",
    ),
    (
        "subl_ins",
        "class _L(list):\n    def p(self, v): super().insert(0, v)\n_a = _L(); _a.p(TagA()); _x0 = _a[0]",
    ),
    ("subl_pop", "class _L(list):\n    def t(self): return super().pop()\n_x0 = _L([TagA()]).t()"),
    (
        "subl_get",
        "class _L(list):\n    def g(self, i): return super().__getitem__(i)\n_x0 = _L([TagA()]).g(0)",
    ),
    ("subl_slc", "class _L(list): pass\n_x0 = _L([TagB(), TagA()])[1:][0]"),
    ("subt_slc", "class _T(tuple): pass\n_x0 = _T((TagB(), TagA()))[1:][0]"),
    (
        "subd_set",
        "class _D(dict):\n    def p(self, k, v): super().__setitem__(k, v)\n_a = _D(); _a.p('k', TagA()); _x0 = _a['k']",
    ),
    (
        "subd_get",
        "class _D(dict):\n    def g(self, k): return super().get(k)\n_x0 = _D({'k': TagA()}).g('k')",
    ),
    (
        "subd_gi",
        "class _D(dict):\n    def g(self, k): return super().__getitem__(k)\n_x0 = _D({'k': TagA()}).g('k')",
    ),
    (
        "subd_sd",
        "class _D(dict):\n    def s(self, k, v): return super().setdefault(k, v)\n_x0 = _D().s('k', TagA())",
    ),
    (
        "subd_pop",
        "class _D(dict):\n    def p(self, k): return super().pop(k)\n_x0 = _D({'k': TagA()}).p('k')",
    ),
    (
        "subd_upd",
        "class _D(dict):\n    def u(self, o): super().update(o)\n_a = _D(); _a.u({'k': TagA()}); _x0 = _a['k']",
    ),
    ("subd_miss", "class _D(dict):\n    def __missing__(self, k): return TagA()\n_x0 = _D()['x']"),
    (
        "subs_add",
        "class _S(set):\n    def p(self, v): super().add(v)\n_a = _S(); _a.p(TagA()); _x0 = next(iter(_a))",
    ),
    (
        "subs_upd",
        "class _S(set):\n    def u(self, it): super().update(it)\n_a = _S(); _a.u([TagA()]); _x0 = next(iter(_a))",
    ),
    ("ub_l_app", "_a = []; list.append(_a, TagA()); _x0 = _a[0]"),
    ("ub_l_pop", "_x0 = list.pop([TagA()])"),
    ("ub_l_gi", "_x0 = list.__getitem__([TagA()], 0)"),
    ("ub_l_si", "_a = [TagB()]; list.__setitem__(_a, 0, TagA()); _x0 = _a[0]"),
    ("ub_d_get", "_x0 = dict.get({'k': TagA()}, 'k')"),
    ("ub_d_gi", "_x0 = dict.__getitem__({'k': TagA()}, 'k')"),
    ("ub_d_val", "_x0 = next(iter(dict.values({'k': TagA()})))"),
    ("ub_d_key", "_x0 = next(iter(dict.keys({TagA(): 1})))"),
    ("ub_s_pop", "_x0 = set.pop({TagA()})"),
]

T28_TRANSFORMS: List[Tuple[str, str]] = [
    ("id", "_x1 = _x0"),
    ("rev_list", "_x1 = list(reversed([TagB(), _x0]))[0]"),
    ("rev_tuple", "_x1 = tuple(reversed((TagB(), _x0)))[0]"),
    ("rev_dk", "_x1 = next(reversed({TagB(): 1, _x0: 2}))"),
    ("rev_dv", "_x1 = next(reversed({'a': TagB(), 'b': _x0}.values()))"),
    ("rev_di", "_, _x1 = next(reversed({'a': TagB(), 'b': _x0}.items()))"),
    ("slc_neg", "_x1 = [TagB(), _x0][-1:][0]"),
    ("slc_rev", "_x1 = [_x0, TagB()][::-1][-1]"),
    ("slc_step", "_x1 = (TagB(), TagC(), _x0)[0:3:2][1]"),
    ("sum_flat", "_x1 = sum([[TagB()], [_x0]], [])[1]"),
    ("sum_kw", "_x1 = sum([[_x0]], start=[])[0]"),
    ("d_copy", "_x1 = dict.copy({'k': _x0})['k']"),
    ("s_copy", "_x1 = next(iter(set.copy({_x0})))"),
    ("l_copy", "_x1 = list.copy([_x0])[0]"),
    ("d_pipe", "_x1 = ({'a': TagB()} | {'b': _x0})['b']"),
    ("s_pipe", "_x1 = next(iter(set() | {_x0}))"),
    ("dk_pipe", "_x1 = [x for x in ({TagB(): 1}.keys() | {_x0}) if isinstance(x, TagA)][0]"),
    ("l_mul", "_x1 = ([_x0] * 2)[1]"),
    ("t_add", "_x1 = ((TagB(),) + (_x0,))[1]"),
    ("l_iadd", "_lx = []; _lx += (_x0,); _x1 = _lx[0]"),
    ("d_ior", "_dx = {}; _dx |= {'k': _x0}; _x1 = _dx['k']"),
    ("l_slc_set", "_lx = [TagB()]; _lx[0:1] = [_x0]; _x1 = _lx[0]"),
    ("l_del0", "_lx = [TagB(), _x0]; del _lx[0]; _x1 = _lx[0]"),
    ("d_del", "_dx = {'a': TagB(), 'b': _x0}; del _dx['a']; _x1 = _dx['b']"),
]

T28_SINKS: List[Tuple[str, str]] = [
    ("direct", "OUT_val = _x1"),
    ("l0", "OUT_val = [_x1][0]"),
    ("t0", "OUT_val = (_x1,)[0]"),
    ("dk", "OUT_val = {'k': _x1}['k']"),
    ("dget", "OUT_val = {'k': _x1}.get('k')"),
    ("dpop", "OUT_val = {'k': _x1}.pop('k')"),
    ("lpop", "OUT_val = [_x1].pop()"),
    ("spop", "OUT_val = {_x1}.pop()"),
    ("fn", "def _sk(x): return x\nOUT_val = _sk(_x1)"),
    ("fn_dc", "def _sk(x): return x\nOUT_val = _sk.__call__(_x1)"),
    ("lam", "OUT_val = (lambda x: x)(_x1)"),
    ("star", "def _sk(*a): return a[0]\nOUT_val = _sk(*[_x1])"),
    ("dstar", "def _sk(**kw): return kw['v']\nOUT_val = _sk(**{'v': _x1})"),
    ("match", "match [_x1]:\n    case [OUT_val]: pass"),
    ("fire", "OUT_val = _x1.fire()"),
]

T28_CONTEXTS = ("top", "fn", "method", "loop", "try", "fire")


# ============================================================================
# TIER 29: Class / Descriptor / Metaclass / Match / Op Matrix (24x25x15x6 = 54,000)
# ============================================================================

T29_SHAPES: List[Tuple[str, str]] = [
    ("plain", "class _C:\n    def __init__(self, v): self.v = v"),
    ("inh", "class _B:\n    def __init__(self, v): self.v = v\nclass _C(_B): pass"),
    (
        "diamond",
        "class _A:\n    def __init__(self, v): self.v = v\nclass _B(_A): pass\nclass _C(_B, _A): pass",
    ),
    (
        "coop_sup",
        "class _A:\n    def __init__(self, v): self.v = v\nclass _B(_A):\n    def __init__(self, v): super().__init__(v)\nclass _C(_B):\n    def __init__(self, v): super().__init__(v)",
    ),
    ("slots", "class _C:\n    __slots__ = ('v',)\n    def __init__(self, v): self.v = v"),
    (
        "slots2",
        "class _B:\n    __slots__ = ('v',)\nclass _C(_B):\n    __slots__ = ('w',)\n    def __init__(self, v): self.v = v",
    ),
    (
        "prop",
        "class _C:\n    def __init__(self, v): self._v = v\n    @property\n    def v(self): return self._v",
    ),
    (
        "prop_sup",
        "class _B:\n    def __init__(self, v): self._v = v\n    @property\n    def v(self): return self._v\nclass _C(_B):\n    @property\n    def v(self): return super().v",
    ),
    (
        "prop_fn",
        "class _C:\n    def __init__(self, v): self._v = v\n    def _g(self): return self._v\n    v = property(_g)",
    ),
    (
        "data_d",
        "class _D:\n    def __set__(self, i, v): i._v = v\n    def __get__(self, i, o=None): return i._v\nclass _C:\n    v = _D()\n    def __init__(self, x): self.v = x",
    ),
    (
        "nondata_d",
        "class _D:\n    def __get__(self, i, o=None): return i._v\nclass _C:\n    v = _D()\n    def __init__(self, x): self._v = x",
    ),
    (
        "inh_desc",
        "class _D:\n    def __get__(self, i, o=None): return i._v\nclass _B:\n    v = _D()\nclass _C(_B):\n    def __init__(self, x): self._v = x",
    ),
    (
        "getattr_f",
        "class _C:\n    def __init__(self, v): self._v = v\n    def __getattr__(self, n): return self._v",
    ),
    (
        "getattri",
        "class _C:\n    def __init__(self, v): self.v = v\n    def __getattribute__(self, n): return super().__getattribute__(n)",
    ),
    (
        "setattr_d",
        "class _C:\n    def __setattr__(self, k, v): self.__dict__[k] = v\n    def __init__(self, v): self.v = v",
    ),
    (
        "setattr_o",
        "class _C:\n    def __setattr__(self, k, v): object.__setattr__(self, k, v)\n    def __init__(self, v): self.v = v",
    ),
    (
        "cust_new",
        "class _C:\n    def __new__(cls, v):\n        i = object.__new__(cls); i.v = v; return i",
    ),
    (
        "meta_c",
        "class _M(type):\n    def __call__(cls, v): return super().__call__(v)\nclass _C(metaclass=_M):\n    def __init__(self, v): self.v = v",
    ),
    (
        "meta_n",
        "class _M(type):\n    def __new__(mcls, n, b, ns): return super().__new__(mcls, n, b, ns)\nclass _C(metaclass=_M):\n    def __init__(self, v): self.v = v",
    ),
    (
        "deco_sub",
        "def _w(c):\n    class _S(c): pass\n    return _S\n@_w\nclass _C:\n    def __init__(self, v): self.v = v",
    ),
    ("type_dyn", "class _B:\n    def __init__(self, v): self.v = v\n_C = type('_C', (_B,), {})"),
    ("match_arg", "class _C:\n    __match_args__ = ('v',)\n    def __init__(self, v): self.v = v"),
    (
        "callable_c",
        "class _C:\n    def __init__(self, v): self.v = v\n    def __call__(self): return self.v",
    ),
    (
        "cm_c",
        "class _C:\n    def __init__(self, v): self.v = v\n    def __enter__(self): return self.v\n    def __exit__(self, *a): return False",
    ),
]

T29_OPS: List[Tuple[str, str]] = [
    ("attr", "_r = _C(_pay).v"),
    ("getattr", "_r = getattr(_C(_pay), 'v')"),
    ("type_call", "_r = type.__call__(_C, _pay).v"),
    ("match_kw", "match _C(_pay):\n    case _C(v=_r): pass"),
    ("match_as", "match _C(_pay):\n    case _C() as _o: _r = _o.v"),
    ("add", "class _O:\n    def __add__(self, o): return o\n_r = _O() + _C(_pay).v"),
    (
        "radd",
        "class _L: pass\nclass _O:\n    def __init__(self, v): self.v = v\n    def __radd__(self, o): return self.v\n_r = _L() + _O(_C(_pay).v)",
    ),
    ("sub", "class _O:\n    def __sub__(self, o): return o\n_r = _O() - _C(_pay).v"),
    ("mul", "class _O:\n    def __mul__(self, o): return o\n_r = _O() * _C(_pay).v"),
    (
        "rmul",
        "class _O:\n    def __init__(self, v): self.v = v\n    def __rmul__(self, o): return self.v\n_r = 2 * _O(_C(_pay).v)",
    ),
    ("tdiv", "class _O:\n    def __truediv__(self, o): return o\n_r = _O() / _C(_pay).v"),
    ("fdiv", "class _O:\n    def __floordiv__(self, o): return o\n_r = _O() // _C(_pay).v"),
    ("mod", "class _O:\n    def __mod__(self, o): return o\n_r = _O() % _C(_pay).v"),
    ("matmul", "class _O:\n    def __matmul__(self, o): return o\n_r = _O() @ _C(_pay).v"),
    ("bor", "class _O:\n    def __or__(self, o): return o\n_r = _O() | _C(_pay).v"),
    ("band", "class _O:\n    def __and__(self, o): return o\n_r = _O() & _C(_pay).v"),
    ("bxor", "class _O:\n    def __xor__(self, o): return o\n_r = _O() ^ _C(_pay).v"),
    ("lsh", "class _O:\n    def __lshift__(self, o): return o\n_r = _O() << _C(_pay).v"),
    ("rsh", "class _O:\n    def __rshift__(self, o): return o\n_r = _O() >> _C(_pay).v"),
    (
        "iadd",
        "class _O:\n    def __iadd__(self, o): return o\n_o = _O(); _o += _C(_pay).v; _r = _o",
    ),
    ("ior", "class _O:\n    def __ior__(self, o): return o\n_o = _O(); _o |= _C(_pay).v; _r = _o"),
    (
        "neg",
        "class _O:\n    def __init__(self, v): self.v = v\n    def __neg__(self): return self.v\n_r = -_O(_C(_pay).v)",
    ),
    (
        "pos",
        "class _O:\n    def __init__(self, v): self.v = v\n    def __pos__(self): return self.v\n_r = +_O(_C(_pay).v)",
    ),
    (
        "inv",
        "class _O:\n    def __init__(self, v): self.v = v\n    def __invert__(self): return self.v\n_r = ~_O(_C(_pay).v)",
    ),
    (
        "pow",
        "class _O:\n    def __init__(self, v): self.v = v\n    def __pow__(self, e): return self.v\n_r = pow(_O(_C(_pay).v), 2)",
    ),
]

T29_CARRIERS: List[Tuple[str, str, str]] = [
    ("raw", "_pay = TagA()", "OUT_val = _r"),
    ("l1", "_pay = [TagA()]", "OUT_val = _r[0]"),
    ("t2", "_pay = (TagB(), TagA())", "OUT_val = _r[1]"),
    ("d1", "_pay = {'k': TagA()}", "OUT_val = _r['k']"),
    ("s1", "_pay = {TagA()}", "OUT_val = next(iter(_r))"),
    ("n_ld", "_pay = [{'k': TagA()}]", "OUT_val = _r[0]['k']"),
    ("n_dl", "_pay = {'k': [TagA()]}", "OUT_val = _r['k'][0]"),
    ("clo", "_pay = (lambda v=TagA(): v)", "OUT_val = _r()"),
    ("gen", "_pay = (x for x in [TagA()])", "OUT_val = next(_r)"),
    ("exc", "_pay = ValueError(TagA())", "OUT_val = _r.args[0]"),
    (
        "box",
        "class _Bx:\n    def __init__(self, v): self.v = v\n_pay = _Bx(TagA())",
        "OUT_val = _r.v",
    ),
    ("sl_l", "_pay = [TagB(), TagA()][1:]", "OUT_val = _r[0]"),
    ("sl_t", "_pay = (TagB(), TagA())[1:]", "OUT_val = _r[0]"),
    ("dk", "_pay = {TagA(): 1}", "OUT_val = next(iter(_r.keys()))"),
    ("dm", "_pay = {'a': TagB()} | {'b': TagA()}", "OUT_val = _r['b']"),
]

T29_CONTEXTS = ("top", "fn", "method", "loop", "try", "fire")


# ============================================================================
# TIER 30: Control-Flow / Exception / Gen / Closure Matrix (20x20x20x6 = 48,000)
# ============================================================================

T30_PRODUCERS: List[Tuple[str, str]] = [
    ("raw", "_c0 = TagA()"),
    ("exc_v", "try:\n    raise ValueError(TagA())\nexcept ValueError as _e:\n    _c0 = _e.args[0]"),
    (
        "exc_tup",
        "try:\n    raise KeyError(TagA())\nexcept (ValueError, KeyError) as _e:\n    _c0 = _e.args[0]",
    ),
    (
        "exc_gen",
        "def _eg():\n    raise ValueError(TagA()); yield TagB()\ntry:\n    next(_eg())\nexcept ValueError as _e:\n    _c0 = _e.args[0]",
    ),
    (
        "exc_cm",
        "_eb = []\nclass _CE:\n    def __enter__(self): return self\n    def __exit__(self, et, ev, tb):\n        if ev is not None: _eb.append(ev.args[0])\n        return True\nwith _CE():\n    raise ValueError(TagA())\n_c0 = _eb[0]",
    ),
    (
        "exc_cause",
        "try:\n    try:\n        raise ValueError(TagA())\n    except ValueError as _k:\n        raise RuntimeError(TagB()) from _k\nexcept RuntimeError as _e:\n    _c0 = _e.__cause__.args[0]",
    ),
    (
        "exc_grp",
        "try:\n    raise ExceptionGroup('g', [ValueError(TagA())])\nexcept* ValueError as _eg:\n    _c0 = _eg.exceptions[0].args[0]",
    ),
    (
        "gen_cm",
        "class _CM:\n    def __enter__(self): return TagA()\n    def __exit__(self, *a): return False\ndef _g():\n    with _CM() as _v: yield _v\n_c0 = next(_g())",
    ),
    ("gen_yf", "def _g1(): yield TagA()\ndef _g2(): yield from _g1()\n_c0 = next(_g2())"),
    (
        "gen_yfr",
        "def _g1(): yield TagB(); return TagA()\ndef _g2(): r = yield from _g1(); yield r\n_i = _g2(); next(_i); _c0 = next(_i)",
    ),
    ("gen_send", "def _g(): x = yield None; yield x\n_i = _g(); next(_i); _c0 = _i.send(TagA())"),
    (
        "gen_throw",
        "def _g():\n    try: yield TagB()\n    except ValueError as _e: yield _e.args[0]\n_i = _g(); next(_i); _c0 = _i.throw(ValueError(TagA()))",
    ),
    ("lam_cell", "_c0 = (lambda v: (lambda: v))(TagA()).__closure__[0].cell_contents"),
    (
        "nl_cell",
        "def _m():\n    c = TagB()\n    def _g(): return c\n    c = TagA(); return _g\n_c0 = _m().__closure__[0].cell_contents",
    ),
    ("fn_def", "def _f(x=TagA()): return x\n_c0 = _f.__defaults__[0]"),
    ("fn_kwdef", "def _f(*, k=TagA()): return k\n_c0 = _f.__kwdefaults__['k']"),
    ("fn_dcall", "def _f(x): return x\n_c0 = _f.__call__(TagA())"),
    (
        "bm_dcall",
        "class _H:\n    def __init__(self, v): self.v = v\n    def g(self): return self.v\n_c0 = _H(TagA()).g.__call__()",
    ),
    ("cyc_l", "_cl = [TagA()]; _cl.append(_cl); _c0 = _cl[1][0]"),
    ("cyc_d", "_cd = {'v': TagA()}; _cd['s'] = _cd; _c0 = _cd['s']['v']"),
]

T30_CONDUITS: List[Tuple[str, str]] = [
    ("id", "_c1 = _c0"),
    ("if_t", "if True: _c1 = _c0\nelse: _c1 = TagB()"),
    ("tern", "_c1 = _c0 if True else TagB()"),
    ("or_s", "_c1 = None or _c0"),
    ("and_s", "_c1 = True and _c0"),
    ("wal", "if (_w := _c0): _c1 = _w"),
    ("for1", "for _t in [_c0]: _c1 = _t"),
    ("while1", "_i = 0\nwhile _i < 1:\n    _c1 = _c0; _i += 1"),
    ("try_else", "try: _t = _c0\nexcept KeyError: _t = TagB()\nelse: _c1 = _t"),
    ("try_fin", "try: _c1 = TagB()\nfinally: _c1 = _c0"),
    ("chain_v", "_a = _b = _c1 = _c0"),
    ("swap_v", "_a, _b = _c0, TagB(); _b, _a = _a, _b; _c1 = _b"),
    ("for_attr", "class _B1: pass\n_b = _B1()\nfor _b.v in [_c0]: pass\n_c1 = _b.v"),
    ("for_sub", "_b = [TagB()]\nfor _b[0] in [_c0]: pass\n_c1 = _b[0]"),
    (
        "with_tup",
        "class _CM1:\n    def __init__(self, v): self.v = v\n    def __enter__(self): return (TagB(), self.v)\n    def __exit__(self, *a): return False\nwith _CM1(_c0) as (_, _c1): pass",
    ),
    (
        "with_attr",
        "class _B1: pass\nclass _CM1:\n    def __init__(self, v): self.v = v\n    def __enter__(self): return self.v\n    def __exit__(self, *a): return False\n_b = _B1()\nwith _CM1(_c0) as _b.v: pass\n_c1 = _b.v",
    ),
    ("rec_id", "def _r(n, v): return v if n == 0 else _r(n - 1, v)\n_c1 = _r(2, _c0)"),
    (
        "deco_id",
        "def _d(f):\n    def _w(x): return f(x)\n    return _w\n@_d\ndef _id(x): return x\n_c1 = _id(_c0)",
    ),
    ("cls_m", "class _P:\n    @classmethod\n    def id(cls, x): return x\n_c1 = _P.id(_c0)"),
    ("stat_m", "class _P:\n    @staticmethod\n    def id(x): return x\n_c1 = _P().id(_c0)"),
]

T30_CONSUMERS: List[Tuple[str, str]] = [
    ("direct", "OUT_val = _c1"),
    ("l0", "OUT_val = [_c1][0]"),
    ("t0", "OUT_val = (_c1,)[0]"),
    ("dk", "OUT_val = {'k': _c1}['k']"),
    ("dget", "OUT_val = {'k': _c1}.get('k')"),
    ("dpop", "OUT_val = {'k': _c1}.pop('k')"),
    ("lpop", "OUT_val = [_c1].pop()"),
    ("snext", "OUT_val = next(iter({_c1}))"),
    ("box", "class _B:\n    def __init__(self, v): self.v = v\nOUT_val = _B(_c1).v"),
    ("gattr", "class _B:\n    def __init__(self, v): self.v = v\nOUT_val = getattr(_B(_c1), 'v')"),
    ("vars_b", "class _B:\n    def __init__(self, v): self.v = v\nOUT_val = vars(_B(_c1))['v']"),
    ("dv_b", "class _B:\n    def __init__(self, v): self.v = v\nOUT_val = _B(_c1).__dict__['v']"),
    ("cls_dv", "class _B:\n    v = _c1\nOUT_val = _B.__dict__['v']"),
    ("star_c", "def _f(*a): return a[0]\nOUT_val = _f(*[_c1])"),
    ("dstar_c", "def _f(**kw): return kw['k']\nOUT_val = _f(**{'k': _c1})"),
    ("match_l", "match [_c1]:\n    case [OUT_val]: pass"),
    ("match_d", "match {'k': _c1}:\n    case {'k': OUT_val}: pass"),
    ("lcomp", "OUT_val = [x for x in [_c1]][0]"),
    ("gen_n", "OUT_val = next(x for x in [_c1])"),
    ("fire", "OUT_val = _c1.fire()"),
]

T30_CONTEXTS = ("top", "fn", "method", "loop", "try", "fire")


# ============================================================================
# TIER 31: Functional / Iterator / Comp / Unpacking Matrix (20x20x20x6 = 48,000)
# ============================================================================

T31_PRODUCERS: List[Tuple[str, str]] = [
    ("list1", "_p = [TagA()]"),
    ("tuple1", "_p = (TagA(),)"),
    ("set1", "_p = {TagA()}"),
    ("fset1", "_p = frozenset([TagA()])"),
    ("dvals", "_p = {'k': TagA()}.values()"),
    ("dkeys", "_p = {TagA(): 1}.keys()"),
    ("ditems", "_p = [v for _, v in {'k': TagA()}.items()]"),
    ("genexp", "_p = (x for x in [TagA()])"),
    ("genfn", "def _g(): yield TagA()\n_p = _g()"),
    ("genyf", "def _g1(): yield TagA()\ndef _g2(): yield from _g1()\n_p = _g2()"),
    ("citer", "class _I:\n    def __iter__(self): return iter([TagA()])\n_p = _I()"),
    (
        "cseq",
        "class _I:\n    def __getitem__(self, i):\n        if i == 0: return TagA()\n        raise IndexError\n_p = _I()",
    ),
    (
        "miter",
        "class _M(type):\n    def __iter__(cls): return iter([TagA()])\nclass _I(metaclass=_M): pass\n_p = _I",
    ),
    ("star_l", "_p = [TagA(), *[]]"),
    ("star_t", "_p = (*(TagA(),),)"),
    ("star_s", "_p = {*[TagA()]}"),
    ("map1", "_p = map(lambda x: x, [TagA()])"),
    ("filt1", "_p = filter(None, [None, TagA()])"),
    ("rev1", "_p = reversed([TagA()])"),
    ("zip1", "_p = [a for a, _ in zip([TagA()], [1])]"),
]

T31_PIPES: List[Tuple[str, str]] = [
    ("iter_id", "_t = iter(_p)"),
    ("list_w", "_t = list(_p)"),
    ("tuple_w", "_t = tuple(_p)"),
    ("set_w", "_t = set(_p)"),
    ("lcomp", "_t = [x for x in _p]"),
    ("lcomp_w", "_t = [w for x in _p if (w := x)]"),
    ("gcomp", "_t = (x for x in _p)"),
    ("gcomp_w", "_t = (w for x in _p if (w := x))"),
    ("scomp", "_t = {x for x in _p}"),
    ("dcomp_v", "_t = {'k': x for x in _p}.values()"),
    ("dcomp_k", "_t = {x: 1 for x in _p}.keys()"),
    ("map_id", "_t = map(lambda x: x, _p)"),
    ("map_2", "_t = map(lambda a, b: a, _p, [1])"),
    ("filt_t", "_t = filter(lambda x: True, _p)"),
    ("filt_n", "_t = filter(None, _p)"),
    ("sort_k", "_t = sorted(_p, key=lambda x: 0)"),
    ("sort_r", "_t = sorted(_p, key=lambda x: 0, reverse=True)"),
    ("enum_v", "_t = [v for _, v in enumerate(_p, start=1)]"),
    ("zip_s", "_t = [a for a, _ in zip(_p, [1], strict=True)]"),
    ("star_l2", "_t = [*_p]"),
]

T31_CONSUMERS: List[Tuple[str, str]] = [
    ("next_i", "OUT_val = next(iter(_t))"),
    ("next_d", "OUT_val = next(iter(_t), TagD())"),
    ("list0", "OUT_val = list(_t)[0]"),
    ("list_n1", "OUT_val = list(_t)[-1]"),
    ("tuple0", "OUT_val = tuple(_t)[0]"),
    ("for_x", "for _x in _t: OUT_val = _x"),
    ("star_a", "OUT_val, *_ = _t"),
    ("star_c", "def _f(*a): return a[0]\nOUT_val = _f(*_t)"),
    ("lpop", "OUT_val = list(_t).pop()"),
    ("lpop0", "OUT_val = list(_t).pop(0)"),
    ("spop", "OUT_val = set(_t).pop()"),
    ("min_k", "OUT_val = min(_t, key=lambda x: 0)"),
    ("max_k", "OUT_val = max(_t, key=lambda x: 0)"),
    ("min_s", "OUT_val = min(*list(_t), TagB(), key=lambda x: 0)"),
    ("match_h", "match list(_t):\n    case [OUT_val, *_]: pass"),
    ("slc0", "OUT_val = list(_t)[:][0]"),
    ("rev0", "OUT_val = list(reversed(list(_t)))[0]"),
    ("ub_pop", "OUT_val = list.pop(list(_t))"),
    ("ub_gi", "OUT_val = list.__getitem__(list(_t), 0)"),
    ("fire_n", "OUT_val = next(iter(_t)).fire()"),
]

T31_CONTEXTS = ("top", "fn", "method", "loop", "try", "fire")


# ============================================================================
# Structured Tier Registry & Random Multi-Step Fuzzer Templates
# ============================================================================

TIER_ALIASES: Dict[str, str] = {
    "corners": "corners",
    "t27": "corners",
    "containers": "containers",
    "t28": "containers",
    "objects": "objects",
    "t29": "objects",
    "controlflow": "controlflow",
    "t30": "controlflow",
    "pipelines": "pipelines",
    "t31": "pipelines",
}

ALL_MATRIX_TIERS: Tuple[str, ...] = (
    "corners",
    "containers",
    "objects",
    "controlflow",
    "pipelines",
)


@dataclass(frozen=True)
class BenchCase:
    """Single CPython-grounded soundness test case."""

    cid: str
    tier: str
    fam: str
    code: str
    check_lifo: bool = False
    check_k0: bool = False


def _stable_mod(cid: str, mod: int) -> int:
    return int.from_bytes(hashlib.blake2b(cid.encode(), digest_size=4).digest(), "little") % mod


def _wrap_ctx(ctx: str, core: str) -> str:
    if ctx == "top":
        return core + "\n"
    if ctx == "fn":
        return f"def _run():\n{_indent(core)}\n    return OUT_val\nOUT_val = _run()\n"
    if ctx == "method":
        return (
            f"class _R:\n    def go(self):\n{_indent(core, 8)}\n"
            f"        return OUT_val\nOUT_val = _R().go()\n"
        )
    if ctx == "loop":
        return f"for _i in range(1):\n{_indent(core)}\n"
    if ctx == "try":
        return f"try:\n{_indent(core)}\nexcept Exception:\n    OUT_val = TagD()\n"
    if ctx == "nested_fn":
        return (
            f"def _outer():\n    def _inner():\n{_indent(core, 8)}\n"
            f"        return OUT_val\n    return _inner()\nOUT_val = _outer()\n"
        )
    if ctx == "gen":
        return (
            f"def _gen_wrap():\n{_indent(core)}\n    yield OUT_val\nOUT_val = next(_gen_wrap())\n"
        )
    return core + "\nOUT_val = OUT_val.fire()\n"


# Each fuzz step factory takes (step_idx, in_var, out_var) -> (imports_tuple, code_block).
FuzzStepFn = Callable[[int, str, str], Tuple[Tuple[str, ...], str]]


def _fuzz_producer_templates() -> List[Tuple[str, Callable[[str], Tuple[Tuple[str, ...], str]]]]:
    return [
        ("tag_direct", lambda v: ((), f"{v} = TagA()")),
        ("tag_list", lambda v: ((), f"{v} = [TagB(), TagA()][-1]")),
        ("tag_dict_fromkeys", lambda v: ((), f"{v} = dict.fromkeys(['k'], TagA())['k']")),
        (
            "tag_od_fromkeys",
            lambda v: (
                ("import collections",),
                f"{v} = collections.OrderedDict.fromkeys(['k'], TagA())['k']",
            ),
        ),
        (
            "tag_subdict_super",
            lambda v: (
                (),
                f"class _P_MD(dict):\n    def getv(self, k): return super().__getitem__(k)\n"
                f"{v} = _P_MD({{'k': TagA()}}).getv('k')",
            ),
        ),
        (
            "tag_closure_cell",
            lambda v: (
                (),
                f"def _p_mk(x):\n    def _f(): return x\n    return _f\n"
                f"{v} = _p_mk(TagA()).__closure__[0].cell_contents",
            ),
        ),
        (
            "tag_fn_defaults",
            lambda v: ((), f"def _p_fd(x=TagA()): return x\n{v} = _p_fd.__defaults__[0]"),
        ),
        (
            "tag_fn_dunder_call",
            lambda v: ((), f"def _p_fc(x): return x\n{v} = _p_fc.__call__(TagA())"),
        ),
        (
            "tag_exc_args",
            lambda v: (
                (),
                f"try:\n    raise ValueError(TagA())\nexcept ValueError as _pe:\n    {v} = _pe.args[0]",
            ),
        ),
        (
            "tag_gen_yield",
            lambda v: ((), f"def _p_g(): yield TagA()\n{v} = next(_p_g())"),
        ),
        (
            "tag_legacy_seq",
            lambda v: (
                (),
                f"class _P_Seq:\n    def __getitem__(self, i):\n"
                f"        if i == 0: return TagA()\n        raise IndexError\n"
                f"{v} = [*_P_Seq()][0]",
            ),
        ),
        (
            "tag_dataclass",
            lambda v: (
                ("import dataclasses",),
                f"@dataclasses.dataclass\nclass _P_DC:\n    x: object\n"
                f"{v} = dataclasses.asdict(_P_DC(TagA()))['x']",
            ),
        ),
        (
            "tag_namedtuple",
            lambda v: (
                ("import collections",),
                f"_P_NT = collections.namedtuple('_P_NT', ['x'])\n{v} = _P_NT(TagA()).x",
            ),
        ),
        (
            "tag_enum_val",
            lambda v: (
                ("import enum",),
                f"class _P_E(enum.Enum):\n    A = TagA()\n{v} = _P_E.A.value",
            ),
        ),
        (
            "tag_list_dunder_call",
            lambda v: ((), f"{v} = list.__call__([TagA()])[0]"),
        ),
    ]


def _fuzz_step_templates() -> List[Tuple[str, FuzzStepFn]]:
    return [
        (
            "list_slice_rev",
            lambda i, a, b: ((), f"_t{i} = [TagB(), {a}][::-1]\n{b} = _t{i}[0]"),
        ),
        (
            "star_unpack_list",
            lambda i, a, b: ((), f"_t{i} = [*[{a}]]\n{b} = _t{i}[0]"),
        ),
        (
            "dict_pipe_merge",
            lambda i, a, b: ((), f"_t{i} = {{'a': TagB()}} | {{'k': {a}}}\n{b} = _t{i}['k']"),
        ),
        (
            "dict_view_rev",
            lambda i, a, b: ((), f"_t{i} = {{'k': {a}}}\n{b} = next(reversed(_t{i}.values()))"),
        ),
        (
            "set_copy_iter",
            lambda i, a, b: ((), f"_t{i} = {{{a}}}.copy()\n{b} = next(iter(_t{i}))"),
        ),
        (
            "unbound_list_pop",
            lambda i, a, b: ((), f"_t{i} = [{a}]\n{b} = list.pop(_t{i})"),
        ),
        (
            "sublist_super_append",
            lambda i, a, b: (
                (),
                f"class _SL{i}(list):\n    def push(self, x): super().append(x)\n"
                f"_t{i} = _SL{i}()\n_t{i}.push({a})\n{b} = _t{i}[0]",
            ),
        ),
        (
            "box_attr_and_vars",
            lambda i, a, b: (
                (),
                f"class _BX{i}:\n    def __init__(self, v): self.v = v\n"
                f"{b} = vars(_BX{i}({a}))['v']",
            ),
        ),
        (
            "box_dunder_call_cls",
            lambda i, a, b: (
                (),
                f"class _BC{i}:\n    def __init__(self, v): self.v = v\n"
                f"{b} = _BC{i}.__call__({a}).v",
            ),
        ),
        (
            "bound_method_dunder_call",
            lambda i, a, b: (
                (),
                f"class _BM{i}:\n    def __init__(self, v): self.v = v\n"
                f"    def get(self): return self.v\n"
                f"{b} = _BM{i}({a}).get.__call__()",
            ),
        ),
        (
            "property_roundtrip",
            lambda i, a, b: (
                (),
                f"class _PR{i}:\n    def __init__(self): self._v = None\n"
                f"    @property\n    def v(self): return self._v\n"
                f"    @v.setter\n    def v(self, x): self._v = x\n"
                f"_p{i} = _PR{i}()\n_p{i}.v = {a}\n{b} = _p{i}.v",
            ),
        ),
        (
            "descriptor_roundtrip",
            lambda i, a, b: (
                (),
                f"class _D{i}:\n    def __set__(self, inst, val): inst._dv = val\n"
                f"    def __get__(self, inst, owner=None): return inst._dv\n"
                f"class _H{i}:\n    x = _D{i}()\n"
                f"_h{i} = _H{i}()\n_h{i}.x = {a}\n{b} = _h{i}.x",
            ),
        ),
        (
            "gen_send_roundtrip",
            lambda i, a, b: (
                (),
                f"def _gs{i}():\n    _x = yield None\n    yield _x\n"
                f"_gi{i} = _gs{i}()\nnext(_gi{i})\n{b} = _gi{i}.send({a})",
            ),
        ),
        (
            "gen_yield_from_ret",
            lambda i, a, b: (
                (),
                f"def _gy1_{i}(v):\n    yield TagB()\n    return v\n"
                f"def _gy2_{i}(v):\n    _r = yield from _gy1_{i}(v)\n    yield _r\n"
                f"_gi{i} = _gy2_{i}({a})\nnext(_gi{i})\n{b} = next(_gi{i})",
            ),
        ),
        (
            "exc_raise_catch",
            lambda i, a, b: (
                (),
                f"try:\n    raise RuntimeError({a})\n"
                f"except RuntimeError as _e{i}:\n    {b} = _e{i}.args[0]",
            ),
        ),
        (
            "context_manager",
            lambda i, a, b: (
                (),
                f"class _CM{i}:\n    def __init__(self, v): self.v = v\n"
                f"    def __enter__(self): return self.v\n"
                f"    def __exit__(self, *args): return False\n"
                f"with _CM{i}({a}) as {b}:\n    pass",
            ),
        ),
        (
            "match_seq_and_map",
            lambda i, a, b: (
                (),
                f"match {{'k': [{a}]}}:\n    case {{'k': [{b}]}}:\n        pass",
            ),
        ),
        (
            "partial_call",
            lambda i, a, b: (
                ("import functools",),
                f"def _pf{i}(x, y): return y\n" f"{b} = functools.partial(_pf{i}, TagB())({a})",
            ),
        ),
        (
            "operator_methodcaller",
            lambda i, a, b: (
                ("import operator",),
                f"def _mf{i}(x): return x\n"
                f"{b} = operator.methodcaller('__call__', {a})(_mf{i})",
            ),
        ),
        (
            "operator_attrgetter",
            lambda i, a, b: (
                ("import operator",),
                f"class _AG{i}:\n    def __init__(self, v): self.v = v\n"
                f"{b} = operator.attrgetter('v')(_AG{i}({a}))",
            ),
        ),
        (
            "itertools_chain_islice",
            lambda i, a, b: (
                ("import itertools",),
                f"{b} = next(itertools.islice(itertools.chain([TagB()], [{a}]), 1, 2))",
            ),
        ),
        (
            "map_filter_lambda",
            lambda i, a, b: (
                (),
                f"{b} = list(filter(lambda x: x is not None, map(lambda x: x, [{a}])))[0]",
            ),
        ),
        (
            "legacy_getitem_star",
            lambda i, a, b: (
                (),
                f"class _SQ{i}:\n    def __init__(self, v): self.v = v\n"
                f"    def __getitem__(self, idx):\n"
                f"        if idx == 0: return self.v\n        raise IndexError\n"
                f"{b} = [*_SQ{i}({a})][0]",
            ),
        ),
        (
            "star_kwargs_forward",
            lambda i, a, b: (
                (),
                f"def _kw{i}(**kw): return kw['k']\n"
                f"def _fw{i}(*args, **kw): return _kw{i}(**kw)\n"
                f"{b} = _fw{i}(**{{'k': {a}}})",
            ),
        ),
        (
            "walrus_ternary",
            lambda i, a, b: ((), f"{b} = (_w{i} := {a}) if True else TagB()"),
        ),
        (
            "sorted_key_hook",
            lambda i, a, b: (
                (),
                f"class _K{i}:\n    def __init__(self, v): self.v = v\n"
                f"    def __lt__(self, other): return False\n"
                f"{b} = sorted([_K{i}({a})])[0].v",
            ),
        ),
    ]


FUZZ_WRAPPERS: Tuple[str, ...] = ("top", "fn", "nested_fn", "method", "loop", "try", "gen", "fire")


def iter_matrix_cases(
    tiers: Sequence[str] = ALL_MATRIX_TIERS,
    lifo_mod: int = 100,
    k0_mod: int = 100,
) -> Iterable[BenchCase]:
    """Yield structured combinatorial cases for the requested tier names."""
    selected = set(tiers)

    if "corners" in selected:
        for cname, imps, body in T27_CORNERS:
            for wname in T27_WRAPS:
                cid = f"corners_{cname}__{wname}"
                src = PREAMBLE + _wrap_t27(wname, imps, body)
                yield BenchCase(
                    cid=cid,
                    tier="corners",
                    fam=f"corners:{cname}",
                    code=src,
                    check_lifo=(wname in ("top", "fn", "method", "fire_after")),
                    check_k0=(wname in ("top", "fn")),
                )

    if "containers" in selected:
        for p_name, p_code in T28_PRODUCERS:
            for tr_name, tr_code in T28_TRANSFORMS:
                for sk_name, sk_code in T28_SINKS:
                    core = f"{p_code}\n{tr_code}\n{sk_code}"
                    for ctx in T28_CONTEXTS:
                        cid = f"containers_{p_name}__{tr_name}__{sk_name}__{ctx}"
                        hval = _stable_mod(cid, max(lifo_mod, k0_mod, 1))
                        yield BenchCase(
                            cid=cid,
                            tier="containers",
                            fam=f"containers:{p_name}+{tr_name}",
                            code=PREAMBLE + _wrap_ctx(ctx, core),
                            check_lifo=(lifo_mod > 0 and hval % lifo_mod == 0),
                            check_k0=(k0_mod > 0 and hval % k0_mod == 1),
                        )

    if "objects" in selected:
        for sh_name, sh_code in T29_SHAPES:
            for op_name, op_code in T29_OPS:
                for cr_name, cr_setup, cr_extract in T29_CARRIERS:
                    core = f"{sh_code}\n{cr_setup}\n{op_code}\n{cr_extract}"
                    for ctx in T29_CONTEXTS:
                        cid = f"objects_{sh_name}__{op_name}__{cr_name}__{ctx}"
                        hval = _stable_mod(cid, max(lifo_mod, k0_mod, 1))
                        yield BenchCase(
                            cid=cid,
                            tier="objects",
                            fam=f"objects:{sh_name}+{op_name}",
                            code=PREAMBLE + _wrap_ctx(ctx, core),
                            check_lifo=(lifo_mod > 0 and hval % lifo_mod == 0),
                            check_k0=(k0_mod > 0 and hval % k0_mod == 1),
                        )

    if "controlflow" in selected:
        for p_name, p_code in T30_PRODUCERS:
            for c_name, c_code in T30_CONDUITS:
                for k_name, k_code in T30_CONSUMERS:
                    core = f"{p_code}\n{c_code}\n{k_code}"
                    for ctx in T30_CONTEXTS:
                        cid = f"controlflow_{p_name}__{c_name}__{k_name}__{ctx}"
                        hval = _stable_mod(cid, max(lifo_mod, k0_mod, 1))
                        yield BenchCase(
                            cid=cid,
                            tier="controlflow",
                            fam=f"controlflow:{p_name}+{c_name}",
                            code=PREAMBLE + _wrap_ctx(ctx, core),
                            check_lifo=(lifo_mod > 0 and hval % lifo_mod == 0),
                            check_k0=(k0_mod > 0 and hval % k0_mod == 1),
                        )

    if "pipelines" in selected:
        for p_name, p_code in T31_PRODUCERS:
            for pi_name, pi_code in T31_PIPES:
                for k_name, k_code in T31_CONSUMERS:
                    core = f"{p_code}\n{pi_code}\n{k_code}"
                    for ctx in T31_CONTEXTS:
                        cid = f"pipelines_{p_name}__{pi_name}__{k_name}__{ctx}"
                        hval = _stable_mod(cid, max(lifo_mod, k0_mod, 1))
                        yield BenchCase(
                            cid=cid,
                            tier="pipelines",
                            fam=f"pipelines:{p_name}+{pi_name}",
                            code=PREAMBLE + _wrap_ctx(ctx, core),
                            check_lifo=(lifo_mod > 0 and hval % lifo_mod == 0),
                            check_k0=(k0_mod > 0 and hval % k0_mod == 1),
                        )


def iter_fuzz_cases(
    count: int,
    *,
    seed: int = 0,
    min_steps: int = 2,
    max_steps: int = 4,
    lifo_rate: float = 0.1,
    k0_rate: float = 0.05,
) -> Iterable[BenchCase]:
    """Generate ``count`` reproducible random multi-step Python programs."""
    rng = random.Random(seed)
    producers = _fuzz_producer_templates()
    steps = _fuzz_step_templates()
    lo = max(1, min_steps)
    hi = max(lo, max_steps)

    for idx in range(count):
        p_name, p_fn = rng.choice(producers)
        n_steps = rng.randint(lo, hi)
        chosen = [rng.choice(steps) for _ in range(n_steps)]
        wrap = rng.choice(FUZZ_WRAPPERS)

        imports: List[str] = []
        blocks: List[str] = []

        p_imps, p_block = p_fn("_v0")
        imports.extend(p_imps)
        blocks.append(p_block)

        step_names: List[str] = []
        for s_idx, (s_name, s_fn) in enumerate(chosen):
            step_names.append(s_name)
            in_var = f"_v{s_idx}"
            out_var = f"_v{s_idx + 1}"
            s_imps, s_block = s_fn(s_idx, in_var, out_var)
            imports.extend(s_imps)
            blocks.append(s_block)

        blocks.append(f"OUT_val = _v{n_steps}")
        unique_imports = list(dict.fromkeys(imports))
        imp_hdr = ("\n".join(unique_imports) + "\n") if unique_imports else ""
        core = "\n".join(blocks)
        code = PREAMBLE + imp_hdr + _wrap_ctx(wrap, core)
        cid = f"fuzz_s{seed}_{idx:06d}_{p_name}__{'__'.join(step_names)}__{wrap}"
        fam = f"fuzz:{p_name}+{'+'.join(step_names[:2])}"
        yield BenchCase(
            cid=cid,
            tier="fuzz",
            fam=fam,
            code=code,
            check_lifo=(rng.random() < lifo_rate),
            check_k0=(rng.random() < k0_rate),
        )


# ============================================================================
# CPython Oracle + PyFlow k-CFA Checker
# ============================================================================


def run_cpython_oracle(code: str) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Execute ``code`` under CPython and return ``(tag_name, called_marks, error)``."""
    ns: Dict[str, object] = {}
    try:
        exec(compile(code, "<kcfa-fuzzer>", "exec", dont_inherit=True), ns, ns)
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"
    val = ns.get("OUT_val")
    tag = type(val).__name__ if type(val).__name__ in TAG_NAMES else None
    marks = sorted(set(ns.get("__MARKS__", [])))
    return tag, marks, None


_PA_CLS = None
_WORKER_K = 1


def _init_worker(k: int = 1) -> None:
    global _PA_CLS, _WORKER_K
    from pyflow.analysis.alias.kcfa import PointerAnalysis

    _PA_CLS = PointerAnalysis
    _WORKER_K = k


def _extract_pts_tags(pts: Sequence[str]) -> set:
    found = set()
    for entry in pts:
        is_inst = "AllocKind.INSTANCE" in entry
        for t in TAG_NAMES:
            if (
                f"{t}()" in entry
                or f"Instance({t}" in entry
                or (is_inst and (f"<{t}>" in entry or f".{t}>" in entry))
            ):
                found.add(t)
    return found


def _extract_called_simples(call_edges) -> set:
    names = set()
    for _, callee in call_edges:
        s = str(callee)
        if "@Ctx[" in s:
            s = s.split("@Ctx[", 1)[0]
        if s.startswith("Scope[fn "):
            s = s[len("Scope[fn ") :]
            if s.startswith("[") and "] " in s:
                s = s.split("] ", 1)[1]
        if "(" in s:
            head = s.split("(", 1)[0]
            tok = head.strip().split()[-1]
            names.add(tok)
    return names


def check_single_case(
    case: BenchCase, *, k: Optional[int] = None
) -> Tuple[str, str, str, List[dict]]:
    """Run CPython oracle + PyFlow k-CFA soundness checks for one ``BenchCase``."""
    tag, marks, err = run_cpython_oracle(case.code)
    if err is not None:
        return case.cid, case.fam, "rt_error", [{"kind": "RT_ERROR", "err": err}]
    if tag is None:
        return case.cid, case.fam, "no_tag", [{"kind": "NO_TAG"}]

    if _PA_CLS is None:
        _init_worker(1 if k is None else k)
    PA = _PA_CLS
    k_val = _WORKER_K if k is None else k
    issues: List[dict] = []

    try:
        res_fifo = PA(case.code, k=k_val, worklist_policy="fifo").run()
    except Exception as exc:
        return (
            case.cid,
            case.fam,
            "crash",
            [{"kind": "CRASH", "cfg": f"k{k_val}-fifo", "err": f"{type(exc).__name__}: {exc}"}],
        )

    pts_fifo = res_fifo.points_to("OUT_val")
    tags_fifo = _extract_pts_tags(pts_fifo)
    complete_fifo = bool(res_fifo.complete)

    if tag not in tags_fifo:
        issues.append(
            {
                "kind": ("SOUND_PTS_UNSOUND_COMPLETE" if complete_fifo else "SOUND_PTS_INCOMPLETE"),
                "cfg": f"k{k_val}-fifo",
                "var": "OUT_val",
                "missing_tag": tag,
                "complete": complete_fifo,
                "sample": sorted(pts_fifo)[:5],
            }
        )

    invalid_calls = [u for u in res_fifo.unknown_details() if u.get("kind") == "invalid_call"]
    if invalid_calls:
        issues.append(
            {
                "kind": "FALSE_INVALID_CALL",
                "cfg": f"k{k_val}-fifo",
                "count": len(invalid_calls),
                "sample": invalid_calls[0],
            }
        )

    if marks:
        called = _extract_called_simples(res_fifo.call_edges())
        for m in marks:
            simple = m.split(".")[-1]
            if simple not in called:
                issues.append(
                    {
                        "kind": (
                            "SOUND_CALL_UNSOUND_COMPLETE"
                            if complete_fifo
                            else "SOUND_CALL_INCOMPLETE"
                        ),
                        "cfg": f"k{k_val}-fifo",
                        "missing_fn": m,
                        "simple": simple,
                    }
                )

    if case.check_lifo:
        try:
            res_lifo = PA(case.code, k=k_val, worklist_policy="lifo").run()
            pts_lifo = res_lifo.points_to("OUT_val")
            if set(pts_fifo) != set(pts_lifo):
                issues.append(
                    {
                        "kind": "ORDER_INV_PTS",
                        "fifo_only": sorted(set(pts_fifo) - set(pts_lifo))[:4],
                        "lifo_only": sorted(set(pts_lifo) - set(pts_fifo))[:4],
                    }
                )
            if bool(res_lifo.complete) != complete_fifo:
                issues.append(
                    {
                        "kind": "ORDER_INV_COMPLETE",
                        "fifo": complete_fifo,
                        "lifo": bool(res_lifo.complete),
                    }
                )
        except Exception as exc:
            issues.append(
                {
                    "kind": "CRASH",
                    "cfg": f"k{k_val}-lifo",
                    "err": f"{type(exc).__name__}: {exc}",
                }
            )

    if case.check_k0 and k_val != 0:
        try:
            res_k0 = PA(case.code, k=0, worklist_policy="fifo").run()
            pts_k0 = res_k0.points_to("OUT_val")
            tags_k0 = _extract_pts_tags(pts_k0)
            if tag not in tags_k0 and bool(res_k0.complete):
                issues.append(
                    {
                        "kind": "K0_UNSOUND_COMPLETE",
                        "var": "OUT_val",
                        "missing_tag": tag,
                    }
                )
        except Exception as exc:
            issues.append(
                {
                    "kind": "CRASH",
                    "cfg": "k0-fifo",
                    "err": f"{type(exc).__name__}: {exc}",
                }
            )

    return case.cid, case.fam, "ok", issues


def _dry_run_worker(case: BenchCase) -> Tuple[str, str, Optional[str]]:
    tag, _, err = run_cpython_oracle(case.code)
    if err is not None:
        return case.cid, "rt_error", err
    if tag is None:
        return case.cid, "no_tag", "OUT_val not a Tag"
    return case.cid, "ok", None


def run_suite(
    cases: Sequence[BenchCase],
    *,
    workers: int = 1,
    k: int = 1,
    dry_run: bool = False,
    quiet: bool = False,
) -> dict:
    """Execute ``cases`` (in-process if ``workers <= 1``, else via ``multiprocessing.Pool``)."""
    tier_counts = Counter(c.tier for c in cases)
    t0 = time.monotonic()

    if dry_run:
        statuses: Counter = Counter()
        errs: List[Tuple[str, str]] = []
        if workers <= 1:
            results_iter = (_dry_run_worker(c) for c in cases)
            for cid, st, err in results_iter:
                statuses[st] += 1
                if err is not None and len(errs) < 30:
                    errs.append((cid, err))
        else:
            with mp.Pool(processes=workers) as pool:
                for cid, st, err in pool.imap_unordered(_dry_run_worker, cases, chunksize=512):
                    statuses[st] += 1
                    if err is not None and len(errs) < 30:
                        errs.append((cid, err))
        elapsed = time.monotonic() - t0
        return {
            "mode": "dry_run",
            "total": len(cases),
            "elapsed_sec": round(elapsed, 2),
            "tier_breakdown": dict(sorted(tier_counts.items())),
            "statuses": dict(statuses),
            "errors": [{"cid": cid, "err": err} for cid, err in errs],
        }

    statuses = Counter()
    issue_benches: Counter = Counter()
    clusters: Dict[str, dict] = {}
    rt_errors: List[dict] = []
    done = 0
    report_step = 500 if len(cases) <= 10000 else 10000

    def _consume(cid: str, fam: str, st: str, issues: List[dict]) -> None:
        nonlocal done
        done += 1
        statuses[st] += 1
        seen_kinds = set()
        for iss in issues:
            kind = iss["kind"]
            seen_kinds.add(kind)
            if kind in ("RT_ERROR", "NO_TAG") and len(rt_errors) < 20:
                rt_errors.append({"cid": cid, "fam": fam, "issue": iss})
            subkey = (
                f"{kind} :: {fam}"
                if kind not in ("SOUND_CALL_UNSOUND_COMPLETE", "SOUND_CALL_INCOMPLETE")
                else f"{kind} :: {fam.split(':')[0]}:{iss.get('missing_fn')}"
            )
            entry = clusters.get(subkey)
            if entry is None:
                entry = {"count": 0, "samples": []}
                clusters[subkey] = entry
            entry["count"] += 1
            if len(entry["samples"]) < 3:
                entry["samples"].append({"cid": cid, "fam": fam, "issue": iss})
        for kind_name in seen_kinds:
            issue_benches[kind_name] += 1
        if not quiet and (done % report_step == 0 or done == len(cases)):
            dt = time.monotonic() - t0
            rate = done / max(dt, 1e-6)
            print(
                f"[{done}/{len(cases)}] {dt:.1f}s ({rate:.0f}/s) "
                f"statuses={dict(statuses)} issue_benches={dict(issue_benches)}",
                flush=True,
            )

    if workers <= 1:
        _init_worker(k)
        for case in cases:
            _consume(*check_single_case(case, k=k))
    else:
        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(k,)) as pool:
            for res in pool.imap_unordered(check_single_case, cases, chunksize=128):
                _consume(*res)

    elapsed = time.monotonic() - t0
    return {
        "mode": "kcfa",
        "k": k,
        "total": len(cases),
        "elapsed_sec": round(elapsed, 2),
        "tier_breakdown": dict(sorted(tier_counts.items())),
        "statuses": dict(statuses),
        "issue_benches": dict(issue_benches),
        "rt_error_samples": rt_errors,
        "cluster_count": len(clusters),
        "clusters": clusters,
    }


def _parse_tiers(raw: str) -> List[str]:
    text = raw.strip().lower()
    if text in ("", "none"):
        return []
    if text == "all":
        return list(ALL_MATRIX_TIERS)
    resolved: List[str] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in TIER_ALIASES:
            valid = ", ".join(["all", "none", *ALL_MATRIX_TIERS])
            raise argparse.ArgumentTypeError(f"Unknown tier {tok!r}; choose from: {valid}")
        canonical = TIER_ALIASES[tok]
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "CPython-grounded differential soundness fuzzer & microbenchmark runner for PyFlow k-CFA."
        )
    )
    ap.add_argument(
        "--tiers",
        type=str,
        default="corners",
        help=(
            "Comma-separated matrix tiers to run: corners, containers, objects, controlflow, "
            "pipelines, all, or none (default: corners; use 'all' for full 205,860-case sweep)."
        ),
    )
    ap.add_argument(
        "--fuzz",
        type=int,
        default=0,
        help="Generate N random multi-step chain programs in addition to selected tiers.",
    )
    ap.add_argument(
        "--min-steps",
        type=int,
        default=2,
        help="Minimum transform chain length in --fuzz mode (default: 2).",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=4,
        help="Maximum transform chain length in --fuzz mode (default: 4).",
    )
    ap.add_argument(
        "--sample",
        type=int,
        default=0,
        help="If > 0, deterministically sample N cases from the generated matrix cases.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PRNG seed for --fuzz and --sample (default: 0).",
    )
    ap.add_argument(
        "--k",
        type=int,
        default=1,
        help="Context-sensitivity depth k for PointerAnalysis (default: 1).",
    )
    ap.add_argument(
        "--lifo-rate",
        type=float,
        default=0.1,
        help="Fraction of --fuzz cases checked for FIFO vs LIFO invariance (default: 0.1).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(14, os.cpu_count() or 4),
        help="Number of parallel worker processes (use 1 for in-process execution).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate generated programs under CPython oracle only (skip PyFlow k-CFA).",
    )
    ap.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to write JSON summary report.",
    )
    ap.add_argument(
        "--dump-case",
        type=str,
        default="",
        help="Print generated source code for the matching case ID and exit.",
    )
    ap.add_argument(
        "--fail-on-issues",
        action="store_true",
        help="Exit with code 1 if any soundness, crash, or order-invariance issue is reported.",
    )
    args = ap.parse_args(argv)

    selected_tiers = _parse_tiers(args.tiers)
    cases: List[BenchCase] = []
    if selected_tiers:
        matrix_cases = list(iter_matrix_cases(tiers=selected_tiers))
        if args.sample > 0 and args.sample < len(matrix_cases):
            rng = random.Random(args.seed)
            matrix_cases = rng.sample(matrix_cases, args.sample)
        cases.extend(matrix_cases)
    if args.fuzz > 0:
        cases.extend(
            iter_fuzz_cases(
                args.fuzz,
                seed=args.seed,
                min_steps=args.min_steps,
                max_steps=args.max_steps,
                lifo_rate=args.lifo_rate,
            )
        )

    if not cases:
        ap.error("No cases selected; pass --tiers <tiers> and/or --fuzz <N>.")

    if args.dump_case:
        for c in cases:
            if c.cid == args.dump_case:
                print(c.code)
                return 0
        print(f"Case ID not found: {args.dump_case}")
        return 2

    tier_counts = Counter(c.tier for c in cases)
    print(
        f"Prepared {len(cases)} CPython-grounded k-CFA test cases. "
        f"Tiers: {dict(sorted(tier_counts.items()))}",
        flush=True,
    )

    summary = run_suite(cases, workers=args.workers, k=args.k, dry_run=args.dry_run)
    if args.dry_run:
        print(
            f"CPython dry-run finished in {summary['elapsed_sec']:.2f}s: "
            f"statuses={summary['statuses']}",
            flush=True,
        )
        for err in summary["errors"]:
            print(f"  ERR {err['cid']}: {err['err']}")
        bad = summary["statuses"].get("rt_error", 0) + summary["statuses"].get("no_tag", 0)
        return 0 if bad == 0 else 1

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nSaved summary to {args.output}", flush=True)

    clusters = summary["clusters"]
    if clusters:
        print(f"\nTop clusters ({len(clusters)} total):", flush=True)
        for key, val in sorted(clusters.items(), key=lambda kv: (-kv[1]["count"], kv[0]))[:45]:
            print(f"  {val['count']:5d}  {key}")

    has_issues = bool(summary["issue_benches"]) or summary["statuses"].get("crash", 0) > 0
    if args.fail_on_issues and has_issues:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
