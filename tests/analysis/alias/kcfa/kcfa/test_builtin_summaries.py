from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.builtin_handlers import (
    BuiltinAPIHandler,
    BuiltinSummaryManager,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.builtin_handlers.flow_specs import (
    FUNCTION_FLOW_SPECS,
    METHOD_FLOW_SPECS,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallStringContext
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinMethodObject,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import PointerAnalysisState


def test_builtin_summary_manager_requires_state_before_lookup():
    manager = BuiltinSummaryManager(Config())

    assert not manager.has_summary("list")
    assert manager.get_handler() is None


def test_builtin_summary_manager_delegates_to_current_handler():
    manager = BuiltinSummaryManager(Config())
    state = PointerAnalysisState()

    manager.set_state(state)

    assert isinstance(manager.get_handler(), BuiltinAPIHandler)
    assert manager.has_summary("list")
    assert manager.has_summary("iter")
    assert manager.has_summary("int")
    assert manager.has_summary("object")
    assert not manager.has_summary("definitely_not_builtin")


def test_declarative_flow_specs_preserve_precision_and_summary_registration():
    state = PointerAnalysisState()
    handler = BuiltinAPIHandler(state, Config())
    ctx = CallStringContext()
    manager = BuiltinSummaryManager(Config())
    manager.set_state(state)

    for fn_name in FUNCTION_FLOW_SPECS:
        assert manager.has_summary(fn_name)
        assert fn_name in handler._function_handlers
        assert handler.is_precise_builtin(
            BuiltinFunctionObject(
                context=ctx,
                alloc_site=AllocSite(f"<builtin:{fn_name}>", AllocKind.BUILTIN),
                function_name=fn_name,
            )
        )
        assert handler.is_precise_builtin(
            BuiltinClassObject(
                context=ctx,
                alloc_site=AllocSite(f"<builtin-cls:{fn_name}>", AllocKind.BUILTIN),
                builtin_name=fn_name,
            )
        )

    for method_name in METHOD_FLOW_SPECS:
        assert method_name in handler._method_handlers
        assert handler.is_precise_builtin(
            BuiltinMethodObject(
                context=ctx,
                alloc_site=AllocSite(f"<builtin-method:{method_name}>", AllocKind.BUILTIN),
                method_name=method_name,
                receiver=None,
            )
        )


def test_declarative_builtin_flow_specs_propagate_dunder_and_list_effects():
    res = PointerAnalysis("""
class MarkerA:
    pass


class MarkerB:
    pass


class IndexProbe:
    def __init__(self, sink, marker):
        self.sink = sink
        self.marker = marker

    def __index__(self):
        self.sink.append(self.marker)
        return 1


class NumericObj:
    def __init__(self, m):
        self.m = m

    def __int__(self):
        sink_int.append(self.m)
        return 2

    def __float__(self):
        sink_float.append(self.m)
        return 1.5

    def __str__(self):
        sink_str.append(self.m)
        return "num"

    def __repr__(self):
        sink_repr.append(self.m)
        return "NumericObj"

    def __hash__(self):
        sink_hash.append(self.m)
        return 7

    def __len__(self):
        sink_len.append(self.m)
        return 3

    def __bool__(self):
        sink_bool.append(self.m)
        return True

    def __abs__(self):
        return self.m

    def __round__(self, ndigits=None):
        return self.m

    def __pow__(self, other):
        return self.m

    def __complex__(self):
        return self.m


class RPowObj:
    def __init__(self, m):
        self.m = m

    def __rpow__(self, base):
        return self.m


sink_base = []
sink_hex = []
sink_find = []
sink_starts = []
sink_int = []
sink_float = []
sink_str = []
sink_repr = []
sink_hash = []
sink_len = []
sink_bool = []

ma = MarkerA()
mb = MarkerB()
obj = NumericObj(ma)
rp = RPowObj(mb)

_a = int(obj, base=IndexProbe(sink_base, ma))
_b = float(obj)
_c = str(obj)
_d = repr(obj)
_e = hash(obj)
_f = len(obj)
_g = bool(obj)
_h = hex(IndexProbe(sink_hex, mb))
_i = "abcde".find("b", IndexProbe(sink_find, ma))
_j = "abcde".startswith("a", IndexProbe(sink_starts, mb))

res_abs = abs(obj)
res_round = round(obj, IndexProbe(sink_base, ma))
res_pow = pow(1, rp)
res_complex = complex(obj)

items = [ma, mb]
rev_res = items.reverse()
elems = items[1]

out_base = sink_base[0]
out_hex = sink_hex[0]
out_find = sink_find[0]
out_starts = sink_starts[0]
out_int = sink_int[0]
out_float = sink_float[0]
out_str = sink_str[0]
out_repr = sink_repr[0]
out_hash = sink_hash[0]
out_len = sink_len[0]
out_bool = sink_bool[0]
""").run()

    assert res.complete
    ma_pts = set(res.points_to("ma"))
    mb_pts = set(res.points_to("mb"))
    assert ma_pts and mb_pts

    for var_name in (
        "out_base",
        "out_find",
        "out_int",
        "out_float",
        "out_str",
        "out_repr",
        "out_hash",
        "out_len",
        "out_bool",
        "res_abs",
        "res_round",
        "res_complex",
        "elems",
    ):
        assert ma_pts <= set(res.points_to(var_name)), f"{var_name} missed MarkerA"

    for var_name in ("out_hex", "out_starts", "res_pow", "elems"):
        assert mb_pts <= set(res.points_to(var_name)), f"{var_name} missed MarkerB"

    rev_pts = set(res.points_to("rev_res"))
    assert rev_pts and any("AllocKind.CONSTANT" in item for item in rev_pts)
    assert not (ma_pts & rev_pts) and not (mb_pts & rev_pts)
