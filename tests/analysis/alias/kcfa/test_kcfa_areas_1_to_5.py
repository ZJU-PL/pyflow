from pathlib import Path
import textwrap

from pyflow.analysis.alias.kcfa import PointerAnalysis


def _points(result, name: str) -> set[str]:
    return set(result.points_to(name))


def test_builtin_class_getitem_returns_class_and_is_complete() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            ListOfInt = list[int]
            DictMap = dict[str, int]
            TupleOfStr = tuple[str, ...]
            xs = ListOfInt([1])
            d = DictMap()
            d["k"] = xs
            read_xs = d["k"]
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "xs") <= _points(result, "read_xs")


def test_interprocedural_raise_flows_into_try_except() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class CustomError(Exception):
                pass

            err = CustomError()

            def deeper():
                raise err

            try:
                deeper()
            except CustomError as exc:
                captured = exc
        """)).run()

    assert _points(result, "err") <= _points(result, "captured")


def test_caught_exception_does_not_leak_into_non_raising_callees() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class OuterErr(Exception):
                pass

            class InnerErr(Exception):
                pass

            def inner_worker():
                try:
                    raise InnerErr()
                except InnerErr as e:
                    return e

            try:
                out = inner_worker()
                raise OuterErr()
            except OuterErr:
                pass
        """)).run()

    out_pts = _points(result, "out")
    assert any("InnerErr" in obj for obj in out_pts)
    assert not any("OuterErr" in obj for obj in out_pts)


def test_starred_class_base_inherits_methods_from_tuple_elements() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Tag:
                pass

            class Mixin:
                def build(self):
                    return Tag()

            Bases = (Mixin,)

            class Combined(*Bases):
                pass

            out = Combined().build()
        """)).run()

    assert any("Tag()" in obj for obj in _points(result, "out"))
    assert any(r["kind"] == "starred_class_base" for r in result.incomplete_reasons())


def test_ssa_dominator_guard_narrowing_is_not_none_and_isinstance() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class A:
                def handle(self):
                    return A()

            class B:
                def handle(self):
                    return B()

            def invoke_optional(cb):
                if cb is not None:
                    return cb()
                return 0

            def maker():
                return A()

            opt_res = invoke_optional(None)
            opt_res = invoke_optional(maker)

            def dispatch(obj):
                if isinstance(obj, A):
                    return obj.handle()
                return 0

            item = A()
            if __name__:
                item = B()
            dispatched = dispatch(item)
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert any("A()" in obj for obj in _points(result, "opt_res"))
    disp_pts = _points(result, "dispatched")
    assert any("A()" in obj for obj in disp_pts)
    assert not any("B()" in obj for obj in disp_pts)


def test_ssa_guard_narrowing_after_early_return_on_is_none() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Marker:
                def ping(self):
                    return self

            def use_if_present(val):
                if val is None:
                    return 0
                return val.ping()

            m = Marker()
            res = use_if_present(None)
            res = use_if_present(m)
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "res")


def test_pep420_namespace_package_imports(tmp_path: Path) -> None:
    (tmp_path / "ns_root" / "sub").mkdir(parents=True)
    (tmp_path / "ns_root" / "sub" / "mod.py").write_text(
        textwrap.dedent("""
            class Widget:
                pass

            def create_widget():
                return Widget()
        """),
        encoding="utf-8",
    )
    entry = tmp_path / "app.py"
    entry.write_text(
        textwrap.dedent("""
            import ns_root
            import ns_root.sub.mod
            from ns_root.sub import mod

            w1 = ns_root.sub.mod.create_widget()
            w2 = mod.create_widget()
        """),
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("w1")
    assert result.points_to("w2")


def test_ssa_assert_callable_and_compound_and_guards() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Box:
                def value(self):
                    return Box()

            def build_box():
                return Box()

            def via_assert(x):
                assert x is not None
                return x.value()

            b = Box()
            a_out = via_assert(b if __name__ else None)

            def call_only(cb):
                if callable(cb):
                    return cb()
                return 0

            c_out = call_only(123 if __name__ else build_box)

            def pair_guard(x, y):
                if x is not None and y is not None:
                    return (x.value(), y.value())
                return 0

            p_out = pair_guard(b if __name__ else None, b if __name__ else None)
        """)).run()

    assert result.complete
    assert not result.unknown_details()
    assert any("Box()" in obj for obj in _points(result, "a_out"))
    assert any("Box()" in obj for obj in _points(result, "c_out"))
    assert result.points_to("p_out")


def test_multi_hop_unhandled_raise_propagates_to_outer_try() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Boom(Exception):
                pass

            err = Boom()

            def leaf():
                raise err

            def middle():
                return leaf()

            try:
                middle()
            except Boom as exc:
                seen = exc
        """)).run()

    assert _points(result, "err") <= _points(result, "seen")


def test_collections_abc_and_annotationlib_resolve_cleanly(tmp_path: Path) -> None:
    (tmp_path / "collections").mkdir()
    entry = tmp_path / "app.py"
    entry.write_text(
        textwrap.dedent("""
            from collections.abc import Callable, Iterable, Iterator, Mapping
            import annotationlib

            ann = annotationlib.get_annotations(Mapping)
            sub_m = Mapping[str, Iterator]
            rep = annotationlib.type_repr(Callable)
        """),
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("ann")
    assert result.points_to("sub_m")
    assert result.points_to("rep")


def test_isinstance_guard_keeps_abc_virtual_subclass_and_protocol() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            from abc import ABC, ABCMeta
            from typing import Protocol, runtime_checkable

            class LegacyABC(metaclass=ABCMeta):
                pass

            class VirtualImpl:
                def run(self):
                    return VirtualImpl()

            LegacyABC.register(VirtualImpl)

            @runtime_checkable
            class Runner(Protocol):
                def run(self): ...

            class Duck:
                def run(self):
                    return Duck()

            def dispatch_abc(x):
                if isinstance(x, LegacyABC):
                    return x.run()
                return None

            def dispatch_proto(x):
                if isinstance(x, Runner):
                    return x.run()
                return None

            abc_out = dispatch_abc(VirtualImpl())
            proto_out = dispatch_proto(Duck())
        """)).run()

    assert result.complete
    assert any("VirtualImpl()" in obj for obj in _points(result, "abc_out"))
    assert any("Duck()" in obj for obj in _points(result, "proto_out"))


def test_callable_guard_keeps_dynamic_and_metaclass_call() -> None:
    result = PointerAnalysis(textwrap.dedent("""
            class Box:
                pass

            class MetaCallable(type):
                def __call__(cls, *args, **kwargs):
                    return Box()

            class DynamicHost:
                pass

            def dyn_call(self, v):
                return v

            DynamicHost.__call__ = dyn_call

            class MetaTarget(metaclass=MetaCallable):
                pass

            def invoke_if_callable(obj, arg):
                if callable(obj):
                    return obj(arg)
                return None

            b = Box()
            dyn_out = invoke_if_callable(DynamicHost(), b)
            meta_out = invoke_if_callable(MetaTarget, b)
        """)).run()

    assert _points(result, "b") <= _points(result, "dyn_out")
    assert any("Box()" in obj for obj in _points(result, "meta_out"))


def test_generic_stub_bare_and_parameterized_decorator(tmp_path: Path) -> None:
    from pyflow.analysis.alias.kcfa.stubs.generator import ModuleSpec, render_module_stub

    stub_src = render_module_stub(
        "custom_deco_mod",
        ModuleSpec(
            functions={
                "deco": {"behavior": "decorator_wrapper", "params": "*args, **kwargs"},
            }
        ),
    )
    (tmp_path / "custom_deco_mod.py").write_text(stub_src, encoding="utf-8")
    entry = tmp_path / "app.py"
    entry.write_text(
        textwrap.dedent("""
            import custom_deco_mod

            class Marker:
                pass

            m = Marker()

            @custom_deco_mod.deco
            def bare_fn(x):
                return x

            @custom_deco_mod.deco(flag=True)
            def param_fn(x):
                return x

            bare_out = bare_fn(m)
            param_out = param_fn(m)
        """),
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "bare_out")
    assert _points(result, "m") <= _points(result, "param_out")
