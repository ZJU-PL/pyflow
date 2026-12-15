# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from pyflow.analysis.alias.kcfa import AliasStatus, PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import ParamContext
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import InstanceObject
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import ClassObject
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRefKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import (
    Config,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_SUMMARY_MAX_ITERATIONS,
)
from pyflow.analysis.alias.kcfa.analysis.dataflow.driver import (
    DataflowAnalysisDriver,
)
from pyflow.analysis.alias.kcfa.world.pipeline import Pipeline
from pyflow.analysis.alias.kcfa.world.namespace import (
    Namespace,
    NamespaceManager,
)
from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager


def _module_points_to(result, name: str) -> set[str]:
    return set().union(
        *(
            points_to
            for binding, points_to in result.bindings_for_name(name)
            if "<module " in binding
        )
    )


class TestBasicPointerAnalysis:

    def test_raised_exception_flows_to_caught_binding(self) -> None:
        source = """
error = ValueError()
try:
    raise error
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert result.points_to("error") <= result.points_to("alias")
        query = result.points_to_query("alias")
        assert query.complete is False

    def test_direct_exception_constructor_flows_to_caught_binding(self) -> None:
        source = """
try:
    raise ValueError()
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert result.points_to("alias")
        assert result.points_to_query("alias").complete is False

    def test_exception_flows_through_called_function_to_handler(self) -> None:
        source = """
error = ValueError()
def fail():
    raise error
try:
    fail()
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert result.points_to("error") <= result.points_to("alias")
        assert result.points_to_query("alias").complete is False

    def test_implicit_attribute_exception_marks_handler_query_incomplete(self) -> None:
        source = """
class Empty:
    pass
value = Empty()
try:
    missing = value.not_present
except AttributeError as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        query = result.points_to_query("alias")
        assert query.objects
        assert query.complete is False
        assert any(reason["kind"] == "implicit_exceptions_unmodeled" for reason in query.reasons)

    def test_class_definition_failure_in_try_has_unknown_exception_target(self) -> None:
        result = PointerAnalysis(
            "try:\n    class Invalid(1):\n        pass\n"
            "except TypeError as caught:\n    alias = caught\n"
        ).run()

        query = result.points_to_query("alias")
        assert query.objects
        assert query.complete is False
        assert any(reason["kind"] == "implicit_exceptions_unmodeled" for reason in query.reasons)

    def test_decorated_function_definition_in_try_marks_implicit_failure(self) -> None:
        result = PointerAnalysis(
            "def decorate(function):\n    return function\n"
            "try:\n    @decorate\n    def callback():\n        pass\n"
            "except Exception as caught:\n    alias = caught\n"
        ).run()

        query = result.points_to_query("alias")
        assert query.objects
        assert query.complete is False

    def test_user_exception_subclasses_are_constructed_and_raised(self) -> None:
        source = """
class CustomError(Exception):
    pass
try:
    raise CustomError
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert result.complete is False
        assert result.points_to("alias")
        assert all("<builtin_function" not in obj for obj in result.points_to("alias"))

    def test_qualified_exception_class_is_constructed_before_raise(self) -> None:
        source = """
class Errors:
    class Failure(Exception):
        pass
try:
    raise Errors.Failure
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert any("AllocKind.INSTANCE" in obj for obj in result.points_to("alias"))

    def test_parameter_raised_as_class_or_instance_keeps_instance_target(self) -> None:
        source = """
class CustomError(Exception):
    pass
def fail(error_type):
    raise error_type
try:
    fail(CustomError)
except Exception as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        query = result.points_to_query("alias")
        assert any("AllocKind.INSTANCE" in obj for obj in query.objects)
        assert query.complete is False
        assert any(reason["kind"] == "ambiguous_raise_value" for reason in query.reasons)

    def test_less_common_builtin_exception_classes_are_resolved(self) -> None:
        source = """
try:
    raise SystemExit
except BaseException as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        assert result.complete is False
        assert result.points_to("alias")
        assert all("<builtin_function" not in obj for obj in result.points_to("alias"))

    def test_bare_raise_with_invalid_constructor_marks_type_error_path(self) -> None:
        source = """
class NeedsArgument(Exception):
    def __init__(self, value):
        self.value = value
try:
    raise NeedsArgument
except TypeError as caught:
    alias = caught
"""
        result = PointerAnalysis(source).run()

        query = result.points_to_query("alias")
        assert query.objects
        assert query.complete is False
        assert any(reason["kind"] == "implicit_exceptions_unmodeled" for reason in query.reasons)

    def test_bare_raise_of_argument_requiring_builtin_marks_incomplete(self) -> None:
        result = PointerAnalysis(
            "try:\n    raise ExceptionGroup\n" "except TypeError as caught:\n    alias = caught\n"
        ).run()

        query = result.points_to_query("alias")
        assert query.objects
        assert query.complete is False

    def test_exception_cause_remains_reachable_from_caught_exception(self) -> None:
        source = """
cause = object()
try:
    raise ValueError() from cause
except Exception as caught:
    alias = caught
    chained = alias.__cause__
"""
        result = PointerAnalysis(source).run()

        assert result.points_to("cause") <= result.points_to("chained")
        assert result.points_to_query("chained").complete is False

        named_source = """
cause = object()
error = ValueError()
try:
    raise error from cause
except Exception as caught:
    alias = caught
    chained = alias.__cause__
"""
        named_result = PointerAnalysis(named_source).run()
        assert named_result.points_to("cause") <= named_result.points_to("chained")
        assert named_result.points_to_query("chained").complete is False

    def test_incomplete_base_taints_loaded_attribute_query(self) -> None:
        result = PointerAnalysis(
            "import missing_native\n"
            "value = missing_native.make_value()\n"
            "field = value.field\n"
        ).run()

        assert result.points_to_query("value").complete is False
        assert result.points_to_query("field").complete is False

    def test_partial_callee_cannot_prove_a_negative_alias(self) -> None:
        result = PointerAnalysis("""
class Marker: pass
marker = Marker()
separate = []
def known():
    return separate
def dispatch(flag):
    callback = known if flag else unresolved_factory()
    return callback()
value = dispatch(True)
""").run()
        query = result.points_to_query("value")
        assert query.objects and not query.complete
        assert any(reason["kind"] == "callee_empty" for reason in query.reasons)
        assert result.alias_status("value", "separate") is AliasStatus.ALIASES
        assert result.alias_status("value", "marker") is AliasStatus.UNKNOWN
        assert result.alias_status("separate", "marker") is AliasStatus.DOES_NOT_ALIAS

    def test_incomplete_awaitable_reaches_async_result(self) -> None:
        result = PointerAnalysis("""
import asyncio
async def known():
    return []
async def dispatch(flag):
    pending = known() if flag else unresolved_factory()
    return await pending
value = asyncio.run(dispatch(True))
""").run()
        query = result.points_to_query("value")
        assert query.objects and not query.complete
        assert any(reason["kind"] == "callee_empty" for reason in query.reasons)

    @pytest.mark.parametrize("policy", ["fifo", "lifo", "random"])
    def test_unresolved_builtin_inputs_preserve_fallbacks_and_uncertainty(self, policy):
        result = PointerAnalysis(
            """
class Marker: pass
obj = Marker()
marker = Marker()
obj.value = marker
missing = unresolved()
selected = getattr(obj, missing)
copied = list(missing)[0]
""",
            worklist_policy=policy,
        ).run()
        assert result.fixpoint_complete
        assert result.points_to("marker") <= result.points_to("selected")
        assert result.alias_status("marker", "selected") is AliasStatus.ALIASES
        assert not result.points_to_query("selected").complete
        assert result.alias_status("marker", "copied") is AliasStatus.UNKNOWN

    def test_opaque_native_truth_method_marks_scope_incomplete(self) -> None:
        result = PointerAnalysis("""
import missing_native
unknown = missing_native.make_value()
safe = object()
flag = bool(unknown)
""").run()

        assert result.points_to_query("safe").complete is False
        assert any(
            reason["kind"] == "native_truth_protocol" for reason in result.incomplete_reasons()
        )

    def test_exception_context_flows_to_nested_raised_exception(self) -> None:
        result = PointerAnalysis("""
original = ValueError()
try:
    raise original
except ValueError:
    try:
        raise RuntimeError()
    except RuntimeError as current:
        context = current.__context__
""").run()

        assert result.points_to("original") <= result.points_to("context")
        assert result.points_to_query("context").complete is False

    def test_exception_context_flows_through_called_function(self) -> None:
        result = PointerAnalysis("""
original = ValueError()
def fail():
    raise RuntimeError()
try:
    raise original
except ValueError:
    try:
        fail()
    except RuntimeError as current:
        context = current.__context__
""").run()

        assert result.points_to("original") <= result.points_to("context")
        assert result.points_to_query("context").complete is False

    def test_exception_args_preserve_constructor_argument_pointers(self) -> None:
        result = PointerAnalysis("""
payload = object()
class CustomError(Exception):
    pass
error = CustomError(payload)
first = error.args[0]
""").run()

        assert result.points_to("payload") <= result.points_to("first")

    @pytest.mark.parametrize(
        "exception_name",
        [
            "ArithmeticError",
            "EOFError",
            "GeneratorExit",
            "KeyboardInterrupt",
            "ModuleNotFoundError",
            "TimeoutError",
            "Warning",
        ],
    )
    def test_other_builtin_exception_names_are_resolved(self, exception_name: str) -> None:
        result = PointerAnalysis(
            f"try:\n    raise {exception_name}\n"
            "except BaseException as caught:\n    alias = caught\n"
        ).run()

        assert result.points_to("alias")
        assert result.complete is False

    def test_config_from_empty_dict_uses_dataclass_defaults(self) -> None:
        assert Config.from_dict({}) == Config()
        assert Config().max_iterations == DEFAULT_MAX_ITERATIONS == 10_000_000
        assert Config().summary_max_iterations == DEFAULT_SUMMARY_MAX_ITERATIONS == 2_000_000
        assert Config().max_import_depth == -1

    def test_public_pointer_analysis_uses_shared_default_solver_budget(self) -> None:
        pa = PointerAnalysis("pass")
        assert pa._max_iterations == DEFAULT_MAX_ITERATIONS
        assert pa._summary_max_iterations == DEFAULT_SUMMARY_MAX_ITERATIONS

    def test_config_uses_k_when_policy_is_omitted_and_rejects_conflicts(self) -> None:
        assert Config.from_dict({"k": 3}).context_policy == "3-cfa"

        with pytest.raises(ValueError, match="conflicting context depth"):
            Config.from_dict({"k": 1, "context_policy": "2-cfa"})

    def test_public_solver_limits_are_forwarded_to_the_backend(self) -> None:
        widened = PointerAnalysis(
            "a = object()\nb = []\nif input():\n    x = a\nelse:\n    x = b\n",
            max_points_to_size=1,
        ).run()
        assert widened.fixpoint_complete is True
        assert widened.stop_reason == "fixpoint"
        assert widened.incomplete_reason == "semantic_incomplete"
        assert widened.points_to_query("x").complete is False
        assert any(detail["kind"] == "points_to_widening" for detail in widened.unknown_details())

        budgeted = PointerAnalysis("x = object()\n", max_iterations=1).run()
        assert budgeted.complete is False
        assert budgeted.fixpoint_complete is False
        assert budgeted.stop_reason == "solver_budget"
        assert budgeted.incomplete_reason == "solver_budget"
        assert budgeted.statistics()["iterations"] == 1
        assert any(detail["kind"] == "solver_budget" for detail in budgeted.unknown_details())

    def test_complete_result_surfaces_fixpoint_status(self) -> None:
        result = PointerAnalysis("x = object()\n").run()

        assert result.complete is True
        assert result.fixpoint_complete is True
        assert result.stop_reason == "fixpoint"
        assert result.incomplete_reason is None

    def test_project_import_depth_has_a_public_name(self, tmp_path) -> None:
        (tmp_path / "grandchild.py").write_text("value = object()\n", encoding="utf-8")
        (tmp_path / "child.py").write_text("import grandchild\n", encoding="utf-8")
        entry = tmp_path / "main.py"
        entry.write_text("import child\n", encoding="utf-8")

        unlimited = PointerAnalysis.from_project(entry)
        depth_zero = PointerAnalysis.from_project(entry, max_import_depth=0).run()

        assert unlimited._import_level == -1
        zero_modules = depth_zero.state.scope_manager.module_graph.get_modules()
        assert {module.get_filename() for module in zero_modules} == {str(entry)}
        assert str(tmp_path / "child.py") not in depth_zero.state.scope_manager.file2mod
        assert depth_zero.statistics()["frontend_complete"] is True
        assert depth_zero.statistics()["semantic_complete"] is False
        assert depth_zero.fixpoint_complete is True
        assert depth_zero.stop_reason == "fixpoint"
        assert depth_zero.incomplete_reason == "semantic_incomplete"
        assert any(detail["kind"] == "import_depth" for detail in depth_zero.unknown_details())

        depth_one = PointerAnalysis.from_project(entry, max_import_depth=1).run()
        one_modules = depth_one.state.scope_manager.module_graph.get_modules()
        assert {module.get_filename() for module in one_modules} == {
            str(entry),
            str(tmp_path / "child.py"),
        }
        assert str(tmp_path / "grandchild.py") not in depth_one.state.scope_manager.file2mod
        with pytest.raises(ValueError, match="must agree"):
            PointerAnalysis.from_project(
                entry,
                import_level=1,
                max_import_depth=2,
            )

    def test_scope_manager_reuses_namespace_for_a_new_resolved_path(self, tmp_path) -> None:
        first = tmp_path / "time.py"
        second = tmp_path / "alternate_time.py"
        first.write_text("value = 1\n", encoding="utf-8")
        second.write_text("value = 2\n", encoding="utf-8")
        namespace = Namespace.from_str("__builtin__.time")
        manager = ScopeManager()
        manager.build()

        module = manager.add_module(namespace, str(first))

        assert manager.add_module(namespace, str(second)) is module
        assert manager.file2mod[str(second)] is module

    def test_import_resolution_caches_missing_modules(self, tmp_path, monkeypatch) -> None:
        manager = NamespaceManager()
        manager.build(str(tmp_path), [], mock_libs=False)
        original = manager.find_ns_in_path
        lookups = 0

        def counted_lookup(paths, namespace):
            nonlocal lookups
            lookups += 1
            return original(paths, namespace)

        monkeypatch.setattr(manager, "find_ns_in_path", counted_lookup)

        assert manager.resolve_import("missing_dependency") is None
        assert manager.resolve_import("missing_dependency") is None
        assert lookups == 1

    def test_project_lowering_visits_each_module_once(self, tmp_path, monkeypatch) -> None:
        (tmp_path / "first.py").write_text(
            "def outer():\n"
            "    value = object()\n"
            "    def inner():\n"
            "        return value\n"
            "    return inner\n",
            encoding="utf-8",
        )
        (tmp_path / "second.py").write_text(
            "class Container:\n" "    def method(self):\n" "        return object()\n",
            encoding="utf-8",
        )
        entry = tmp_path / "main.py"
        entry.write_text("import first\nimport second\n", encoding="utf-8")

        from collections import Counter
        from pyflow.analysis.alias.kcfa.analysis.transform.lower import Lower

        original = Lower.transform
        visits = []

        def record_module(driver, module):
            visits.append(module.get_qualname())
            return original(driver, module)

        monkeypatch.setattr(Lower, "transform", record_module)
        pipeline = Pipeline(
            config={
                "filename": str(entry),
                "project_path": str(tmp_path),
                "library_paths": [],
                "mock_libs": True,
                "prefer_mock_libs": True,
                "lazy_ir_construction": False,
                "import_level": -1,
                "time_count": False,
                "analysis": [],
            }
        )

        expected = {
            mod.get_qualname() for mod in pipeline.world.scope_manager.module_graph.get_modules()
        }
        assert Counter(visits) == Counter({name: 1 for name in expected})
        first_mod = pipeline.world.scope_manager.get_module("first")
        first_canon = pipeline.world.scope_manager.get_ir(first_mod, "canonical_ir")
        outer_graph = next(sub for sub in first_canon.subscopes if sub.name == "outer")
        inner_graph = next(sub for sub in outer_graph.subscopes if sub.name == "inner")
        assert "value" in outer_graph.lexical.cell_vars
        assert "value" in inner_graph.lexical.free_vars

    def test_nested_imports_expand_the_eager_module_graph(self, tmp_path) -> None:
        eager = tmp_path / "eager.py"
        nested = tmp_path / "nested.py"
        eager.write_text("value = object()\n", encoding="utf-8")
        nested.write_text("value = object()\n", encoding="utf-8")
        entry = tmp_path / "main.py"
        entry.write_text(
            "import eager\n"
            "def load_later():\n"
            "    import nested\n"
            "    return nested.value\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry).run()
        modules = result.state.scope_manager.module_graph.get_modules()

        # Imports inside function bodies resolve relative to the containing
        # module and must be lowered like module-level imports; otherwise their
        # members silently degrade to opaque native objects.
        assert {module.get_filename() for module in modules} == {
            str(entry),
            str(eager),
            str(nested),
        }
        assert str(nested) in result.state.scope_manager.file2mod

    def test_type_checking_imports_do_not_expand_the_module_graph(self, tmp_path) -> None:
        type_only = tmp_path / "type_only.py"
        runtime = tmp_path / "runtime.py"
        type_only.write_text("value = object()\n", encoding="utf-8")
        runtime.write_text("value = object()\n", encoding="utf-8")
        entry = tmp_path / "main.py"
        entry.write_text(
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import type_only\n"
            "else:\n"
            "    import runtime\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry).run()
        filenames = {
            module.get_filename()
            for module in result.state.scope_manager.module_graph.get_modules()
        }

        assert str(type_only) not in filenames
        assert str(runtime) in filenames

    def test_from_project_resolves_src_layout_when_repo_root_is_passed(self, tmp_path) -> None:
        src_pkg = tmp_path / "src" / "pkg"
        sub = src_pkg / "sub"
        sub.mkdir(parents=True)
        (src_pkg / "__init__.py").write_text("", encoding="utf-8")
        (sub / "__init__.py").write_text("", encoding="utf-8")
        model = src_pkg / "model.py"
        model.write_text("class Item: pass\ndef make():\n    return Item()\n", encoding="utf-8")
        extra = src_pkg / "extra.py"
        extra.write_text("class Extra: pass\n", encoding="utf-8")
        entry = sub / "cli.py"
        entry.write_text(
            "from ..model import make\n"
            "from pkg.extra import Extra\n"
            "built = make()\n"
            "extra_obj = Extra()\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()

        assert result.complete
        assert result.points_to("built")
        assert result.points_to("extra_obj")
        qualnames = {
            mod.get_qualname() for mod in result.state.scope_manager.module_graph.get_modules()
        }
        assert "pkg.sub.cli" in qualnames
        assert "pkg.model" in qualnames
        assert "pkg.extra" in qualnames
        assert all(not name.startswith("src.") for name in qualnames)

    def test_from_project_discovers_monorepo_and_pep420_source_roots(self, tmp_path) -> None:
        core_pkg = tmp_path / "lib" / "core" / "src" / "core_pkg"
        cli_pkg = tmp_path / "lib" / "cli" / "src" / "app_cli"
        ns_pkg = tmp_path / "ns_pkg"
        core_pkg.mkdir(parents=True)
        cli_pkg.mkdir(parents=True)
        ns_pkg.mkdir(parents=True)
        (core_pkg / "__init__.py").write_text("", encoding="utf-8")
        (core_pkg / "api.py").write_text(
            "class Token: pass\ndef create():\n    return Token()\n", encoding="utf-8"
        )
        (cli_pkg / "__init__.py").write_text("", encoding="utf-8")
        cli_entry = cli_pkg / "main.py"
        cli_entry.write_text("from core_pkg.api import create\nout = create()\n", encoding="utf-8")

        mono_result = PointerAnalysis.from_project(cli_entry, project_path=tmp_path).run()
        assert mono_result.complete
        assert mono_result.points_to("out")

        (ns_pkg / "helper.py").write_text("class Helper: pass\n", encoding="utf-8")
        ns_entry = ns_pkg / "entry.py"
        ns_entry.write_text("from . import helper\ncreated = helper.Helper()\n", encoding="utf-8")
        ns_result = PointerAnalysis.from_project(ns_entry, project_path=tmp_path).run()
        assert ns_result.complete
        assert ns_result.points_to("created")

    def test_analysis_results_are_independent_of_worklist_schedule(self) -> None:
        source = """
def first(a, b):
    return a

x = object()
y = []
items = (x, y)
result = first(*items)
"""
        results = [
            PointerAnalysis(
                source,
                k=1,
                worklist_policy=policy,
                worklist_seed=seed,
            )
            .run()
            .points_to("result")
            for policy, seed in (
                ("fifo", 0),
                ("lifo", 0),
                ("random", 1),
                ("random", 19),
            )
        ]

        assert all(result == results[0] for result in results[1:])

    def test_concurrent_analysis_runs_do_not_share_object_interning(self) -> None:
        sources = [
            "x = object()\ny = x",
            "x = []\ny = x",
            "x = {}\ny = x",
            "x = ()\ny = x",
        ]

        with ThreadPoolExecutor(max_workers=len(sources)) as executor:
            results = list(executor.map(lambda source: PointerAnalysis(source).run(), sources))

        for result in results:
            assert result.points_to("x") == result.points_to("y")
            assert result.points_to("x")

    def test_pointer_analysis_accepts_call_depth_above_three(self) -> None:
        result = PointerAnalysis("x = object()", k=4).run()

        assert result.points_to("x")

    def test_list_alias(self) -> None:
        source = "x = [1, 2, 3]\ny = x"
        result = PointerAnalysis(source).run()
        pts_x = result.points_to("x")
        pts_y = result.points_to("y")
        assert pts_x == pts_y
        assert len(pts_x) > 0

    def test_object_call_alias(self) -> None:
        source = "x = object()\ny = x"
        result = PointerAnalysis(source, k=1).run()
        pts_x = result.points_to("x")
        pts_y = result.points_to("y")
        assert pts_x == pts_y
        assert len(pts_x) > 0

    def test_constants(self) -> None:
        source = "x = 42\ny = 3.14"
        result = PointerAnalysis(source).run()
        pts_x = result.points_to("x")
        pts_y = result.points_to("y")
        assert len(pts_x) > 0
        assert len(pts_y) > 0
        assert pts_x != pts_y

    def test_not_produces_boolean_without_propagating_bool_method_return(self) -> None:
        source = """
def target():
    pass

class Value:
    def __bool__(self):
        return target

result = not Value()
result()
"""

        analysis = PointerAnalysis(source).run()

        assert any("AllocKind.CONSTANT" in obj for obj in analysis.points_to("result"))
        assert any("__bool__" in callee for _, callee in analysis.call_edges())
        assert not any("target" in callee for _, callee in analysis.call_edges())

    def test_class_instance(self) -> None:
        source = """
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Point(1, 2)
q = p
"""
        result = PointerAnalysis(source, k=1).run()
        pts_p = result.points_to("p")
        pts_q = result.points_to("q")
        assert pts_p == pts_q
        assert len(pts_p) > 0

    def test_inherited_method_return_flows_to_call_target(self) -> None:
        source = """
class A:
    def m(self):
        return object()

class B(A):
    pass

b = B()
y = b.m()
"""
        result = PointerAnalysis(source, k=1).run()
        pts_y = result.points_to("y")

        assert pts_y
        assert any("AllocKind.OBJECT" in obj for obj in pts_y)

    def test_multiple_inheritance_uses_mro_first_method(self) -> None:
        source = """
class A:
    def m(self):
        return object()

class B:
    def m(self):
        return []

class C(A, B):
    pass

c = C()
y = c.m()
"""
        result = PointerAnalysis(source, k=1).run()
        pts_y = result.points_to("y")

        assert pts_y
        assert any("AllocKind.OBJECT" in obj for obj in pts_y)
        assert all("AllocKind.LIST" not in obj for obj in pts_y)

    def test_abstract_base_alternatives_are_not_simultaneous_bases(self) -> None:
        source = """
class A:
    x = object()

class B:
    x = []

if object():
    Base = A
else:
    Base = B

class C(Base):
    pass

y = C.x
"""
        result = PointerAnalysis(source, k=1).run()
        pts_y = result.points_to("y")

        assert any("AllocKind.OBJECT" in obj for obj in pts_y)
        assert any("AllocKind.LIST" in obj for obj in pts_y)

        class_c = next(
            obj
            for obj in result.state._heap.objects.values()
            if isinstance(obj, ClassObject) and obj.ir.name == "C"
        )
        variants = result.state.class_variants(class_c)
        assert len(variants) == 2
        assert all(len(variant.effective_bases) == 1 for variant in variants)
        assert all(variant.effective_bases[0].kind is TypeRefKind.USER for variant in variants)

    def test_metaclass_conflict_does_not_publish_class_variant(self) -> None:
        source = """
class M1(type):
    pass

class M2(type):
    pass

class A(metaclass=M1):
    pass

class B(metaclass=M2):
    pass

class C(A, B):
    pass
"""
        result = PointerAnalysis(source, k=1).run()

        assert not result.points_to("C")
        class_c = next(
            obj
            for obj in result.state._heap.objects.values()
            if isinstance(obj, ClassObject) and obj.ir.name == "C"
        )
        assert not result.state.class_variants(class_c)
        assert result.state.invalid_class_variants(class_c)

    def test_most_derived_compatible_metaclass_is_selected(self) -> None:
        source = """
class M1(type):
    pass

class M2(M1):
    pass

class A(metaclass=M1):
    pass

class B(metaclass=M2):
    pass

class C(A, B):
    pass

x = C()
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("x")
        class_c = next(
            obj
            for obj in result.state._heap.objects.values()
            if isinstance(obj, ClassObject) and obj.ir.name == "C"
        )
        variants = result.state.class_variants(class_c)
        assert {variant.metaclass.name for variant in variants} == {"M2"}

    def test_bare_class_annotation_does_not_cut_off_inherited_field(self) -> None:
        source = """
sentinel = object()

class B:
    x = sentinel

class C(B):
    x: int

y = C.x
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("sentinel") <= result.points_to("y")

    def test_deleted_class_field_does_not_cut_off_inherited_field(self) -> None:
        source = """
sentinel = object()

class B:
    x = sentinel

class C(B):
    x = object()
    del x

y = C.x
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("sentinel") <= result.points_to("y")

    def test_class_must_presence_with_suppressed_exception(self) -> None:
        source = """
sentinel = object()

class B:
    x = sentinel

class Suppress:
    def __enter__(self):
        return self

    def __exit__(self, typ, val, tb):
        return True

class C(B):
    with Suppress():
        raise RuntimeError
        x = object()

y = C.x
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("sentinel") <= result.points_to("y")

    def test_class_base_mro_entries(self) -> None:
        source = """
sentinel = object()

class A:
    x = sentinel

class Proxy:
    def __mro_entries__(self, bases):
        return (A,)

class C(Proxy()):
    pass

y = C.x
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("y") == result.points_to("sentinel")

    def test_mro_entries_accepts_builtin_class_results(self) -> None:
        source = """
class Proxy:
    def __mro_entries__(self, bases):
        return (object,)

class C(Proxy()):
    pass

x = C()
"""
        result = PointerAnalysis(source, k=1).run()
        class_c = next(
            obj
            for obj in result.state._heap.objects.values()
            if isinstance(obj, ClassObject) and obj.ir.name == "C"
        )

        assert result.points_to("x")
        assert any(
            variant.effective_bases
            and variant.effective_bases[0].kind is TypeRefKind.BUILTIN
            and variant.effective_bases[0].name == "object"
            for variant in result.state.class_variants(class_c)
        )

    def test_inconsistent_c3_is_not_treated_as_instantiable(self) -> None:
        source = """
class X:
    pass

class Y:
    pass

class A(X, Y):
    pass

class B(Y, X):
    pass

class C(A, B):
    pass

value = C()
"""
        result = PointerAnalysis(source, k=1).run()

        assert not result.points_to("C")
        assert not result.points_to("value")

    def test_local_lexical_class_base_is_resolved(self) -> None:
        source = """
def make_child():
    class Base:
        def m(self):
            return object()

    class Child(Base):
        pass

    return Child

Child = make_child()
y = Child().m()
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("y")
        assert any("AllocKind.OBJECT" in obj for obj in result.points_to("y"))

    def test_qualified_and_computed_class_bases_use_lowered_temporaries(self) -> None:
        source = """
class Namespace:
    pass

class Base:
    def m(self):
        return object()

ns = Namespace()
ns.Base = Base

def choose_base():
    return ns.Base

class Qualified(ns.Base):
    pass

class Computed(choose_base()):
    pass

q = Qualified().m()
c = Computed().m()
"""
        result = PointerAnalysis(source, k=1).run()

        assert any("AllocKind.OBJECT" in obj for obj in result.points_to("q"))
        assert any("AllocKind.OBJECT" in obj for obj in result.points_to("c"))

    def test_dict_constructor_keyword_value_flows_to_subscript_load(self) -> None:
        source = """
v = object()
d = dict(a=v)
y = d["a"]
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("y") == result.points_to("v")

    def test_dict_constructor_unpack_flows_to_subscript_load(self) -> None:
        source = """
v = object()
base = {"a": v}
d = dict(**base)
y = d["a"]
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("y") == result.points_to("v")

    def test_function_pointer(self) -> None:
        source = """
def foo():
    return 42

f = foo
"""
        result = PointerAnalysis(source, k=1).run()
        pts_f = result.points_to("f")
        pts_foo = result.points_to("foo")
        assert len(pts_f) > 0
        assert pts_f == pts_foo

    def test_call_edges(self) -> None:
        source = """
def foo():
    return 42

x = foo()
"""
        result = PointerAnalysis(source, k=1).run()
        edges = result.call_edges()
        assert isinstance(edges, list)

    def test_empty_source(self) -> None:
        result = PointerAnalysis("pass").run()
        assert isinstance(result.points_to("x"), set)
        assert len(result.points_to("x")) == 0

    def test_uncalled_function_body_is_not_analyzed(self) -> None:
        source = """
x = [1]
def f():
    x = [2]
    return x
"""
        result = PointerAnalysis(source, k=1).run()
        bindings = result.bindings_for_name("x")
        assert len(bindings) == 1
        assert result.points_to("x") == set().union(*(pts for _, pts in bindings))

    def test_binding_ids_support_precise_points_to_queries(self) -> None:
        source = """
x = object()

def f():
    x = []
    return x

y = f()
"""
        result = PointerAnalysis(source, k=1).run()
        bindings = result.binding_ids_for_name("x")

        assert len(bindings) == 2
        precise_sets = [result.points_to(binding) for binding in bindings]
        assert all(precise_sets)
        assert precise_sets[0].isdisjoint(precise_sets[1])
        assert result.points_to_name_union("x") == set().union(*precise_sets)

    def test_completeness_aware_queries_do_not_treat_empty_as_impossible(self) -> None:
        incomplete = PointerAnalysis("code = input()\nexec(code)\ny = x\n", k=1).run()
        query = incomplete.points_to_query("y")

        assert query.objects == frozenset()
        assert query.complete is False
        assert query.reasons
        assert incomplete.alias_status("x", "y") is AliasStatus.UNKNOWN

        constant_exec = PointerAnalysis('exec("x = object()")\ny = x\n', k=1).run()
        assert constant_exec.points_to("y")
        assert constant_exec.points_to_query("y").complete is True

        complete = PointerAnalysis("a = object()\nb = []\nc = a\n", k=1).run()
        assert complete.alias_status("a", "c") is AliasStatus.ALIASES
        assert complete.alias_status("a", "b") is AliasStatus.DOES_NOT_ALIAS

    def test_incompleteness_is_scoped_to_affected_dataflow_region(self) -> None:
        source = """
safe = object()
other = []

def dynamic():
    code = input()
    exec(code)
    return created

result = dynamic()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to_query("safe").complete is True
        assert analysis.points_to_query("result").complete is False
        assert analysis.alias_status("safe", "other") is AliasStatus.DOES_NOT_ALIAS

    def test_exhaustive_native_return_effect_is_precise_and_complete(self) -> None:
        source = """
import missing_native
sentinel = object()
result = missing_native.identity(sentinel)
"""
        analysis = PointerAnalysis(
            source,
            k=1,
            native_effects=(
                {
                    "access_path": "missing_native.identity",
                    "kind": "return_argument",
                    "arguments": [0],
                    "exhaustive": True,
                },
            ),
        ).run()

        assert analysis.points_to("result") == analysis.points_to("sentinel")
        assert analysis.points_to_query("result").complete is True

    def test_native_incompleteness_reasons_are_deduplicated_by_scope(self) -> None:
        analysis = PointerAnalysis(
            "import missing_native\n"
            "first = missing_native.alpha()\n"
            "second = missing_native.beta()\n"
        ).run()

        reasons = analysis.incomplete_reasons()
        native = [reason for reason in reasons if reason["kind"] == "native_effect"]
        query = analysis.points_to_query("first")

        assert len(native) == 1
        assert native[0]["count"] == 1
        assert native[0]["message"] == "native calls in this scope lack exhaustive effect summaries"
        assert query.complete is False
        assert len(query.reasons) == 1

    @pytest.mark.parametrize("policy", ["fifo", "lifo"])
    def test_native_effects_select_unpacked_values_and_write_unknown_fields(self, policy):
        source = """
import missing_native as lib
class Box: pass
class Marker: pass
box = Box()
marker = Marker()
class Options:
    def keys(self): return ["value"]
    def __getitem__(self, name): return marker
lib.write(*(box, marker))
observed = box.any_field
named = lib.by_name(**{"item": marker})
positional = lib.by_position(*(box, marker))
wildcard = lib.any_value(**Options())
unpacked = lib.any_value(*[marker])
"""
        result = PointerAnalysis(
            source,
            worklist_policy=policy,
            native_effects=(
                {
                    "access_path": "missing_native.write",
                    "kind": "write_argument_field",
                    "arguments": [0],
                    "values": [1],
                    "field": "*",
                    "exhaustive": True,
                },
                *(
                    {
                        "access_path": f"missing_native.{name}",
                        "kind": "return_argument",
                        "arguments": [selector],
                        "exhaustive": True,
                    }
                    for name, selector in (
                        ("by_name", "item"),
                        ("by_position", 1),
                        ("any_value", "*"),
                    )
                ),
            ),
        ).run()
        marker = result.points_to("marker")
        assert marker
        for name in ("observed", "named", "positional", "wildcard", "unpacked"):
            assert marker == result.points_to(name), name

    def test_native_container_effects_preserve_iteration_and_mutation(self):
        result = PointerAnalysis(
            """
import missing_native as lib
class Marker: pass
marker = Marker()
container = lib.allocate()
container.append(marker)
stored = container[0]
first = lib.sequence({marker: "value"})[0]
unmodeled = lib.future_op()
""",
            native_effects=(
                {
                    "access_path": "missing_native.allocate",
                    "kind": "return_fresh",
                    "alloc_kind": "list",
                    "exhaustive": True,
                },
                {
                    "access_path": "missing_native.sequence",
                    "kind": "return_sequence",
                    "arguments": [0],
                    "exhaustive": True,
                },
                {
                    "access_path": "missing_native.future_op",
                    "kind": "unsupported",
                    "exhaustive": True,
                },
            ),
        ).run()
        marker = result.points_to("marker")
        assert marker and marker == result.points_to("stored")
        assert marker == result.points_to("first")
        assert not result.points_to_query("unmodeled").complete

    def test_native_write_and_escape_effects_update_heap_metadata(self) -> None:
        source = """
import missing_native

class Box:
    pass

box = Box()
sentinel = object()
missing_native.store(box, sentinel)
result = box.value
"""
        analysis = PointerAnalysis(
            source,
            k=1,
            native_effects=(
                {
                    "access_path": "missing_native.store",
                    "kind": "write_argument_field",
                    "arguments": [0],
                    "values": [1],
                    "field": "value",
                    "exhaustive": True,
                },
                {
                    "access_path": "missing_native.store",
                    "kind": "escape_argument",
                    "arguments": [0],
                    "exhaustive": True,
                },
            ),
        ).run()

        assert analysis.points_to("result") == analysis.points_to("sentinel")
        box_objects = {
            obj
            for cvar, points in analysis.state._env.items()
            if getattr(getattr(cvar, "content", None), "name", None) == "box"
            for obj in points
        }
        assert box_objects
        assert all(analysis.state.is_escaped(obj) for obj in box_objects)

    def test_project_import_not_found_and_super_stay_scoped(self, tmp_path) -> None:
        (tmp_path / "clean_mod.py").write_text(
            "left = object()\nright = []\n",
            encoding="utf-8",
        )
        (tmp_path / "broken_mod.py").write_text(
            "from .does_not_exist import missing_sym\n"
            "import missing_native\n"
            "class Derived(missing_native.Base):\n"
            "    def f(self):\n"
            "        return super().f()\n"
            "broken_val = Derived().f()\n",
            encoding="utf-8",
        )
        entry = tmp_path / "main.py"
        entry.write_text(
            "import clean_mod\nimport broken_mod\nlocal_safe = object()\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry, project_path=tmp_path, k=1).run()

        assert result.complete is False
        assert any(r["kind"] == "import_not_found" for r in result.incomplete_reasons())
        assert result.points_to_query("local_safe").complete is True
        assert result.alias_status("left", "right") is AliasStatus.DOES_NOT_ALIAS

    def test_return_values_remain_separate_across_call_contexts(self) -> None:
        source = """
def ident(value):
    return value

a = object()
b = []
x = ident(a)
y = ident(b)
"""
        result = PointerAnalysis(source, k=1).run()

        def module_points_to(name: str) -> set[str]:
            return set().union(
                *(pts for binding, pts in result.bindings_for_name(name) if "<module " in binding)
            )

        assert module_points_to("x") == module_points_to("a")
        assert module_points_to("y") == module_points_to("b")
        assert module_points_to("x").isdisjoint(module_points_to("y"))

    def test_class_allocations_are_replayed_in_each_call_context(self) -> None:
        source = """
class A:
    pass

def allocate():
    value = A()
    return value

def caller():
    first = allocate()
    second = allocate()
    return first, second

result = caller()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("first")
        assert analysis.points_to("second")
        assert all(
            "AllocKind.INSTANCE" in obj
            for obj in analysis.points_to("first") | analysis.points_to("second")
        )

    def test_explicit_nonlocal_resolves_through_lexical_scopes(self) -> None:
        source = """
def outer():
    x = object()
    def middle():
        def inner():
            nonlocal x
            return x
        return inner
    return middle()

f = outer()
y = f()
"""
        result = PointerAnalysis(source, k=1).run()

        assert result.points_to("y")
        assert any("AllocKind.OBJECT" in obj for obj in result.points_to("y"))

    def test_param_context_preserves_argument_order(self) -> None:
        source = """
def first(a, b):
    return a

x = object()
y = []
r1 = first(x, y)
r2 = first(y, x)
"""
        result = PointerAnalysis(source, context_policy="1-param").run()
        callees = [callee for _, callee in result.call_edges() if "first" in callee]

        assert len(callees) == 2
        assert len(set(callees)) == 2

    def test_pointer_stdlib_stubs_are_resolved_from_vendor_tree(self, monkeypatch) -> None:
        from pyflow.analysis.alias.kcfa.world import namespace

        monkeypatch.setattr(namespace, "builtin_module_names", lambda: {"math"})
        manager = NamespaceManager()
        manager.build("/tmp", [], mock_libs=True, prefer_mock_libs=True)
        resolved = manager.resolve_import("math")
        assert resolved is not None
        _, path = resolved
        assert Path(path).resolve() == manager.mock_root / "math.py"

    def test_imported_module_attribute_flows_to_local(self, tmp_path) -> None:
        (tmp_path / "mod.py").write_text("v = object()\n", encoding="utf-8")
        entry = tmp_path / "main.py"
        entry.write_text("import mod\nx = mod.v\n", encoding="utf-8")

        pipeline = Pipeline(
            config={
                "filename": str(entry),
                "project_path": str(tmp_path),
                "library_paths": [],
                "mock_libs": True,
                "prefer_mock_libs": True,
                "lazy_ir_construction": False,
                "import_level": -1,
                "time_count": False,
                "analysis": [
                    {
                        "name": "pointer-analysis",
                        "id": "PointerAnalysis",
                        "description": "k-CFA pointer analysis",
                        "prev_analysis": ["lower"],
                        "inter_procedure": True,
                        "options": {
                            "type": "pointer analysis",
                            "context_policy": "1-cfa",
                        },
                    }
                ],
            }
        )
        pipeline.run()
        result = pipeline.analysis_manager.get_results("pointer-analysis")
        state = result.query()._state
        pts_x = {
            str(obj)
            for cvar, pts in state._env.items()
            if getattr(getattr(cvar, "content", cvar), "name", None) == "x"
            for obj in pts
        }
        assert pts_x

    def test_constructor_param_context_preserves_argument_order(self) -> None:
        source = """
class C:
    pass

a = object()
b = []
x = C(a, b)
y = C(b, a)
"""
        result = PointerAnalysis(source, context_policy="1-param").run()
        signatures = []
        for obj, scope in result.state._internal_scope.items():
            if not isinstance(obj, InstanceObject):
                continue
            if not isinstance(scope.context, ParamContext):
                continue
            signature = scope.context.params[-1]
            signatures.append(
                tuple(entry[2].content.name for entry in signature if entry[0] == "pos")
            )

        assert set(signatures) == {("a", "b"), ("b", "a")}

    def test_starred_positional_arguments_expand_by_position(self) -> None:
        source = """
def first(a, b):
    return a

x = object()
y = []
items = (x, y)
result = first(*items)
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("result") == analysis.points_to("x")

    def test_multiple_mapping_expansions_remain_distinct(self) -> None:
        source = """
def second(a, b):
    return b

x = object()
y = []
left = {"a": x}
right = {"b": y}
result = second(**left, **right)
"""
        analysis = PointerAnalysis(source, k=1).run()

        # Dicts are mutable, so allocation-site keys are only hints.  The
        # concrete "b" flow must be retained even if conservative generic
        # mapping flow also reaches the parameter.
        assert analysis.points_to("y") <= analysis.points_to("result")

    def test_class_assignment_does_not_leak_into_module_binding(self) -> None:
        source = """
x = object()
class C:
    x = []

module_x = x
class_x = C.x
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("module_x") == _module_points_to(analysis, "x")
        assert any("AllocKind.OBJECT" in obj for obj in analysis.points_to("module_x"))
        assert any("AllocKind.LIST" in obj for obj in analysis.points_to("class_x"))
        assert analysis.points_to("module_x").isdisjoint(analysis.points_to("class_x"))

    def test_later_assignment_makes_earlier_load_function_local(self) -> None:
        source = """
x = object()
def f():
    before = x
    x = []
    return before

result = f()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert any("AllocKind.LIST" in obj for obj in analysis.points_to("result"))
        assert all("AllocKind.OBJECT" not in obj for obj in analysis.points_to("result"))

    def test_static_method_uses_module_not_class_namespace(self) -> None:
        source = """
x = object()
class C:
    x = []

    @staticmethod
    def f():
        return x

result = C.f()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("result") == _module_points_to(analysis, "x")
        assert all("AllocKind.LIST" not in obj for obj in analysis.points_to("result"))

    def test_targetless_call_in_class_body_translates(self) -> None:
        source = """
def register():
    return object()

class C:
    register()
"""
        result = PointerAnalysis(source, k=1).run()

        assert any("register" in callee for _, callee in result.call_edges())

    def test_duplicate_positional_and_keyword_rejects_call_before_body(self) -> None:
        source = """
def f(a, b):
    return b

x = object()
y = []
z = f(x, a=y)
"""
        result = PointerAnalysis(source, k=1).run()

        assert not result.points_to("z")
        assert not any("f" in callee for _, callee in result.call_edges())
        assert any(
            detail["kind"] == "invalid_call" and "multiple values" in detail["message"]
            for detail in result.unknown_details()
        )

    def test_mutated_dict_shape_is_not_rejected_from_allocation_syntax(self) -> None:
        source = """
def f(a):
    return a

x = object()
d = {}
d["a"] = x
result = f(**d)
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("result") == analysis.points_to("x")
        assert not any(detail["kind"] == "invalid_call" for detail in analysis.unknown_details())

    def test_unknown_star_flows_to_every_feasible_position(self) -> None:
        source = """
def f(a, *rest):
    return a

x = object()
y = []
xs = [x]
result = f(*xs, y)
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("x") <= analysis.points_to("result")
        assert analysis.points_to("y") <= analysis.points_to("result")

    def test_known_star_overflow_rejects_call_before_body(self) -> None:
        source = """
def f(a):
    return object()

x = object()
y = []
items = (x, y)
result = f(*items)
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert not analysis.points_to("result")
        assert any(
            detail["kind"] == "invalid_call" and "too many positional" in detail["message"]
            for detail in analysis.unknown_details()
        )

    def test_precise_new_return_does_not_include_synthetic_instance(self) -> None:
        source = """
sentinel = object()

class C:
    def __new__(cls):
        return sentinel

x = C()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("x") == analysis.points_to("sentinel")
        assert all("AllocKind.INSTANCE" not in obj for obj in analysis.points_to("x"))

    def test_call_default_is_evaluated_when_definition_executes(self) -> None:
        source = """
x = object()

def make():
    return x

def f(a=make()):
    return a

y = f()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("y") == analysis.points_to("x")
        make_edges = [callee for _, callee in analysis.call_edges() if "make" in callee]
        assert len(make_edges) == 1

    def test_init_is_skipped_for_foreign_instance_returned_by_new(self) -> None:
        source = """
class D:
    pass

foreign = D()

class C:
    def __new__(cls):
        return foreign

    def __init__(self, required):
        self.impossible = []

x = C()
y = x.impossible
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert analysis.points_to("x") == analysis.points_to("foreign")
        assert not analysis.points_to("y")

    def test_invalid_constructor_arguments_do_not_create_instance(self) -> None:
        source = """
class C:
    def __init__(self, required):
        self.required = required

x = C()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert not analysis.points_to("x")
        assert any(
            detail["kind"] == "invalid_call" and "missing required" in detail["message"]
            for detail in analysis.unknown_details()
        )

    def test_custom_new_invalid_init_has_no_instance_result(self) -> None:
        source = """
class C:
    def __new__(cls):
        return object.__new__(cls)

    def __init__(self, required):
        pass

x = C()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert not analysis.points_to("x")

    def test_non_none_init_return_has_no_instance_result(self) -> None:
        source = """
class C:
    def __init__(self):
        return object()

x = C()
"""
        analysis = PointerAnalysis(source, k=1).run()

        assert not analysis.points_to("x")
        assert any(
            detail["kind"] == "invalid_call" and "non-None" in detail["message"]
            for detail in analysis.unknown_details()
        )

    def test_closure_if_branch_pointer_analysis(self) -> None:
        closure_source = """
def outer(flag):
    captured = object()
    def inner():
        if flag:
            return captured
        return None
    return inner()
"""
        result = PointerAnalysis(closure_source, k=1).run()
        assert result.points_to("outer") is not None

    def test_finite_import_depth_links_already_graphed_modules(self, tmp_path) -> None:
        (tmp_path / "b.py").write_text("class Item:\n    pass\nVAL = Item()\n", encoding="utf-8")
        (tmp_path / "a.py").write_text(
            "import b\ndef get_val():\n    return b.VAL\n", encoding="utf-8"
        )
        entry = tmp_path / "entry.py"
        entry.write_text("import a\nimport b\nout = a.get_val()\n", encoding="utf-8")

        result = PointerAnalysis.from_project(entry, max_import_depth=1).run()
        assert result.complete
        pts = result.points_to("out")
        assert any("b.Item" in str(obj) for obj in pts)

    def test_finite_import_depth_preserves_bundled_stub_transitive_internals(
        self, tmp_path
    ) -> None:
        entry = tmp_path / "entry.py"
        entry.write_text(
            "from typing import Any, Callable\n"
            "class Validator:\n"
            "    def __init__(self, fn: Callable[[Any], bool]):\n"
            "        self.fn = fn\n"
            "v = Validator(lambda x: True)\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry, max_import_depth=1).run()
        assert result.complete
        assert any("Callable" in str(obj) for obj in result.points_to("Callable"))

    def test_from_project_discovers_ancestor_pyproject_and_src_without_project_path(
        self, tmp_path
    ) -> None:
        # Layout 1: pyproject.toml root above non-package agents/ directory.
        backend1 = tmp_path / "proj1" / "backend"
        (backend1 / "agents").mkdir(parents=True)
        (backend1 / "config").mkdir(parents=True)
        (backend1 / "pyproject.toml").write_text("[project]\nname='proj1'\n", encoding="utf-8")
        (backend1 / "config" / "llm.py").write_text(
            "class Model:\n    pass\ndef get_model():\n    return Model()\n", encoding="utf-8"
        )
        entry1 = backend1 / "agents" / "itinerary.py"
        entry1.write_text("from config.llm import get_model\nm = get_model()\n", encoding="utf-8")

        res1 = PointerAnalysis.from_project(entry1).run()
        assert res1.complete
        assert any("Model" in str(obj) for obj in res1.points_to("m"))

        # Layout 2: src/__init__.py + services/__init__.py importing ``from services.text_processing``.
        backend2 = tmp_path / "proj2" / "backend"
        services = backend2 / "src" / "services"
        services.mkdir(parents=True)
        (backend2 / "pyproject.toml").write_text("[project]\nname='proj2'\n", encoding="utf-8")
        (backend2 / "src" / "__init__.py").write_text("", encoding="utf-8")
        (services / "__init__.py").write_text("", encoding="utf-8")
        (services / "text_processing.py").write_text(
            "class CleanText:\n    pass\ndef strip_calls():\n    return CleanText()\n",
            encoding="utf-8",
        )
        entry2 = services / "reporter.py"
        entry2.write_text(
            "from services.text_processing import strip_calls\nres = strip_calls()\n",
            encoding="utf-8",
        )

        res2 = PointerAnalysis.from_project(entry2).run()
        assert res2.complete
        assert any("CleanText" in str(obj) for obj in res2.points_to("res"))

    def test_lazy_ir_construction_resolves_transitive_cycles_star_and_called_imports(
        self, tmp_path
    ) -> None:
        (tmp_path / "leaf.py").write_text(
            "class StarVal:\n    pass\nSTAR_ITEM = StarVal()\n__all__ = ['STAR_ITEM']\n",
            encoding="utf-8",
        )
        (tmp_path / "late_mod.py").write_text(
            "class Late:\n    pass\ndef make_late():\n    return Late()\n", encoding="utf-8"
        )
        # Mutual static import cycle: cyc_a <-> cyc_b
        (tmp_path / "cyc_a.py").write_text(
            "import cyc_b\nclass AObj:\n    pass\ndef get_from_b():\n    return cyc_b.make_b()\n",
            encoding="utf-8",
        )
        (tmp_path / "cyc_b.py").write_text(
            "import cyc_a\n"
            "class BObj:\n"
            "    pass\n"
            "def make_b():\n"
            "    return BObj()\n"
            "def make_a():\n"
            "    return cyc_a.AObj()\n"
            "def dead_unused():\n"
            "    import missing_dead_mod\n"
            "    return missing_dead_mod\n",
            encoding="utf-8",
        )
        entry = tmp_path / "entry.py"
        entry.write_text(
            "from leaf import *\n"
            "import cyc_a\n"
            "import cyc_b\n"
            "def use_late():\n"
            "    import late_mod\n"
            "    return late_mod.make_late()\n"
            "a_out = cyc_b.make_a()\n"
            "b_out = cyc_a.get_from_b()\n"
            "s_out = STAR_ITEM\n"
            "l_out = use_late()\n",
            encoding="utf-8",
        )

        result = PointerAnalysis.from_project(entry, lazy_ir_construction=True).run()
        assert result.complete
        assert any("AObj" in str(obj) for obj in result.points_to("a_out"))
        assert any("BObj" in str(obj) for obj in result.points_to("b_out"))
        assert any("StarVal" in str(obj) for obj in result.points_to("s_out"))
        assert any("Late" in str(obj) for obj in result.points_to("l_out"))

        # Verify a missing project import inside a called function still reports incomplete.
        bad_pkg = tmp_path / "bad_pkg"
        bad_pkg.mkdir()
        (bad_pkg / "__init__.py").write_text("", encoding="utf-8")
        bad_entry = bad_pkg / "bad_entry.py"
        bad_entry.write_text(
            "def fail_late():\n"
            "    from .missing_sub import missing_val\n"
            "    return missing_val\n"
            "x = fail_late()\n",
            encoding="utf-8",
        )
        bad_result = PointerAnalysis.from_project(bad_entry, lazy_ir_construction=True).run()
        assert not bad_result.complete
        assert any(d["kind"] == "import_not_found" for d in bad_result.unknown_details())
