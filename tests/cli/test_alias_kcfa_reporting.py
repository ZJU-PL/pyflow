"""CLI reporting regressions for ``pyflow alias --engine kcfa``.

The k-CFA result carries completeness metadata; the CLI used to drop it and to
enumerate only ``ast.Name`` nodes, which hid imported names and definitions.
"""

import argparse
import json

from pyflow.cli import alias


def _args(*argv):
    parser = argparse.ArgumentParser()
    alias.add_alias_parser(parser.add_subparsers())
    return parser.parse_args(["alias", *map(str, argv)])


def test_collect_variable_names_covers_bindings_without_name_nodes():
    names = alias._collect_variable_names("""
import os
import package.sub
import json.decoder as dec
from pathlib import Path as P

def handler(arg, *, kwarg):
    try:
        pass
    except ValueError as exc:
        pass

class Widget:
    pass

match object():
    case {"k": value}:
        pass
""")

    assert {
        "os",
        "package",
        "dec",
        "P",
        "handler",
        "arg",
        "kwarg",
        "exc",
        "Widget",
    } <= names
    assert "value" in names


def test_json_report_exposes_completeness(tmp_path, capsys):
    entry = tmp_path / "main.py"
    entry.write_text("x = [1]\ny = x[0]\n", encoding="utf-8")

    args = _args(entry, "--engine", "kcfa", "--json", "--max-seconds", "30")
    assert alias.run_alias_analysis(str(entry), args) == 0

    payload = json.loads(capsys.readouterr().out)
    report = payload[0]
    assert report["complete"] is True
    assert report["fixpoint_complete"] is True
    assert report["stop_reason"] == "fixpoint"
    assert report["incomplete_reason"] is None
    assert "statistics" in report
    assert "incomplete_reasons" in report

    incomplete_entry = tmp_path / "incomplete.py"
    incomplete_entry.write_text(
        "import missing_native\nr = missing_native.call()\n", encoding="utf-8"
    )
    inc_args = _args(incomplete_entry, "--engine", "kcfa", "--json", "--max-seconds", "30")
    assert alias.run_alias_analysis(str(incomplete_entry), inc_args) == 0
    inc_report = json.loads(capsys.readouterr().out)[0]
    assert inc_report["complete"] is False
    assert inc_report["fixpoint_complete"] is True
    assert inc_report["stop_reason"] == "fixpoint"
    assert inc_report["incomplete_reason"] == "semantic_incomplete"


def test_json_report_counts_native_effect_scope_summaries(tmp_path, capsys):
    entry = tmp_path / "main.py"
    entry.write_text(
        "import missing_native\n"
        "first = missing_native.alpha()\n"
        "second = missing_native.beta()\n",
        encoding="utf-8",
    )

    args = _args(entry, "--engine", "kcfa", "--json", "--max-seconds", "30")
    assert alias.run_alias_analysis(str(entry), args) == 0

    report = json.loads(capsys.readouterr().out)[0]
    native = [
        reason for reason in report["incomplete_reasons"] if reason["kind"] == "native_effect"
    ]
    assert len(native) == 1
    assert native[0]["count"] == 1
    assert report["incomplete_reason_count"] == sum(
        reason.get("count", 1) for reason in report["incomplete_reasons"]
    )


def test_text_report_prints_solver_status(tmp_path, capsys):
    entry = tmp_path / "main.py"
    entry.write_text("x = [1]\n", encoding="utf-8")

    args = _args(entry, "--engine", "kcfa")
    assert alias.run_alias_analysis(str(entry), args) == 0

    out = capsys.readouterr().out
    assert "solver: complete=yes" in out
    assert "stop_reason=fixpoint" in out
    assert "incomplete_reason=" not in out

    incomplete_entry = tmp_path / "incomplete_text.py"
    incomplete_entry.write_text(
        "import missing_native\nr = missing_native.call()\n", encoding="utf-8"
    )
    inc_args = _args(incomplete_entry, "--engine", "kcfa")
    assert alias.run_alias_analysis(str(incomplete_entry), inc_args) == 0
    inc_out = capsys.readouterr().out
    assert (
        "solver: complete=no stop_reason=fixpoint incomplete_reason=semantic_incomplete" in inc_out
    )


def test_package_directory_is_accepted_as_project_root(tmp_path, capsys):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "core.py").write_text(
        "class A:\n    def m(self):\n        return [1]\n", encoding="utf-8"
    )
    entry = tmp_path / "main.py"
    entry.write_text("from pkg.core import A\nr = A().m()\n", encoding="utf-8")

    args = _args(
        entry, "--engine", "kcfa", "--json", "--project-root", str(package), "--max-seconds", "30"
    )
    assert alias.run_alias_analysis(str(entry), args) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["call_edges"], "package root must resolve project imports"
    assert not any("<native" in item for item in payload[0]["variables"]["r"]["points_to"])


def test_budget_exhaustion_marks_remaining_files_as_skipped(tmp_path, capsys, monkeypatch):
    for index in range(3):
        (tmp_path / f"mod{index}.py").write_text(f"x{index} = [1]\n", encoding="utf-8")

    from pyflow.cli import analysis_budget

    class BudgetExceeded(analysis_budget.AnalysisBudgetExceeded):
        pass

    calls = {"count": 0}

    def fake_budget(seconds):
        class _Budget:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Budget()

    def fake_analyze(filepath, *args, **kwargs):
        calls["count"] += 1
        raise BudgetExceeded("Analysis exceeded 0.1 seconds")

    monkeypatch.setattr(alias, "analysis_time_budget", fake_budget)
    monkeypatch.setattr(alias, "_analyze_file_kcfa_json", fake_analyze)

    args = _args(tmp_path, "--engine", "kcfa", "--json", "-r", "--max-seconds", "30")
    assert alias.run_alias_analysis(str(tmp_path), args) == 0

    payload = json.loads(capsys.readouterr().out)
    statuses = [entry["status"] for entry in payload]
    assert statuses[0] == "partial"
    assert statuses[1:] == ["skipped", "skipped"]


def test_text_and_json_reports_qualify_scopes_and_filter_stubs_by_default(tmp_path, capsys):
    entry = tmp_path / "sample.py"
    entry.write_text(
        "from typing import Any\n"
        "\n"
        "class Alpha:\n"
        "    def __init__(self):\n"
        "        self.tag = 'alpha'\n"
        "\n"
        "class Beta:\n"
        "    def __init__(self):\n"
        "        self.tag = 'beta'\n"
        "\n"
        "class Meta(type):\n"
        "    def __call__(cls, *args, **kwargs):\n"
        "        return super().__call__(*args, **kwargs)\n"
        "\n"
        "class Singleton(metaclass=Meta):\n"
        "    pass\n"
        "\n"
        "a = Alpha()\n"
        "b = Beta()\n"
        "s = Singleton()\n",
        encoding="utf-8",
    )

    text_args = _args(entry, "--engine", "kcfa")
    assert alias.run_alias_analysis(str(entry), text_args) == 0
    text_out = capsys.readouterr().out
    assert "sample.Alpha::__init__" in text_out
    assert "sample.Beta::__init__" in text_out
    assert "[sample.Alpha.__init__]" in text_out
    assert "[sample.Beta.__init__]" in text_out
    assert "<sample.Singleton>" in text_out
    assert "Ctx[sample:" in text_out
    assert "Ctx[__main__:" not in text_out
    assert "typing._SpecialForm.__init__::" not in text_out
    assert not any(line.lstrip().startswith("typing.") for line in text_out.splitlines())

    stub_args = _args(entry, "--engine", "kcfa", "--include-stubs")
    assert alias.run_alias_analysis(str(entry), stub_args) == 0
    stub_out = capsys.readouterr().out
    assert "typing._SpecialForm.__init__::self" in stub_out

    json_args = _args(entry, "--engine", "kcfa", "--json")
    assert alias.run_alias_analysis(str(entry), json_args) == 0
    report = json.loads(capsys.readouterr().out)[0]
    assert "sample.Alpha::__init__" in report["scoped_variables"]
    assert "sample.Beta::__init__" in report["scoped_variables"]
    assert not any(key.startswith("typing.") for key in report["scoped_variables"])
    assert "s" in report["variables"]


def test_cli_completes_advanced_oop_fixture_by_default(capsys):
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[1] / "fixtures/analysis_inputs/advanced_oop.py"
    args = _args(fixture, "--engine", "kcfa", "--json")
    assert alias.run_alias_analysis(str(fixture), args) == 0

    report = json.loads(capsys.readouterr().out)[0]
    assert report["complete"] is True
    assert report["stop_reason"] == "fixpoint"
    assert report["incomplete_reason"] is None
    assert any("Callable" in item for item in report["variables"]["Callable"]["points_to"])


def test_cli_resolves_multi_hop_project_imports_without_lowering_dead_functions(tmp_path, capsys):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "c.py").write_text(
        "class LeafObj:\n    pass\ndef build_leaf():\n    return LeafObj()\n",
        encoding="utf-8",
    )
    (pkg / "b.py").write_text(
        "from pkg.c import build_leaf\ndef relay():\n    return build_leaf()\n",
        encoding="utf-8",
    )
    (pkg / "a.py").write_text(
        "from pkg.b import relay\n"
        "def entry_helper():\n"
        "    return relay()\n"
        "def dead_unused():\n"
        "    import nonexistent_dead_dep\n"
        "    return nonexistent_dead_dep\n",
        encoding="utf-8",
    )
    main = tmp_path / "main.py"
    main.write_text("from pkg.a import entry_helper\nout = entry_helper()\n", encoding="utf-8")

    args = _args(main, "--engine", "kcfa", "--json")
    assert alias.run_alias_analysis(str(main), args) == 0

    report = json.loads(capsys.readouterr().out)[0]
    assert report["complete"] is True
    assert report["incomplete_reason"] is None
    assert any("pkg.c.LeafObj" in item for item in report["variables"]["out"]["points_to"])


def test_cli_explicit_import_depth_one_keeps_stdlib_complete_and_truncates_project_hop2(
    tmp_path, capsys
):
    (tmp_path / "hop2.py").write_text("def make():\n    return [1]\n", encoding="utf-8")
    (tmp_path / "hop1.py").write_text(
        "from hop2 import make\ndef wrap():\n    return make()\n", encoding="utf-8"
    )
    (tmp_path / "entry.py").write_text(
        "from typing import Any, Callable\n"
        "from hop1 import wrap\n"
        "class Box:\n"
        "    def __init__(self, fn: Callable[[Any], bool]):\n"
        "        self.fn = fn\n"
        "b = Box(lambda x: True)\n"
        "out = wrap()\n",
        encoding="utf-8",
    )

    args = _args(tmp_path / "entry.py", "--engine", "kcfa", "--import-depth", "1", "--json")
    assert alias.run_alias_analysis(str(tmp_path / "entry.py"), args) == 0

    report = json.loads(capsys.readouterr().out)[0]
    assert report["complete"] is False
    kinds = {reason["kind"] for reason in report["incomplete_reasons"]}
    assert "import_depth" in kinds
    entry_native = [
        reason
        for reason in report["incomplete_reasons"]
        if reason["kind"] == "native_effect" and reason.get("scope") in ("entry", "entry.Box")
    ]
    assert not entry_native
