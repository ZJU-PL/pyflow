from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace

import pytest

from pyflow.cli.capabilities import add_capabilities_parser, run_capabilities


def test_capabilities_cli_json(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text(
        "import subprocess\nsubprocess.run(['id'])\n",
        encoding="utf-8",
    )
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        import_depth=-1,
        format="json",
        output=None,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    direct = next(finding for finding in payload["findings"] if finding["report_kind"] == "direct")
    assert direct["capability"] == "process.execute"
    assert direct["location"]["line"] == 2


def test_capabilities_cli_sarif(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text("eval('1 + 1')\n", encoding="utf-8")
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        import_depth=-1,
        format="sarif",
        output=None,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    result = payload["runs"][0]["results"][0]
    assert result["ruleId"] == "code.execute"
    assert result["properties"]["reportKind"] == "runtime_guarded"


def test_capabilities_does_not_report_bundled_stub_locations(tmp_path, capsys) -> None:
    """Stdlib models must not leak their own source lines into the report."""
    target = tmp_path / "main.py"
    target.write_text("import os\nos.getcwd()\n", encoding="utf-8")
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        import_depth=-1,
        format="json",
        output=None,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert all(
        "alias/kcfa/stubs" not in finding["location"]["file"].replace("\\", "/")
        for finding in payload["findings"]
    )
    assert payload["findings"] == []


def test_capabilities_still_reports_user_public_exports(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text("import subprocess\nrun = subprocess.run\n", encoding="utf-8")
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        import_depth=-1,
        format="json",
        output=None,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    exports = [
        finding
        for finding in payload["findings"]
        if finding["escape_kind"] == "public_export" and finding["location"]["file"] == str(target)
    ]
    assert exports


def test_capabilities_cli_extends_project_model(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text("import acme\nacme.audit()\n", encoding="utf-8")
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "patterns": [
                    {
                        "capability": "company.audit",
                        "category": "company",
                        "operation": "call",
                        "access_paths": ["acme.audit"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        context_policy=None,
        import_depth=-1,
        format="json",
        output=None,
        capability_model=[model],
        no_public_exports=False,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(finding["capability"] == "company.audit" for finding in payload["findings"])


def test_capabilities_cli_applies_external_effect_model(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text(
        "import vendor\n"
        "from subprocess import run\n"
        "callback = vendor.identity(run)\n"
        "callback(['id'])\n",
        encoding="utf-8",
    )
    model = tmp_path / "effects.json"
    model.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "patterns": [],
                "effects": [
                    {
                        "kind": "return_argument",
                        "arguments": [0],
                        "access_paths": ["vendor.identity"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    args = Namespace(
        input_path=str(target),
        entry=None,
        context_depth=1,
        context_policy=None,
        import_depth=-1,
        format="json",
        output=None,
        capability_model=[model],
        no_public_exports=False,
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(
        finding["capability"] == "process.execute"
        and finding["report_kind"] == "direct"
        and finding["location"]["line"] == 4
        for finding in payload["findings"]
    )


@pytest.mark.parametrize("include_boundaries", [False, True])
def test_callable_boundary_reports_are_opt_in(tmp_path, capsys, include_boundaries) -> None:
    target = tmp_path / "main.py"
    target.write_text(
        "from subprocess import run\n"
        "def factory():\n"
        "    return run\n"
        "_callback = factory()\n",
        encoding="utf-8",
    )
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers(dest="command"))
    argv = ["capabilities", str(target), "--format", "json", "--no-public-exports"]
    if include_boundaries:
        argv.append("--report-callable-boundaries")

    assert run_capabilities(parser.parse_args(argv)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    assert any(finding["escape_kind"] == "return" for finding in payload["findings"]) == (
        include_boundaries
    )


def test_indirect_sarif_reports_potential_transfer_as_note(tmp_path, capsys) -> None:
    target = tmp_path / "main.py"
    target.write_text(
        "from subprocess import run\nimport plugin_api\nplugin_api.register(run)\n",
        encoding="utf-8",
    )
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["capabilities", str(target), "--format", "sarif"])
    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    indirect = [
        result
        for result in payload["runs"][0]["results"]
        if result["properties"]["reportKind"] == "indirect"
    ]
    assert indirect
    assert all(result["level"] == "note" for result in indirect)
    assert all("potential capability transfer" in result["message"]["text"] for result in indirect)


def test_file_target_uses_package_root_for_relative_imports(tmp_path, capsys) -> None:
    package = tmp_path / "src" / "pkg"
    subpackage = package / "sub"
    subpackage.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (subpackage / "__init__.py").write_text("", encoding="utf-8")
    (package / "helper.py").write_text(
        "from subprocess import run\n",
        encoding="utf-8",
    )
    entry = subpackage / "entry.py"
    entry.write_text(
        "from ..helper import run\nrun(['id'])\n",
        encoding="utf-8",
    )

    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["capabilities", str(entry), "--format", "json", "--no-public-exports"]
    )

    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(
        finding["report_kind"] == "direct"
        and finding["capability"] == "process.execute"
        and finding["location"]["file"] == str(entry.resolve())
        and finding["location"]["line"] == 2
        for finding in payload["findings"]
    )


def test_invalid_import_depth_is_rejected_by_the_parser(tmp_path) -> None:
    target = tmp_path / "main.py"
    target.write_text("pass\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers(dest="command"))

    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["capabilities", str(target), "--import-depth", "-2"])

    assert raised.value.code == 2


def test_unresolvable_relative_import_reports_diagnostic_without_traceback(
    tmp_path, capsys
) -> None:
    target = tmp_path / "standalone.py"
    target.write_text("from ..helper import value\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["capabilities", str(target), "--format", "json"])

    assert run_capabilities(args) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "partial"
    assert any(
        diagnostic["kind"] == "unknown" and "import_not_found" in diagnostic["message"]
        for diagnostic in payload["diagnostics"]
    )
    assert "Traceback" not in captured.err


def test_capabilities_findings_exit_policy_is_opt_in(tmp_path, capsys):
    source = tmp_path / "app.py"
    source.write_text("import subprocess\nsubprocess.run(['id'])\n")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(
        ["capabilities", str(source), "--exit-code-policy", "findings", "--format", "json"]
    )
    assert run_capabilities(args) == 1
    assert json.loads(capsys.readouterr().out)["findings"]


def test_capabilities_directory_survives_syntax_errors(tmp_path, capsys):
    (tmp_path / "good.py").write_text("import subprocess\nsubprocess.run(['id'])\n")
    (tmp_path / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(["capabilities", str(tmp_path), "--recursive", "--format", "json"])

    assert run_capabilities(args) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "partial"
    assert any(finding["capability"] == "process.execute" for finding in payload["findings"])
    bad = next(
        item for item in payload["diagnostics"] if item["location"]["file"].endswith("bad.py")
    )
    assert bad["kind"] == "unsupported"
    assert "SyntaxError" in bad["message"]
    assert "Traceback" not in captured.err


def test_capabilities_single_syntax_error_returns_clean_json(tmp_path, capsys):
    bad = tmp_path / "bad.py"
    bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(["capabilities", str(bad), "--format", "json"])

    assert run_capabilities(args) == 2

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "failed"
    assert payload["diagnostics"][0]["kind"] == "unsupported"
    assert "SyntaxError" in payload["diagnostics"][0]["message"]
    assert "Traceback" not in captured.err


def test_capabilities_rejects_missing_explicit_entry(tmp_path, capsys):
    (tmp_path / "main.py").write_text("import subprocess\nsubprocess.run(['id'])\n")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(
        ["capabilities", str(tmp_path), "--entry", "missing.py", "--format", "json"]
    )

    assert run_capabilities(args) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not found" in captured.err
    assert "Traceback" not in captured.err


def test_capabilities_reports_unwritable_output(tmp_path, capsys):
    source = tmp_path / "main.py"
    source.write_text("import subprocess\nsubprocess.run(['id'])\n")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(
        ["capabilities", str(source), "--format", "json", "--output", str(tmp_path)]
    )

    assert run_capabilities(args) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "could not write" in captured.err
    assert "Traceback" not in captured.err


def test_capabilities_recursive_empty_directory_reports_no_sources(tmp_path, capsys):
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(["capabilities", str(tmp_path), "--recursive", "--format", "json"])

    assert run_capabilities(args) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no Python source files" in captured.err
    assert "--entry or -r" not in captured.err


def test_default_text_summarizes_internal_diagnostics_but_verbose_expands():
    from types import SimpleNamespace
    from pyflow.cli.capabilities import _to_text
    from pyflow.checker.capability.model import CapabilityDiagnostic

    result = SimpleNamespace(
        status="partial",
        findings=[],
        statistics={"findings": 0, "diagnostics": 20},
        diagnostics=[CapabilityDiagnostic("unknown", "unresolved call target") for _ in range(20)],
    )
    compact = _to_text(result)
    assert "20 unresolved-operation diagnostics" in compact
    assert "diagnostic[unknown]" not in compact
    assert _to_text(result, verbose=True).count("diagnostic[unknown]") == 20


def test_capabilities_root_init_py_handles_empty_namespace(tmp_path, capsys):
    from pyflow.analysis.alias.kcfa.world.namespace import Namespace as KcfaNamespace

    ns1 = KcfaNamespace.from_path("__init__.py")
    assert ns1.names == ["__init__"]
    ns2 = KcfaNamespace.from_path("./__init__.py")
    assert ns2.names == ["__init__"]
    ns3 = KcfaNamespace.from_path("")
    assert ns3.names == ["__main__"]

    target = tmp_path / "__init__.py"
    target.write_text("import subprocess\nsubprocess.run(['id'])\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(["capabilities", str(target), "--format", "json"])
    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    assert any(f["capability"] == "process.execute" for f in payload["findings"])


def test_context_policy_overrides_default_context_depth(tmp_path, capsys):
    target = tmp_path / "main.py"
    target.write_text("import subprocess\nsubprocess.run(['id'])\n", encoding="utf-8")
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(
        ["capabilities", str(target), "--context-policy", "0-cfa", "--format", "json"]
    )

    assert args.context_depth == 1
    assert run_capabilities(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    assert any(finding["capability"] == "process.execute" for finding in payload["findings"])


def test_text_output_distinguishes_operation_and_boundary(tmp_path, capsys):
    target = tmp_path / "main.py"
    target.write_text(
        "import subprocess\n"
        "class Handler:\n"
        "    run = subprocess.run\n"
        "Handler.run(['id'])\n",
        encoding="utf-8",
    )
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    args = parser.parse_args(["capabilities", str(target)])

    assert run_capabilities(args) == 0
    output = capsys.readouterr().out
    assert "direct call process.execute (subprocess.run)" in output


def test_recursive_capabilities_splits_stop_reason_and_incomplete_reason(tmp_path, capsys):
    (tmp_path / "clean.py").write_text("import os\nos.getcwd()\n", encoding="utf-8")
    (tmp_path / "missing_mod.py").write_text(
        "import unknown_ext\nunknown_ext.call()\n", encoding="utf-8"
    )
    parser = ArgumentParser()
    add_capabilities_parser(parser.add_subparsers())
    text_args = parser.parse_args(["capabilities", str(tmp_path), "-r"])
    assert run_capabilities(text_args) == 0
    text_out = capsys.readouterr().out
    assert "stop=fixpoint incomplete=semantic_incomplete" in text_out

    json_args = parser.parse_args(["capabilities", str(tmp_path), "-r", "--format", "json"])
    assert run_capabilities(json_args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage"]["fixpoint_complete"] is True
    assert payload["coverage"]["stop_reason"] == "fixpoint"
    assert payload["coverage"]["incomplete_reason"] == "semantic_incomplete"
