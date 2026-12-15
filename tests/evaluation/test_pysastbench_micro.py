"""Threat-model arguments used by the synthetic benchmark."""

from types import SimpleNamespace

import pytest

from evaluation.pysastbench import bench_micro


@pytest.mark.parametrize("engine", ["ast-scanner", "legacy-dataflow", "cpg", "ifds"])
def test_public_parameter_source_is_passed_to_dataflow_engines(monkeypatch, tmp_path, engine):
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(bench_micro.subprocess, "run", run)
    bench_micro._run_one(engine, tmp_path / "case.py", tmp_path, tmp_path / "pyflow", 45)

    command = commands[0]
    assert ("--entry-source-kind" in command) == (engine in {"legacy-dataflow", "ifds"})
    if "--entry-source-kind" in command:
        assert command[command.index("--entry-source-kind") + 1] == "user_input"


def test_public_parameter_source_can_be_disabled(monkeypatch, tmp_path):
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(bench_micro.subprocess, "run", run)
    bench_micro._run_one("ifds", tmp_path / "case.py", tmp_path, tmp_path / "pyflow", 45, "none")

    assert "--entry-source-kind" not in commands[0]


def test_micro_accepts_unified_v2_and_legacy_v1_findings(tmp_path):
    sample = tmp_path / "77_DS-1_vul.py"
    sample.write_text(
        "class Svc:\n"
        "    def run(self, x):\n"
        "        return eval(x)\n"
        "    def other(self, x):\n"
        "        return eval(x)\n",
        encoding="utf-8",
    )
    row = {"CWE Type": "77", "Vul Position": "Svc.run"}

    v2_ast = {
        "schema_version": 2,
        "findings": [
            {"cwe": "CWE-78", "procedure": "", "location": {"filename": str(sample), "line": 3}},
        ],
    }
    matched, items = bench_micro._is_relevant("ast-scanner", sample, row, v2_ast, strict=False)
    assert matched and len(items) == 1

    wrong_line_ast = {
        "schema_version": 2,
        "findings": [
            {"cwe": "CWE-78", "procedure": "", "location": {"filename": str(sample), "line": 5}},
        ],
    }
    matched, items = bench_micro._is_relevant(
        "ast-scanner", sample, row, wrong_line_ast, strict=False
    )
    assert not matched and items == []

    v1_ast = {
        "results": [
            {"issue_cwe": {"id": 78}, "line_number": 3},
        ],
    }
    matched, items = bench_micro._is_relevant("ast-scanner", sample, row, v1_ast, strict=False)
    assert matched and len(items) == 1

    for engine in ("legacy-dataflow", "cpg", "ifds"):
        matched_proc = {
            "schema_version": 2,
            "findings": [{"cwe": "CWE-78", "procedure": "mod.Svc.run"}],
        }
        wrong_proc = {
            "schema_version": 2,
            "findings": [{"cwe": "CWE-78", "procedure": "mod.Svc.other"}],
        }
        assert bench_micro._is_relevant(engine, sample, row, matched_proc, strict=False)[0]
        assert not bench_micro._is_relevant(engine, sample, row, wrong_proc, strict=False)[0]

    nested_row = {"CWE Type": "94", "Vul Position": "Handler.post.render"}
    nested_payload = {
        "schema_version": 2,
        "findings": [
            {"cwe": "CWE-94", "procedure": "Handler.post.<locals>.render"},
        ],
    }
    assert bench_micro._is_relevant("cpg", sample, nested_row, nested_payload, strict=False)[0]


def test_realworld_accepts_unified_v2_and_legacy_v1_findings(tmp_path):
    from evaluation.pysastbench import bench_realworld

    project = tmp_path / "CVE-2026-0001" / "demo-vul"
    extracted_root = project / "demo-main"
    app_dir = extracted_root / "pkg"
    app_dir.mkdir(parents=True)
    target_file = app_dir / "views.py"
    target_file.write_text(
        "class View:\n" "    def get(self, x):\n" "        return eval(x)\n",
        encoding="utf-8",
    )
    metadata = {
        "CVE-2026-0001": {
            "CVE": "CVE-2026-0001",
            "CWE Type": "CWE-94",
            "vul position": "pkg/views.py:View.get",
        }
    }

    for engine in ("ast-scanner", "legacy-dataflow", "cpg", "ifds"):
        payload = {
            "schema_version": 2,
            "findings": [
                {
                    "cwe": "CWE-94",
                    "cwes": ["CWE-94"],
                    "procedure": "" if engine == "ast-scanner" else "View.get",
                    "location": {"filename": str(target_file), "line": 3},
                }
            ],
        }
        assert bench_realworld._finding_count(engine, payload) == 1
        rec = bench_realworld._record(engine, project, payload=payload)
        assert bench_realworld._detected(rec, metadata)

    legacy_ast = {
        "results": [
            {"filename": str(target_file), "line_number": 3, "issue_cwe": {"id": 94}},
        ]
    }
    assert bench_realworld._finding_count("ast-scanner", legacy_ast) == 1
    assert bench_realworld._detected(
        bench_realworld._record("ast-scanner", project, payload=legacy_ast),
        metadata,
    )
