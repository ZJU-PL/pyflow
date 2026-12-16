"""Threat-model arguments used by the synthetic benchmark."""

from types import SimpleNamespace

import pytest

from evaluation.pysastbench import synthetic


@pytest.mark.parametrize("engine", ["ast-scanner", "legacy-dataflow", "cpg", "ifds"])
def test_public_parameter_source_is_passed_to_dataflow_engines(monkeypatch, tmp_path, engine):
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(synthetic.subprocess, "run", run)
    synthetic._run_one(engine, tmp_path / "case.py", tmp_path, tmp_path / "pyflow", 45)

    command = commands[0]
    assert ("--entry-source-kind" in command) == (engine in {"legacy-dataflow", "ifds"})
    if "--entry-source-kind" in command:
        assert command[command.index("--entry-source-kind") + 1] == "user_input"


def test_public_parameter_source_can_be_disabled(monkeypatch, tmp_path):
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(synthetic.subprocess, "run", run)
    synthetic._run_one("ifds", tmp_path / "case.py", tmp_path, tmp_path / "pyflow", 45, "none")

    assert "--entry-source-kind" not in commands[0]


def test_synthetic_accepts_unified_v2_and_legacy_v1_findings(tmp_path):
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
    matched, items = synthetic._is_relevant("ast-scanner", sample, row, v2_ast, strict=False)
    assert matched and len(items) == 1

    wrong_line_ast = {
        "schema_version": 2,
        "findings": [
            {"cwe": "CWE-78", "procedure": "", "location": {"filename": str(sample), "line": 5}},
        ],
    }
    matched, items = synthetic._is_relevant(
        "ast-scanner", sample, row, wrong_line_ast, strict=False
    )
    assert not matched and items == []

    v1_ast = {
        "results": [
            {"issue_cwe": {"id": 78}, "line_number": 3},
        ],
    }
    matched, items = synthetic._is_relevant("ast-scanner", sample, row, v1_ast, strict=False)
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
        assert synthetic._is_relevant(engine, sample, row, matched_proc, strict=False)[0]
        assert not synthetic._is_relevant(engine, sample, row, wrong_proc, strict=False)[0]

    nested_row = {"CWE Type": "94", "Vul Position": "Handler.post.render"}
    nested_payload = {
        "schema_version": 2,
        "findings": [
            {"cwe": "CWE-94", "procedure": "Handler.post.<locals>.render"},
        ],
    }
    assert synthetic._is_relevant("cpg", sample, nested_row, nested_payload, strict=False)[0]


def test_bundled_pairs_match_metadata(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["synthetic.py"])
    args = synthetic._parse_args()
    expected = synthetic._expected_rows(args.dataset.parent / "SyntheticDataset.csv")
    assert len(expected) == 120
    assert {path.stem for path in args.dataset.glob("*/*.py")} == {
        f"{case}_{variant}" for case in expected for variant in ("fix", "vul")
    }
