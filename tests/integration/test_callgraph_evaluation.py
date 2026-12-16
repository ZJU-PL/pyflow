"""Run the bundled call-graph suites independently of the caller's directory."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SUITE = Path(__file__).resolve().parents[2] / "evaluation" / "callgraph"
PROJECTS = {"cli_tool", "data_pipeline", "ml_utils", "repo_sample", "web_framework"}
pytestmark = pytest.mark.integration


def test_repository_manifest():
    data = SUITE / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert {p["name"] for p in manifest["projects"]} == PROJECTS
    for project in manifest["projects"]:
        root = data / project["path"]
        assert (root / "callgraph.json").is_file()
        assert len(list(root.rglob("*.py"))) == project["python_files"]


@pytest.mark.parametrize("suite", ["repositories", "snippets"])
def test_default_inputs_outside_checkout(tmp_path, suite):
    report = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            str(SUITE / "run.py"),
            suite,
            "--engine",
            "constraint",
            "--output-json",
            str(report),
        ],
        cwd=tmp_path,
        check=True,
    )
    rows = json.loads(report.read_text(encoding="utf-8"))
    assert rows and all(row["error"] is None for row in rows)
    if suite == "repositories":
        assert {row["project"] for row in rows} == PROJECTS
    else:
        assert len({row["feature"] for row in rows}) > 1
