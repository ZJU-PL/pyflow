"""The project runner separates exported facts, metrics and opted-in clients."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

RUNNER = Path(__file__).resolve().parents[4] / "evaluation" / "kcfa" / "run.py"


@pytest.fixture
def run(tmp_path):
    entry = tmp_path / "sample.py"
    entry.write_text("""
def readonly(f): return f
@readonly
def add(cfg):
    cfg["roles"].append(1)
settings = {"roles": []}
local = settings.copy()
add(local)
for key in settings:
    settings.clear()
""")

    def invoke(*args):
        output = subprocess.check_output(
            [sys.executable, str(RUNNER), str(entry), *args], text=True
        )
        return json.loads(output)["runs"]

    return invoke


def test_stats_and_fact_exports_do_not_run_clients(run):
    rows = run(
        "--policy", "0-cfa", "--policy", "1-cfa", "--stats", "full", "--functions", "--modref"
    )
    assert [row["policy"] for row in rows] == ["0-cfa", "1-cfa"]
    for row in rows:
        assert row["complete"] and not row["clients"]
        assert row["statistics"]["effects"]["modifies_arguments"] >= 1
        assert any(
            access["operation"] == "append" and access["mode"] == "write"
            for access in row["facts"]["modref"]
        )
        summaries = row["facts"]["functions"]["summaries"]
        add = next(s for s in summaries if s["function"] == "sample.add")
        assert add["readonly"] is False
        assert "violations" not in add


@pytest.mark.parametrize(
    "client",
    [
        "iteration_invalidation",
        "shared_state_writes",
        "protected_object_writes",
        "effect_contracts",
    ],
)
def test_clients_are_independently_selectable(run, client):
    roots = ("--protected-root", "settings") if client == "protected_object_writes" else ()
    (row,) = run("--stats", "none", "--client", client, *roots)
    assert not row["statistics"] and not row["facts"]
    assert list(row["clients"]) == [client]
    report = row["clients"][client]
    if client == "effect_contracts":
        assert report[0]["status"] == "may_violate"
    else:
        assert report["complete"] and report["findings"]


def test_validation_and_relation_export_for_multiple_heap_depths(run, tmp_path):
    rows = run(
        "--policy",
        "2-cfa",
        "--heap-depth",
        "0",
        "--heap-depth",
        "1",
        "--heap-abstraction",
        '{"strings":"value"}',
        "--validate",
        "--relations-dir",
        str(tmp_path),
    )
    assert [row["heap_depth"] for row in rows] == [0, 1]
    for row in rows:
        assert row["validation"]["valid"]
        assert row["heap_abstraction"]["strings"] == "value"
        assert row["facts"]["export"]["counts"]["VarPointsTo"] > 0
        assert (tmp_path / f"2-cfa-h{row['heap_depth']}" / "VarPointsTo.tsv").is_file()
