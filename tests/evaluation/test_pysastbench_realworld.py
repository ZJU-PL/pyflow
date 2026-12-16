"""Regression tests for real-world PySASTBench matching semantics."""

from evaluation.pysastbench import realworld


def test_cwe_hierarchy_is_used_by_realworld_matching(tmp_path):
    project = tmp_path / "CVE-TEST" / "sample-vul"
    project.mkdir(parents=True)
    target = project / "app.py"
    target.write_text("def run():\n    pass\n", encoding="utf-8")
    metadata = {
        "CVE-TEST": {
            "CWE Type": "77;707",
            "vul position": "app.py:run",
        }
    }
    record = {
        "engine": "ifds",
        "project": str(project),
        "cve": "CVE-TEST",
        "payload": {
            "findings": [
                {
                    "procedure": "run",
                    "cwe": "CWE-78",
                    "cwes": ["CWE-78", "CWE-77"],
                    "primary_location": {
                        "uri": str(target),
                        "start_line": 1,
                    },
                }
            ]
        },
    }

    assert realworld._detected(record, metadata)


def test_realworld_accepts_unified_v2_and_legacy_v1_findings(tmp_path):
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
        assert realworld._finding_count(engine, payload) == 1
        rec = realworld._record(engine, project, payload=payload)
        assert realworld._detected(rec, metadata)

    legacy_ast = {
        "results": [
            {"filename": str(target_file), "line_number": 3, "issue_cwe": {"id": 94}},
        ]
    }
    assert realworld._finding_count("ast-scanner", legacy_ast) == 1
    assert realworld._detected(
        realworld._record("ast-scanner", project, payload=legacy_ast),
        metadata,
    )
