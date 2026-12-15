import argparse
import json

from pyflow.cli import alias


def _args(*argv):
    parser = argparse.ArgumentParser()
    alias.add_alias_parser(parser.add_subparsers())
    return parser.parse_args(["alias", *map(str, argv)])


def test_kcfa_cli_resolves_project_imports(tmp_path, capsys):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text("class A: pass\na = A()\n", encoding="utf-8")
    entry = tmp_path / "main.py"
    entry.write_text(
        "from pkg.model import A, a\naa = a\ninstance = A()\n",
        encoding="utf-8",
    )

    args = _args(entry, "--engine", "kcfa", "--json", "--max-seconds", "20")
    assert alias.run_alias_analysis(str(entry), args) == 0

    payload = json.loads(capsys.readouterr().out)
    variables = payload[0]["variables"]
    assert any("A()" in item for item in variables["instance"]["points_to"])
    assert variables["aa"]["points_to"] == variables["a"]["points_to"]
    assert not any("<native" in item for item in variables["instance"]["points_to"])


def test_kcfa_import_depth_defaults_to_unlimited_and_accepts_bounds():
    assert _args("input.py").import_depth == -1
    assert _args("input.py", "--import-depth", "0").import_depth == 0
    assert _args("input.py", "--import-depth", "1").import_depth == 1
    assert _args("input.py", "--import-depth", "-1").import_depth == -1


def test_kcfa_cli_resolves_src_layout_with_repo_project_root(tmp_path, capsys):
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text("class A: pass\na = A()\n", encoding="utf-8")
    entry = package / "main.py"
    entry.write_text(
        "from pkg.model import A, a\nfrom .model import a as rel_a\ninstance = A()\n",
        encoding="utf-8",
    )

    args = _args(
        entry,
        "--engine",
        "kcfa",
        "--project-root",
        tmp_path,
        "--json",
        "--max-seconds",
        "20",
    )
    assert alias.run_alias_analysis(str(entry), args) == 0

    payload = json.loads(capsys.readouterr().out)
    variables = payload[0]["variables"]
    assert any("A()" in item for item in variables["instance"]["points_to"])
    assert variables["rel_a"]["points_to"] == variables["a"]["points_to"]
    assert payload[0]["complete"] is True
