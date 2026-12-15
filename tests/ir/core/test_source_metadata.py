"""Regression tests for parsed-once module source metadata sharing."""

from __future__ import annotations

from types import SimpleNamespace

from pyflow.analysis.ifds import build_supergraph_from_cfgs
from pyflow.analysis.ifds.frontend.preparation import prepare_program_for_ifds
from pyflow.ir.cfg import transform as cfg_transform
from pyflow.analysis.ifds.reporting import SourceSpan
from pyflow.application import context
from pyflow.application.cpg import build_cpg_from_directory
from pyflow.application.program import Program
from pyflow.checker.ifds import reporting as ifds_reporting
from pyflow.frontend import extractor as frontend_extractor
from pyflow.frontend import source as frontend_source
from pyflow.frontend import source_metadata
from pyflow.frontend.extractor import Extractor, extract_program
from pyflow.frontend.source_metadata import extract_module_source_metadata
from pyflow.ir.core import IRCatalog, ensure_codes_indexed, rebuild_program_ir
from pyflow.ir.core.source_metadata import SourceModuleMetadata
from pyflow.ir.cpg import CPGEdgeKind
from pyflow.language import source_compat


def _no_reparse(*args, **kwargs):  # pragma: no cover - assertion helper
    raise AssertionError("Downstream consumer unexpectedly re-parsed source")


def test_extractor_publishes_source_metadata_and_ifds_reuses_it_without_reparsing(
    tmp_path, monkeypatch
):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "handler.py"
    target.write_text(
        "import sqlite3\n"
        "from .helpers import get_conn\n"
        "def run(raw):\n"
        "    conn = sqlite3.connect(':memory:')\n"
        "    cur = conn.cursor()\n"
        "    def inner():\n"
        "        return cur.execute(raw)\n"
        "    return inner()\n",
        encoding="utf-8",
    )

    compiler = context.CompilerContext(None)
    extractor = Extractor(compiler, verbose=False, analysis_root=str(tmp_path))
    program = extractor.extract_from_file(str(target))

    metadata = program.ir.source_metadata_for(str(target))
    assert metadata is not None
    assert metadata.module_imports["sqlite3"] == "sqlite3"
    assert metadata.module_imports["get_conn"] == "pkg.helpers.get_conn"

    # Delete the file on disk and poison source parsing; IFDS adapter and reporting
    # must rely strictly on the IRCatalog metadata published during extraction.
    target.unlink()
    monkeypatch.setattr(source_compat, "parse_python_source", _no_reparse)
    monkeypatch.setattr(frontend_source, "read_python_source", _no_reparse)
    monkeypatch.setattr(source_metadata, "load_source_metadata", _no_reparse)

    prepared = prepare_program_for_ifds(
        compiler,
        program,
        get_cfg=lambda code: cfg_transform.evaluate(compiler, code),
    )
    adapter = build_supergraph_from_cfgs(
        prepared.cfgs,
        catalog=program.ir,
        cfgs_indexed=True,
    )
    call_bindings = adapter._source_call_bindings

    run_cfg = next(cfg for cfg in prepared.cfgs if cfg.code.codeName() == "run")
    assert call_bindings[run_cfg]["conn"] == "sqlite3.Connection"
    assert call_bindings[run_cfg]["cur"] == "sqlite3.Cursor"
    assert call_bindings[run_cfg]["get_conn"] == "pkg.helpers.get_conn"

    fake_node = SimpleNamespace(procedure=run_cfg)
    monkeypatch.setattr(
        ifds_reporting,
        "source_span_for_node",
        lambda _adapter, _node: SourceSpan(str(target), 7, 4),
    )
    assert ifds_reporting._source_procedure(adapter, fake_node) == "run.inner"


def test_source_metadata_survives_batch_extraction_and_catalog_rebuild(tmp_path):
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("import sqlite3\ndef helper():\n    return sqlite3.connect(':memory:')\n")
    second.write_text("from a import helper\ndef caller():\n    return helper()\n")

    compiler = context.CompilerContext(None)
    compiler.extractor = Extractor(
        compiler,
        verbose=False,
        source_code={
            str(first): first.read_text(encoding="utf-8"),
            str(second): second.read_text(encoding="utf-8"),
        },
        analysis_root=str(tmp_path),
    )
    program = Program()
    extract_program(compiler, program)

    assert program.ir.source_metadata_for(str(first)) is not None
    assert program.ir.source_metadata_for(str(second)) is not None
    assert program.ir.source_metadata_for(str(first)).factory_return_types["helper"] == (
        "sqlite3.Connection"
    )

    rebuilt = rebuild_program_ir(program)
    assert rebuilt.source_metadata_for(str(first)) is not None
    assert rebuilt.source_metadata_for(str(second)) is not None

    merged = ensure_codes_indexed(list(program.liveCode), rebuild_semantics=False)
    assert merged.source_metadata_for(str(first)) is not None
    assert merged.source_metadata_for(str(second)) is not None


def test_cpg_build_reuses_extractor_source_metadata_without_reparsing(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text(
        "class Base:\n"
        "    def run(self):\n"
        "        return 1\n"
        "class Derived(Base):\n"
        "    pass\n"
        "def helper():\n"
        "    return Derived()\n",
        encoding="utf-8",
    )
    (tmp_path / "b.py").write_text(
        "from a import helper\n" "def caller():\n" "    return helper()\n",
        encoding="utf-8",
    )

    real_parse = frontend_extractor.parse_python_source
    parsed_files: list[str] = []

    def counting_parse(source: str, filename: str = "<string>", **kwargs):
        parsed_files.append(filename)
        return real_parse(source, filename=filename, **kwargs)

    monkeypatch.setattr(frontend_extractor, "parse_python_source", counting_parse)
    monkeypatch.setattr(source_compat, "parse_python_source", counting_parse)
    monkeypatch.setattr(source_metadata, "load_source_metadata", _no_reparse)

    cpg = build_cpg_from_directory(str(tmp_path))
    assert any(
        edge.kind == CPGEdgeKind.CALL
        and edge.target in cpg.nodes("helper")
        and edge.source in cpg.nodes("caller")
        for edge in cpg.all_edges(kinds={CPGEdgeKind.CALL})
    )
    # Exactly one parse per source file across the entire extraction + CPG build.
    assert parsed_files.count(str(tmp_path / "a.py")) == 1
    assert parsed_files.count(str(tmp_path / "b.py")) == 1


def test_ir_catalog_source_metadata_lookup_matches_normalized_and_synthetic_keys(tmp_path):
    file_path = tmp_path / "sub" / "mod.py"
    file_path.parent.mkdir()
    meta = extract_module_source_metadata(
        source_compat.parse_python_source("import os\n", filename=str(file_path)),
        filename=str(file_path),
    )
    catalog = IRCatalog()
    catalog.register_source_metadata(meta)

    assert catalog.source_metadata_for(str(tmp_path / "sub" / "." / "mod.py")) is meta
    assert isinstance(meta, SourceModuleMetadata)
