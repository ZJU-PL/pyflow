"""Context and session helpers for running PyFlow canonical dataflow analyses."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pyflow.application.context import CompilerContext
from pyflow.application.program import Program
from pyflow.checker.common.diagnostics import CheckerDiagnostic
from pyflow.frontend.source import read_python_source
from pyflow.util.application.console import Console

from ..frontend.canonical import collect_canonical_sources

if TYPE_CHECKING:
    from pyflow.ir.canonical import IRScopeGraph


@dataclass
class AnalysisSession:
    """Holds analysis state and canonical IR scopes for dataflow detectors."""

    compiler: Optional[CompilerContext]
    program: Optional[Program]
    queries: object
    sources_by_name: Dict[str, str]
    analysis_facts: object
    # Cross-module tracking
    func_to_file: Dict[str, str]  # Maps function name to its defining file
    file_imports: Dict[str, Dict[str, str]]  # Maps file -> {imported_name: imported_symbol}
    all_source_code: Dict[str, str]  # Maps filename -> source code
    diagnostics: tuple[CheckerDiagnostic, ...] = ()
    ir_graphs_by_name: Dict[str, "IRScopeGraph"] = field(default_factory=dict)
    declared_entries: tuple[str, ...] = ()

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[Union[str, Path]],
        *,
        verbose: bool = False,
        recursive: bool = False,
        include: Optional[Iterable[str]] = None,
        exclude: Optional[Iterable[str]] = None,
    ) -> "AnalysisSession":
        console = Console(out=None if verbose else io.StringIO(), verbose=verbose)
        compiler = CompilerContext(console)
        program = Program()

        include = tuple(include or ("*.py",))
        exclude = tuple(exclude or ())

        python_files = cls._collect_files(paths, recursive, include, exclude)
        if not python_files:
            raise ValueError("No Python files found to analyze.")

        all_source_code: Dict[str, str] = {}
        diagnostics = []
        for path in python_files:
            try:
                all_source_code[str(path)] = read_python_source(path)
            except (OSError, UnicodeError, SyntaxError) as error:
                diagnostics.append(
                    CheckerDiagnostic(
                        message=str(error),
                        code="legacy-dataflow-source-read-error",
                        affects_completeness=True,
                        filename=str(path),
                        operation="read",
                    )
                )

        compiler.program = program
        sources_by_name, func_to_file, file_imports, ir_graphs_by_name, declared_entries = (
            collect_canonical_sources(all_source_code)
        )
        return cls(
            compiler=compiler,
            program=program,
            queries=None,
            sources_by_name=sources_by_name,
            analysis_facts=None,
            func_to_file=func_to_file,
            file_imports=file_imports,
            all_source_code=all_source_code,
            diagnostics=tuple(diagnostics),
            ir_graphs_by_name=ir_graphs_by_name,
            declared_entries=declared_entries,
        )

    @staticmethod
    def _collect_files(
        paths: Sequence[Union[str, Path]],
        recursive: bool,
        include: Tuple[str, ...],
        exclude: Tuple[str, ...],
    ) -> List[Path]:
        from fnmatch import fnmatch
        from pyflow.frontend.file_selection import discover_python_files, path_is_excluded

        def matches(name: str) -> bool:
            return any(fnmatch(name, pat) for pat in include)

        files: List[Path] = []
        for raw in paths:
            path = Path(raw)
            if path.is_file():
                if matches(path.name) and not path_is_excluded(path, exclude, path.parent):
                    files.append(path)
                continue
            if path.is_dir():
                iterator = discover_python_files(path, recursive=recursive, exclude=exclude)
                for candidate in iterator:
                    if matches(candidate.name):
                        files.append(candidate)
        return sorted(set(files))

    @staticmethod
    def _collect_sources_and_imports(
        program: Program, all_source_code: Dict[str, str]
    ) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Dict[str, str]]]:
        """Lower source files via canonical IR and map qualified names to sources and imports."""
        del program
        name_to_source, func_to_file, file_imports, _, _ = collect_canonical_sources(
            all_source_code
        )
        return name_to_source, func_to_file, file_imports
