"""CLI entrypoint for alias analysis — flow-sensitive heap and k-CFA pointer."""

from __future__ import annotations

import argparse
import ast
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from pyflow.analysis.alias.flow_sensitive import HeapAnalysis
from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import (
    DEFAULT_MAX_ITERATIONS,
)
from pyflow.cli.analysis_budget import (
    AnalysisBudgetExceeded,
    analysis_time_budget,
    positive_seconds,
)


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _import_depth(value: str) -> int:
    parsed = int(value)
    if parsed < -1:
        raise argparse.ArgumentTypeError("must be >= -1 (-1 means unlimited)")
    return parsed


def add_alias_parser(subparsers):
    """Add the alias subcommand parser."""
    parser = subparsers.add_parser(
        "alias",
        help="Run alias analysis on Python files (flow-sensitive or k-CFA)",
        description=(
            "Parse one or more Python source files and run alias analysis. "
            "Supports two engines: flow-sensitive (heap alias/escape analysis) "
            "and kcfa (k-CFA pointer/call-graph analysis)."
        ),
    )
    parser.add_argument(
        "input_path",
        help="Python file or directory to analyze",
    )
    parser.add_argument(
        "--engine",
        choices=["flow-sensitive", "kcfa"],
        default="flow-sensitive",
        help="Analysis engine: flow-sensitive (default) or kcfa",
    )
    parser.add_argument(
        "--k",
        type=_non_negative_int,
        default=1,
        help="k-CFA context sensitivity depth (kcfa engine only, default: 1)",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project source root for kcfa imports (default: inferred from the entry file)",
    )
    parser.add_argument(
        "--import-depth",
        type=_import_depth,
        default=-1,
        help=(
            "Maximum transitive import depth for kcfa "
            "(default: -1 for unlimited demand-driven resolution; 0 analyzes only the entry module)"
        ),
    )
    parser.add_argument(
        "--max-seconds",
        type=positive_seconds,
        default=30.0,
        help="Wall-clock budget for the entire analysis (default: 30; reports partial)",
    )
    parser.add_argument(
        "--max-iterations",
        type=_positive_int,
        default=None,
        help=(
            "kcfa engine only: solver work-item budget "
            f"(default: backend default, {DEFAULT_MAX_ITERATIONS})"
        ),
    )
    parser.add_argument(
        "--max-points-to-size",
        type=_positive_int,
        default=200,
        help=(
            "kcfa engine only: widen points-to sets at this size "
            "(default: 200; widened queries are reported incomplete)"
        ),
    )
    parser.add_argument(
        "--all-scopes",
        action="store_true",
        help=(
            "kcfa engine only: analyze every function/method body, not just code "
            "reachable from the entry module (slower, needed for library modules)"
        ),
    )
    parser.add_argument(
        "--include-stubs",
        action="store_true",
        help="kcfa engine only: include stdlib/framework stub bindings in variable reports",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recursively analyze Python files in a directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of human-friendly text",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Include per-entry details",
    )
    return parser


def _discover_python_files(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        pattern = "**/*.py" if recursive else "*.py"
        return sorted(p for p in input_path.glob(pattern) if p.is_file())
    raise FileNotFoundError(f"Path not found: {input_path}")


def _convert_functions(source: str, filename: str) -> dict[str, object]:
    from pyflow.frontend.conversion.ast import ASTConverter
    from pyflow.language.source_compat import parse_python_source

    tree = parse_python_source(source, filename=filename)
    converter = ASTConverter(verbose=False)
    result: dict[str, object] = {}

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        try:
            func_def = converter._convert_function_def(node)
        except Exception:
            continue
        if func_def is None:
            continue
        code = getattr(func_def, "code", None)
        if code is None:
            continue
        result[code.name] = code

    return result


# ---------------------------------------------------------------------------
# Flow-sensitive (heap) engine
# ---------------------------------------------------------------------------


def _format_entry(entry, verbose: bool) -> str:
    loc = entry.location
    sig = "S" if entry.is_singleton else " "
    esc = "E" if entry.is_escaped else " "
    label = entry.label

    if verbose:
        strong = "strong" if entry.is_strong else "weak"
        sel = getattr(loc, "selectors", ())
        sel_str = f"  selectors={list(sel)}" if sel else ""
        return f"    [{sig}{esc}] refs={entry.ref_count} {label}  " f"[{strong}]{sel_str}"
    return f"    [{sig}{esc}] refs={entry.ref_count} {label}"


def _build_alias_group_lines(all_entries, graph, verbose: bool) -> list[str]:
    lines: list[str] = []
    groups: dict[int, list] = {}
    group_ref_count: dict[int, int] = {}
    for entry in all_entries:
        key = id(entry.aliases)
        groups.setdefault(key, []).append(entry)
        group_ref_count[key] = entry.ref_count

    multi_member = {k: v for k, v in groups.items() if len(v) >= 2}
    if not multi_member and not verbose:
        return lines

    header = "    alias groups (must-alias):" if multi_member else ""
    if header:
        lines.append(header)
    for group_list in multi_member.values():
        labels = sorted(e.label for e in group_list)
        refs = group_ref_count[id(group_list[0].aliases)]
        status_flags = []
        if any(e.is_singleton for e in group_list):
            status_flags.append("S")
        if any(e.is_escaped for e in group_list):
            status_flags.append("E")
        flags = f" [{''.join(status_flags)}]" if status_flags else ""
        lines.append(f"      {{{', '.join(labels)}}}{flags}  refs={refs}")

    group_keys = list(groups.keys())
    may_pairs: list[tuple[str, str, str]] = []
    for i in range(len(group_keys)):
        for j in range(i + 1, len(group_keys)):
            a_entry = groups[group_keys[i]][0]
            b_entry = groups[group_keys[j]][0]
            if graph.may_alias(a_entry.location, b_entry.location):
                a_labels = ", ".join(sorted(e.label for e in groups[group_keys[i]]))
                b_labels = ", ".join(sorted(e.label for e in groups[group_keys[j]]))
                exact = "≡" if graph.must_alias(a_entry.location, b_entry.location) else "~"
                may_pairs.append((f"{{{a_labels}}}", f"{{{b_labels}}}", exact))

    if may_pairs:
        if header:
            lines.append("    may-alias:")
        else:
            lines.append("    may-alias:")
        for a_lab, b_lab, exact in may_pairs:
            lines.append(f"      {exact} {a_lab}  ↔  {b_lab}")

    return lines


def _collect_param_names(code) -> list[str]:
    param_names: list[str] = []
    if hasattr(code, "codeparameters") and code.codeparameters is not None:
        cp = code.codeparameters
        for attr in ("selfparam", "posonlyparams", "params"):
            objs = getattr(cp, attr, None) or ()
            if not isinstance(objs, (list, tuple)):
                objs = (objs,)
            for p in objs:
                if hasattr(p, "name"):
                    param_names.append(p.name)
    return param_names


def _analyze_file_flow_sensitive(filepath: Path, verbose: bool) -> None:
    from pyflow.frontend.source import read_python_source
    from pyflow.language.source_compat import parse_python_source

    source = read_python_source(filepath)
    codes = _convert_functions(source, str(filepath))
    source_names = {
        node.id
        for node in ast.walk(parse_python_source(source, filename=str(filepath)))
        if isinstance(node, ast.Name)
    }

    if not codes:
        print(f"  (no functions found to analyze)")
        return

    print(f"# {filepath}  [engine: flow-sensitive]")
    print()

    for func_name, code in codes.items():
        analysis = HeapAnalysis()
        try:
            graph = analysis.analyze(None, code)
        except Exception as exc:
            print(f"  {func_name}(): ERROR — {exc}", file=sys.stderr)
            continue

        param_names = _collect_param_names(code)
        all_entries = list(graph.iter_entries())
        if not verbose:
            all_entries = [
                entry
                for entry in all_entries
                if entry.label in source_names
                or not (
                    entry.label.startswith(("interpreter_", "__pyflow_"))
                    or entry.label in {"UnboundLocalError", "NameError"}
                )
            ]
        singleton_count = sum(1 for e in all_entries if e.is_singleton)
        escaped_count = sum(1 for e in all_entries if e.is_escaped)

        seen_groups: set[int] = set()
        for e in all_entries:
            seen_groups.add(id(e.aliases))
        group_count = len(seen_groups)

        print(f"  {func_name}({', '.join(param_names)})")
        print(
            f"    entries={len(all_entries)}  "
            f"singletons={singleton_count}  "
            f"escaped={escaped_count}  "
            f"alias-groups={group_count}"
        )

        for entry in all_entries:
            print(_format_entry(entry, verbose))

        group_lines = _build_alias_group_lines(all_entries, graph, verbose)
        if group_lines:
            for l in group_lines:
                print(l)

        print()


def _to_json_entry_flow_sensitive(entry, graph) -> dict:
    must_aliases = sorted(
        e.label for e in graph.iter_entries() if graph.must_alias(e.location, entry.location)
    )
    may_aliases = sorted(
        e.label
        for e in graph.iter_entries()
        if graph.may_alias(e.location, entry.location)
        and not graph.must_alias(e.location, entry.location)
    )
    return {
        "label": entry.label,
        "is_singleton": entry.is_singleton,
        "cardinality": entry.cardinality.value,
        "is_escaped": entry.is_escaped,
        "is_strong": entry.is_strong,
        "ref_count": entry.ref_count,
        "must_aliases": must_aliases,
        "may_aliases": may_aliases,
    }


def _analyze_file_flow_sensitive_json(filepath: Path) -> dict:
    source = filepath.read_text()
    codes = _convert_functions(source, str(filepath))
    functions: dict[str, object] = {}

    for func_name, code in codes.items():
        analysis = HeapAnalysis()
        try:
            graph = analysis.analyze(None, code)
        except Exception as exc:
            functions[func_name] = {"error": str(exc)}
            continue

        entries = [_to_json_entry_flow_sensitive(e, graph) for e in graph.iter_entries()]
        functions[func_name] = {
            "entry_count": len(entries),
            "singleton_count": sum(1 for e in entries if e["is_singleton"]),
            "escaped_count": sum(1 for e in entries if e["is_escaped"]),
            "entries": entries,
        }

    return {"file": str(filepath), "functions": functions}


# ---------------------------------------------------------------------------
# k-CFA pointer engine
# ---------------------------------------------------------------------------


def _resolve_project_root(project_root: Path | None) -> Path | None:
    """Return the import root for ``project_root``.

    Passing a package directory (one containing ``__init__.py``) makes
    ``from pkg.mod import name`` unresolvable and silently degrades every
    project import to an opaque native object, so walk out to the real import
    root the same way ``pyflow capabilities`` does.
    """
    if project_root is None:
        return None
    root = project_root.resolve()
    while (root / "__init__.py").is_file() and root.parent != root:
        root = root.parent
    return root


def _analyze_file_kcfa(
    filepath: Path,
    k: int,
    verbose: bool,
    *,
    project_root: Path | None = None,
    import_depth: int | None = None,
    analyze_all_scopes: bool = False,
    max_iterations: int | None = None,
    max_points_to_size: int | None = None,
    include_stubs: bool = False,
) -> None:
    source = filepath.read_text()

    print(f"# {filepath}  [engine: kcfa, k={k}]")
    print()

    try:
        solver_options = {}
        if max_iterations is not None:
            solver_options["max_iterations"] = max_iterations
        if max_points_to_size is not None:
            solver_options["max_points_to_size"] = max_points_to_size
        resolved_depth = import_depth if import_depth is not None else -1
        analysis = PointerAnalysis.from_project(
            filepath,
            project_path=project_root,
            k=k,
            max_import_depth=resolved_depth,
            analyze_all_scopes=analyze_all_scopes,
            lazy_ir_construction=(resolved_depth != 0 and not analyze_all_scopes),
            **solver_options,
        )
        result = analysis.run()
    except Exception as exc:
        print(f"  ERROR — {exc}", file=sys.stderr)
        return

    call_edges = result.call_edges()
    print(f"  call edges: {len(call_edges)}")
    solver_line = (
        "  solver: "
        f"complete={'yes' if result.complete else 'no'} "
        f"stop_reason={result.stop_reason}"
    )
    if result.incomplete_reason is not None:
        solver_line += f" incomplete_reason={result.incomplete_reason}"
    print(solver_line)
    if not result.complete and verbose:
        for reason in result.incomplete_reasons()[:10]:
            kind = reason.get("kind", "unknown")
            message = str(reason.get("message", ""))[:160]
            print(f"    incomplete[{kind}]: {message}")
    if verbose:
        for caller, callee in call_edges:
            print(f"    {caller} → {callee}")

    scoped_entries: dict[str, list[tuple[str, set[str]]]] = {}
    for name in _collect_variable_names(source):
        for scope_label, bindings in result.scoped_bindings_for_name(
            name, include_stubs=include_stubs
        ).items():
            qual = f"{scope_label}::{name}"
            scoped_entries.setdefault(qual, []).extend(bindings)

    print(f"  tracked variables: {len(scoped_entries)}")
    for qual in sorted(scoped_entries):
        bindings = scoped_entries[qual]
        pts = set().union(*(ctx_pts for _, ctx_pts in bindings))
        print(f"    {qual} → {sorted(pts) if pts else '∅'}")
        if verbose:
            for ctx, ctx_pts in sorted(bindings, key=lambda item: item[0]):
                print(f"      [{ctx}] → {sorted(ctx_pts)}")

    print()


def _collect_variable_names(source: str) -> set[str]:
    """Collect every name the source can bind.

    Only ``ast.Name`` nodes used to be collected, which silently omitted
    imported names (``from x import y``), functions, classes, parameters and
    exception variables from the report even though their bindings exist.
    """
    from pyflow.language.source_compat import parse_python_source

    names: set[str] = set()
    for node in ast.walk(parse_python_source(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            # ``import a.b`` binds ``a``; ``import a.b as c`` binds ``c``.
            names.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
    return names


def _analyze_file_kcfa_json(
    filepath: Path,
    k: int,
    *,
    project_root: Path | None = None,
    import_depth: int | None = None,
    analyze_all_scopes: bool = False,
    max_iterations: int | None = None,
    max_points_to_size: int | None = None,
    include_stubs: bool = False,
) -> dict:
    source = filepath.read_text()
    result_data: dict = {
        "file": str(filepath),
        "engine": "kcfa",
        "k": k,
        "all_scopes": analyze_all_scopes,
    }

    try:
        solver_options = {}
        if max_iterations is not None:
            solver_options["max_iterations"] = max_iterations
        if max_points_to_size is not None:
            solver_options["max_points_to_size"] = max_points_to_size
        resolved_depth = import_depth if import_depth is not None else -1
        analysis = PointerAnalysis.from_project(
            filepath,
            project_path=project_root,
            k=k,
            max_import_depth=resolved_depth,
            analyze_all_scopes=analyze_all_scopes,
            lazy_ir_construction=(resolved_depth != 0 and not analyze_all_scopes),
            **solver_options,
        )
        result = analysis.run()
    except Exception as exc:
        result_data["error"] = str(exc)
        return result_data

    # Partial analyses must be distinguishable from complete ones; without
    # these fields a consumer cannot tell "no targets" from "gave up".
    result_data["complete"] = result.complete
    result_data["fixpoint_complete"] = result.fixpoint_complete
    result_data["stop_reason"] = result.stop_reason
    result_data["incomplete_reason"] = result.incomplete_reason
    result_data["statistics"] = result.statistics()
    reasons = result.incomplete_reasons()
    result_data["incomplete_reasons"] = reasons[: int(50)]
    result_data["incomplete_reason_count"] = sum(reason.get("count", 1) for reason in reasons)

    call_edges = result.call_edges()
    result_data["call_edges"] = [{"caller": c, "callee": t} for c, t in call_edges]

    variables: dict[str, object] = {}
    scoped_variables: dict[str, object] = {}
    for name in sorted(_collect_variable_names(source)):
        pts = result.points_to_name_union(name, include_stubs=include_stubs)
        if pts:
            variables[name] = {
                "points_to": sorted(pts),
                "bindings": [
                    {"context": ctx, "points_to": sorted(ctx_pts)}
                    for ctx, ctx_pts in result.bindings_for_name(name, include_stubs=include_stubs)
                ],
            }
        for scope_label, bindings in sorted(
            result.scoped_bindings_for_name(name, include_stubs=include_stubs).items()
        ):
            scoped_pts = set().union(*(ctx_pts for _, ctx_pts in bindings))
            scoped_variables[f"{scope_label}::{name}"] = {
                "scope": scope_label,
                "name": name,
                "points_to": sorted(scoped_pts),
                "bindings": [
                    {"context": ctx, "points_to": sorted(ctx_pts)} for ctx, ctx_pts in bindings
                ],
            }
    result_data["variables"] = variables
    result_data["scoped_variables"] = scoped_variables

    return result_data


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def run_alias_analysis(input_path: str, args) -> int:
    engine: str = getattr(args, "engine", "flow-sensitive")
    k: int = getattr(args, "k", 1)

    try:
        files = _discover_python_files(Path(input_path), getattr(args, "recursive", False))
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    if not files:
        print("No Python files found to analyze", file=sys.stderr)
        return 1

    verbose = getattr(args, "verbose", False)
    json_mode = getattr(args, "json", False)
    project_root = _resolve_project_root(getattr(args, "project_root", None))
    import_depth = getattr(args, "import_depth", None)
    analyze_all_scopes = bool(getattr(args, "all_scopes", False))
    include_stubs = bool(getattr(args, "include_stubs", False))
    max_iterations = getattr(args, "max_iterations", None)
    max_points_to_size = getattr(args, "max_points_to_size", None)

    all_results = []
    text_results = []
    filepath = files[0]
    analyzed = 0
    failed = 0
    current_index = 0
    try:
        with analysis_time_budget(getattr(args, "max_seconds", 30.0)):
            for current_index, filepath in enumerate(files):
                try:
                    if json_mode:
                        with redirect_stdout(sys.stderr):
                            result = (
                                _analyze_file_kcfa_json(
                                    filepath,
                                    k,
                                    project_root=project_root,
                                    import_depth=import_depth,
                                    analyze_all_scopes=analyze_all_scopes,
                                    max_iterations=max_iterations,
                                    max_points_to_size=max_points_to_size,
                                    include_stubs=include_stubs,
                                )
                                if engine == "kcfa"
                                else _analyze_file_flow_sensitive_json(filepath)
                            )
                        all_results.append(result)
                    else:
                        buffer = StringIO()
                        with redirect_stdout(buffer):
                            if engine == "kcfa":
                                _analyze_file_kcfa(
                                    filepath,
                                    k,
                                    verbose,
                                    project_root=project_root,
                                    import_depth=import_depth,
                                    analyze_all_scopes=analyze_all_scopes,
                                    max_iterations=max_iterations,
                                    max_points_to_size=max_points_to_size,
                                    include_stubs=include_stubs,
                                )
                            else:
                                _analyze_file_flow_sensitive(filepath, verbose)
                        text_results.append(buffer.getvalue())
                    analyzed += 1
                except (OSError, SyntaxError, UnicodeError) as exc:
                    failed += 1
                    if json_mode:
                        all_results.append(
                            {"file": str(filepath), "engine": engine, "error": str(exc)}
                        )
                    else:
                        text_results.append(f"# {filepath}\n  ERROR — {exc}\n")
    except AnalysisBudgetExceeded as exc:
        all_results.append(
            {
                "file": str(filepath),
                "engine": engine,
                "status": "partial",
                "diagnostics": [{"code": "analysis-time-budget", "message": str(exc)}],
            }
        )
        # Record every file the budget prevented us from analyzing, otherwise a
        # machine consumer cannot distinguish "clean" from "never looked at".
        for skipped in files[current_index + 1 :]:
            all_results.append(
                {
                    "file": str(skipped),
                    "engine": engine,
                    "status": "skipped",
                    "diagnostics": [
                        {
                            "code": "analysis-time-budget",
                            "message": str(exc),
                        }
                    ],
                }
            )
        print(
            f"Alias analysis is partial: {exc}; remaining files were not analyzed",
            file=sys.stderr,
        )
        text_results.append(f"Alias analysis: partial ({exc})\n")
    if json_mode:
        import json

        print(json.dumps(all_results, indent=2))
    else:
        print("".join(text_results), end="")
    return 0 if analyzed or not failed else 1
