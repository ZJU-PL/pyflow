"""Runtime trace and recall measurements, separate from static queries."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import runpy
import sys
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..analysis.pointer.kcfa.constraints import CallConstraint
from ..analysis.pointer.kcfa.events import PointerEventKind
from ..analysis.pointer.kcfa.object import ClassObject, FunctionObject, MethodObject
from .precision import _scope_filename, _statement_location, _scope_qualname, _callee_object_label

_EVALUATION_MODULE_FILE = str(Path(__file__).resolve())


@dataclass(frozen=True, order=True)
class DynamicTraceEdge:
    caller_file: str
    caller_line: int
    caller_qualname: str
    callee_file: str
    callee_qualname: str


@dataclass(frozen=True)
class DynamicTrace:
    edges: FrozenSet[DynamicTraceEdge]
    call_count: int


@dataclass(frozen=True)
class DynamicRecallReport:
    dynamic_unique_edges: int
    matched_exact_site_edges: int
    matched_by_qualname_edges: int
    missed_edges: int
    recall_exact_site: float
    recall_relaxed: float
    static_edges_on_dynamic_sites: int
    precision_over_dynamic_sites: float
    missed_samples: Tuple[DynamicTraceEdge, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dynamic_unique_edges": self.dynamic_unique_edges,
            "matched_exact_site_edges": self.matched_exact_site_edges,
            "matched_by_qualname_edges": self.matched_by_qualname_edges,
            "missed_edges": self.missed_edges,
            "recall_exact_site": round(self.recall_exact_site, 6),
            "recall_relaxed": round(self.recall_relaxed, 6),
            "static_edges_on_dynamic_sites": self.static_edges_on_dynamic_sites,
            "precision_over_dynamic_sites": round(self.precision_over_dynamic_sites, 6),
            "missed_samples": [
                {
                    "caller_file": e.caller_file,
                    "caller_line": e.caller_line,
                    "caller_qualname": e.caller_qualname,
                    "callee_file": e.callee_file,
                    "callee_qualname": e.callee_qualname,
                }
                for e in self.missed_samples
            ],
        }


def trace_python_execution(
    target: Callable[[], Any] | str | Path,
    *,
    project_roots: Iterable[str | Path] = (),
    argv: Sequence[str] = (),
    extra_sys_paths: Iterable[str | Path] = (),
) -> DynamicTrace:
    """Record runtime call edges under ``project_roots`` using ``sys.monitoring``."""
    roots = tuple(str(Path(r).resolve()) for r in project_roots)
    if not roots and isinstance(target, (str, Path)):
        roots = (str(Path(target).resolve().parent),)

    root_cache: Dict[str, Optional[str]] = {}

    def _resolved_in_roots(filename: Optional[str]) -> Optional[str]:
        if not filename or filename.startswith("<"):
            return None
        cached = root_cache.get(filename, "")
        if cached != "":
            return cached
        try:
            resolved = str(Path(filename).resolve())
        except Exception:
            root_cache[filename] = None
            return None
        ok = (not roots) or any(
            resolved == root or resolved.startswith(root + "/") for root in roots
        )
        res = resolved if ok else None
        root_cache[filename] = res
        return res

    edges: Set[DynamicTraceEdge] = set()
    call_count = 0
    monitoring = getattr(sys, "monitoring", None)
    code_lines_cache: Dict[Any, List[int]] = {}
    type_file_cache: Dict[type, Optional[str]] = {}

    def _resolve_callee(callable_obj: Any) -> Optional[Tuple[str, str]]:
        target_fn = getattr(callable_obj, "__func__", callable_obj)
        callee_code = getattr(target_fn, "__code__", None)
        if callee_code is not None:
            resolved = _resolved_in_roots(callee_code.co_filename)
            if resolved is None:
                return None
            qual = str(getattr(callee_code, "co_qualname", callee_code.co_name))
            return resolved, qual
        if isinstance(callable_obj, type):
            if callable_obj in type_file_cache:
                resolved = type_file_cache[callable_obj]
            else:
                mod = sys.modules.get(getattr(callable_obj, "__module__", ""))
                mod_file = getattr(mod, "__file__", None)
                resolved = _resolved_in_roots(mod_file)
                type_file_cache[callable_obj] = resolved
            if resolved is None:
                return None
            qual = str(getattr(callable_obj, "__qualname__", callable_obj.__name__))
            return resolved, qual
        return None

    if monitoring is not None:
        tool_id = None
        for candidate_id in (monitoring.PROFILER_ID, monitoring.OPTIMIZER_ID, 3, 4):
            try:
                if monitoring.get_tool(candidate_id) is None:
                    monitoring.use_tool_id(candidate_id, "pyflow_kcfa_oracle")
                    tool_id = candidate_id
                    break
            except Exception:
                continue

        if tool_id is not None:

            def _on_call(caller_code: Any, offset: int, callable_obj: Any, _arg0: Any) -> Any:
                nonlocal call_count
                caller_file = _resolved_in_roots(caller_code.co_filename)
                if caller_file is None:
                    return monitoring.DISABLE
                caller_qual = str(getattr(caller_code, "co_qualname", caller_code.co_name))
                if caller_file == _EVALUATION_MODULE_FILE and caller_qual in {
                    "_invoke_trace_target",
                    "trace_python_execution",
                }:
                    return None
                callee_info = _resolve_callee(callable_obj)
                if callee_info is None:
                    return None
                callee_file, callee_qual = callee_info
                lines = code_lines_cache.get(caller_code)
                if lines is None:
                    lines = [int(pos[0] or 0) for pos in caller_code.co_positions()]
                    code_lines_cache[caller_code] = lines
                idx = offset // 2
                caller_line = (
                    lines[idx] if idx < len(lines) else int(caller_code.co_firstlineno or 0)
                )
                call_count += 1
                edges.add(
                    DynamicTraceEdge(
                        caller_file=caller_file,
                        caller_line=caller_line,
                        caller_qualname=str(
                            getattr(caller_code, "co_qualname", caller_code.co_name)
                        ),
                        callee_file=callee_file,
                        callee_qualname=callee_qual,
                    )
                )
                return None

            monitoring.register_callback(tool_id, monitoring.events.CALL, _on_call)
            monitoring.set_events(tool_id, monitoring.events.CALL)
            try:
                _invoke_trace_target(target, argv=argv, extra_sys_paths=extra_sys_paths)
            finally:
                monitoring.set_events(tool_id, 0)
                monitoring.register_callback(tool_id, monitoring.events.CALL, None)
                monitoring.free_tool_id(tool_id)
            return DynamicTrace(edges=frozenset(edges), call_count=call_count)

    # Fallback profiler path
    def _profile(frame, event, _arg):
        nonlocal call_count
        if event != "call":
            return
        callee_code = frame.f_code
        callee_file = _resolved_in_roots(callee_code.co_filename)
        if callee_file is None:
            return
        caller_frame = frame.f_back
        if caller_frame is None:
            return
        caller_code = caller_frame.f_code
        caller_file = _resolved_in_roots(caller_code.co_filename)
        if caller_file is None:
            return
        caller_qual = str(getattr(caller_code, "co_qualname", caller_code.co_name))
        if caller_file == _EVALUATION_MODULE_FILE and caller_qual in {
            "_invoke_trace_target",
            "trace_python_execution",
        }:
            return
        if (
            callee_file == caller_file
            and getattr(callee_code, "co_firstlineno", -1) == caller_frame.f_lineno
            and getattr(caller_code, "co_qualname", caller_code.co_name) == "<module>"
        ):
            # Class body evaluation during module import, not an invocation
            return
        call_count += 1
        edges.add(
            DynamicTraceEdge(
                caller_file=caller_file,
                caller_line=int(caller_frame.f_lineno or 0),
                caller_qualname=str(getattr(caller_code, "co_qualname", caller_code.co_name)),
                callee_file=callee_file,
                callee_qualname=str(getattr(callee_code, "co_qualname", callee_code.co_name)),
            )
        )

    old_prof = sys.getprofile()
    sys.setprofile(_profile)
    try:
        _invoke_trace_target(target, argv=argv, extra_sys_paths=extra_sys_paths)
    finally:
        sys.setprofile(old_prof)
    return DynamicTrace(edges=frozenset(edges), call_count=call_count)


def _invoke_trace_target(
    target: Callable[[], Any] | str | Path,
    *,
    argv: Sequence[str],
    extra_sys_paths: Iterable[str | Path],
) -> None:
    if callable(target):
        target()
        return
    old_argv = list(sys.argv)
    old_path = list(sys.path)
    try:
        script_path = str(Path(target).resolve())
        sys.argv = [script_path, *argv]
        for extra in reversed([str(Path(p).resolve()) for p in extra_sys_paths]):
            if extra not in sys.path:
                sys.path.insert(0, extra)
        runpy.run_path(script_path, run_name="__main__")
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path


def _norm_qualname_suffix(qualname: str) -> str:
    return qualname.replace(".<locals>.", ".").split(".")[-1]


def _qualnames_compatible(static_q: str, dyn_q: str) -> bool:
    if static_q == dyn_q:
        return True
    s_norm = static_q.replace(".<locals>.", ".")
    d_norm = dyn_q.replace(".<locals>.", ".")
    if s_norm == d_norm or s_norm.endswith("." + d_norm) or d_norm.endswith("." + s_norm):
        return True
    # Match class instantiation __init__ / __new__ or local short names
    if _norm_qualname_suffix(s_norm) == _norm_qualname_suffix(d_norm):
        return True
    return False


def evaluate_dynamic_recall(
    result: Any,
    trace: DynamicTrace,
) -> DynamicRecallReport:
    """Measure static k-CFA soundness recall against a recorded ``DynamicTrace``."""
    cg = result.state.call_graph
    static_by_file_line: Dict[Tuple[str, int], Set[str]] = defaultdict(set)
    static_by_caller_qual: Dict[str, Set[str]] = defaultdict(set)

    for edge in cg.get_edges():
        callsite_ctx = edge.callsite
        caller_scope = getattr(callsite_ctx, "scope", None)
        call_site = getattr(callsite_ctx, "content", callsite_ctx)
        stmt = getattr(call_site, "statement", None)
        caller_file = _scope_filename(caller_scope)
        if caller_file and not caller_file.startswith("<"):
            caller_file = str(Path(caller_file).resolve())
        line, _ = _statement_location(stmt)
        caller_q = _scope_qualname(caller_scope)

        callee_stmt = getattr(edge.callee, "stmt", edge.callee)
        callee_q = _scope_qualname(callee_stmt)
        static_by_file_line[(caller_file, line)].add(callee_q)
        static_by_caller_qual[caller_q].add(callee_q)

        # Class call edges target ClassObject (IRScopeGraph with kind == "class") or __init__ / __new__
        if (
            isinstance(callee_stmt, type)
            or getattr(getattr(callee_stmt, "lexical", None), "kind", None) == "class"
        ):
            static_by_file_line[(caller_file, line)].add(f"{callee_q}.__init__")
            static_by_caller_qual[caller_q].add(f"{callee_q}.__init__")
        if callee_q.endswith(".__init__"):
            cls_q = callee_q[: -len(".__init__")]
            static_by_file_line[(caller_file, line)].add(cls_q)
            static_by_caller_qual[caller_q].add(cls_q)

    for event in result.state._semantic_events:
        if event.kind is not PointerEventKind.CALL:
            continue
        constraint = event.constraint
        if not isinstance(constraint, CallConstraint):
            continue
        caller_file = _scope_filename(event.scope)
        if caller_file and not caller_file.startswith("<"):
            caller_file = str(Path(caller_file).resolve())
        line, _ = _statement_location(getattr(constraint.call_site, "statement", None))
        caller_q = _scope_qualname(event.scope)
        obj = event.abstract_object
        if isinstance(obj, (FunctionObject, MethodObject, ClassObject)):
            lbl = _callee_object_label(obj)
            static_by_file_line[(caller_file, line)].add(lbl)
            static_by_caller_qual[caller_q].add(lbl)

    # Ignore top-level <module> import wrapper calls that Python traces at runtime
    relevant_dyn = [e for e in trace.edges if e.callee_qualname != "<module>"]
    matched_exact = 0
    matched_relaxed = 0
    missed: List[DynamicTraceEdge] = []
    covered_sites: Set[Tuple[str, int]] = set()

    for de in relevant_dyn:
        exact_targets = set()
        for delta in (0, -1, 1):
            exact_targets.update(
                static_by_file_line.get((de.caller_file, de.caller_line + delta), ())
            )
        if any(_qualnames_compatible(st, de.callee_qualname) for st in exact_targets):
            matched_exact += 1
            matched_relaxed += 1
            covered_sites.add((de.caller_file, de.caller_line))
            continue

        relaxed_targets: Set[str] = set()
        for cq, targets in static_by_caller_qual.items():
            if de.caller_qualname == "<module>" and cq.endswith(Path(de.caller_file).stem):
                relaxed_targets.update(targets)
            elif _qualnames_compatible(cq, de.caller_qualname):
                relaxed_targets.update(targets)
        if any(_qualnames_compatible(st, de.callee_qualname) for st in relaxed_targets):
            matched_relaxed += 1
            covered_sites.add((de.caller_file, de.caller_line))
        else:
            missed.append(de)

    static_on_dyn_sites = sum(
        len(static_by_file_line.get((f, ln), ())) for (f, ln) in covered_sites
    )
    total_dyn = len(relevant_dyn)
    return DynamicRecallReport(
        dynamic_unique_edges=total_dyn,
        matched_exact_site_edges=matched_exact,
        matched_by_qualname_edges=matched_relaxed,
        missed_edges=len(missed),
        recall_exact_site=(matched_exact / total_dyn) if total_dyn else 1.0,
        recall_relaxed=(matched_relaxed / total_dyn) if total_dyn else 1.0,
        static_edges_on_dynamic_sites=static_on_dyn_sites,
        precision_over_dynamic_sites=(
            (matched_exact / static_on_dyn_sites) if static_on_dyn_sites else 1.0
        ),
        missed_samples=tuple(sorted(missed)[:20]),
    )
