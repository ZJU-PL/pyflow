"""Interprocedural orchestration for canonical dataflow taint analysis."""

from __future__ import annotations

from pyflow.checker.common.diagnostics import CheckerDiagnostic

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

from pyflow.analysis.taint_policy import TaintPolicy, TaintRule

from ..core.base import Detector
from ..core.context import AnalysisSession
from ...common.issue import Issue
from pyflow.checker.common.taint import ProvenanceEdge, ProvenanceNode, TaintFact
from ._taint_models import (
    LegacyDataflowTaintFinding,
    LegacyDataflowTaintResult,
    LegacyDataflowTraceStep,
)
from ..semantics import TaintSinkEvent
from ..solver.interprocedural import LegacyInterproceduralAnalyzer


class LegacyDataflowTaintDetector(Detector):
    """Canonical dataflow taint detector leveraging PyFlow's CFG and relational summaries."""

    name = "legacy_dataflow_taint"
    description = "Interprocedural taint detection over canonical IR basic blocks."

    def __init__(
        self,
        sources: Optional[Set[str]] = None,
        sinks: Optional[Set[str]] = None,
        sanitizers: Optional[Set[str]] = None,
        *,
        policy: TaintPolicy | None = None,
        frameworks: Sequence[str] | None = None,
        registry_paths: Sequence[str | Path] = (),
        shape_contracts=None,
        unknown_call_policy: str = "havoc",
        entry_parameter_kinds=None,
        solver_options=None,
        max_summary_rounds: int = 100,
    ):
        self._manual_sources = set(sources or ())
        self._manual_sinks = set(sinks or ())
        self._manual_sanitizers = set(sanitizers or ())
        self._configured_policy = policy
        self.policy = policy
        self.frameworks = None if frameworks is None else tuple(frameworks)
        self.registry_paths = tuple(registry_paths)
        self.solver_options = solver_options
        self.max_summary_rounds = max_summary_rounds
        self.shape_contracts = shape_contracts
        if unknown_call_policy not in {"preserve", "havoc"}:
            raise ValueError("legacy-dataflow unknown-call policy must be preserve or havoc")
        self.unknown_call_policy = unknown_call_policy
        self.entry_parameter_kinds = (
            None if entry_parameter_kinds is None else frozenset(entry_parameter_kinds)
        )
        self.sources: Set[str] = set()
        self.sinks: Set[str] = set()
        self.sanitizers: Set[str] = set()
        self.sink_positions: Dict[str, Set[int]] = {}

    def run(self, session: AnalysisSession) -> List[Issue]:
        """
        Run taint analysis using PyFlow's infrastructure.

        Args:
            session: Analysis session with queries and program

        Returns:
            List of issues for each detected taint flow
        """
        return self.issues_from_result(self.analyze(session))

    def issues_from_result(self, result: LegacyDataflowTaintResult) -> List[Issue]:
        """Adapt typed findings to the common checker ``Issue`` interface."""
        reports: List[Issue] = []
        for finding in result.findings:
            issue = Issue(
                severity=finding.severity.upper(),
                confidence=finding.confidence,
                cwe=self._cwe_number(finding.cwe),
                text=f"Untrusted data can reach sink '{finding.sink_name}'.",
                ident=finding.sink_name,
                lineno=finding.sink_line,
                test_id=finding.rule_id,
            )
            issue.fname = finding.filename
            issue.test = self.name
            setattr(issue, "taint_kinds", tuple(sorted(finding.source_kinds)))
            setattr(issue, "precision_reasons", finding.precision_reasons)
            setattr(issue, "trace", finding.trace)
            setattr(issue, "suggestion", finding.suggestion)
            reports.append(issue)
        return reports

    def analyze(self, session: AnalysisSession) -> LegacyDataflowTaintResult:
        """Run typed legacy dataflow analysis and retain completion metadata."""
        if self._configured_policy is None:
            self.policy = self._policy_for_session(session)
        else:
            self.policy = self._configured_policy
            if self._manual_sources or self._manual_sinks or self._manual_sanitizers:
                self.policy = self._merge_policies(self.policy, self._manual_policy(self.policy))
        self.sources = set(self.policy.source_names) | self._manual_sources
        self.sinks = set(self.policy.sink_names) | self._manual_sinks
        self.sanitizers = {
            name for name, kinds in self.policy.sanitizer_kinds_by_call.items() if "*" in kinds
        } | self._manual_sanitizers
        self.sink_positions = {
            name: set(positions) for name, positions in self.policy.sink_positions_by_call.items()
        }

        return self._analyze_formal(session)

    def _analyze_formal(self, session: AnalysisSession) -> LegacyDataflowTaintResult:
        """Run the CFG/lattice-based engine and adapt its relational summaries."""

        policy = self.policy
        if policy is None:
            raise RuntimeError("taint policy must be configured before analysis")
        refinement = None
        analysis_facts = getattr(session, "analysis_facts", None)
        if analysis_facts is not None:
            from pyflow.ir.core import Capabilities

            has_alias_facts = analysis_facts.catalog.facts.has(Capabilities.ALIAS_POINTS_TO)
        else:
            has_alias_facts = False
        if has_alias_facts:
            from pyflow.checker.common.taint.refinement import (
                AdaptiveRefinementProvider,
                HeapGraphRefinementProvider,
                heap_location_adapter,
            )

            refinement = AdaptiveRefinementProvider(
                (
                    HeapGraphRefinementProvider(
                        analysis_facts, heap_location_adapter(analysis_facts)
                    ),
                )
            )
        from pyflow.analysis.entrypoints import EntryPointMode, EntryPointOptions

        interprocedural = LegacyInterproceduralAnalyzer(
            policy,
            refinement=refinement,
            shape_contracts=self.shape_contracts,
            solver_options=self.solver_options,
            max_rounds=self.max_summary_rounds,
            unknown_call_policy=self.unknown_call_policy,
        ).analyze(
            session.sources_by_name,
            getattr(session, "func_to_file", {}),
            self._entry_functions(session),
            entry_point_options=policy.entry_point_defaults.resolve(
                EntryPointOptions(
                    mode=EntryPointMode.DECLARED_PLUS_ROOTS,
                    taint_parameters=True,
                )
            ),
            ir_graphs=getattr(session, "ir_graphs_by_name", None),
        )
        findings: dict[tuple, LegacyDataflowTaintFinding] = {}
        framework_entries = self._framework_entry_functions(session)
        for name, analysis in interprocedural.analyses.items():
            if name not in interprocedural.reachable:
                continue
            provenance = self._analysis_provenance(analysis)
            for event in analysis.events:
                if not isinstance(event, TaintSinkEvent):
                    continue
                # Parameter facts are symbolic while summaries are built. At
                # externally reachable roots, however, those parameters are
                # the program boundary (HTTP/CLI/RPC inputs) and therefore
                # represent real untrusted sources. Keep filtering symbolic
                # parameters for non-entry helpers so they only report when a
                # concrete caller instantiates their summary.
                actual_facts = frozenset(
                    fact
                    for fact in event.facts
                    if (
                        interprocedural.entry_point_options.taint_parameters
                        and name in interprocedural.entries
                        and (
                            self.entry_parameter_kinds is None
                            or fact.kind in self.entry_parameter_kinds
                            or (
                                fact.kind == "user_input"
                                and (
                                    getattr(session, "func_to_file", {}).get(name),
                                    name.rsplit("::", 1)[-1],
                                )
                                in framework_entries
                            )
                        )
                    )
                    or not (fact.origin.symbol or "").startswith("parameter:")
                )
                source_kinds = frozenset(fact.kind for fact in actual_facts)
                if not source_kinds:
                    continue
                sink_kinds = (
                    policy.sink_kinds_for(event.sink_name)
                    or event.sink_kinds
                    or frozenset({"dangerous"})
                )
                for rule in policy.matching_rules(source_kinds, sink_kinds):
                    matched_source_kinds = frozenset(source_kinds & rule.source_kinds)
                    if not matched_source_kinds:
                        continue
                    cwe = policy.sink_cwe_for(event.sink_name) or rule.cwe
                    from pyflow.util.cwe import default_cwe_suggestion

                    suggestion = (
                        policy.sink_suggestion_for(event.sink_name)
                        or rule.suggestion
                        or default_cwe_suggestion(cwe)
                        or None
                    )
                    finding = LegacyDataflowTaintFinding(
                        function=(event.procedure or name).rsplit("::", 1)[-1],
                        filename=(
                            event.filename or getattr(session, "func_to_file", {}).get(name, name)
                        ),
                        sink_name=event.sink_name,
                        sink_line=event.line,
                        sink_column=event.column,
                        sink_end_column=event.end_column,
                        source_kinds=matched_source_kinds,
                        rule_id=rule.rule_id,
                        rule_title=rule.title,
                        severity=policy.sink_severity_for(event.sink_name) or rule.severity,
                        cwe=cwe,
                        suggestion=suggestion,
                        precision_reasons=tuple(
                            sorted(
                                {
                                    diagnostic.code
                                    for diagnostic in interprocedural.diagnostics
                                    if diagnostic.function in {None, name, event.procedure}
                                }
                            )
                        ),
                        trace=self._build_trace(
                            actual_facts,
                            provenance,
                            event.sink_name,
                            event.filename,
                            event.line,
                            caller_procedure=name,
                            event=event,
                            analyses=interprocedural.analyses,
                            source_by_file=getattr(session, "all_source_code", None),
                        ),
                    )
                    key = (
                        finding.function,
                        finding.filename,
                        finding.sink_name,
                        finding.sink_line,
                        finding.rule_id,
                        finding.source_kinds,
                    )
                    findings[key] = finding

        diagnostics = tuple(
            CheckerDiagnostic(
                message=diagnostic.message,
                code=diagnostic.code,
                affects_completeness=diagnostic.affects_completeness,
                function=diagnostic.function,
                level=diagnostic.level.value,
                filename=diagnostic.filename,
                line=diagnostic.line,
                operation=diagnostic.operation,
            )
            for diagnostic in interprocedural.diagnostics
        ) + tuple(getattr(session, "diagnostics", ()))
        return LegacyDataflowTaintResult(
            findings=tuple(findings.values()),
            status=(
                "partial"
                if any(d.affects_completeness for d in diagnostics)
                else interprocedural.status
            ),
            diagnostics=diagnostics,
            statistics={
                "source_kinds": len(
                    {kind for kinds in policy.source_kinds_by_call.values() for kind in kinds}
                ),
                "summary_updates": interprocedural.rounds,
                "summaries": len(interprocedural.summaries),
                "refinement_requests": getattr(refinement, "refinement_requests", 0),
                "successful_refinements": getattr(refinement, "successful_refinements", 0),
                "findings": len(findings),
            },
        )

    @staticmethod
    def _framework_entry_functions(session):
        from pyflow.frontend.frameworks import http_entry_functions

        return http_entry_functions(getattr(session, "all_source_code", {}))

    @staticmethod
    def _entry_functions(session: AnalysisSession) -> tuple[str, ...]:
        program = getattr(session, "program", None)
        queries = getattr(session, "queries", None)
        context = getattr(queries, "context", None)
        names: list[str] = []
        for entry in getattr(program, "entryPoints", ()) if program is not None else ():
            code = getattr(entry, "code", None)
            if code is None:
                continue
            if context is not None:
                try:
                    aliases = context.code_aliases(code)
                except Exception:
                    aliases = ()
                names.extend(alias for alias in aliases if isinstance(alias, str))
            else:
                code_name = getattr(code, "codeName", None)
                if callable(code_name):
                    names.append(str(code_name()))
        names.extend(getattr(session, "declared_entries", ()) or ())
        return tuple(dict.fromkeys(names))

    @staticmethod
    def _analysis_provenance(analysis) -> frozenset[ProvenanceEdge]:
        edges: set[ProvenanceEdge] = set()
        for state in analysis.cfg_result.in_states.values():
            edges.update(state.provenance)
        for state in analysis.cfg_result.edge_states.values():
            edges.update(state.provenance)
        for outcome in (
            analysis.cfg_result.returned,
            analysis.cfg_result.raised,
            analysis.cfg_result.yielded,
        ):
            if outcome is not None:
                edges.update(outcome.state.provenance)
        return frozenset(edges)

    @staticmethod
    def _is_synthetic_location(location) -> bool:
        root = getattr(location, "root", None)
        if isinstance(root, tuple):
            if not root:
                return True
            if len(root) > 2:
                return True
            if isinstance(root[-1], int):
                return True
            if isinstance(root[0], str) and root[0] in {
                "call",
                "dict",
                "list",
                "set",
                "tuple",
                "expr",
                "subscript",
                "attr",
                "temp",
                "literal",
                "comprehension",
                "fstring",
            }:
                return True
        return False

    @classmethod
    def _friendly_location_label(cls, location) -> str:
        """Render a TaintLocation into a readable variable/expression label."""
        if cls._is_synthetic_location(location):
            return ""
        root = getattr(location, "root", None)
        if isinstance(root, tuple):
            base = str(root[-1]) if root else ""
        else:
            base = str(root or "")
        if not base or base.isdigit():
            return ""
        path = getattr(location, "selectors", None) or getattr(location, "path", ()) or ()
        suffix = "".join(
            f".{sel.value}" if getattr(sel, "value", None) is not None else "[*]" for sel in path
        )
        return f"{base}{suffix}"

    @classmethod
    def _humanize_edge_detail(cls, edge: ProvenanceEdge) -> str:
        target_var = cls._friendly_location_label(edge.target.location)
        detail = edge.detail or ""
        op = edge.operation.value
        if detail == "local-binding" or op == "assign":
            if target_var and not target_var.startswith("("):
                return f"Assigns tainted value to '{target_var}'"
            return "Assigns tainted value"
        if op == "call":
            callee = detail.rsplit("::", 1)[-1] if detail else ""
            if callee and callee != "call" and target_var and not target_var.startswith("("):
                return f"Calls {callee}() -> '{target_var}'"
            if callee and callee != "call":
                return f"Calls {callee}()"
            return "Passes tainted value to call"
        if detail:
            cleaned = detail.rsplit("::", 1)[-1]
            if cleaned != op:
                return cleaned
        return f"Flows to '{target_var}'" if target_var else "Propagates tainted value"

    @staticmethod
    def _find_def_line(source_text: str | None, func_name: str) -> int | None:
        if not source_text or not func_name:
            return None
        leaf = func_name.rsplit(".", 1)[-1]
        prefix_sync = f"def {leaf}("
        prefix_async = f"async def {leaf}("
        for lineno, line in enumerate(source_text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith(prefix_sync) or stripped.startswith(prefix_async):
                return lineno
        return None

    @classmethod
    def _build_trace(
        cls,
        facts: Iterable[TaintFact],
        provenance: Iterable[ProvenanceEdge],
        sink: str,
        filename: str | None,
        line: int | None,
        *,
        caller_procedure: str = "",
        event: TaintSinkEvent | None = None,
        analyses: dict | None = None,
        source_by_file: dict | None = None,
    ) -> tuple[LegacyDataflowTraceStep, ...]:
        steps: list[LegacyDataflowTraceStep] = []
        seen_line_ops: set[tuple[str | None, int | None, str, str]] = set()
        caller_short = caller_procedure.rsplit("::", 1)[-1] if caller_procedure else ""
        incoming: dict[ProvenanceNode, list[ProvenanceEdge]] = {}
        for edge in provenance:
            incoming.setdefault(edge.target, []).append(edge)

        for fact in sorted(facts, key=repr):
            chain = []
            current = fact.provenance_node
            seen_nodes = set()
            while current not in seen_nodes and incoming.get(current):
                seen_nodes.add(current)
                edge = sorted(incoming[current], key=repr)[0]
                chain.append(edge)
                current = edge.source
            origin = fact.origin
            origin_label = (origin.symbol or origin.kind).rsplit("::", 1)[-1]
            if origin_label.startswith("parameter:"):
                origin_label = f"parameter '{origin_label.split(':', 1)[1]}'"
            source_step = LegacyDataflowTraceStep(
                "source",
                cls._friendly_location_label(current.location) or origin_label,
                origin.filename,
                origin.line,
                f"Source {origin_label}" + (f" in {caller_short}" if caller_short else ""),
                procedure=caller_short,
                nesting_level=0,
            )
            key = (
                source_step.filename,
                source_step.line,
                source_step.operation,
                source_step.detail or "",
            )
            if key not in seen_line_ops:
                seen_line_ops.add(key)
                steps.append(source_step)

            for edge in reversed(chain):
                friendly_loc = cls._friendly_location_label(edge.target.location)
                # Drop synthetic intermediate expression nodes that lack both
                # a source line and a named Python variable.
                if edge.line is None and not friendly_loc:
                    continue
                edge_detail = cls._humanize_edge_detail(edge)
                step = LegacyDataflowTraceStep(
                    edge.operation.value,
                    friendly_loc or edge.operation.value,
                    edge.filename,
                    edge.line,
                    edge_detail,
                    procedure=caller_short,
                    nesting_level=0,
                )
                step_key = (step.filename, step.line, step.operation, step.detail or "")
                if step_key not in seen_line_ops:
                    seen_line_ops.add(step_key)
                    steps.append(step)

        # If the sink was reached through a callee summary, include the call site
        # and stitch in the callee's internal propagation steps at nesting_level=1.
        sink_nesting = 0
        sink_proc_short = (
            event.procedure.rsplit("::", 1)[-1]
            if event is not None and event.procedure
            else caller_short
        )
        if (
            event is not None
            and event.call_site is not None
            and event.procedure != caller_procedure
        ):
            _caller_proc, call_file, call_line, callee_raw = event.call_site
            callee_short = callee_raw.rsplit("::", 1)[-1]
            call_step = LegacyDataflowTraceStep(
                "call",
                callee_short,
                call_file,
                call_line,
                f"Calls {callee_short}()",
                procedure=caller_short,
                nesting_level=0,
            )
            if not (
                steps
                and steps[-1].filename == call_file
                and steps[-1].line == call_line
                and steps[-1].operation == "call"
            ):
                steps.append(call_step)

            sink_nesting = 1
            callee_analysis = (analyses or {}).get(event.procedure)
            if callee_analysis is not None:
                callee_prov = cls._analysis_provenance(callee_analysis)
                callee_incoming: dict[ProvenanceNode, list[ProvenanceEdge]] = {}
                for edge in callee_prov:
                    callee_incoming.setdefault(edge.target, []).append(edge)
                callee_sink_event = next(
                    (
                        ev
                        for ev in callee_analysis.events
                        if isinstance(ev, TaintSinkEvent)
                        and ev.sink_name == event.sink_name
                        and ev.line == event.line
                    ),
                    None,
                )
                if callee_sink_event is not None:
                    enter_line = None
                    if callee_sink_event.facts:
                        first_origin = sorted(callee_sink_event.facts, key=repr)[0].origin
                        enter_line = first_origin.line
                    if enter_line is None and source_by_file and event.filename:
                        enter_line = cls._find_def_line(
                            source_by_file.get(event.filename), sink_proc_short
                        )
                    steps.append(
                        LegacyDataflowTraceStep(
                            "call_flow",
                            sink_proc_short,
                            event.filename,
                            enter_line,
                            f"Enters {sink_proc_short}()",
                            procedure=sink_proc_short,
                            nesting_level=1,
                        )
                    )
                    for c_fact in sorted(callee_sink_event.facts, key=repr):
                        c_chain = []
                        c_cur = c_fact.provenance_node
                        c_seen = set()
                        while c_cur not in c_seen and callee_incoming.get(c_cur):
                            c_seen.add(c_cur)
                            c_edge = sorted(callee_incoming[c_cur], key=repr)[0]
                            c_chain.append(c_edge)
                            c_cur = c_edge.source
                        for c_edge in reversed(c_chain):
                            if c_edge.line == event.line and c_edge.filename == event.filename:
                                continue
                            c_loc = cls._friendly_location_label(c_edge.target.location)
                            if c_edge.line is None and not c_loc:
                                continue
                            c_step = LegacyDataflowTraceStep(
                                c_edge.operation.value,
                                c_loc or c_edge.operation.value,
                                c_edge.filename,
                                c_edge.line,
                                cls._humanize_edge_detail(c_edge),
                                procedure=sink_proc_short,
                                nesting_level=1,
                            )
                            c_key = (
                                c_step.filename,
                                c_step.line,
                                c_step.operation,
                                c_step.detail or "",
                            )
                            if c_key not in seen_line_ops:
                                seen_line_ops.add(c_key)
                                steps.append(c_step)

        sink_detail = (
            f"Reaches sink {sink} in {sink_proc_short}"
            if sink_proc_short
            else f"Reaches sink {sink}"
        )
        sink_step = LegacyDataflowTraceStep(
            "sink",
            sink,
            filename,
            line,
            sink_detail,
            column=event.column if event is not None else None,
            procedure=sink_proc_short,
            nesting_level=sink_nesting,
        )
        sink_key = (sink_step.filename, sink_step.line, sink_step.operation, sink_step.detail or "")
        if sink_key not in seen_line_ops:
            steps.append(sink_step)
        return tuple(steps)

    def _policy_for_session(self, session: AnalysisSession) -> TaintPolicy:
        from pyflow.analysis.ifds.modeling.registry import load_registry

        registry = load_registry()
        if self.frameworks is None:
            registry.activate("stdlib", type="taint")
            for source in getattr(session, "all_source_code", {}).values():
                registry.detect(source.splitlines(), type="taint")
        elif self.frameworks:
            registry.activate("stdlib", *self.frameworks, type="taint")
        else:
            registry.activate("stdlib", type="taint")
            for source in getattr(session, "all_source_code", {}).values():
                registry.detect(source.splitlines(), type="taint")
        if self.registry_paths:
            registry.load_custom(*self.registry_paths)
        base = registry.as_taint_policy()

        manual = self._manual_policy(base)
        if not (
            manual.source_kinds_by_call
            or manual.sink_kinds_by_call
            or manual.sanitizer_kinds_by_call
        ):
            return base
        return self._merge_policies(base, manual)

    def _manual_policy(self, base: TaintPolicy) -> TaintPolicy:
        from pyflow.analysis.ifds.modeling.calls import CallModel, CallModelRegistry

        manual_models = [
            *(
                CallModel(name, source_kinds=frozenset({"untrusted"}))
                for name in self._manual_sources
            ),
            *(CallModel(name, sink_kinds=frozenset({"dangerous"})) for name in self._manual_sinks),
            *(
                CallModel(name, sanitizer_kinds=frozenset({"*"}))
                for name in self._manual_sanitizers
            ),
        ]
        manual_rules: tuple[TaintRule, ...] = ()
        if self._manual_sinks:
            manual_rules = (
                TaintRule(
                    "PYFLOW-SEMANTIC-MANUAL",
                    "Untrusted data reaches configured legacy-dataflow sink",
                    frozenset(
                        {
                            "untrusted",
                            *(
                                kind
                                for kinds in base.source_kinds_by_call.values()
                                for kind in kinds
                            ),
                        }
                    ),
                    frozenset({"dangerous"}),
                    severity="high",
                ),
            )
        return TaintPolicy.from_call_models(CallModelRegistry(manual_models), manual_rules)

    @staticmethod
    def _merge_policies(left: TaintPolicy, right: TaintPolicy) -> TaintPolicy:
        def merge_maps(first, second):
            result = dict(first)
            for name, values in second.items():
                result[name] = result.get(name, frozenset()) | values
            return result

        return TaintPolicy(
            modeled_call_names=left.modeled_call_names | right.modeled_call_names,
            source_kinds_by_call=merge_maps(left.source_kinds_by_call, right.source_kinds_by_call),
            sink_kinds_by_call=merge_maps(left.sink_kinds_by_call, right.sink_kinds_by_call),
            sink_positions_by_call=merge_maps(
                left.sink_positions_by_call, right.sink_positions_by_call
            ),
            sink_cwe_by_call={**left.sink_cwe_by_call, **right.sink_cwe_by_call},
            sink_severity_by_call={
                **left.sink_severity_by_call,
                **right.sink_severity_by_call,
            },
            sink_suggestion_by_call={
                **left.sink_suggestion_by_call,
                **right.sink_suggestion_by_call,
            },
            sink_behavior_by_call={
                **left.sink_behavior_by_call,
                **right.sink_behavior_by_call,
            },
            sanitizer_kinds_by_call=merge_maps(
                left.sanitizer_kinds_by_call,
                right.sanitizer_kinds_by_call,
            ),
            rules=left.rules + right.rules,
            entry_point_defaults=left.entry_point_defaults.overlay(right.entry_point_defaults),
        )

    def _rule_for_sink(self, sink: str) -> TaintRule | None:
        policy = self.policy
        if policy is None:
            return None
        sink_kinds = policy.sink_kinds_for(sink)
        if not sink_kinds and sink in self._manual_sinks:
            sink_kinds = frozenset({"dangerous"})
        source_kinds = frozenset(
            kind for kinds in policy.source_kinds_by_call.values() for kind in kinds
        ) | ({"untrusted"} if self._manual_sources else set())
        matches = policy.matching_rules(source_kinds, sink_kinds)
        return matches[0] if matches else None

    @staticmethod
    def _cwe_number(cwe: str | None) -> int:
        if cwe and cwe.startswith("CWE-") and cwe[4:].isdigit():
            return int(cwe[4:])
        return 0
