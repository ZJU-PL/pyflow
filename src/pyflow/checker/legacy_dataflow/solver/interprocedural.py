"""Relational summary construction over canonical ``IRScopeGraph`` function CFGs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from pyflow.analysis.entrypoints import (
    EntryPointMode,
    EntryPointOptions,
    ProcedureDescriptor,
    select_entry_points,
)
from pyflow.analysis.taint_policy import TaintPolicy
from pyflow.frontend.source import read_python_source

from pyflow.checker.common.taint import AnalysisUncertainty, PrecisionLevel, TaintFact
from pyflow.ir.canonical import Call, IRScopeGraph, LoadAttr, Reg
from ..frontend import (
    CanonicalCFGBuilder,
    CanonicalProcedureGraph,
    canonical_import_aliases,
    find_scope_graph,
    lower_source_to_module_graph,
)
from ..modeling import CallShapeContractRegistry, SanitizerContractRegistry
from ..semantics.events import TaintSinkEvent
from pyflow.checker.common.taint.refinement import RefinementProvider
from ..semantics.transfer import LegacyFunctionAnalysisResult, analyze_legacy_function
from .cfg import SolverOptions
from .summaries import (
    ProcedureTaintSummary,
    SummaryPort,
    SummaryPortKind,
    SummaryRelation,
    SummaryKillEffect,
    SummarySinkEvent,
)


@dataclass(frozen=True)
class LegacyInterproceduralResult:
    summaries: Mapping[str, ProcedureTaintSummary]
    analyses: Mapping[str, LegacyFunctionAnalysisResult]
    diagnostics: tuple[AnalysisUncertainty, ...]
    status: str
    rounds: int
    reachable: frozenset[str]
    entries: frozenset[str]
    entry_point_options: EntryPointOptions


class LegacyInterproceduralAnalyzer:
    """Compute context-insensitive relational summaries to a fixed point."""

    def __init__(
        self,
        policy: TaintPolicy,
        *,
        contracts: SanitizerContractRegistry | None = None,
        shape_contracts: CallShapeContractRegistry | None = None,
        refinement: RefinementProvider | None = None,
        solver_options: SolverOptions | None = None,
        max_rounds: int = 100,
        unknown_call_policy: str = "havoc",
    ) -> None:
        self.policy = policy
        self.contracts = contracts or SanitizerContractRegistry()
        self.shape_contracts = shape_contracts or CallShapeContractRegistry()
        self.refinement = refinement
        self.solver_options = solver_options
        self.max_rounds = max_rounds
        self.unknown_call_policy = unknown_call_policy

    def analyze(
        self,
        sources_by_name: Mapping[str, str],
        filenames: Mapping[str, str] | None = None,
        entry_functions: tuple[str, ...] = (),
        *,
        entry_point_options: EntryPointOptions = EntryPointOptions(
            mode=EntryPointMode.INFERRED_ROOTS
        ),
        ir_graphs: Mapping[str, IRScopeGraph] | None = None,
    ) -> LegacyInterproceduralResult:
        built_cfgs: dict[str, CanonicalProcedureGraph] = {}
        import_aliases: dict[str, Mapping[str, str]] = {}
        diagnostics: set[AnalysisUncertainty] = set()
        prelowered_graphs = ir_graphs or {}
        file_sources = {
            (filenames or {}).get(name): source
            for name, source in sources_by_name.items()
            if name.endswith("::<module>")
        }
        prelowered_modules = {
            (filenames or {}).get(name): graph
            for name, graph in prelowered_graphs.items()
            if name.endswith("::<module>")
        }
        # Lower and extract imports once per file rather than once per function.
        file_import_aliases: dict[str, dict[str, str] | None] = {}
        lowered_module_cache: dict[tuple[str | None, str], IRScopeGraph] = {}

        def _aliases_for_file(filename: str) -> dict[str, str] | None:
            if filename in file_import_aliases:
                return file_import_aliases[filename]
            alias_graph: IRScopeGraph | None = prelowered_modules.get(filename)
            if alias_graph is None:
                try:
                    source_text = (
                        file_sources[filename]
                        if filename in file_sources
                        else read_python_source(filename)
                    )
                    alias_graph = lower_source_to_module_graph(source_text, filename=filename)
                except (OSError, SyntaxError, UnicodeError, RecursionError):
                    alias_graph = None
            result = (
                self._import_aliases(alias_graph, filename=filename)
                if alias_graph is not None
                else None
            )
            file_import_aliases[filename] = result
            return result

        for name, source in sources_by_name.items():
            filename = (filenames or {}).get(name)
            prelowered = prelowered_graphs.get(name)
            if prelowered is not None:
                built_cfgs[name] = CanonicalCFGBuilder(name).build_from_graph(prelowered)
                file_aliases = _aliases_for_file(filename) if filename else None
                import_aliases[name] = (
                    file_aliases
                    if file_aliases is not None
                    else self._import_aliases(prelowered, filename=filename)
                )
                continue

            cache_key = (filename, source)
            module_graph = lowered_module_cache.get(cache_key)
            if module_graph is None:
                try:
                    module_graph = lower_source_to_module_graph(
                        source, filename=filename or "<unknown>", dedent=True
                    )
                except (SyntaxError, RecursionError) as error:
                    diagnostics.add(
                        AnalysisUncertainty(
                            code="legacy-dataflow-syntax-error",
                            message=str(error),
                            level=PrecisionLevel.UNSUPPORTED,
                            function=name,
                            filename=filename,
                            line=getattr(error, "lineno", None),
                            operation="parse",
                        )
                    )
                    continue
                lowered_module_cache[cache_key] = module_graph

            lexical_name = name.rsplit("::", 1)[-1]
            if lexical_name == "<module>":
                target_graph: IRScopeGraph | None = module_graph
                if filename and filename not in file_import_aliases:
                    file_import_aliases[filename] = self._import_aliases(
                        module_graph, filename=filename
                    )
            else:
                target_graph = find_scope_graph(module_graph, lexical_name)
            if target_graph is not None:
                built_cfgs[name] = CanonicalCFGBuilder(name).build_from_graph(target_graph)
                file_aliases = _aliases_for_file(filename) if filename else None
                import_aliases[name] = (
                    file_aliases
                    if file_aliases is not None
                    else self._import_aliases(module_graph, filename=filename)
                )

        # Index by file and module suffix once. A per-caller search across
        # every definition would make collision-safe project scans quadratic.
        definitions_by_file = {}
        definitions_by_module = {}
        for target in built_cfgs:
            filename = (filenames or {}).get(target)
            lexical = target.rsplit("::", 1)[-1]
            definitions_by_file.setdefault(filename, {})[lexical] = target
            if filename:
                path = Path(filename)
                module_path = path.parent if path.name == "__init__.py" else path.with_suffix("")
                parts = module_path.parts
                for index in range(len(parts)):
                    module = ".".join(parts[index:])
                    definitions_by_module.setdefault(module, {}).setdefault(lexical, []).append(
                        target
                    )

        resolved_imports = {}
        for caller in built_cfgs:
            filename = (filenames or {}).get(caller)
            original = import_aliases[caller]
            cache_key = (filename, tuple(sorted(original.items())))
            if cache_key in resolved_imports:
                import_aliases[caller] = resolved_imports[cache_key]
                continue
            aliases = dict(original)
            for lexical, target in definitions_by_file.get(filename, {}).items():
                aliases.setdefault(lexical, target)
            for alias, imported in original.items():
                for lexical, targets in definitions_by_module.get(imported, {}).items():
                    if len(targets) == 1:
                        aliases[f"{imported}.{lexical}"] = targets[0]
                        if alias != imported:
                            aliases[f"{alias}.{lexical}"] = targets[0]
                module, separator, lexical = imported.rpartition(".")
                targets = (
                    definitions_by_module.get(module, {}).get(lexical, ()) if separator else ()
                )
                if len(targets) == 1:
                    aliases[alias] = targets[0]
            import_aliases[caller] = aliases
            resolved_imports[cache_key] = aliases

        parameters_by_fn = {
            name: self._parameter_names(built_cfgs[name].ir_graph) for name in built_cfgs
        }
        summaries = {
            name: ProcedureTaintSummary(name, parameters=parameters_by_fn[name])
            for name in built_cfgs
        }
        # Precompute caller->callee dependencies once so subsequent rounds only
        # re-analyze callers whose callees' summaries actually changed.
        callers_by_callee: dict[str, set[str]] = {name: set() for name in built_cfgs}
        by_short: dict[str, list[str]] = {}
        for fn_name in built_cfgs:
            by_short.setdefault(fn_name.rsplit("::", 1)[-1].rsplit(".", 1)[-1], []).append(fn_name)
        summary_short_index: dict[str, tuple[str, ...]] = {
            short: tuple(names) for short, names in by_short.items()
        }
        for caller_name in built_cfgs:
            aliases = import_aliases.get(caller_name, {})
            for raw in self._called_names(built_cfgs[caller_name].ir_graph):
                head, sep, tail = raw.partition(".")
                resolved = aliases.get(head, head) + (sep + tail if sep else "")
                resolved = aliases.get(resolved, resolved)
                if resolved in built_cfgs:
                    callers_by_callee[resolved].add(caller_name)
                leaf = resolved.rsplit(".", 1)[-1]
                for target in by_short.get(leaf, ()):
                    callers_by_callee[target].add(caller_name)

        from pyflow.analysis.taint_policy.call_types import canonical_receiver_bindings

        analyses: dict[str, LegacyFunctionAnalysisResult] = {}
        universe = self._taint_kind_universe()
        known_functions_set = frozenset(built_cfgs)
        resolved_receiver_aliases: dict[str, Mapping[str, str]] = {}
        rounds = 0
        dirty: list[str] = list(built_cfgs.keys())
        changed = bool(dirty)
        while changed and rounds < self.max_rounds:
            rounds += 1
            changed = False
            next_dirty: set[str] = set()
            for name in dirty:
                parameters = parameters_by_fn[name]
                entry = {parameter: universe for parameter in parameters}
                built_cfg = built_cfgs[name]
                resolved_aliases = resolved_receiver_aliases.get(name)
                if resolved_aliases is None:
                    resolved_aliases = (
                        dict(import_aliases.get(name, {}))
                        if built_cfg.ir_graph.lexical.kind == "module"
                        else canonical_receiver_bindings(
                            built_cfg.ir_graph, import_aliases.get(name, {})
                        )
                    )
                    resolved_receiver_aliases[name] = resolved_aliases
                analysis = analyze_legacy_function(
                    built_cfg.ir_graph,
                    procedure=name,
                    filename=(filenames or {}).get(name),
                    policy=self.policy,
                    entry_taint=entry,
                    summaries=summaries,
                    contracts=self.contracts,
                    shape_contracts=self.shape_contracts,
                    refinement=self.refinement,
                    solver_options=self.solver_options,
                    known_functions=known_functions_set,
                    import_aliases=import_aliases.get(name, {}),
                    unknown_call_policy=self.unknown_call_policy,
                    summary_short_index=summary_short_index,
                    built_cfg=built_cfg,
                    resolved_import_aliases=resolved_aliases,
                )
                analyses[name] = analysis
                diagnostics.update(analysis.diagnostics)
                candidate = self._summarize(name, parameters, analysis)
                joined = summaries[name].join(candidate)
                if joined != summaries[name]:
                    summaries[name] = joined
                    changed = True
                    next_dirty.update(callers_by_callee.get(name, ()))
            dirty = [name for name in built_cfgs if name in next_dirty]

        if changed:
            diagnostics.add(
                AnalysisUncertainty(
                    code="legacy-dataflow-summary-round-limit",
                    message=(
                        "Interprocedural summaries did not converge within "
                        f"{self.max_rounds} rounds"
                    ),
                    level=PrecisionLevel.UNSUPPORTED,
                )
            )
        ordered_diagnostics = tuple(sorted(diagnostics, key=repr))
        entries, reachable = self._entry_and_reachable_functions(
            built_cfgs,
            entry_functions,
            filenames=filenames or {},
            entry_point_options=entry_point_options,
            import_aliases=import_aliases,
        )
        status = (
            "partial"
            if any(item.affects_completeness for item in ordered_diagnostics)
            else "complete"
        )
        return LegacyInterproceduralResult(
            summaries=summaries,
            analyses=analyses,
            diagnostics=ordered_diagnostics,
            status=status,
            rounds=rounds,
            reachable=reachable,
            entries=entries,
            entry_point_options=entry_point_options,
        )

    @staticmethod
    def _import_aliases(ir_graph: IRScopeGraph, *, filename: str | None = None) -> dict[str, str]:
        return canonical_import_aliases(ir_graph, filename=filename)

    def _summarize(
        self,
        name: str,
        parameters: tuple[str, ...],
        analysis: LegacyFunctionAnalysisResult,
    ) -> ProcedureTaintSummary:
        relations: set[SummaryRelation] = set()
        seeds: set[tuple[SummaryPort, str]] = set()
        sinks: set[SummarySinkEvent] = set()
        writes: set[SummaryPort] = set()
        kills: set[SummaryKillEffect] = set()

        if analysis.cfg_result.returned is not None:
            self._add_facts(
                analysis.cfg_result.returned.values,
                SummaryPort(SummaryPortKind.RETURN),
                parameters,
                relations,
                seeds,
            )
        if analysis.cfg_result.raised is not None:
            self._add_facts(
                analysis.cfg_result.raised.values,
                SummaryPort(SummaryPortKind.RAISE),
                parameters,
                relations,
                seeds,
            )
        if analysis.cfg_result.yielded is not None:
            self._add_facts(
                analysis.cfg_result.yielded.values,
                SummaryPort(SummaryPortKind.YIELD),
                parameters,
                relations,
                seeds,
            )

        normal_state = self._normal_exit_state(analysis)
        if normal_state is not None:
            facts_by_root = normal_state._facts_by_root
            for index, parameter in enumerate(parameters):
                root = (name, parameter)
                for fact in facts_by_root.get(root, ()):
                    if not fact.location.selectors:
                        continue
                    target = SummaryPort(
                        SummaryPortKind.PARAMETER,
                        index=index,
                        path=fact.location.selectors,
                    )
                    writes.add(target)
                    self._add_facts(
                        frozenset({fact}),
                        target,
                        parameters,
                        relations,
                        seeds,
                    )
            parameter_indices = {parameter: index for index, parameter in enumerate(parameters)}
            for location, kind in normal_state.guarantees:
                root = location.root
                if not (
                    isinstance(root, tuple)
                    and len(root) == 2
                    and root[0] == name
                    and root[1] in parameter_indices
                    and location.selectors
                ):
                    continue
                port = SummaryPort(
                    SummaryPortKind.PARAMETER,
                    index=parameter_indices[root[1]],
                    path=location.selectors,
                )
                kills.add(SummaryKillEffect(port, frozenset({kind})))

        for event in analysis.events:
            if not isinstance(event, TaintSinkEvent):
                continue
            sink_port = SummaryPort(
                SummaryPortKind.SINK,
                name=event.sink_name,
                index=event.argument_index,
            )
            sinks.add(
                SummarySinkEvent(
                    event.sink_name,
                    event.argument_index,
                    sink_port,
                    event.line,
                    event.procedure,
                    event.filename,
                )
            )
            self._add_facts(
                event.facts,
                sink_port,
                parameters,
                relations,
                seeds,
            )

        return ProcedureTaintSummary(
            procedure=name,
            parameters=parameters,
            seeds=frozenset(seeds),
            relations=frozenset(relations),
            writes=frozenset(writes),
            kills=frozenset(kills),
            sinks=frozenset(sinks),
            uncertainties=frozenset(analysis.diagnostics),
        )

    @staticmethod
    def _normal_exit_state(analysis: LegacyFunctionAnalysisResult):
        if (
            analysis.normal_exit is not None
            and analysis.normal_exit in analysis.cfg_result.in_states
        ):
            return analysis.cfg_result.in_states[analysis.normal_exit]
        for node, state in analysis.cfg_result.in_states.items():
            if getattr(node, "block_id", None) == -1:
                return state
        return None

    @staticmethod
    def _add_facts(
        facts: frozenset[TaintFact],
        target: SummaryPort,
        parameters: tuple[str, ...],
        relations: set[SummaryRelation],
        seeds: set[tuple[SummaryPort, str]],
    ) -> None:
        indices = {parameter: index for index, parameter in enumerate(parameters)}
        for fact in facts:
            symbol = fact.origin.symbol or ""
            prefix = "parameter:"
            if symbol.startswith(prefix) and symbol[len(prefix) :] in indices:
                parameter = symbol[len(prefix) :]
                source = SummaryPort(SummaryPortKind.PARAMETER, index=indices[parameter])
                mapped = ((fact.origin.kind, fact.kind),) if fact.origin.kind != fact.kind else ()
                relations.add(
                    SummaryRelation(
                        source,
                        target,
                        kinds=frozenset({fact.origin.kind}),
                        mapped_kinds=mapped,
                    )
                )
            else:
                seeds.add((target, fact.kind))

    def _taint_kind_universe(self) -> frozenset[str]:
        kinds = {kind for values in self.policy.source_kinds_by_call.values() for kind in values}
        for rule in self.policy.rules:
            kinds.update(rule.source_kinds)
        return frozenset(kinds or {"untrusted"})

    @staticmethod
    def _parameter_names(ir_graph: IRScopeGraph) -> tuple[str, ...]:
        meta = ir_graph.func_meta
        if meta is None:
            return ()
        return tuple(param.name for param in meta.params)

    @staticmethod
    def _called_names(ir_graph: IRScopeGraph) -> list[str]:
        names: list[str] = []
        reg_names: dict[str, str] = {}
        for blk in ir_graph.blocks:
            reg_names.clear()
            for ins in blk.instrs:
                if isinstance(ins, LoadAttr):
                    base = (
                        reg_names.get(ins.base.name, ins.base.name)
                        if isinstance(ins.base, Reg)
                        else ""
                    )
                    reg_names[ins.target.name] = f"{base}.{ins.attr}" if base else ins.attr
                elif isinstance(ins, Call):
                    if isinstance(ins.callee, Reg):
                        names.append(reg_names.get(ins.callee.name, ins.callee.name))
        return names

    @staticmethod
    def _entry_and_reachable_functions(
        built_cfgs: Mapping[str, CanonicalProcedureGraph],
        entries: tuple[str, ...],
        *,
        filenames: Mapping[str, str],
        entry_point_options: EntryPointOptions,
        import_aliases: Mapping[str, Mapping[str, str]],
    ) -> tuple[frozenset[str], frozenset[str]]:
        by_short: dict[str, list[str]] = {}
        for name in built_cfgs:
            by_short.setdefault(name.rsplit("::", 1)[-1].rsplit(".", 1)[-1], []).append(name)
        calls: dict[str, set[str]] = {name: set() for name in built_cfgs}
        for caller, built_cfg in built_cfgs.items():
            aliases = import_aliases.get(caller, {})
            for raw in LegacyInterproceduralAnalyzer._called_names(built_cfg.ir_graph):
                head, separator, tail = raw.partition(".")
                raw = aliases.get(head, head) + (separator + tail if separator else "")
                raw = aliases.get(raw, raw)
                candidates = (
                    (raw,) if raw in built_cfgs else by_short.get(raw.rsplit(".", 1)[-1], ())
                )
                if len(candidates) != 1:
                    continue
                callee = candidates[0]
                calls[caller].add(callee)

        declared = {
            candidate
            for entry in entries
            for candidate in built_cfgs
            if candidate == entry or candidate.rsplit("::", 1)[-1].rsplit(".", 1)[-1] == entry
        }
        descriptors = (
            ProcedureDescriptor(
                identity=name,
                qualified_name=name,
                filename=filenames.get(name),
                callees=frozenset(calls[name]),
                declared=name in declared,
            )
            for name in built_cfgs
        )
        roots = {
            selected.identity for selected in select_entry_points(descriptors, entry_point_options)
        }
        reachable = set(roots)
        pending = list(roots)
        while pending:
            caller = pending.pop()
            for callee in calls.get(caller, ()):
                if callee not in reachable:
                    reachable.add(callee)
                    pending.append(callee)
        return frozenset(roots), frozenset(reachable)
