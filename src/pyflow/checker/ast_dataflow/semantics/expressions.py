"""Formal canonical-IR expression and call taint semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from pyflow.analysis.taint_policy import TaintPolicy, sink_behavior_is_active
from pyflow.checker.common.taint import (
    AccessSelector,
    AnalysisUncertainty,
    PrecisionLevel,
    ProvenanceOperation,
    TaintFact,
    TaintLocation,
    TaintOrigin,
    TaintState,
)
from pyflow.ir.canonical import SourceSpan

from ..modeling import CallShapeContractRegistry, SanitizerContractRegistry
from ..solver.summaries import ProcedureTaintSummary, SummaryPort, SummaryPortKind
from .events import TaintSinkEvent

_SQL_QUERY_ARGUMENT_CALLS = frozenset({"execute", "executemany", "executescript"})
_SHELL_OPTION_SUBPROCESS_CALLS = frozenset({"call", "check_call", "check_output", "popen", "run"})
_UNSET = object()

_TAINT_PRESERVING_PURE_CALLS = frozenset(
    {
        "aiter",
        "anext",
        "copy.copy",
        "copy.deepcopy",
        "dict",
        "iter",
        "list",
        "next",
        "os.path.abspath",
        "os.path.basename",
        "os.path.commonpath",
        "os.path.commonprefix",
        "os.path.dirname",
        "os.path.expanduser",
        "os.path.expandvars",
        "os.path.join",
        "os.path.normpath",
        "os.path.realpath",
        "os.path.relpath",
        "os.path.splitext",
        "re.sub",
        "set",
        "tuple",
    }
)
_TAINT_DROPPING_PURE_CALLS = frozenset(
    {
        "all",
        "any",
        "hasattr",
        "isinstance",
        "issubclass",
        "len",
        "os.path.exists",
        "os.path.isdir",
        "os.path.isfile",
        "os.path.islink",
        "os.path.ismount",
        "os.path.lexists",
    }
)


@dataclass(frozen=True)
class ExpressionResult:
    state: TaintState
    facts: frozenset[TaintFact] = frozenset()
    location: TaintLocation | None = None
    events: frozenset[object] = frozenset()


@dataclass(frozen=True)
class ExpressionContext:
    procedure: str
    filename: str | None
    policy: TaintPolicy
    summaries: Mapping[str, ProcedureTaintSummary] = field(default_factory=dict)
    contracts: SanitizerContractRegistry = field(default_factory=SanitizerContractRegistry)
    shape_contracts: CallShapeContractRegistry = field(default_factory=CallShapeContractRegistry)
    known_functions: frozenset[str] = frozenset()
    import_aliases: Mapping[str, str] = field(default_factory=dict)
    unknown_call_policy: str = "havoc"
    summary_short_index: Mapping[str, tuple[str, ...]] | None = field(
        default=None, repr=False, compare=False
    )


class PythonExpressionSemantics:
    """Canonical-IR taint evaluation for attributes, calls, contracts, and summaries."""

    def __init__(self, context: ExpressionContext) -> None:
        self.context = context
        self._summary_short_index = context.summary_short_index

    @staticmethod
    def _span_pos(span: SourceSpan | None) -> tuple[int | None, int | None, int | None]:
        if span is None or span.lineno <= 0:
            return None, None, None
        end_col = span.end_col_offset if span.lineno == span.end_lineno else None
        return span.lineno, span.col_offset, end_col

    def evaluate_attr_source(
        self,
        name: str,
        location: TaintLocation,
        span: SourceSpan | None,
        state: TaintState,
    ) -> TaintState:
        """Introduce attribute-configured source taint at ``location``."""
        source_kinds = self.context.policy.source_kinds_for(name)
        if not source_kinds:
            return state
        line, col, _ = self._span_pos(span)
        current = state
        for kind in source_kinds:
            current = current.introduce(
                location,
                {kind},
                TaintOrigin(kind, self.context.filename, line, col, name),
            )
        return current

    def evaluate_call(
        self,
        name: str,
        positional: Sequence[ExpressionResult],
        positional_consts: Sequence[object],
        keywords: Sequence[ExpressionResult],
        keyword_names: Sequence[str | None],
        keyword_consts: Sequence[object],
        *,
        receiver_method_name: str | None,
        receiver_result: ExpressionResult | None,
        span: SourceSpan | None,
        state: TaintState,
    ) -> ExpressionResult:
        """Apply taint models, contracts, summaries, and sink checks for a canonical ``Call``."""
        line, col, end_col = self._span_pos(span)
        current = state
        events: set[object] = set()
        if receiver_result is not None:
            events.update(receiver_result.events)
        for item in (*positional, *keywords):
            events.update(item.events)

        call_location = TaintLocation(("call", self.context.procedure, line, col))
        method_state, method_facts, modeled_method = self._model_builtin_method(
            receiver_method_name,
            receiver_result,
            positional,
            positional_consts,
            keywords,
            line,
            current,
        )
        summary_name, ambiguous_summary = self._resolve_summary_name(name)

        source_kinds = self.context.policy.source_kinds_for(name)
        sink_kinds = self.context.policy.sink_kinds_for(name)
        inactive_sink = bool(sink_kinds) and (
            not self._shell_sink_is_active(name, keyword_names, keyword_consts)
            or not self._sink_behavior_is_active(name, positional_consts)
        )
        if inactive_sink:
            sink_kinds = frozenset()
        if source_kinds:
            current = current.introduce_many(
                (
                    call_location,
                    (kind,),
                    TaintOrigin(kind, self.context.filename, line, col, name),
                )
                for kind in source_kinds
            )

        all_argument_facts = frozenset(
            fact for result in (*positional, *keywords) for fact in result.facts
        )
        sanitizer_kinds = self.context.policy.sanitizer_kinds_for(name)
        contracts = self.context.contracts.for_call(name)
        shape_contracts = self.context.shape_contracts.for_call(name)

        if contracts:
            kinds = {fact.kind for fact in all_argument_facts}
            for sanitizer_contract in contracts:
                transformed = set(sanitizer_contract.transform.apply(kinds))
                if sanitizer_contract.guard:
                    kinds.update(transformed)
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="conditional-sanitizer-guard",
                            message=(
                                f"Sanitizer guard {sanitizer_contract.guard!r} was not "
                                "proven; sanitized and unsanitized outcomes join"
                            ),
                            level=PrecisionLevel.CONSERVATIVE,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name,
                        )
                    )
                else:
                    kinds = transformed
                for assumption in sanitizer_contract.assumptions:
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="sanitizer-contract-assumption",
                            message=assumption,
                            level=PrecisionLevel.ASSUMED,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name,
                        )
                    )
                if sanitizer_contract.mutates_input:
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="sanitizer-mutation-weak-update",
                            message=(
                                "In-place sanitizer mutation retained its input "
                                "facts until heap refinement proves a strong update"
                            ),
                            level=PrecisionLevel.CONSERVATIVE,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name,
                        )
                    )
            retained = tuple(fact for fact in all_argument_facts if fact.kind in kinds)
            mapped_origins = {
                kind: next(iter(all_argument_facts)).origin for kind in kinds if all_argument_facts
            }
            current = current.write(
                call_location,
                retained,
                strong=True,
                operation=ProvenanceOperation.SANITIZE,
                filename=self.context.filename,
                line=line,
                detail=name,
            )
            for kind in kinds - {fact.kind for fact in retained}:
                current = current.introduce(call_location, {kind}, mapped_origins[kind])
        elif sanitizer_kinds:
            current = current.write(
                call_location,
                all_argument_facts,
                strong=True,
                operation=ProvenanceOperation.SANITIZE,
                filename=self.context.filename,
                line=line,
                detail=name,
            ).kill(call_location, sanitizer_kinds)
        elif source_kinds:
            pass
        elif summary_name is not None:
            current = self._apply_summary(
                summary_name,
                positional,
                keywords,
                keyword_names,
                call_location,
                line,
                current,
                events,
                receiver_result,
            )
        elif shape_contracts:
            current = current.kill(call_location, record_guarantee=False)
            for shape_contract in shape_contracts:
                if shape_contract.input_index >= len(positional):
                    continue
                source = positional[shape_contract.input_index]
                for partition in shape_contract.index_partitions:
                    for residue in partition.residues:
                        target = call_location.index_class(partition.modulus, residue)
                        if source.location is not None:
                            current = current.copy(
                                source.location,
                                target,
                                strong=True,
                                operation=ProvenanceOperation.CALL,
                                filename=self.context.filename,
                                line=line,
                                detail=name,
                            )
                        else:
                            current = current.write(target, source.facts, strong=True)
                for assumption in shape_contract.assumptions:
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="shape-contract-assumption",
                            message=assumption,
                            level=PrecisionLevel.ASSUMED,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name,
                        )
                    )
        elif sink_kinds or inactive_sink:
            current = current.write(call_location, (), strong=True)
        elif modeled_method:
            current = method_state.write(
                call_location,
                method_facts,
                strong=True,
                operation=ProvenanceOperation.CALL,
                filename=self.context.filename,
                line=line,
                detail=name,
            )
        elif name.lower() in _TAINT_PRESERVING_PURE_CALLS:
            current = current.write(
                call_location,
                all_argument_facts,
                strong=True,
                operation=ProvenanceOperation.CALL,
                filename=self.context.filename,
                line=line,
                detail=name,
            )
        elif name.lower() in _TAINT_DROPPING_PURE_CALLS:
            current = current.write(call_location, (), strong=True)
        else:
            current = current.write(
                call_location,
                all_argument_facts,
                strong=True,
                operation=ProvenanceOperation.CALL,
                filename=self.context.filename,
                line=line,
                detail=name or "<dynamic>",
            )
            if name not in self.context.known_functions:
                uncertainty = AnalysisUncertainty(
                    code="unknown-call-effect",
                    message=f"Unknown call effects for {name or '<dynamic>'}",
                    level=PrecisionLevel.CONSERVATIVE,
                    function=self.context.procedure,
                    filename=self.context.filename,
                    line=line,
                    operation=name or "<dynamic>",
                )
                havoc_kinds = {
                    kind
                    for values in self.context.policy.source_kinds_by_call.values()
                    for kind in values
                } or {"unknown"}
                locations = {call_location}
                locations.update(
                    result.location
                    for result in (*positional, *keywords)
                    if result.location is not None
                )
                if self.context.unknown_call_policy == "preserve":
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="unknown-call-effect",
                            message=(
                                f"Unknown call {name or '<dynamic>'} preserves argument taint; "
                                "other effects are unmodeled"
                            ),
                            level=PrecisionLevel.ASSUMED,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name or "<dynamic>",
                        )
                    )
                else:
                    current = current.havoc(
                        locations,
                        havoc_kinds,
                        TaintOrigin(
                            "unknown",
                            self.context.filename,
                            line,
                            symbol=name or "<dynamic>",
                        ),
                        uncertainty,
                    )
                if ambiguous_summary:
                    current = current.with_uncertainty(
                        AnalysisUncertainty(
                            code="ambiguous-call-target",
                            message=f"Multiple local summaries match call {name!r}",
                            level=PrecisionLevel.CONSERVATIVE,
                            function=self.context.procedure,
                            filename=self.context.filename,
                            line=line,
                            operation=name,
                        )
                    )

        if sink_kinds:
            positions = self._sink_positions_for_call(name, len(positional))
            for index, positional_result in enumerate(positional):
                if index in positions and positional_result.facts:
                    events.add(
                        TaintSinkEvent(
                            self.context.procedure,
                            self.context.filename,
                            name,
                            sink_kinds,
                            index,
                            line,
                            positional_result.facts,
                            column=col,
                            end_column=end_col,
                        )
                    )
            for keyword_result in keywords:
                if keyword_result.facts:
                    events.add(
                        TaintSinkEvent(
                            self.context.procedure,
                            self.context.filename,
                            name,
                            sink_kinds,
                            None,
                            line,
                            keyword_result.facts,
                            column=col,
                            end_column=end_col,
                        )
                    )

        return ExpressionResult(
            current,
            current.facts_at(call_location),
            call_location,
            frozenset(events),
        )

    def _shell_sink_is_active(
        self,
        name: str,
        keyword_names: Sequence[str | None],
        keyword_consts: Sequence[object],
    ) -> bool:
        """Distinguish shell execution from argv-based subprocess calls."""
        if self.context.policy.sink_cwe_for(name) != "CWE-78":
            return True
        if not name.lower().startswith("subprocess."):
            return True
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf not in _SHELL_OPTION_SUBPROCESS_CALLS:
            return True
        for arg_name, arg_const in zip(keyword_names, keyword_consts):
            if arg_name == "shell":
                return not (arg_const is False)
        return False

    def _sink_behavior_is_active(self, name: str, positional_consts: Sequence[object]) -> bool:
        """Evaluate the context-dependent behavior declared by the sink model."""
        constants = tuple(None if val is _UNSET else val for val in positional_consts)
        return sink_behavior_is_active(self.context.policy.sink_behavior_for(name), constants)

    def _sink_positions_for_call(self, name: str, argument_count: int) -> frozenset[int]:
        """Normalize source-level argument positions for known API families."""
        if (
            self.context.policy.sink_cwe_for(name) == "CWE-89"
            and name.rsplit(".", 1)[-1].lower() in _SQL_QUERY_ARGUMENT_CALLS
        ):
            return frozenset({0})
        return self.context.policy.sink_positions_for(name) or frozenset(range(argument_count))

    def _model_builtin_method(
        self,
        method: str | None,
        receiver_result: ExpressionResult | None,
        positional: Sequence[ExpressionResult],
        positional_consts: Sequence[object],
        keywords: Sequence[ExpressionResult],
        line: int | None,
        state: TaintState,
    ) -> tuple[TaintState, frozenset[TaintFact], bool]:
        if not method:
            return state, frozenset(), False
        if method in {
            "encode",
            "decode",
            "format",
            "format_map",
            "replace",
            "join",
            "lower",
            "upper",
            "strip",
            "lstrip",
            "rstrip",
            "split",
            "splitlines",
        }:
            facts = (receiver_result.facts if receiver_result else frozenset()) | frozenset(
                fact for value in (*positional, *keywords) for fact in value.facts
            )
            return state, facts, True
        receiver = receiver_result.location if receiver_result else None
        if receiver is None:
            return state, frozenset(), False
        if method in {"get", "pop"}:
            first_const = positional_consts[0] if positional_consts else _UNSET
            key = (
                first_const
                if isinstance(first_const, (str, int)) and not isinstance(first_const, bool)
                else None
            )
            target = (
                receiver.index(key)
                if isinstance(key, int)
                else receiver.key(key) if key is not None else receiver.wildcard()
            )
            return state, state.facts_at(target), True
        if method == "values":
            return state, state.facts_at(receiver), True
        if method == "keys":
            key_location = receiver.select(AccessSelector.mapping_key())
            return state, state.facts_at(key_location), True
        if method == "items":
            key_location = receiver.select(AccessSelector.mapping_key())
            return state, state.facts_at(receiver) | state.facts_at(key_location), True
        if method in {"append", "add", "extend", "insert", "update", "setdefault"}:
            facts = frozenset(fact for value in (*positional, *keywords) for fact in value.facts)
            mutated = state.write(
                receiver.wildcard(),
                facts,
                strong=False,
                operation=ProvenanceOperation.WRITE,
                filename=self.context.filename,
                line=line,
                detail=method,
            )
            return mutated, frozenset(), True
        if method == "clear":
            uncertainty = AnalysisUncertainty(
                code="container-clear-alias-unknown",
                message="Container clear requires heap refinement for a strong kill",
                level=PrecisionLevel.CONSERVATIVE,
                function=self.context.procedure,
                filename=self.context.filename,
                line=line,
                operation=method,
            )
            return state.with_uncertainty(uncertainty), frozenset(), True
        return state, frozenset(), False

    def _apply_summary(
        self,
        name: str,
        positional: Sequence[ExpressionResult],
        keywords: Sequence[ExpressionResult],
        keyword_names: Sequence[str | None],
        call_location: TaintLocation,
        line: int | None,
        state: TaintState,
        events: set[object],
        receiver_result: ExpressionResult | None,
    ) -> TaintState:
        summary = self.context.summaries[name]
        bound_receiver = (
            receiver_result is not None
            and bool(summary.parameters)
            and summary.parameters[0] in {"self", "cls"}
        )
        offset = 1 if bound_receiver else 0
        inputs = {
            SummaryPort(SummaryPortKind.PARAMETER, index=index + offset): {
                (fact.kind, fact) for fact in result.facts
            }
            for index, result in enumerate(positional)
        }
        if bound_receiver and receiver_result is not None:
            inputs[SummaryPort(SummaryPortKind.PARAMETER, index=0)] = {
                (fact.kind, fact) for fact in receiver_result.facts
            }
        parameter_indices = {parameter: index for index, parameter in enumerate(summary.parameters)}
        for kw_name, result in zip(keyword_names, keywords):
            if kw_name is None or kw_name not in parameter_indices:
                continue
            port = SummaryPort(
                SummaryPortKind.PARAMETER,
                index=parameter_indices[kw_name],
            )
            inputs[port] = inputs.get(port, set()) | {(fact.kind, fact) for fact in result.facts}
        values = summary.propagate_tokens(inputs)
        returned = values.get(SummaryPort(SummaryPortKind.RETURN), frozenset())
        if returned:
            returned_sources: list[TaintFact] = []
            introduced_entries: list[tuple[TaintLocation, tuple[str, ...], TaintOrigin]] = []
            for kind, token in returned:
                if isinstance(token, TaintFact):
                    returned_sources.append(TaintFact(token.location, kind, token.origin))
                else:
                    origin = TaintOrigin(
                        kind,
                        self.context.filename,
                        line,
                        symbol=name,
                    )
                    introduced_entries.append((call_location, (kind,), origin))
            if returned_sources:
                state = state.write(
                    call_location,
                    returned_sources,
                    strong=False,
                    operation=ProvenanceOperation.CALL,
                    filename=self.context.filename,
                    line=line,
                    detail=name,
                )
            if introduced_entries:
                state = state.introduce_many(introduced_entries)
        for sink in summary.sinks:
            sink_values = values.get(sink.port, frozenset())
            if not sink_values:
                continue
            facts = frozenset(
                TaintFact(
                    token.location if isinstance(token, TaintFact) else call_location,
                    kind,
                    (
                        token.origin
                        if isinstance(token, TaintFact)
                        else TaintOrigin(
                            kind,
                            self.context.filename,
                            line,
                            symbol=name,
                        )
                    ),
                )
                for kind, token in sink_values
            )
            if facts:
                events.add(
                    TaintSinkEvent(
                        sink.procedure or self.context.procedure,
                        sink.filename or self.context.filename,
                        sink.sink_name,
                        frozenset({"dangerous"}),
                        sink.argument_index,
                        sink.line,
                        facts,
                        call_site=(
                            self.context.procedure,
                            self.context.filename,
                            line,
                            name,
                        ),
                    )
                )
        actuals: dict[int, ExpressionResult] = {
            index + offset: result for index, result in enumerate(positional)
        }
        if bound_receiver and receiver_result is not None:
            actuals[0] = receiver_result
        for port in summary.writes:
            actual = actuals.get(port.index if port.index is not None else -1)
            if actual is None or actual.location is None:
                continue
            target = actual.location.descendants(port.path)
            tokens = values.get(port, frozenset())
            write_facts = tuple(
                TaintFact(
                    target,
                    kind,
                    (
                        token.origin
                        if isinstance(token, TaintFact)
                        else TaintOrigin(
                            kind,
                            self.context.filename,
                            line,
                            symbol=name,
                        )
                    ),
                )
                for kind, token in tokens
            )
            state = state.write(
                target,
                write_facts,
                strong=False,
                operation=ProvenanceOperation.WRITE,
                filename=self.context.filename,
                line=line,
                detail=f"summary:{name}",
            )
        for effect in summary.kills:
            port = effect.port
            actual = actuals.get(port.index if port.index is not None else -1)
            if actual is None or actual.location is None:
                continue
            target = actual.location.descendants(port.path)
            state = state.kill(target, effect.kinds)
        return state

    def _resolve_summary_name(self, name: str) -> tuple[str | None, bool]:
        name = self.context.import_aliases.get(name, name)
        if name.startswith(("self.", "cls.")):
            scope = self.context.procedure.rsplit("::", 1)[-1].rsplit(".", 1)[0]
            lexical = scope + "." + name.split(".", 1)[1]
            name = self.context.import_aliases.get(lexical, name)
        if name in self.context.summaries:
            return name, False
        short = name.rsplit(".", 1)[-1]
        short_index = self._summary_short_index
        if short_index is None:
            built: dict[str, list[str]] = {}
            for candidate in self.context.summaries:
                built.setdefault(candidate.rsplit("::", 1)[-1].rsplit(".", 1)[-1], []).append(
                    candidate
                )
            short_index = {k: tuple(v) for k, v in built.items()}
            self._summary_short_index = short_index
        candidates = short_index.get(short, ())
        if len(candidates) == 1:
            return candidates[0], False
        return None, len(candidates) > 1
