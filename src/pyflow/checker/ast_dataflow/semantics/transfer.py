"""CFG-based formal transfer functions over canonical ``IRScopeGraph`` basic blocks."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable, Mapping

from pyflow.analysis.taint_policy import TaintPolicy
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
from pyflow.checker.common.taint.refinement import RefinementProvider, SyntacticRefinementProvider
from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    Annotate,
    AssignConst,
    Await,
    BasicBlock,
    BinaryOp,
    Branch,
    Call,
    CompareOp,
    ConstOperand,
    ContainerKind,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    DeleteVar,
    Exit,
    FormatString,
    GuardNarrow,
    IRInstr,
    ImportModule,
    Jump,
    LoadAttr,
    LoadSubscr,
    MakeClass,
    MakeFunc,
    Operand,
    Phi,
    Raise,
    Reg,
    Return,
    SourceSpan,
    StorageKind,
    StoreAttr,
    StoreSubscr,
    TruthCheck,
    UnaryOp,
    UnaryOpKind,
    WrapExceptionGroup,
    Yield,
)
from pyflow.ir.canonical.frame_slots import CAUGHT_EXC_VAR

from ..frontend import CanonicalCFGBuilder, CanonicalProcedureGraph
from ..modeling import CallShapeContractRegistry, SanitizerContractRegistry
from ..solver import (
    CFGEdge,
    CFGSolverResult,
    EdgeKind,
    FlowOutcome,
    MonotoneCFGDataflowSolver,
    SolverOptions,
    TransferResult,
)
from ..solver.summaries import ProcedureTaintSummary
from .events import TaintSinkEvent
from .expressions import ExpressionContext, ExpressionResult, PythonExpressionSemantics

_UNSET = object()


@dataclass(frozen=True)
class ASTFunctionAnalysisResult:
    procedure: str
    cfg_result: CFGSolverResult[BasicBlock]
    diagnostics: tuple[AnalysisUncertainty, ...]
    status: str
    normal_exit: BasicBlock | None = None

    @property
    def events(self) -> frozenset[object]:
        return self.cfg_result.events


class PythonStatementTransfer:
    """Dataflow transfer over canonical ``BasicBlock`` instructions and terminators."""

    def __init__(
        self,
        expressions: PythonExpressionSemantics,
        refinement: RefinementProvider | None = None,
        *,
        cross_block_temps: frozenset[str] = frozenset(),
    ) -> None:
        self.expressions = expressions
        self.refinement = refinement or SyntacticRefinementProvider()
        self.cross_block_temps = cross_block_temps

    @property
    def _procedure(self) -> str:
        return self.expressions.context.procedure

    @property
    def _filename(self) -> str | None:
        return self.expressions.context.filename

    def _var_location(self, reg: Reg) -> TaintLocation:
        if reg.name == CAUGHT_EXC_VAR:
            return TaintLocation(("exception", self._procedure))
        if reg.storage is StorageKind.TEMPORARY:
            return TaintLocation(("$temp", self._procedure, reg.name))
        return TaintLocation((self._procedure, reg.name))

    def _resolve_loc(
        self, op: Operand | None, reg_locs: Mapping[str, TaintLocation]
    ) -> TaintLocation | None:
        if not isinstance(op, Reg):
            return None
        if op.storage is StorageKind.TEMPORARY and op.name in reg_locs:
            return reg_locs[op.name]
        return self._var_location(op)

    def _eval_operand(
        self,
        op: Operand | None,
        state: TaintState,
        reg_locs: Mapping[str, TaintLocation],
    ) -> ExpressionResult:
        if op is None or isinstance(op, ConstOperand):
            return ExpressionResult(state)
        loc = self._resolve_loc(op, reg_locs)
        if loc is None:
            return ExpressionResult(state)
        return ExpressionResult(state, state.facts_at(loc), loc)

    def _eval_const(
        self,
        op: Operand | None,
        reg_consts: Mapping[str, object],
    ) -> object:
        if isinstance(op, ConstOperand):
            return op.value
        if isinstance(op, Reg) and op.name in reg_consts:
            return reg_consts[op.name]
        return _UNSET

    def _eval_const_bool(
        self,
        op: Operand | None,
        reg_consts: Mapping[str, object],
    ) -> bool | None:
        val = self._eval_const(op, reg_consts)
        if val is _UNSET:
            return None
        if isinstance(val, (bool, tuple, list, dict, set, str, bytes, int, float)):
            return bool(val)
        return None

    def _resolve_name(
        self,
        op: Operand | None,
        reg_names: Mapping[str, str],
    ) -> str:
        if not isinstance(op, Reg):
            return ""
        if op.name in reg_names:
            return reg_names[op.name]
        return self.expressions.context.import_aliases.get(op.name, op.name)

    def _assign_reg(
        self,
        target: Reg,
        value: ExpressionResult,
        state: TaintState,
        span: SourceSpan | None,
        program_point: object,
    ) -> TaintState:
        location = state.abstract_location(self._var_location(target))
        line = span.lineno if span is not None and span.lineno > 0 else None
        if target.storage is StorageKind.TEMPORARY:
            if value.location is not None:
                return state.copy(
                    value.location,
                    location,
                    strong=True,
                    operation=ProvenanceOperation.ASSIGN,
                    filename=self._filename,
                    line=None,
                )
            return state.write(
                location,
                value.facts,
                strong=True,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=None,
            )
        decision = self.refinement.update_decision(location, program_point)
        current = state
        for uncertainty in decision.uncertainties:
            current = current.with_uncertainty(uncertainty)
        detail = ",".join(decision.reasons) or None
        if value.location is not None:
            return current.copy(
                value.location,
                location,
                strong=decision.strong,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=line,
                detail=detail,
            )
        return current.write(
            location,
            value.facts,
            strong=decision.strong,
            operation=ProvenanceOperation.ASSIGN,
            filename=self._filename,
            line=line,
            detail=detail,
        )

    def _assign_location(
        self,
        location: TaintLocation,
        value: ExpressionResult,
        state: TaintState,
        span: SourceSpan | None,
        program_point: object,
        *,
        force_weak: bool = False,
        detail_override: str | None = None,
    ) -> TaintState:
        abstracted = state.abstract_location(location)
        decision = self.refinement.update_decision(abstracted, program_point)
        strong = False if force_weak else decision.strong
        line = span.lineno if span is not None and span.lineno > 0 else None
        current = state
        for uncertainty in decision.uncertainties:
            current = current.with_uncertainty(uncertainty)
        detail = detail_override or (",".join(decision.reasons) or None)
        if value.location is not None:
            return current.copy(
                value.location,
                abstracted,
                strong=strong,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=line,
                detail=detail,
            )
        return current.write(
            abstracted,
            value.facts,
            strong=strong,
            operation=ProvenanceOperation.ASSIGN,
            filename=self._filename,
            line=line,
            detail=detail,
        )

    def _clear_temp_metadata(
        self,
        name: str,
        reg_consts: dict[str, object],
        reg_names: dict[str, str],
        reg_locs: dict[str, TaintLocation],
        reg_loadattrs: dict[str, tuple[Operand, str]],
    ) -> None:
        reg_consts.pop(name, None)
        reg_names.pop(name, None)
        reg_locs.pop(name, None)
        reg_loadattrs.pop(name, None)

    def _response_attribute_event(
        self,
        base: Operand,
        attr: str,
        value: ExpressionResult,
        span: SourceSpan | None,
        reg_names: Mapping[str, str],
    ) -> TaintSinkEvent | None:
        if attr not in {"text", "body"} or not value.facts:
            return None
        base_name = self._resolve_name(base, reg_names)
        root_name = base_name.split(".", 1)[0] if base_name else ""
        if root_name not in {"resp", "response"}:
            return None
        line = span.lineno if span is not None and span.lineno > 0 else None
        return TaintSinkEvent(
            self._procedure,
            self._filename,
            f"{root_name}.{attr}",
            frozenset({"xss"}),
            None,
            line,
            value.facts,
        )

    def __call__(
        self,
        block: BasicBlock,
        state: TaintState,
        edges: tuple[CFGEdge[BasicBlock], ...],
    ) -> TransferResult[BasicBlock]:
        if block.block_id == -1:
            return TransferResult.identity(edges, state)

        current = state
        events: set[object] = set()
        yielded: FlowOutcome | None = None
        exc_edges = tuple(edge for edge in edges if edge.kind is EdgeKind.EXCEPTION)
        normal_edges = tuple(edge for edge in edges if edge.kind is not EdgeKind.EXCEPTION)
        exc_accum_state = state if exc_edges else None

        reg_consts: dict[str, object] = {}
        reg_names: dict[str, str] = {}
        reg_locs: dict[str, TaintLocation] = {}
        reg_loadattrs: dict[str, tuple[Operand, str]] = {}

        for index, instr in enumerate(block.instrs):
            program_point = (block.block_id, index)
            current, instr_yielded = self._transfer_instr(
                instr,
                current,
                events,
                program_point,
                reg_consts=reg_consts,
                reg_names=reg_names,
                reg_locs=reg_locs,
                reg_loadattrs=reg_loadattrs,
            )
            if instr_yielded is not None:
                yielded = instr_yielded
            if exc_accum_state is not None:
                exc_accum_state = exc_accum_state.join(current)

        term = block.terminator
        if isinstance(term, Branch):
            cond_res = self._eval_operand(term.cond, current, reg_locs)
            events.update(cond_res.events)
            current = cond_res.state
            decided = self._eval_const_bool(term.cond, reg_consts)
            outgoing: list[tuple[CFGEdge[BasicBlock], TaintState]] = []
            for edge in normal_edges:
                if decided is True and edge.kind is EdgeKind.FALSE:
                    continue
                if decided is False and edge.kind is EdgeKind.TRUE:
                    continue
                outgoing.append((edge, current))
            for edge in exc_edges:
                outgoing.append((edge, exc_accum_state or current))
            return TransferResult(tuple(outgoing), yielded=yielded, events=frozenset(events))

        if isinstance(term, Return):
            ret_res = self._eval_operand(term.value, current, reg_locs)
            events.update(ret_res.events)
            current = ret_res.state
            outgoing = [(edge, current) for edge in normal_edges]
            for edge in exc_edges:
                outgoing.append((edge, (exc_accum_state or current).join(current)))
            return TransferResult(
                tuple(outgoing),
                returned=FlowOutcome(current, ret_res.facts),
                yielded=yielded,
                events=frozenset(events),
            )

        if isinstance(term, Raise):
            exc_res = self._eval_operand(term.exc, current, reg_locs)
            events.update(exc_res.events)
            current = exc_res.state
            if exc_edges:
                exc_loc = TaintLocation(("exception", self._procedure))
                line = term.span.lineno if term.span is not None and term.span.lineno > 0 else None
                exc_state = current.write(
                    exc_loc,
                    exc_res.facts,
                    strong=True,
                    operation=ProvenanceOperation.RAISE,
                    filename=self._filename,
                    line=line,
                )
                if exc_accum_state is not None:
                    exc_state = exc_accum_state.join(exc_state)
                return TransferResult(
                    tuple((edge, exc_state) for edge in exc_edges),
                    yielded=yielded,
                    events=frozenset(events),
                )
            return TransferResult(
                raised=FlowOutcome(current, exc_res.facts),
                yielded=yielded,
                events=frozenset(events),
            )

        outgoing = [(edge, current) for edge in normal_edges]
        for edge in exc_edges:
            outgoing.append((edge, exc_accum_state or current))
        return TransferResult(tuple(outgoing), yielded=yielded, events=frozenset(events))

    def _transfer_instr(
        self,
        instr: IRInstr,
        state: TaintState,
        events: set[object],
        program_point: object,
        *,
        reg_consts: dict[str, object],
        reg_names: dict[str, str],
        reg_locs: dict[str, TaintLocation],
        reg_loadattrs: dict[str, tuple[Operand, str]],
    ) -> tuple[TaintState, FlowOutcome | None]:
        span = getattr(instr, "span", None)

        if isinstance(instr, AssignConst):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            reg_consts[target.name] = instr.value.value
            if target.storage is not StorageKind.TEMPORARY or target.name in self.cross_block_temps:
                state = self._assign_reg(
                    target, ExpressionResult(state), state, span, program_point
                )
            return state, None

        if isinstance(instr, Copy):
            target = instr.target
            src_res = self._eval_operand(instr.src, state, reg_locs)
            events.update(src_res.events)
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            if isinstance(instr.src, Reg):
                if instr.src.name in reg_consts:
                    reg_consts[target.name] = reg_consts[instr.src.name]
                if instr.src.name in reg_names:
                    reg_names[target.name] = reg_names[instr.src.name]
                if target.storage is StorageKind.TEMPORARY:
                    if src_res.location is not None:
                        reg_locs[target.name] = src_res.location
                    if instr.src.name in reg_loadattrs:
                        reg_loadattrs[target.name] = reg_loadattrs[instr.src.name]
            if target.storage is not StorageKind.TEMPORARY or target.name in self.cross_block_temps:
                state = self._assign_reg(target, src_res, src_res.state, span, program_point)
            return state, None

        if isinstance(instr, LoadAttr):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            base_res = self._eval_operand(instr.base, state, reg_locs)
            events.update(base_res.events)
            current = base_res.state
            base_name = self._resolve_name(instr.base, reg_names)
            full_name = f"{base_name}.{instr.attr}" if base_name else instr.attr
            reg_names[target.name] = full_name
            reg_loadattrs[target.name] = (instr.base, instr.attr)
            base_loc = self._resolve_loc(instr.base, reg_locs)
            attr_loc = (
                base_loc.attribute(instr.attr)
                if base_loc is not None
                else self._var_location(target)
            )
            current = self.expressions.evaluate_attr_source(full_name, attr_loc, span, current)
            if base_loc is not None:
                reg_locs[target.name] = attr_loc
            if target.storage is not StorageKind.TEMPORARY or target.name in self.cross_block_temps:
                attr_res = ExpressionResult(current, current.facts_at(attr_loc), attr_loc)
                current = self._assign_reg(target, attr_res, current, span, program_point)
            return current, None

        if isinstance(instr, StoreAttr):
            val_res = self._eval_operand(instr.value, state, reg_locs)
            events.update(val_res.events)
            current = val_res.state
            response_event = self._response_attribute_event(
                instr.base, instr.attr, val_res, span, reg_names
            )
            if response_event is not None:
                events.add(response_event)
            base_loc = self._resolve_loc(instr.base, reg_locs)
            if base_loc is None:
                return self._emit_unknown_target(current, "Attribute", span), None
            target_loc = base_loc.attribute(instr.attr)
            return (
                self._assign_location(target_loc, val_res, current, span, program_point),
                None,
            )

        if isinstance(instr, LoadSubscr):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            base_res = self._eval_operand(instr.base, state, reg_locs)
            idx_res = self._eval_operand(instr.index, base_res.state, reg_locs)
            events.update(base_res.events | idx_res.events)
            current = idx_res.state
            base_loc = self._resolve_loc(instr.base, reg_locs)
            if base_loc is not None:
                key = self._eval_const(instr.index, reg_consts)
                if isinstance(key, int) and not isinstance(key, bool):
                    sub_loc = base_loc.index(key)
                elif isinstance(key, str):
                    sub_loc = base_loc.key(key)
                else:
                    sub_loc = base_loc.wildcard()
                reg_locs[target.name] = sub_loc
                if (
                    target.storage is not StorageKind.TEMPORARY
                    or target.name in self.cross_block_temps
                ):
                    sub_res = ExpressionResult(current, current.facts_at(sub_loc), sub_loc)
                    current = self._assign_reg(target, sub_res, current, span, program_point)
            return current, None

        if isinstance(instr, StoreSubscr):
            val_res = self._eval_operand(instr.value, state, reg_locs)
            idx_res = self._eval_operand(instr.index, val_res.state, reg_locs)
            events.update(val_res.events | idx_res.events)
            current = idx_res.state
            base_loc = self._resolve_loc(instr.base, reg_locs)
            if base_loc is None:
                return self._emit_unknown_target(current, "Subscript", span), None
            key = self._eval_const(instr.index, reg_consts)
            if isinstance(key, int) and not isinstance(key, bool):
                target_loc = base_loc.index(key)
            elif isinstance(key, str):
                target_loc = base_loc.key(key)
            else:
                target_loc = base_loc.wildcard()
            return (
                self._assign_location(target_loc, val_res, current, span, program_point),
                None,
            )

        if isinstance(instr, Call):
            target = instr.target
            receiver_op: Operand | None = None
            method_name: str | None = None
            if isinstance(instr.callee, Reg) and instr.callee.name in reg_loadattrs:
                receiver_op, method_name = reg_loadattrs[instr.callee.name]
            receiver_result = (
                self._eval_operand(receiver_op, state, reg_locs)
                if receiver_op is not None
                else None
            )
            current = receiver_result.state if receiver_result is not None else state
            positional: list[ExpressionResult] = []
            positional_consts: list[object] = []
            for arg_op, _is_starred in instr.pos_args:
                evaluated = self._eval_operand(arg_op, current, reg_locs)
                current = evaluated.state
                positional.append(evaluated)
                positional_consts.append(self._eval_const(arg_op, reg_consts))
            keywords: list[ExpressionResult] = []
            keyword_names: list[str | None] = []
            keyword_consts: list[object] = []
            for kw_name, kw_op in instr.kw_args:
                evaluated = self._eval_operand(kw_op, current, reg_locs)
                current = evaluated.state
                keywords.append(evaluated)
                keyword_names.append(kw_name)
                keyword_consts.append(self._eval_const(kw_op, reg_consts))

            call_name = self._resolve_name(instr.callee, reg_names)
            result = self.expressions.evaluate_call(
                call_name,
                positional,
                positional_consts,
                keywords,
                keyword_names,
                keyword_consts,
                receiver_method_name=method_name,
                receiver_result=receiver_result,
                span=span,
                state=current,
            )
            events.update(result.events)
            current = result.state
            if target is not None:
                self._clear_temp_metadata(
                    target.name, reg_consts, reg_names, reg_locs, reg_loadattrs
                )
                from pyflow.analysis.taint_policy.call_types import CALL_RETURN_TYPES

                ret_type = CALL_RETURN_TYPES.get(call_name)
                if ret_type:
                    reg_names[target.name] = ret_type
                if target.storage is StorageKind.TEMPORARY and result.location is not None:
                    reg_locs[target.name] = result.location
                if (
                    target.storage is not StorageKind.TEMPORARY
                    or target.name in self.cross_block_temps
                ):
                    current = self._assign_reg(target, result, current, span, program_point)
            return current, None

        if isinstance(instr, AllocSequence):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            if not instr.elements:
                reg_consts[target.name] = ()
            target_loc = self._var_location(target)
            current = state.kill(target_loc, record_guarantee=False)
            saw_starred = False
            for idx, (elem_op, is_starred) in enumerate(instr.elements):
                elem_res = self._eval_operand(elem_op, current, reg_locs)
                events.update(elem_res.events)
                current = elem_res.state
                if is_starred or saw_starred or instr.kind is ContainerKind.SET:
                    saw_starred = saw_starred or is_starred
                    child = target_loc.wildcard()
                    strong = False
                else:
                    child = target_loc.index(idx)
                    strong = True
                if elem_res.location is not None:
                    current = current.copy(
                        elem_res.location, child, strong=strong, detail="sequence-literal"
                    )
                else:
                    current = current.write(child, elem_res.facts, strong=strong)
            return current, None

        if isinstance(instr, AllocDict):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            if not instr.entries:
                reg_consts[target.name] = {}
            target_loc = self._var_location(target)
            current = state.kill(target_loc, record_guarantee=False)
            for key_op, val_op in instr.entries:
                if key_op is None:
                    val_res = self._eval_operand(val_op, current, reg_locs)
                    events.update(val_res.events)
                    current = val_res.state
                    if val_res.location is not None:
                        current = current.copy(
                            val_res.location,
                            target_loc.wildcard(),
                            strong=False,
                            detail="dict-literal",
                        )
                    else:
                        current = current.write(target_loc.wildcard(), val_res.facts, strong=False)
                    continue
                key_res = self._eval_operand(key_op, current, reg_locs)
                current = key_res.state
                events.update(key_res.events)
                lit_key = self._eval_const(key_op, reg_consts)
                if isinstance(lit_key, int) and not isinstance(lit_key, bool):
                    child = target_loc.index(lit_key)
                elif isinstance(lit_key, str):
                    child = target_loc.key(lit_key)
                else:
                    child = target_loc.wildcard()
                val_res = self._eval_operand(val_op, current, reg_locs)
                current = val_res.state
                events.update(val_res.events)
                if val_res.location is not None:
                    current = current.copy(
                        val_res.location, child, strong=True, detail="dict-literal"
                    )
                else:
                    current = current.write(child, val_res.facts, strong=True)
                if key_res.facts:
                    key_location = target_loc.select(AccessSelector.mapping_key()).wildcard()
                    current = current.write(key_location, key_res.facts, strong=False)
            return current, None

        if isinstance(instr, AllocSlice):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            current, facts = self._eval_many(
                (instr.lower, instr.upper, instr.step), state, events, reg_locs
            )
            current = current.write(self._var_location(target), facts, strong=True)
            return current, None

        if isinstance(instr, BinaryOp):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            current, facts = self._eval_many((instr.left, instr.right), state, events, reg_locs)
            line = span.lineno if span is not None and span.lineno > 0 else None
            current = current.write(
                self._var_location(target),
                facts,
                strong=True,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=None if target.storage is StorageKind.TEMPORARY else line,
            )
            return current, None

        if isinstance(instr, UnaryOp):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            val_res = self._eval_operand(instr.operand, state, reg_locs)
            events.update(val_res.events)
            current = val_res.state
            if instr.op is UnaryOpKind.NOT:
                inner_truth = self._eval_const_bool(instr.operand, reg_consts)
                if inner_truth is not None:
                    reg_consts[target.name] = not inner_truth
                current = current.write(self._var_location(target), (), strong=True)
            else:
                current = self._assign_reg(target, val_res, current, span, program_point)
            return current, None

        if isinstance(instr, CompareOp):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            current, _ = self._eval_many((instr.left, instr.right), state, events, reg_locs)
            current = current.write(self._var_location(target), (), strong=True)
            return current, None

        if isinstance(instr, FormatString):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            parts: list[Operand | None] = []
            for part in instr.parts:
                parts.append(part.value)
                if part.format_spec is not None:
                    parts.append(part.format_spec)
            current, facts = self._eval_many(parts, state, events, reg_locs)
            current = current.write(
                self._var_location(target),
                facts,
                strong=True,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=(
                    None
                    if target.storage is StorageKind.TEMPORARY
                    else (span.lineno if span else None)
                ),
            )
            return current, None

        if isinstance(instr, TruthCheck):
            target = instr.target
            val_res = self._eval_operand(instr.value, state, reg_locs)
            events.update(val_res.events)
            current = val_res.state
            if target is not None:
                self._clear_temp_metadata(
                    target.name, reg_consts, reg_names, reg_locs, reg_loadattrs
                )
                truth = self._eval_const_bool(instr.value, reg_consts)
                if truth is not None:
                    reg_consts[target.name] = truth
                current = current.write(self._var_location(target), (), strong=True)
            return current, None

        if isinstance(instr, GuardNarrow):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            val_res = self._eval_operand(instr.src, state, reg_locs)
            events.update(val_res.events)
            if isinstance(instr.src, Reg):
                if instr.src.name in reg_consts:
                    reg_consts[target.name] = reg_consts[instr.src.name]
                if instr.src.name in reg_names:
                    reg_names[target.name] = reg_names[instr.src.name]
                if target.storage is StorageKind.TEMPORARY and val_res.location is not None:
                    reg_locs[target.name] = val_res.location
            if target.storage is not StorageKind.TEMPORARY or target.name in self.cross_block_temps:
                state = self._assign_reg(target, val_res, val_res.state, span, program_point)
            else:
                state = val_res.state
            return state, None

        if isinstance(instr, Await):
            val_res = self._eval_operand(instr.value, state, reg_locs)
            events.update(val_res.events)
            if instr.target is not None:
                self._clear_temp_metadata(
                    instr.target.name, reg_consts, reg_names, reg_locs, reg_loadattrs
                )
                return (
                    self._assign_reg(instr.target, val_res, val_res.state, span, program_point),
                    None,
                )
            return val_res.state, None

        if isinstance(instr, Yield):
            val_res = self._eval_operand(instr.value, state, reg_locs)
            events.update(val_res.events)
            current = val_res.state
            if instr.target is not None:
                self._clear_temp_metadata(
                    instr.target.name, reg_consts, reg_names, reg_locs, reg_loadattrs
                )
                current = current.write(self._var_location(instr.target), (), strong=True)
            return current, FlowOutcome(current, val_res.facts)

        if isinstance(instr, DeleteVar):
            loc = state.abstract_location(TaintLocation((self._procedure, instr.name)))
            return state.kill(loc), None

        if isinstance(instr, DeleteAttr):
            base_loc = self._resolve_loc(instr.base, reg_locs)
            if base_loc is not None:
                return state.kill(base_loc.attribute(instr.attr), record_guarantee=False), None
            return state, None

        if isinstance(instr, DeleteSubscr):
            base_loc = self._resolve_loc(instr.base, reg_locs)
            if base_loc is not None:
                key = self._eval_const(instr.index, reg_consts)
                if isinstance(key, int) and not isinstance(key, bool):
                    return state.kill(base_loc.index(key), record_guarantee=False), None
                if isinstance(key, str):
                    return state.kill(base_loc.key(key), record_guarantee=False), None
                return state.kill(base_loc.wildcard(), record_guarantee=False), None
            return state, None

        if isinstance(instr, Phi):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            ops = [op for _pid, op in instr.incoming]
            current, facts = self._eval_many(ops, state, events, reg_locs)
            current = current.write(
                self._var_location(target),
                facts,
                strong=True,
                operation=ProvenanceOperation.ASSIGN,
                filename=self._filename,
                line=None,
            )
            return current, None

        if isinstance(instr, WrapExceptionGroup):
            target = instr.target
            self._clear_temp_metadata(target.name, reg_consts, reg_names, reg_locs, reg_loadattrs)
            current, facts = self._eval_many((instr.exc,), state, events, reg_locs)
            return current.write(self._var_location(target), facts, strong=True), None

        if isinstance(instr, ImportModule):
            for imp_name, asname in instr.names:
                local_name = asname or imp_name.split(".", 1)[0]
                if instr.module:
                    reg_names[local_name] = f"{instr.module}.{imp_name}"
                else:
                    reg_names[local_name] = imp_name if asname else local_name
            return state, None

        if isinstance(instr, (MakeFunc, MakeClass, Annotate)):
            return state, None

        return (
            state.with_uncertainty(
                AnalysisUncertainty(
                    code="unsupported-statement",
                    message=f"No precise transfer for {type(instr).__name__}",
                    level=PrecisionLevel.UNSUPPORTED,
                    function=self._procedure,
                    filename=self._filename,
                    line=span.lineno if span is not None and span.lineno > 0 else None,
                    operation=type(instr).__name__,
                )
            ),
            None,
        )

    def _eval_many(
        self,
        operands: Iterable[Operand | None],
        state: TaintState,
        events: set[object],
        reg_locs: Mapping[str, TaintLocation],
    ) -> tuple[TaintState, frozenset[TaintFact]]:
        current = state
        facts: set[TaintFact] = set()
        for op in operands:
            res = self._eval_operand(op, current, reg_locs)
            current = res.state
            facts.update(res.facts)
            events.update(res.events)
        return current, frozenset(facts)

    def _emit_unknown_target(
        self, state: TaintState, operation: str, span: SourceSpan | None
    ) -> TaintState:
        return state.with_uncertainty(
            AnalysisUncertainty(
                code="unknown-assignment-target",
                message=f"Cannot resolve assignment target {operation}",
                level=PrecisionLevel.UNSUPPORTED,
                function=self._procedure,
                filename=self._filename,
                line=span.lineno if span is not None and span.lineno > 0 else None,
                operation=operation,
            )
        )


def _compute_cross_block_temps(graph_blocks: Iterable[BasicBlock]) -> frozenset[str]:
    """Identify temporary registers read in a block different from their definition."""
    from dataclasses import fields

    def_block: dict[str, int] = {}
    used_blocks: dict[str, set[int]] = {}
    blocks = list(graph_blocks)

    def _collect_reads(val: object, bid: int) -> None:
        if isinstance(val, Reg):
            if val.storage is StorageKind.TEMPORARY:
                used_blocks.setdefault(val.name, set()).add(bid)
            return
        if isinstance(val, (tuple, list, frozenset)):
            for item in val:
                _collect_reads(item, bid)
            return
        if hasattr(val, "__dataclass_fields__"):
            for f in fields(val):
                if f.name == "span":
                    continue
                _collect_reads(getattr(val, f.name), bid)

    for blk in blocks:
        bid = blk.block_id
        for ins in blk.instrs:
            tgt = None if isinstance(ins, Annotate) else getattr(ins, "target", None)
            if isinstance(tgt, Reg) and tgt.storage is StorageKind.TEMPORARY:
                def_block[tgt.name] = bid
            if hasattr(ins, "__dataclass_fields__"):
                for f in fields(ins):
                    if f.name in {"target", "span"}:
                        continue
                    _collect_reads(getattr(ins, f.name), bid)
        if blk.terminator is not None:
            _collect_reads(blk.terminator, bid)

    return frozenset(
        name
        for name, use_bids in used_blocks.items()
        if def_block.get(name) is None or any(b != def_block[name] for b in use_bids)
    )


def analyze_ast_function(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Module,
    *,
    procedure: str,
    filename: str | None,
    policy: TaintPolicy,
    entry_taint: Mapping[str, Iterable[str]] | None = None,
    summaries: Mapping[str, ProcedureTaintSummary] | None = None,
    contracts: SanitizerContractRegistry | None = None,
    shape_contracts: CallShapeContractRegistry | None = None,
    refinement: RefinementProvider | None = None,
    solver_options: SolverOptions | None = None,
    known_functions: Iterable[str] = (),
    import_aliases: Mapping[str, str] | None = None,
    unknown_call_policy: str = "havoc",
    summary_short_index: Mapping[str, tuple[str, ...]] | None = None,
    built_cfg: CanonicalProcedureGraph | None = None,
    resolved_import_aliases: Mapping[str, str] | None = None,
) -> ASTFunctionAnalysisResult:
    """Analyze a Python function or module over canonical ``IRScopeGraph`` basic blocks."""
    from pyflow.analysis.taint_policy.call_types import canonical_receiver_bindings

    known_set = (
        known_functions if isinstance(known_functions, frozenset) else frozenset(known_functions)
    )
    built = (
        built_cfg
        if built_cfg is not None
        else CanonicalCFGBuilder(procedure).build(function, filename=filename or "<unknown>")
    )
    if resolved_import_aliases is not None:
        resolved_aliases = resolved_import_aliases
    elif built.ir_graph.lexical.kind == "module":
        resolved_aliases = dict(import_aliases or {})
    else:
        resolved_aliases = canonical_receiver_bindings(built.ir_graph, import_aliases or {})

    context = ExpressionContext(
        procedure=procedure,
        filename=filename,
        policy=policy,
        summaries=summaries or {},
        contracts=contracts or SanitizerContractRegistry(),
        shape_contracts=shape_contracts or CallShapeContractRegistry(),
        known_functions=known_set,
        import_aliases=resolved_aliases,
        unknown_call_policy=unknown_call_policy,
        summary_short_index=summary_short_index,
    )
    expressions = PythonExpressionSemantics(context)
    cross_block_temps = _compute_cross_block_temps(built.ir_graph.blocks)
    transfer = PythonStatementTransfer(expressions, refinement, cross_block_temps=cross_block_temps)
    initial = TaintState()
    if entry_taint:
        initial = initial.introduce_many(
            (
                TaintLocation((procedure, name)),
                (kind,),
                TaintOrigin(kind, filename, symbol=f"parameter:{name}"),
            )
            for name, kinds in entry_taint.items()
            for kind in kinds
        )
    cfg_result: CFGSolverResult[BasicBlock] = MonotoneCFGDataflowSolver[BasicBlock](
        solver_options
    ).solve(built.graph, initial, transfer)
    uncertainties = set(cfg_result.diagnostics)
    for state in cfg_result.in_states.values():
        uncertainties.update(state.uncertainties)
    for outcome in (cfg_result.returned, cfg_result.raised, cfg_result.yielded):
        if outcome is not None:
            uncertainties.update(outcome.state.uncertainties)
    diagnostics = tuple(sorted(uncertainties, key=repr))
    status = (
        "partial"
        if cfg_result.status != "complete" or any(item.affects_completeness for item in diagnostics)
        else "complete"
    )
    return ASTFunctionAnalysisResult(
        procedure, cfg_result, diagnostics, status, normal_exit=built.normal_exit
    )
