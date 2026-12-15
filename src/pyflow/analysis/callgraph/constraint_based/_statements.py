"""Canonical IR control-flow and definition interpretation for constraint call analysis."""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from pyflow.ir.canonical.frame_slots import CAUGHT_EXC_VAR
from pyflow.ir.canonical.graph import (
    BasicBlock,
    BlockId,
    Branch,
    Call,
    ConstOperand,
    ExceptionEdge,
    Exit,
    GuardFact,
    IRScopeGraph,
    Jump,
    MakeClass,
    MakeFunc,
    Operand,
    Phi,
    Raise,
    Reg,
    Return,
    SourceSpan,
    StorageKind,
)

from ._expressions import (
    _AttrOrigin,
    _CallableCheckOrigin,
    _HasAttrOrigin,
    _IREvalContext,
    _IsNoneOrigin,
    _NotOrigin,
    _RegistryBindingOrigin,
    _SingleDispatchRegOrigin,
    _TypeCheckOrigin,
    _TypeGuardOrigin,
)
from .model import (
    AbstractValue,
    BOOL_VALUE,
    CLASS_KIND,
    ContextKey,
    FUNC_KIND,
    GLOBAL_CONTEXT,
    NONE_VALUE,
    STRING_KIND,
    ScopeInfo,
    UNKNOWN_VALUE,
    copy_env,
    join_envs,
    make_class,
    make_func,
    make_instance,
)

_MAX_BLOCK_VISITS = 256


@dataclass
class _IRGraphResult:
    """Aggregated interprocedural and intra-procedural effects of an IR CFG run."""

    env: Dict[str, Set[AbstractValue]]
    returns: Set[AbstractValue] = field(default_factory=set)
    callees: Set[str] = field(default_factory=set)
    input_changed_scope_contexts: Set[Tuple[str, ContextKey]] = field(default_factory=set)
    changed_instance_fields: Set[Tuple[str, str]] = field(default_factory=set)
    changed_class_fields: Set[Tuple[str, str]] = field(default_factory=set)
    global_writes: Dict[str, Set[AbstractValue]] = field(default_factory=dict)
    nonlocal_writes: Dict[str, Set[AbstractValue]] = field(default_factory=dict)
    falls_through: bool = False


def _merge_reg_maps(
    target: Dict[Reg, Set[AbstractValue]],
    source: Mapping[Reg, Set[AbstractValue]],
) -> bool:
    changed = False
    for reg, values in source.items():
        if not values:
            continue
        bucket = target.get(reg)
        if bucket is None:
            target[reg] = set(values)
            changed = True
        else:
            before = len(bucket)
            bucket.update(values)
            if len(bucket) != before:
                changed = True
    return changed


def _merge_slot_maps(
    target: Dict[str, Set[AbstractValue]],
    source: Mapping[str, Set[AbstractValue]],
) -> bool:
    changed = False
    for name, values in source.items():
        if not values:
            continue
        bucket = target.get(name)
        if bucket is None:
            target[name] = set(values)
            changed = True
        else:
            before = len(bucket)
            bucket.update(values)
            if len(bucket) != before:
                changed = True
    return changed


def _compute_rpo_ranks(
    graph: IRScopeGraph,
    exc_edges_by_protected: Mapping[BlockId, Sequence[ExceptionEdge]],
) -> Dict[BlockId, int]:
    """Compute reverse post-order ranks over CFG and exception edges."""
    if not graph.blocks:
        return {}
    blocks_by_id = {blk.block_id: blk for blk in graph.blocks}
    visited: Set[BlockId] = set()
    postorder: List[BlockId] = []
    entry_id = graph.blocks[0].block_id
    stack: List[Tuple[BlockId, int]] = [(entry_id, 0)]
    while stack:
        blk_id, phase = stack.pop()
        if phase == 1:
            postorder.append(blk_id)
            continue
        if blk_id in visited or blk_id not in blocks_by_id:
            continue
        visited.add(blk_id)
        stack.append((blk_id, 1))
        blk = blocks_by_id[blk_id]
        succs: List[BlockId] = []
        term = blk.terminator
        if isinstance(term, Jump):
            succs.append(term.target)
        elif isinstance(term, Branch):
            succs.extend((term.true_target, term.false_target))
        for edge in exc_edges_by_protected.get(blk_id, ()):
            succs.append(edge.handler_block)
        for succ_id in reversed(succs):
            if succ_id not in visited:
                stack.append((succ_id, 0))
    postorder.reverse()
    ranks = {blk_id: idx for idx, blk_id in enumerate(postorder)}
    next_rank = len(ranks)
    for blk in graph.blocks:
        if blk.block_id not in ranks:
            ranks[blk.block_id] = next_rank
            next_rank += 1
    return ranks


class _StatementAnalysisMixin:
    """Interpret canonical IR control-flow graphs and definition instructions."""

    def _refine_state_for_cond_origin(
        self,
        ctx: _IREvalContext,
        cond_op: Operand,
        slots: Dict[str, Set[AbstractValue]],
        regs: Dict[Reg, Set[AbstractValue]],
        positive: bool,
    ) -> None:
        """Apply provenance-based narrowing for globals/cells/issubclass/hasattr/TypeGuard."""
        if not self.options.refine_type_guards or not isinstance(cond_op, Reg):
            return
        origin = ctx.reg_origin.get(cond_op)
        while isinstance(origin, _NotOrigin):
            positive = not positive
            if not isinstance(origin.inner, Reg):
                return
            cond_op = origin.inner
            origin = ctx.reg_origin.get(cond_op)

        if origin is None or not isinstance(getattr(origin, "subject", None), Reg):
            return
        subj_reg: Reg = origin.subject
        temp_ctx = _IREvalContext(
            scope=ctx.scope,
            scope_context=ctx.scope_context,
            class_definition_env=ctx.class_definition_env,
            env_slots=slots,
            regs=regs,
        )
        current = self._read_reg(temp_ctx, subj_reg)
        if not current:
            return

        refined: Optional[Set[AbstractValue]] = None
        if isinstance(origin, _TypeCheckOrigin):
            type_values = set(origin.type_values)
            if not type_values and origin.type_text:
                type_values = self._resolve_type_expression_text(
                    origin.type_text, ctx.scope.module, env=slots
                )
            if type_values:
                refined = self._refine_values_with_type_filter(current, type_values, positive)
        elif isinstance(origin, _TypeGuardOrigin):
            if positive and origin.type_values:
                refined = self._refine_values_with_type_filter(
                    current, set(origin.type_values), True
                )
        elif isinstance(origin, _CallableCheckOrigin):
            refined = {
                value
                for value in current
                if self._is_callable_value(value) == positive or value.kind == UNKNOWN_VALUE.kind
            }
        elif isinstance(origin, _HasAttrOrigin):
            if origin.attr_names:
                out_set: Set[AbstractValue] = set()
                for value in current:
                    if value.kind == UNKNOWN_VALUE.kind:
                        out_set.add(value)
                        continue
                    if positive:
                        if any(
                            self._resolve_attribute({value}, attr_name)
                            for attr_name in origin.attr_names
                        ):
                            out_set.add(value)
                    else:
                        definitely_present = all(
                            self._has_definite_static_attribute(value, attr_name)
                            for attr_name in origin.attr_names
                        )
                        if not definitely_present:
                            out_set.add(value)
                refined = out_set
        elif isinstance(origin, _IsNoneOrigin):
            effective_pos = positive if origin.is_none else not positive
            refined = self._refine_values_with_type_filter(current, {NONE_VALUE}, effective_pos)

        if refined is None:
            return
        regs[subj_reg] = refined
        if subj_reg.storage != StorageKind.TEMPORARY and subj_reg.name in slots:
            slots[subj_reg.name] = set(refined)

    def _apply_branch_edge_guards(
        self,
        ctx: _IREvalContext,
        cond_op: Operand,
        guards: Sequence[GuardFact],
        slots: Dict[str, Set[AbstractValue]],
        regs: Dict[Reg, Set[AbstractValue]],
        *,
        positive: bool,
    ) -> None:
        if not self.options.refine_type_guards and not guards:
            return
        temp_ctx = _IREvalContext(
            scope=ctx.scope,
            scope_context=ctx.scope_context,
            class_definition_env=ctx.class_definition_env,
            env_slots=slots,
            regs=regs,
        )
        for guard in guards:
            if not self.options.refine_type_guards and (
                guard.include_types or guard.exclude_types or guard.require_callable
            ):
                continue
            current = self._read_reg(temp_ctx, guard.var)
            refined = self._apply_guard_fact_values(temp_ctx, current, guard)
            regs[guard.var] = refined
            if guard.var.storage != StorageKind.TEMPORARY and guard.var.name in slots:
                slots[guard.var.name] = set(refined)
        self._refine_state_for_cond_origin(ctx, cond_op, slots, regs, positive=positive)

    def _is_match_exhausted_on_false(
        self,
        ctx: _IREvalContext,
        false_target_blk: Optional[BasicBlock],
        false_guards: Sequence[GuardFact],
        false_regs: Mapping[Reg, Set[AbstractValue]],
    ) -> bool:
        """Return whether a false ``match`` arm eliminated all concrete candidates."""
        if false_target_blk is None or not false_target_blk.label.startswith("match"):
            return False
        for guard in false_guards:
            if not (guard.exclude_types or guard.exclude_none):
                continue
            before = self._read_reg(ctx, guard.var)
            if not before:
                continue
            has_open_abstract = any(
                val == UNKNOWN_VALUE
                or val == BOOL_VALUE
                or (val.kind == STRING_KIND and val.name in {"<joined>", "#int"})
                for val in before
            )
            if has_open_abstract:
                continue
            after = false_regs.get(guard.var, set())
            if not after:
                return True
        return False

    def _apply_ir_decorators(
        self,
        ctx: _IREvalContext,
        *,
        qualname: str,
        short_name: str,
        initial_values: Set[AbstractValue],
        decorator_ops: Sequence[Operand],
        span: SourceSpan,
    ) -> Set[AbstractValue]:
        """Apply lowered decorator operands right-to-left using IR provenance."""
        if not decorator_ops:
            return set(initial_values)

        current_values = set(initial_values)
        ctx.env_slots[short_name] = set(current_values)
        evaluated = [self._read_operand(ctx, op) for op in decorator_ops]
        for dec_op, targets in reversed(list(zip(decorator_ops, evaluated))):
            origin = ctx.reg_origin.get(dec_op) if isinstance(dec_op, Reg) else None
            is_singledispatch = any(
                target.kind == FUNC_KIND and target.name == "functools.singledispatch"
                for target in targets
            )
            if is_singledispatch:
                for value in current_values:
                    if value.kind == FUNC_KIND:
                        self.singledispatch_functions.add(value.name)

            registered_sd = False
            if isinstance(origin, _SingleDispatchRegOrigin):
                for generic_name in origin.generic_names:
                    for callback in current_values:
                        if callback.kind != FUNC_KIND:
                            continue
                        resolved_types = set(
                            origin.dispatch_types
                        ) or self._singledispatch_registration_types(callback.name)
                        self._register_singledispatch_implementation(
                            generic_name, callback.name, resolved_types
                        )
                registered_sd = True
            elif (
                isinstance(origin, _AttrOrigin)
                and origin.generic_names
                and origin.attr == "register"
            ):
                for generic_name in origin.generic_names:
                    for callback in current_values:
                        if callback.kind != FUNC_KIND:
                            continue
                        resolved_types = self._singledispatch_registration_types(callback.name)
                        self._register_singledispatch_implementation(
                            generic_name, callback.name, resolved_types
                        )
                registered_sd = True

            registered_owner = False
            if isinstance(origin, _RegistryBindingOrigin):
                self._assign_reflective_attribute(
                    set(origin.owner_values),
                    set(origin.keys),
                    set(current_values),
                )
                registered_owner = True

            if not targets:
                current_values = set()
                ctx.env_slots[short_name] = set()
                continue

            dec_call = self._call_spec_from_span(
                span,
                is_decorator_call=True,
                arg_values=(set(current_values),),
            )
            decorated_values = self._invoke_targets(
                caller_scope=ctx.scope,
                caller_context=ctx.scope_context,
                target_values=targets or {UNKNOWN_VALUE},
                call_spec=dec_call,
                env=ctx.env_slots,
                callees=ctx.callees,
                input_changed_scope_contexts=ctx.input_changed_scope_contexts,
            )
            if is_singledispatch or registered_sd:
                current_values = set(initial_values)
            elif registered_owner:
                current_values = set(decorated_values or set()) | set(initial_values)
                if not current_values:
                    current_values = {UNKNOWN_VALUE}
            else:
                current_values = set(decorated_values)
            ctx.env_slots[short_name] = set(current_values)
        return set(current_values)

    def _eval_make_func(self, ctx: _IREvalContext, instr: MakeFunc) -> None:
        qualname = instr.scope_qualname
        if qualname not in self.functions:
            self._write_reg(ctx, instr.target, {UNKNOWN_VALUE})
            return

        fn_info = self.functions[qualname]
        short_name = (
            fn_info.lexical.name if fn_info.lexical is not None else qualname.rsplit(".", 1)[-1]
        )
        base_values = {make_func(qualname)}

        if fn_info.is_lambda:
            if self.options.context_sensitive and self.options.context_depth > 0:
                callee_context = self._normalize_context_for_scope(
                    qualname,
                    (
                        (
                            *ctx.scope_context,
                            f"lambda@{ctx.scope.name}:{instr.span.lineno}:{instr.span.col_offset}",
                        )[-self.options.context_depth :]
                    ),
                )
            else:
                callee_context = GLOBAL_CONTEXT
            closure_context = ctx.scope_context if ctx.scope_context[0] == "<decorator>" else None
            if closure_context is not None:
                callee_context = closure_context
            capture_env = (
                ctx.class_definition_env
                if ctx.scope.class_owner is not None and ctx.class_definition_env is not None
                else ctx.env_slots
            )
            if fn_info.closure_vars:
                captured = {
                    name: set(capture_env.get(name, set())) for name in fn_info.closure_vars
                }
                if self._bind_closure_values(
                    qualname,
                    callee_context,
                    captured,
                    closure_origin=(ctx.scope.name, ctx.scope_context),
                ):
                    ctx.input_changed_scope_contexts.add((qualname, callee_context))
            base_values = {make_func(qualname, closure_context)}
        elif ctx.scope.name not in self.modules:
            capture_env = (
                ctx.class_definition_env
                if ctx.scope.class_owner is not None and ctx.class_definition_env is not None
                else ctx.env_slots
            )
            callee_context = self._normalize_context_for_scope(
                qualname,
                (
                    (
                        *ctx.scope_context,
                        f"def@{ctx.scope.name}:{instr.span.lineno}",
                    )[-self.options.context_depth :]
                    if self.options.context_sensitive and self.options.context_depth > 0
                    else GLOBAL_CONTEXT
                ),
            )
            if ctx.scope_context[0] == "<decorator>":
                callee_context = ctx.scope_context
                base_values = {make_func(qualname, callee_context)}
            if fn_info.closure_vars:
                captured = {
                    name: set(capture_env.get(name, set())) for name in fn_info.closure_vars
                }
                if self._bind_closure_values(
                    qualname,
                    callee_context,
                    captured,
                    closure_origin=(ctx.scope.name, ctx.scope_context),
                ):
                    ctx.input_changed_scope_contexts.add((qualname, callee_context))

        final_values = self._apply_ir_decorators(
            ctx,
            qualname=qualname,
            short_name=short_name,
            initial_values=base_values,
            decorator_ops=instr.decorators,
            span=instr.span,
        )
        self._write_reg(ctx, instr.target, final_values)

    def _eval_make_class(self, ctx: _IREvalContext, instr: MakeClass) -> None:
        qualname = instr.scope_qualname
        if qualname not in self.classes:
            self._write_reg(ctx, instr.target, {UNKNOWN_VALUE})
            return

        class_info = self.classes[qualname]
        short_name = (
            class_info.lexical.name
            if class_info.lexical is not None
            else qualname.rsplit(".", 1)[-1]
        )
        self_cls = make_class(qualname)

        resolved_bases: List[Set[AbstractValue]] = []
        for base_op, is_starred in instr.bases:
            b_vals = self._read_operand(ctx, base_op)
            if is_starred:
                b_vals = self._iterable_members(
                    b_vals,
                    scope=ctx.scope,
                    scope_context=ctx.scope_context,
                    env=ctx.env_slots,
                    callees=ctx.callees,
                    input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                    span=instr.span,
                )
            resolved_bases.append({v for v in b_vals if v != self_cls})

        for kw_name, kw_op in instr.keywords:
            kw_vals = self._read_operand(ctx, kw_op)
            if kw_name == "metaclass" and class_info.metaclass is None:
                cls_names = [v.name for v in kw_vals if v.kind == CLASS_KIND]
                if len(cls_names) == 1:
                    class_info.metaclass = cls_names[0]

        self._update_runtime_class_bases(qualname, resolved_bases)

        if ctx.scope.name not in self.modules:
            capture_env = (
                ctx.class_definition_env
                if ctx.scope.class_owner is not None and ctx.class_definition_env is not None
                else ctx.env_slots
            )
            callee_context = self._normalize_context_for_scope(
                qualname,
                (
                    (
                        *ctx.scope_context,
                        f"class@{ctx.scope.name}:{instr.span.lineno}",
                    )[-self.options.context_depth :]
                    if self.options.context_sensitive and self.options.context_depth > 0
                    else GLOBAL_CONTEXT
                ),
            )
            if class_info.closure_vars:
                captured = {
                    name: set(capture_env.get(name, set())) for name in class_info.closure_vars
                }
                if self._bind_closure_values(
                    qualname,
                    callee_context,
                    captured,
                    closure_origin=(ctx.scope.name, ctx.scope_context),
                ):
                    ctx.input_changed_scope_contexts.add((qualname, callee_context))
            if (qualname, callee_context) not in self._analyzed_scope_contexts:
                ctx.input_changed_scope_contexts.add((qualname, callee_context))

        class_call = self._call_spec_from_span(instr.span, callee_name=short_name)
        for base_name in self._class_lookup_order(qualname)[1:]:
            hook_name = f"{base_name}.__init_subclass__"
            if hook_name not in self.scopes and (base_name in self.classes or "." not in base_name):
                continue
            self._invoke_with_implicit_receiver(
                hook_name,
                {self_cls},
                ctx.scope,
                ctx.scope_context,
                class_call,
                ctx.env_slots,
                ctx.callees,
                ctx.input_changed_scope_contexts,
                [],
                {},
            )
            break

        final_values = self._apply_ir_decorators(
            ctx,
            qualname=qualname,
            short_name=short_name,
            initial_values={self_cls},
            decorator_ops=instr.decorators,
            span=instr.span,
        )
        self._write_reg(ctx, instr.target, final_values)

    def _ir_callsite_ordinals(self, graph: IRScopeGraph) -> Dict[int, int]:
        ordinals: Dict[int, int] = {}
        idx = 0
        for blk in graph.blocks:
            for instr in blk.instrs:
                if isinstance(instr, Call) and not instr.is_synthetic and not instr.is_optional:
                    ordinals[id(instr)] = idx
                    idx += 1
        return ordinals

    def _evaluate_ir_graph(
        self,
        scope: ScopeInfo,
        scope_context: ContextKey,
        graph: IRScopeGraph,
        entry_env: Dict[str, Set[AbstractValue]],
        *,
        class_definition_env: Optional[Dict[str, Set[AbstractValue]]] = None,
        collect_all_targets: bool = True,
    ) -> _IRGraphResult:
        """Execute a canonical ``IRScopeGraph`` to a monotone intra-CFG fixpoint."""
        if not graph.blocks:
            return _IRGraphResult(env=copy_env(entry_env), falls_through=True)

        blocks_by_id: Dict[BlockId, BasicBlock] = {blk.block_id: blk for blk in graph.blocks}
        exc_edges_by_protected: Dict[BlockId, List[ExceptionEdge]] = defaultdict(list)
        for edge in graph.exception_edges:
            for pblk in edge.protected_blocks:
                exc_edges_by_protected[pblk].append(edge)

        decorator_operands: FrozenSet[Operand] = frozenset(
            op
            for blk in graph.blocks
            for instr in blk.instrs
            if isinstance(instr, (MakeFunc, MakeClass))
            for op in instr.decorators
        )
        call_ordinals: Mapping[int, int]
        if collect_all_targets and scope.graph is graph:
            by_scope = getattr(self, "_callsite_ordinals_by_scope", None)
            if by_scope is None:
                by_scope = {}
                self._callsite_ordinals_by_scope = by_scope
            cached_ords = by_scope.get(scope.name)
            if cached_ords is None:
                cached_ords = self._ir_callsite_ordinals(graph)
                by_scope[scope.name] = cached_ords
            call_ordinals = cached_ords
        else:
            call_ordinals = self._ir_callsite_ordinals(graph)

        rpo_ranks = _compute_rpo_ranks(graph, exc_edges_by_protected)
        entry_id = graph.blocks[0].block_id

        in_slots: Dict[BlockId, Dict[str, Set[AbstractValue]]] = {entry_id: copy_env(entry_env)}
        in_regs: Dict[BlockId, Dict[Reg, Set[AbstractValue]]] = {entry_id: {}}
        edge_states: Dict[
            Tuple[BlockId, BlockId],
            Tuple[Dict[str, Set[AbstractValue]], Dict[Reg, Set[AbstractValue]]],
        ] = {}
        reached_preds: Dict[BlockId, Set[BlockId]] = defaultdict(set)
        visited_counts: Dict[BlockId, int] = defaultdict(int)
        exit_slots: Dict[str, Set[AbstractValue]] = {}
        terminal_slots: Dict[str, Set[AbstractValue]] = {}

        shared_ctx = _IREvalContext(
            scope=scope,
            scope_context=scope_context,
            class_definition_env=class_definition_env,
            env_slots=copy_env(entry_env),
            regs={},
        )

        worklist: List[Tuple[int, BlockId]] = [(rpo_ranks.get(entry_id, 0), entry_id)]
        queued: Set[BlockId] = {entry_id}

        def push_edge(
            pred_id: BlockId,
            succ_id: BlockId,
            out_slots: Mapping[str, Set[AbstractValue]],
            out_regs: Mapping[Reg, Set[AbstractValue]],
        ) -> None:
            if succ_id not in blocks_by_id:
                return
            edge_states[(pred_id, succ_id)] = (
                {k: set(v) for k, v in out_slots.items() if v},
                {r: set(v) for r, v in out_regs.items() if v},
            )
            pred_added = pred_id not in reached_preds[succ_id]
            reached_preds[succ_id].add(pred_id)
            if succ_id not in in_slots:
                in_slots[succ_id] = {k: set(v) for k, v in out_slots.items() if v}
                in_regs[succ_id] = {r: set(v) for r, v in out_regs.items() if v}
                changed = True
            else:
                changed = _merge_slot_maps(in_slots[succ_id], out_slots)
                newly_added_regs = [r for r in out_regs if r not in in_regs[succ_id]]
                changed = _merge_reg_maps(in_regs[succ_id], out_regs) or changed
                for new_reg in newly_added_regs:
                    if new_reg.storage != StorageKind.TEMPORARY and (
                        new_reg.storage != StorageKind.LOCAL_SSA or new_reg.version == 0
                    ):
                        for prev_pred in reached_preds[succ_id]:
                            if prev_pred == pred_id:
                                continue
                            prev_state = edge_states.get((prev_pred, succ_id))
                            if prev_state is not None and new_reg not in prev_state[1]:
                                prev_vals = prev_state[0].get(new_reg.name)
                                if prev_vals:
                                    in_regs[succ_id][new_reg].update(prev_vals)
                # Keep un-narrowed slots visible if another edge did not narrow a shared reg.
                for shared_reg in list(in_regs[succ_id].keys()):
                    if (
                        shared_reg not in out_regs
                        and shared_reg.storage != StorageKind.TEMPORARY
                        and (shared_reg.storage != StorageKind.LOCAL_SSA or shared_reg.version == 0)
                        and shared_reg.name in out_slots
                    ):
                        before_len = len(in_regs[succ_id][shared_reg])
                        in_regs[succ_id][shared_reg].update(out_slots[shared_reg.name])
                        if len(in_regs[succ_id][shared_reg]) != before_len:
                            changed = True
            if (changed or pred_added or visited_counts[succ_id] == 0) and succ_id not in queued:
                if visited_counts[succ_id] < _MAX_BLOCK_VISITS:
                    queued.add(succ_id)
                    heapq.heappush(worklist, (rpo_ranks.get(succ_id, 0), succ_id))

        while worklist:
            _, blk_id = heapq.heappop(worklist)
            queued.discard(blk_id)
            visited_counts[blk_id] += 1
            blk = blocks_by_id[blk_id]

            shared_ctx.env_slots = copy_env(in_slots.get(blk_id, {}))
            shared_ctx.regs = {reg: set(vals) for reg, vals in in_regs.get(blk_id, {}).items()}

            preds = reached_preds.get(blk_id, ())
            for instr in blk.instrs:
                if isinstance(instr, Phi):
                    phi_vals: Set[AbstractValue] = set()
                    for pred_id, in_op in instr.incoming:
                        if preds and pred_id not in preds:
                            continue
                        edge_state = edge_states.get((pred_id, blk_id))
                        if edge_state is not None:
                            p_slots, p_regs = edge_state
                            temp_ctx = _IREvalContext(
                                scope=scope,
                                scope_context=scope_context,
                                class_definition_env=class_definition_env,
                                env_slots=p_slots,
                                regs=p_regs,
                            )
                            phi_vals.update(self._read_operand(temp_ctx, in_op))
                        else:
                            phi_vals.update(self._read_operand(shared_ctx, in_op))
                        is_c, cval = self._operand_const(shared_ctx, in_op)
                        self._merge_reg_const(shared_ctx.reg_const, instr.target, is_c, cval)
                        self._merge_reg_truth(
                            shared_ctx.reg_truth,
                            instr.target,
                            self._operand_truth(shared_ctx, in_op),
                        )
                    self._write_reg(shared_ctx, instr.target, phi_vals)
                elif isinstance(instr, MakeFunc):
                    self._eval_make_func(shared_ctx, instr)
                elif isinstance(instr, MakeClass):
                    self._eval_make_class(shared_ctx, instr)
                else:
                    self._eval_ir_instr(
                        shared_ctx,
                        instr,
                        decorator_operands=decorator_operands,
                        call_ordinals=call_ordinals,
                    )

            for exc_edge in exc_edges_by_protected.get(blk_id, ()):
                exc_slots = copy_env(shared_ctx.env_slots)
                exc_regs = {r: set(v) for r, v in shared_ctx.regs.items()}
                exc_vals: Set[AbstractValue] = set()
                for exc_op in exc_edge.exc_types:
                    for type_val in self._read_operand(shared_ctx, exc_op):
                        if type_val.kind == CLASS_KIND:
                            exc_vals.add(make_instance(type_val.name))
                term = blk.terminator
                if isinstance(term, Raise) and term.exc is not None:
                    exc_vals.update(self._read_operand(shared_ctx, term.exc))
                if not exc_vals:
                    exc_vals.add(UNKNOWN_VALUE)
                caught_reg = Reg(CAUGHT_EXC_VAR, version=None, storage=StorageKind.TEMPORARY)
                exc_regs[caught_reg] = exc_vals
                push_edge(blk_id, exc_edge.handler_block, exc_slots, exc_regs)

            term = blk.terminator
            if term is None or isinstance(term, Exit):
                shared_ctx.falls_through = True
                _merge_slot_maps(exit_slots, shared_ctx.env_slots)
                continue

            if isinstance(term, Jump):
                push_edge(blk_id, term.target, shared_ctx.env_slots, shared_ctx.regs)
                continue

            if isinstance(term, Branch):
                if term.is_nondet:
                    push_edge(blk_id, term.true_target, shared_ctx.env_slots, shared_ctx.regs)
                    push_edge(blk_id, term.false_target, shared_ctx.env_slots, shared_ctx.regs)
                    continue

                cond_vals = self._read_operand(shared_ctx, term.cond)
                cond_origin = (
                    shared_ctx.reg_origin.get(term.cond) if isinstance(term.cond, Reg) else None
                )
                if not isinstance(
                    cond_origin,
                    (_TypeCheckOrigin, _CallableCheckOrigin, _HasAttrOrigin, _IsNoneOrigin),
                ):
                    self._eval_truth_test_values(shared_ctx, cond_vals, term.span)

                truth = self._operand_truth(shared_ctx, term.cond)

                if truth is not False:
                    true_slots = copy_env(shared_ctx.env_slots)
                    true_regs = {r: set(v) for r, v in shared_ctx.regs.items()}
                    self._apply_branch_edge_guards(
                        shared_ctx,
                        term.cond,
                        term.true_guards,
                        true_slots,
                        true_regs,
                        positive=True,
                    )
                    push_edge(blk_id, term.true_target, true_slots, true_regs)

                if truth is not True:
                    false_slots = copy_env(shared_ctx.env_slots)
                    false_regs = {r: set(v) for r, v in shared_ctx.regs.items()}
                    self._apply_branch_edge_guards(
                        shared_ctx,
                        term.cond,
                        term.false_guards,
                        false_slots,
                        false_regs,
                        positive=False,
                    )
                    false_blk = blocks_by_id.get(term.false_target)
                    if not self._is_match_exhausted_on_false(
                        shared_ctx, false_blk, term.false_guards, false_regs
                    ):
                        push_edge(blk_id, term.false_target, false_slots, false_regs)
                continue

            if isinstance(term, Return):
                if term.value is not None:
                    shared_ctx.returns.update(self._read_operand(shared_ctx, term.value))
                _merge_slot_maps(terminal_slots, shared_ctx.env_slots)
                continue

            if isinstance(term, Raise):
                if term.exc is not None:
                    self._read_operand(shared_ctx, term.exc)
                if term.cause is not None:
                    self._read_operand(shared_ctx, term.cause)
                _merge_slot_maps(terminal_slots, shared_ctx.env_slots)
                continue

        if exit_slots:
            final_env = exit_slots
        elif terminal_slots:
            final_env = terminal_slots
        else:
            final_env = shared_ctx.env_slots
        _merge_slot_maps(final_env, shared_ctx.local_slot_writes)

        return _IRGraphResult(
            env=final_env,
            returns=shared_ctx.returns,
            callees=shared_ctx.callees,
            input_changed_scope_contexts=shared_ctx.input_changed_scope_contexts,
            changed_instance_fields=shared_ctx.changed_instance_fields,
            changed_class_fields=shared_ctx.changed_class_fields,
            global_writes=shared_ctx.global_writes,
            nonlocal_writes=shared_ctx.nonlocal_writes,
            falls_through=shared_ctx.falls_through,
        )

    def _evaluate_ir_scope(
        self,
        scope: ScopeInfo,
        scope_context: ContextKey,
        entry_env: Dict[str, Set[AbstractValue]],
        *,
        class_definition_env: Optional[Dict[str, Set[AbstractValue]]] = None,
    ) -> _IRGraphResult:
        """Materialize ``scope.graph`` lazily if needed and interpret its IR CFG."""
        graph = self._materialize_ir_scope(scope)
        return self._evaluate_ir_graph(
            scope,
            scope_context,
            graph,
            entry_env,
            class_definition_env=class_definition_env,
            collect_all_targets=True,
        )
