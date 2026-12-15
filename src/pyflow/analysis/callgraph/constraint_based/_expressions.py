"""Canonical IR expression and operation evaluation for constraint call analysis."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from pyflow.ir.canonical.frame_slots import CAUGHT_EXC_VAR, NONE_LITERAL_VAR
from pyflow.ir.canonical.graph import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    Annotate,
    AssignConst,
    Await,
    BinaryOp,
    BinaryOpKind,
    Call,
    CompareOp,
    CompareOpKind,
    ConstOperand,
    ContainerKind,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    DeleteVar,
    FormatString,
    GuardFact,
    GuardNarrow,
    IRInstr,
    ImportModule,
    LoadAttr,
    LoadSubscr,
    Operand,
    Reg,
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

from .model import (
    AbstractValue,
    BOOL_VALUE,
    CLASS_KIND,
    CONTAINER_KIND,
    COROUTINE_KIND,
    CallSpec,
    ContextKey,
    FUNC_KIND,
    GENERATOR_KIND,
    INSTANCE_KIND,
    NONE_VALUE,
    STRING_KIND,
    ScopeInfo,
    UNKNOWN_VALUE,
    make_bound_method,
    make_func,
    make_string,
)

_WIDENED = object()
_TRUTH_UNSET = object()
_TRUTH_WIDENED = object()

_COMPARE_OPERATIONS: Mapping[CompareOpKind, Any] = {
    CompareOpKind.EQ: operator.eq,
    CompareOpKind.NE: operator.ne,
    CompareOpKind.LT: operator.lt,
    CompareOpKind.LE: operator.le,
    CompareOpKind.GT: operator.gt,
    CompareOpKind.GE: operator.ge,
    CompareOpKind.IS: operator.is_,
    CompareOpKind.IS_NOT: operator.is_not,
    CompareOpKind.IN: lambda left, right: operator.contains(right, left),
    CompareOpKind.NOT_IN: lambda left, right: not operator.contains(right, left),
}

_COMPARE_DUNDER_METHODS: Mapping[CompareOpKind, Tuple[str, str]] = {
    CompareOpKind.EQ: ("__eq__", "__eq__"),
    CompareOpKind.NE: ("__ne__", "__ne__"),
    CompareOpKind.LT: ("__lt__", "__gt__"),
    CompareOpKind.LE: ("__le__", "__ge__"),
    CompareOpKind.GT: ("__gt__", "__lt__"),
    CompareOpKind.GE: ("__ge__", "__le__"),
}


@dataclass(frozen=True)
class _AttrOrigin:
    base: Operand
    attr: str
    base_vals: FrozenSet[AbstractValue]
    root_name: Optional[str]
    generic_names: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class _SubscrOrigin:
    base: Operand
    index: Operand
    root_name: Optional[str]


@dataclass(frozen=True)
class _NotOrigin:
    inner: Operand


@dataclass(frozen=True)
class _TypeCheckOrigin:
    subject: Operand
    type_values: FrozenSet[AbstractValue]
    type_text: Optional[str] = None


@dataclass(frozen=True)
class _HasAttrOrigin:
    subject: Operand
    attr_names: FrozenSet[str]


@dataclass(frozen=True)
class _CallableCheckOrigin:
    subject: Operand


@dataclass(frozen=True)
class _TypeGuardOrigin:
    subject: Operand
    type_values: FrozenSet[AbstractValue]


@dataclass(frozen=True)
class _IsNoneOrigin:
    subject: Operand
    is_none: bool


@dataclass(frozen=True)
class _SingleDispatchRegOrigin:
    generic_names: FrozenSet[str]
    dispatch_types: FrozenSet[AbstractValue]


@dataclass(frozen=True)
class _RegistryBindingOrigin:
    owner_values: FrozenSet[AbstractValue]
    keys: FrozenSet[str]


@dataclass
class _IREvalContext:
    """Mutable per-run execution state threaded across canonical CFG blocks."""

    scope: ScopeInfo
    scope_context: ContextKey
    class_definition_env: Optional[Dict[str, Set[AbstractValue]]]
    env_slots: Dict[str, Set[AbstractValue]]
    regs: Dict[Reg, Set[AbstractValue]]
    reg_const: Dict[Reg, Tuple[bool, Any]] = field(default_factory=dict)
    reg_truth: Dict[Reg, Any] = field(default_factory=dict)
    reg_slice: Dict[Reg, Tuple[Optional[int], Optional[int], Optional[int]]] = field(
        default_factory=dict
    )
    reg_origin: Dict[Reg, Any] = field(default_factory=dict)
    reg_expr_text: Dict[Reg, str] = field(default_factory=dict)
    returns: Set[AbstractValue] = field(default_factory=set)
    callees: Set[str] = field(default_factory=set)
    input_changed_scope_contexts: Set[Tuple[str, ContextKey]] = field(default_factory=set)
    changed_instance_fields: Set[Tuple[str, str]] = field(default_factory=set)
    changed_class_fields: Set[Tuple[str, str]] = field(default_factory=set)
    global_writes: Dict[str, Set[AbstractValue]] = field(default_factory=dict)
    nonlocal_writes: Dict[str, Set[AbstractValue]] = field(default_factory=dict)
    local_slot_writes: Dict[str, Set[AbstractValue]] = field(default_factory=dict)
    falls_through: bool = False
    seen_iter_values: Set[AbstractValue] = field(default_factory=set)


class _ExpressionAnalysisMixin:
    """Evaluates canonical IR operands and value-producing instructions."""

    @staticmethod
    def _const_to_abstract(value: Any) -> Set[AbstractValue]:
        if isinstance(value, bool):
            return {BOOL_VALUE}
        if isinstance(value, str):
            return {make_string(value)}
        if isinstance(value, int):
            return {make_string(f"#{value}")}
        if value is None:
            return {NONE_VALUE}
        return {UNKNOWN_VALUE}

    @staticmethod
    def _call_spec_from_span(span: Optional[SourceSpan], **kwargs) -> CallSpec:
        if span is None:
            return CallSpec(**kwargs)
        return CallSpec(
            lineno=span.lineno,
            col_offset=span.col_offset,
            end_lineno=span.end_lineno,
            end_col_offset=span.end_col_offset,
            **kwargs,
        )

    @staticmethod
    def _root_var_name(ctx: _IREvalContext, operand: Operand) -> Optional[str]:
        if not isinstance(operand, Reg):
            return None
        if operand.storage != StorageKind.TEMPORARY:
            return operand.name
        origin = ctx.reg_origin.get(operand)
        if isinstance(origin, _AttrOrigin):
            return origin.root_name
        if isinstance(origin, _SubscrOrigin):
            return origin.root_name
        return None

    def _read_reg(self, ctx: _IREvalContext, reg: Reg) -> Set[AbstractValue]:
        if reg.name == CAUGHT_EXC_VAR:
            return set(ctx.regs.get(reg) or {UNKNOWN_VALUE})
        if reg.name == NONE_LITERAL_VAR and reg not in ctx.regs:
            return {NONE_VALUE}
        if reg.storage == StorageKind.TEMPORARY:
            return set(ctx.regs.get(reg, ()))
        if reg.storage == StorageKind.LOCAL_SSA:
            if reg in ctx.regs:
                return set(ctx.regs[reg])
            if reg.version == 0:
                if reg.name in ctx.env_slots:
                    return set(ctx.env_slots[reg.name])
                return set(self._lookup_name(ctx.scope.module, reg.name, ctx.env_slots))
            return set()
        if reg in ctx.regs:
            return set(ctx.regs[reg])
        if reg.storage == StorageKind.PARAM:
            return set(self._lookup_name(ctx.scope.module, reg.name, ctx.env_slots))
        if (
            reg.storage == StorageKind.CLASS_SLOT
            and reg.name not in ctx.env_slots
            and ctx.class_definition_env is not None
            and reg.name in ctx.class_definition_env
        ):
            return set(ctx.class_definition_env[reg.name])
        return set(self._lookup_name(ctx.scope.module, reg.name, ctx.env_slots))

    def _read_operand(self, ctx: _IREvalContext, operand: Operand) -> Set[AbstractValue]:
        if isinstance(operand, ConstOperand):
            return self._const_to_abstract(operand.value)
        if isinstance(operand, Reg):
            return self._read_reg(ctx, operand)
        return set()

    def _operand_const(self, ctx: _IREvalContext, operand: Operand) -> Tuple[bool, Any]:
        if isinstance(operand, ConstOperand):
            return True, operand.value
        if isinstance(operand, Reg):
            entry = ctx.reg_const.get(operand)
            if entry is not None and entry[0]:
                return entry
        return False, None

    def _merge_reg_const(
        self, reg_const: Dict[Reg, Tuple[bool, Any]], target: Reg, is_const: bool, value: Any
    ) -> None:
        if not is_const:
            reg_const[target] = (False, None)
            return
        existing = reg_const.get(target)
        if existing is None:
            reg_const[target] = (True, value)
            return
        if not existing[0]:
            return
        if type(existing[1]) is not type(value) or existing[1] != value:
            reg_const[target] = (False, None)

    def _operand_truth(self, ctx: _IREvalContext, operand: Operand) -> Optional[bool]:
        if isinstance(operand, ConstOperand):
            return bool(operand.value)
        if isinstance(operand, Reg):
            truth = ctx.reg_truth.get(operand, _TRUTH_UNSET)
            if truth is True or truth is False:
                return truth
        return None

    def _merge_reg_truth(
        self, reg_truth: Dict[Reg, Any], target: Reg, truth: Optional[bool]
    ) -> None:
        if truth is None:
            reg_truth[target] = _TRUTH_WIDENED
            return
        existing = reg_truth.get(target, _TRUTH_UNSET)
        if existing is _TRUTH_UNSET:
            reg_truth[target] = truth
        elif existing is not _TRUTH_WIDENED and existing is not truth:
            reg_truth[target] = _TRUTH_WIDENED

    def _operand_expr_text(self, ctx: _IREvalContext, operand: Operand) -> Optional[str]:
        if isinstance(operand, ConstOperand):
            return repr(operand.value)
        if isinstance(operand, Reg):
            if operand in ctx.reg_expr_text:
                return ctx.reg_expr_text[operand]
            if operand.storage != StorageKind.TEMPORARY:
                return operand.name
        return None

    def _write_reg(
        self,
        ctx: _IREvalContext,
        target: Optional[Reg],
        values: Set[AbstractValue],
        *,
        update_slot: bool = True,
    ) -> None:
        if target is None:
            return
        stored = set(values)
        if not update_slot or target.storage == StorageKind.TEMPORARY:
            ctx.regs[target] = stored
            return
        name = target.name
        if target.storage == StorageKind.GLOBAL_SLOT:
            ctx.regs.pop(target, None)
            ctx.env_slots[name] = set(stored)
            if stored:
                self._merge_value_set(
                    ctx.global_writes.setdefault(name, set()),
                    set(stored),
                    preserve_callables=True,
                )
            return
        if target.storage == StorageKind.CELL_SLOT:
            ctx.regs.pop(target, None)
            ctx.env_slots[name] = set(stored)
            if name in ctx.scope.nonlocal_names:
                if stored:
                    self._merge_value_set(
                        ctx.nonlocal_writes.setdefault(name, set()),
                        set(stored),
                        preserve_callables=True,
                    )
                    self._propagate_nonlocal_write(name, set(stored))
            else:
                self._merge_value_set(
                    ctx.local_slot_writes.setdefault(name, set()),
                    set(stored),
                    preserve_callables=True,
                )
            return
        if target.storage == StorageKind.CLASS_SLOT:
            ctx.regs.pop(target, None)
            ctx.env_slots[name] = set(stored)
            self._merge_value_set(
                ctx.local_slot_writes.setdefault(name, set()),
                set(stored),
                preserve_callables=True,
            )
            return
        ctx.regs[target] = stored
        ctx.env_slots[name] = set(stored)
        self._merge_value_set(
            ctx.local_slot_writes.setdefault(name, set()),
            set(stored),
            preserve_callables=True,
        )

    def _apply_guard_fact_values(
        self,
        ctx: _IREvalContext,
        current: Set[AbstractValue],
        guard: GuardFact,
    ) -> Set[AbstractValue]:
        refined = set(current)
        if guard.exclude_none:
            refined = self._refine_values_with_type_filter(refined, {NONE_VALUE}, False)
        if guard.require_callable:
            refined = {
                value
                for value in refined
                if self._is_callable_value(value) or value.kind == UNKNOWN_VALUE.kind
            }
        if guard.include_types:
            type_values: Set[AbstractValue] = set()
            for type_reg in guard.include_types:
                type_values.update(self._read_reg(ctx, type_reg))
            if type_values:
                refined = self._refine_values_with_type_filter(refined, type_values, True)
        if guard.exclude_types:
            excl_values: Set[AbstractValue] = set()
            for type_reg in guard.exclude_types:
                excl_values.update(self._read_reg(ctx, type_reg))
            if excl_values:
                refined = self._refine_values_with_type_filter(refined, excl_values, False)
        return refined

    def _iterable_members(
        self,
        values,
        scope: ScopeInfo | None = None,
        scope_context: ContextKey | None = None,
        env: Dict[str, Set[AbstractValue]] | None = None,
        callees: Set[str] | None = None,
        input_changed_scope_contexts: Set[Tuple[str, ContextKey]] | None = None,
        *,
        span: Optional[SourceSpan] = None,
        _seen: Optional[Set[AbstractValue]] = None,
    ) -> Set[AbstractValue]:
        """Expand containers, generators, and custom ``__iter__``/``__next__`` iterables."""
        seen = _seen if _seen is not None else set()
        out: Set[AbstractValue] = set()
        for value in values:
            if value.kind == CONTAINER_KIND:
                self._register_container_dependency(value.name, "*")
                out.update(self.container_elements.get(value.name, set()))
            elif (
                value.kind == GENERATOR_KIND
                and scope is not None
                and scope_context is not None
                and env is not None
                and input_changed_scope_contexts is not None
            ):
                out.update(
                    self._materialize_suspended_values(
                        {value},
                        expected_kind=GENERATOR_KIND,
                        caller_scope=scope,
                        caller_context=scope_context,
                        env=env,
                        input_changed_scope_contexts=input_changed_scope_contexts,
                    )
                )
            elif (
                value.kind == INSTANCE_KIND
                and value not in seen
                and scope is not None
                and scope_context is not None
                and env is not None
                and callees is not None
                and input_changed_scope_contexts is not None
            ):
                seen.add(value)
                iter_targets = self._resolve_attribute({value}, "__iter__")
                if not iter_targets:
                    direct_next = self._resolve_attribute({value}, "__next__")
                    if direct_next:
                        out.update(
                            self._invoke_targets(
                                caller_scope=scope,
                                caller_context=scope_context,
                                target_values=direct_next,
                                call_spec=self._call_spec_from_span(span),
                                env=env,
                                callees=callees,
                                input_changed_scope_contexts=input_changed_scope_contexts,
                            )
                        )
                    else:
                        out.add(value)
                    continue
                iterated_values = self._invoke_targets(
                    caller_scope=scope,
                    caller_context=scope_context,
                    target_values=iter_targets,
                    call_spec=self._call_spec_from_span(span),
                    env=env,
                    callees=callees,
                    input_changed_scope_contexts=input_changed_scope_contexts,
                )
                extra_iterables: Set[AbstractValue] = set()
                for iv in iterated_values:
                    if iv.kind in {CONTAINER_KIND, GENERATOR_KIND}:
                        extra_iterables.add(iv)
                if extra_iterables:
                    out.update(
                        self._iterable_members(
                            extra_iterables,
                            scope=scope,
                            scope_context=scope_context,
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                            span=span,
                            _seen=seen,
                        )
                    )
                next_targets = self._resolve_attribute(iterated_values, "__next__")
                if next_targets:
                    out.update(
                        self._invoke_targets(
                            caller_scope=scope,
                            caller_context=scope_context,
                            target_values=next_targets,
                            call_spec=self._call_spec_from_span(span),
                            env=env,
                            callees=callees,
                            input_changed_scope_contexts=input_changed_scope_contexts,
                        )
                    )
            else:
                out.add(value)
        return out

    def _string_constants(self, values) -> Set[str]:
        """Extract concrete string-like keys from abstract value sets."""
        return {value.name for value in values if value.kind == STRING_KIND and value.name}

    def _resolve_index_keys_for_values(
        self,
        ctx: _IREvalContext,
        base_values: Set[AbstractValue],
        index_op: Operand,
        index_values: Set[AbstractValue],
    ) -> Tuple[Set[str], Dict[str, Set[str]]]:
        """Resolve static string/index keys plus per-container negative-index keys."""
        keys = self._string_constants(index_values)
        neg_ints: Set[int] = set()
        is_c, cval = self._operand_const(ctx, index_op)
        if is_c and isinstance(cval, int) and not isinstance(cval, bool):
            keys.add(f"#{cval}")
            if cval < 0:
                neg_ints.add(cval)
        for key in list(keys):
            if key.startswith("#-") and key[2:].isdigit():
                neg_ints.add(-int(key[2:]))
        per_container_keys: Dict[str, Set[str]] = {}
        if neg_ints:
            for base_val in base_values:
                if base_val.kind != CONTAINER_KIND:
                    continue
                lengths = self.container_lengths.get(base_val.name, ())
                if not lengths:
                    continue
                extra: Set[str] = set()
                for length in lengths:
                    for neg in neg_ints:
                        idx = length + neg
                        if idx >= 0:
                            extra.add(f"#{idx}")
                if extra:
                    per_container_keys[base_val.name] = keys | extra
        return keys, per_container_keys

    def _combine_string_values(
        self, left: Set[AbstractValue], right: Set[AbstractValue]
    ) -> Set[AbstractValue]:
        """Build concrete string abstractions when both operands are string-like."""
        left_strings = self._string_constants(left)
        right_strings = self._string_constants(right)
        if not left_strings or not right_strings:
            return set()
        if any(value.startswith("#") for value in (*left_strings, *right_strings)):
            # Integer literals use ``#n`` tokens in the lightweight domain.
            return {make_string("#int")}
        combination_cap = max(1, int(self.options.max_values_per_binding))
        if len(left_strings) * len(right_strings) > combination_cap:
            return {UNKNOWN_VALUE}
        result: Set[AbstractValue] = set()
        max_length = max(1, int(self.options.max_concrete_string_length))
        for lhs in left_strings:
            for rhs in right_strings:
                combined = f"{lhs}{rhs}"
                if not self.options.strict_precision_mode and len(combined) > max_length:
                    result.add(UNKNOWN_VALUE)
                else:
                    result.add(make_string(combined))
        return result

    def _eval_truth_test_values(
        self,
        ctx: _IREvalContext,
        values: Set[AbstractValue],
        span: Optional[SourceSpan] = None,
    ) -> None:
        """Record Python's implicit ``__bool__``/``__len__`` protocol calls."""
        for value in values:
            truth_targets = self._resolve_attribute({value}, "__bool__")
            if not truth_targets:
                truth_targets = self._resolve_attribute({value}, "__len__")
            if not truth_targets:
                continue
            self._invoke_targets(
                caller_scope=ctx.scope,
                caller_context=ctx.scope_context,
                target_values=truth_targets,
                call_spec=self._call_spec_from_span(span, callee_name="bool"),
                env=ctx.env_slots,
                callees=ctx.callees,
                input_changed_scope_contexts=ctx.input_changed_scope_contexts,
            )

    def _eval_operator_protocol_values(
        self,
        ctx: _IREvalContext,
        receiver_values: Set[AbstractValue],
        method_name: str,
        arg_value_sets: Tuple[Set[AbstractValue], ...],
        span: Optional[SourceSpan] = None,
    ) -> Set[AbstractValue]:
        targets = self._resolve_attribute(receiver_values, method_name)
        if not targets:
            return set()
        return self._invoke_targets(
            caller_scope=ctx.scope,
            caller_context=ctx.scope_context,
            target_values=targets,
            call_spec=self._call_spec_from_span(
                span,
                callee_name=method_name,
                arg_values=arg_value_sets,
            ),
            env=ctx.env_slots,
            callees=ctx.callees,
            input_changed_scope_contexts=ctx.input_changed_scope_contexts,
        )

    def _eval_load_attr(self, ctx: _IREvalContext, instr: LoadAttr) -> None:
        base_values = self._read_operand(ctx, instr.base)
        resolved = self._resolve_attribute(base_values, instr.attr)
        has_instance = False
        all_instances = True
        for value in base_values:
            if value.kind == INSTANCE_KIND:
                has_instance = True
            else:
                all_instances = False
        if has_instance:
            instance_values = (
                base_values
                if all_instances
                else {value for value in base_values if value.kind == INSTANCE_KIND}
            )
            hook_names: Tuple[str, ...] = (
                ("__getattribute__", "__getattr__")
                if (not resolved or self._attribute_maybe_missing(instance_values, instr.attr))
                else ("__getattribute__",)
            )
            for hook_name in hook_names:
                hook_targets = self._resolve_attr_hook(instance_values, hook_name)
                if not hook_targets:
                    continue
                resolved.update(
                    self._invoke_targets(
                        caller_scope=ctx.scope,
                        caller_context=ctx.scope_context,
                        target_values=hook_targets,
                        call_spec=self._call_spec_from_span(
                            instr.span,
                            arg_values=({make_string(instr.attr)},),
                            attr_receiver_root=self._root_var_name(ctx, instr.base),
                        ),
                        env=ctx.env_slots,
                        callees=ctx.callees,
                        input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                    )
                )
        if (
            isinstance(instr.base, Reg)
            and instr.base.storage != StorageKind.TEMPORARY
            and instr.base.name == ctx.scope.method_self_param
        ):
            owner_class = self._owner_class_for_scope(ctx.scope.name)
            if owner_class:
                owner_info = self.classes.get(owner_class)
                owner_method = owner_info.methods.get(instr.attr) if owner_info else None
                if owner_method:
                    for base_value in base_values:
                        if base_value.kind == INSTANCE_KIND:
                            resolved.add(make_bound_method(owner_method, base_value.name))

        generic_names = frozenset(
            v.name
            for v in base_values
            if v.kind == FUNC_KIND and v.name in self.singledispatch_functions
        )
        ctx.reg_origin[instr.target] = _AttrOrigin(
            base=instr.base,
            attr=instr.attr,
            base_vals=frozenset(base_values),
            root_name=self._root_var_name(ctx, instr.base),
            generic_names=generic_names,
        )
        base_text = self._operand_expr_text(ctx, instr.base)
        if base_text:
            ctx.reg_expr_text[instr.target] = f"{base_text}.{instr.attr}"
        self._write_reg(ctx, instr.target, resolved)

    def _eval_load_subscr(self, ctx: _IREvalContext, instr: LoadSubscr) -> None:
        base_values = self._read_operand(ctx, instr.base)
        slice_spec = ctx.reg_slice.get(instr.index) if isinstance(instr.index, Reg) else None
        slice_values = self._read_operand(ctx, instr.index) if slice_spec is None else set()
        keys, per_container_keys = self._resolve_index_keys_for_values(
            ctx, base_values, instr.index, slice_values
        )
        out: Set[AbstractValue] = set()
        for base_value in base_values:
            if base_value.kind != CONTAINER_KIND:
                for key_name in keys:
                    out.update(self._resolve_attribute({base_value}, key_name))
                continue
            eff_keys = per_container_keys.get(base_value.name, keys)
            if slice_spec is None and eff_keys:
                for key_name in eff_keys:
                    self._register_container_dependency(base_value.name, key_name)
            else:
                self._register_container_dependency(base_value.name, "*")
            key_map = self.container_key_values.get(base_value.name, {})
            if slice_spec is not None:
                indexed_pairs: List[Tuple[int, str]] = []
                for key in key_map:
                    if not (key.startswith("#") and key[1:].isdigit()):
                        continue
                    indexed_pairs.append((int(key[1:]), key))
                indexed_pairs.sort(key=lambda pair: pair[0])
                index_values = [set(key_map[key]) for _idx, key in indexed_pairs]
                start, stop, step = slice_spec
                if step == 0:
                    step = None
                sliced_values = index_values[slice(start, stop, step)]
                slice_container = self._new_container(
                    "slice", ctx.scope, ctx.scope_context, instr.span
                )
                slice_elements = self.container_elements[slice_container.name]
                slice_key_map = self.container_key_values[slice_container.name]
                for idx, vals in enumerate(sliced_values):
                    if self._merge_value_set(slice_elements, vals, preserve_callables=True):
                        self._note_container_state_changed(slice_container.name, "*")
                    key_name = f"#{idx}"
                    if self._merge_value_set(
                        slice_key_map[key_name], vals, preserve_callables=True
                    ):
                        self._note_container_state_changed(slice_container.name, key_name)
                if sliced_values:
                    self._record_container_length(slice_container.name, len(sliced_values))
                dynamic_int_values = key_map.get("#int")
                if dynamic_int_values:
                    if self._merge_value_set(
                        slice_elements, dynamic_int_values, preserve_callables=True
                    ):
                        self._note_container_state_changed(slice_container.name, "*")
                if not sliced_values:
                    if self._merge_value_set(
                        slice_elements,
                        self.container_elements.get(base_value.name, set()),
                        preserve_callables=True,
                    ):
                        self._note_container_state_changed(slice_container.name, "*")
                out.add(slice_container)
                continue
            if eff_keys:
                matched: Set[AbstractValue] = set()
                for key_name in eff_keys:
                    matched.update(key_map.get(key_name, set()))
                if matched:
                    out.update(matched)
                    continue
                self._register_container_dependency(base_value.name, "*")
            out.update(self.container_elements.get(base_value.name, set()))

        base_text = self._operand_expr_text(ctx, instr.base)
        idx_text = self._operand_expr_text(ctx, instr.index)
        if base_text and idx_text:
            ctx.reg_expr_text[instr.target] = f"{base_text}[{idx_text}]"
        ctx.reg_origin[instr.target] = _SubscrOrigin(
            base=instr.base,
            index=instr.index,
            root_name=self._root_var_name(ctx, instr.base),
        )
        self._write_reg(ctx, instr.target, out)

    def _eval_call_instr(
        self,
        ctx: _IREvalContext,
        instr: Call,
        *,
        decorator_operands: FrozenSet[Operand],
        call_ordinals: Mapping[int, int],
    ) -> None:
        callee_origin = ctx.reg_origin.get(instr.callee) if isinstance(instr.callee, Reg) else None
        pos_evals = [self._read_operand(ctx, arg_op) for arg_op, _ in instr.pos_args]

        if isinstance(callee_origin, _SingleDispatchRegOrigin) and pos_evals:
            for generic_name in callee_origin.generic_names:
                for callback in pos_evals[0]:
                    if callback.kind != FUNC_KIND:
                        continue
                    resolved_types = set(
                        callee_origin.dispatch_types
                    ) or self._singledispatch_registration_types(callback.name)
                    self._register_singledispatch_implementation(
                        generic_name, callback.name, resolved_types
                    )
            self._write_reg(ctx, instr.target, pos_evals[0])
            return

        if isinstance(callee_origin, _RegistryBindingOrigin) and pos_evals:
            self._assign_reflective_attribute(
                set(callee_origin.owner_values),
                set(callee_origin.keys),
                pos_evals[0],
            )
            self._write_reg(ctx, instr.target, pos_evals[0])
            return

        # Extract positional/starred and keyword/unpacked arguments uniformly.
        arg_values: List[Set[AbstractValue]] = []
        star_arg_values: List[Set[AbstractValue]] = []
        for (arg_op, is_starred), evaluated in zip(instr.pos_args, pos_evals):
            if is_starred:
                expanded = self._iterable_members(
                    evaluated,
                    scope=ctx.scope,
                    scope_context=ctx.scope_context,
                    env=ctx.env_slots,
                    callees=ctx.callees,
                    input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                    span=instr.span,
                )
                star_arg_values.append(expanded or {UNKNOWN_VALUE})
            else:
                arg_values.append(evaluated)

        kwarg_values: Dict[str, Set[AbstractValue]] = {}
        dynamic_kwarg_values: Set[AbstractValue] = set()
        for kw_name, kw_op in instr.kw_args:
            vals = self._read_operand(ctx, kw_op)
            if kw_name is not None:
                kwarg_values.setdefault(kw_name, set()).update(vals)
                continue
            if not vals:
                dynamic_kwarg_values.add(UNKNOWN_VALUE)
                continue
            for unpacked in vals:
                if unpacked.kind == CONTAINER_KIND:
                    self._register_container_read(unpacked.name)
                    key_map = self.container_key_values.get(unpacked.name, {})
                    if key_map:
                        for k_name, k_vals in key_map.items():
                            kwarg_values.setdefault(k_name, set()).update(k_vals)
                    el_vals = self.container_elements.get(unpacked.name, set())
                    if el_vals:
                        dynamic_kwarg_values.update(el_vals)
                    else:
                        dynamic_kwarg_values.add(UNKNOWN_VALUE)
                else:
                    dynamic_kwarg_values.add(unpacked)

        target_values = self._read_operand(ctx, instr.callee)
        direct_callee_name: Optional[str] = None
        receiver_values: Tuple[AbstractValue, ...] = ()
        receiver_root: Optional[str] = None
        subscript_root: Optional[str] = None
        attr_receiver_root: Optional[str] = None
        if isinstance(callee_origin, _AttrOrigin):
            receiver_values = tuple(self._read_operand(ctx, callee_origin.base))
            attr_receiver_root = callee_origin.root_name
            receiver_root = callee_origin.root_name
        elif isinstance(callee_origin, _SubscrOrigin):
            subscript_root = callee_origin.root_name
        elif isinstance(instr.callee, Reg) and instr.callee.storage != StorageKind.TEMPORARY:
            direct_callee_name = instr.callee.name

        # Handle container += ([f1] += [f2]) via in-place __iadd__ fallback.
        if (
            not target_values
            and isinstance(callee_origin, _AttrOrigin)
            and callee_origin.attr == "__iadd__"
            and arg_values
        ):
            for base_val in receiver_values:
                if base_val.kind != CONTAINER_KIND:
                    continue
                rhs_members = self._iterable_members(
                    arg_values[0],
                    scope=ctx.scope,
                    scope_context=ctx.scope_context,
                    env=ctx.env_slots,
                    callees=ctx.callees,
                    input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                    span=instr.span,
                )
                if rhs_members and self._merge_value_set(
                    self.container_elements[base_val.name],
                    rhs_members,
                    preserve_callables=True,
                ):
                    self._note_container_state_changed(base_val.name, "*")
            if receiver_values:
                self._write_reg(ctx, instr.target, set(receiver_values))
                return

        first_arg_text = (
            self._operand_expr_text(ctx, instr.pos_args[0][0]) if instr.pos_args else None
        )
        second_arg_text = (
            self._operand_expr_text(ctx, instr.pos_args[1][0]) if len(instr.pos_args) >= 2 else None
        )

        # Direct typing.cast returns refined values without emitting a call edge.
        resolved_builtin_or_func_names = {v.name for v in target_values if v.kind == FUNC_KIND}
        if (
            direct_callee_name == "cast" or resolved_builtin_or_func_names == {"typing.cast"}
        ) and len(arg_values) >= 2:
            cast_vals = set(arg_values[1])
            target_types = (
                self._resolve_type_expression_text(
                    first_arg_text, ctx.scope.module, env=ctx.env_slots
                )
                if first_arg_text
                else set()
            )
            if target_types:
                result = self._refine_values_with_type_filter(cast_vals, target_types, True)
            else:
                result = cast_vals or {UNKNOWN_VALUE}
            self._write_reg(ctx, instr.target, result)
            return

        registered_decorator_factory = False
        if instr.target is not None and isinstance(callee_origin, _AttrOrigin):
            if callee_origin.generic_names and callee_origin.attr == "register":
                dispatch_types: Set[AbstractValue] = set()
                if arg_values:
                    dispatch_types.update(
                        v for v in arg_values[0] if v.kind in {CLASS_KIND, UNKNOWN_VALUE.kind}
                    )
                    if second_arg_text is None and first_arg_text:
                        dispatch_types.update(
                            self._resolve_type_expression_text(
                                first_arg_text, ctx.scope.module, env=ctx.env_slots
                            )
                        )
                ctx.reg_origin[instr.target] = _SingleDispatchRegOrigin(
                    generic_names=callee_origin.generic_names,
                    dispatch_types=frozenset(dispatch_types),
                )
                registered_decorator_factory = True
            elif callee_origin.attr == "register" and arg_values:
                owner_vals = frozenset(
                    v for v in callee_origin.base_vals if v.kind in {CLASS_KIND, INSTANCE_KIND}
                )
                reg_keys = frozenset(self._string_constants(arg_values[0]))
                if owner_vals and reg_keys:
                    ctx.reg_origin[instr.target] = _RegistryBindingOrigin(
                        owner_values=owner_vals,
                        keys=reg_keys,
                    )
                    registered_decorator_factory = True

        if registered_decorator_factory and not target_values:
            self._write_reg(ctx, instr.target, set())
            return

        call_spec = self._call_spec_from_span(
            instr.span,
            site_id=id(instr) if id(instr) in call_ordinals else None,
            callee_name=direct_callee_name,
            receiver_values=receiver_values,
            receiver_root=receiver_root,
            subscript_root=subscript_root,
            attr_receiver_root=attr_receiver_root,
            first_arg_annotation_text=first_arg_text,
            is_decorator_call=(instr.target in decorator_operands),
            is_optional=instr.is_optional,
            is_synthetic=instr.is_synthetic,
            arg_values=tuple(arg_values),
            star_arg_values=tuple(star_arg_values),
            kwarg_values=kwarg_values,
            dynamic_kwarg_values=dynamic_kwarg_values,
        )
        if (
            instr.is_optional
            and not target_values
            and direct_callee_name not in self._builtin_callable_names
        ):
            self._write_reg(ctx, instr.target, set())
            return

        result = self._invoke_targets(
            caller_scope=ctx.scope,
            caller_context=ctx.scope_context,
            target_values=target_values,
            call_spec=call_spec,
            env=ctx.env_slots,
            callees=ctx.callees,
            input_changed_scope_contexts=ctx.input_changed_scope_contexts,
        )

        # Record provenance on bool guard checks so Branch can narrow globals/cells/issubclass/hasattr/TypeGuard.
        if instr.target is not None and len(instr.pos_args) >= 1 and not instr.kw_args:
            subj_op = instr.pos_args[0][0]
            if (
                direct_callee_name in {"isinstance", "issubclass"}
                or resolved_builtin_or_func_names & {"<builtin>.isinstance", "<builtin>.issubclass"}
            ) and len(instr.pos_args) >= 2:
                type_vals = set(arg_values[1]) if len(arg_values) >= 2 else set()
                if second_arg_text:
                    type_vals.update(
                        self._resolve_type_expression_text(
                            second_arg_text, ctx.scope.module, env=ctx.env_slots
                        )
                    )
                ctx.reg_origin[instr.target] = _TypeCheckOrigin(
                    subject=subj_op,
                    type_values=frozenset(type_vals),
                    type_text=second_arg_text,
                )
            elif (
                direct_callee_name == "callable"
                or "<builtin>.callable" in resolved_builtin_or_func_names
            ):
                ctx.reg_origin[instr.target] = _CallableCheckOrigin(subject=subj_op)
            elif (
                direct_callee_name == "hasattr"
                or "<builtin>.hasattr" in resolved_builtin_or_func_names
            ) and len(arg_values) >= 2:
                attrs = frozenset(self._string_constants(arg_values[1]))
                if attrs:
                    ctx.reg_origin[instr.target] = _HasAttrOrigin(subject=subj_op, attr_names=attrs)
            else:
                guard_refinements: Set[AbstractValue] = set()
                for target_val in target_values:
                    if target_val.kind != FUNC_KIND:
                        continue
                    fn_info = self.functions.get(target_val.name)
                    if fn_info is None:
                        continue
                    guard_refinements.update(
                        self._type_guard_refinement_text(
                            fn_info.return_annotation,
                            fn_info.module,
                            env=ctx.env_slots,
                        )
                    )
                if guard_refinements:
                    ctx.reg_origin[instr.target] = _TypeGuardOrigin(
                        subject=subj_op, type_values=frozenset(guard_refinements)
                    )

        self._write_reg(ctx, instr.target, result)

    def _eval_ir_instr(
        self,
        ctx: _IREvalContext,
        instr: IRInstr,
        *,
        decorator_operands: FrozenSet[Operand],
        call_ordinals: Mapping[int, int],
    ) -> None:
        """Evaluate one non-terminator canonical IR instruction."""
        if isinstance(instr, AssignConst):
            val = instr.value.value
            self._write_reg(ctx, instr.target, self._const_to_abstract(val))
            if isinstance(val, (bool, int, str, float, bytes, type(None))):
                self._merge_reg_const(ctx.reg_const, instr.target, True, val)
                self._merge_reg_truth(ctx.reg_truth, instr.target, bool(val))
                if isinstance(val, str):
                    ctx.reg_expr_text[instr.target] = repr(val)
            else:
                self._merge_reg_const(ctx.reg_const, instr.target, False, None)
                self._merge_reg_truth(ctx.reg_truth, instr.target, None)
            return

        if isinstance(instr, Copy):
            src_vals = self._read_reg(ctx, instr.src)
            src_const, cval = self._operand_const(ctx, instr.src)
            self._merge_reg_const(ctx.reg_const, instr.target, src_const, cval)
            self._merge_reg_truth(ctx.reg_truth, instr.target, self._operand_truth(ctx, instr.src))
            if instr.src in ctx.reg_slice:
                ctx.reg_slice[instr.target] = ctx.reg_slice[instr.src]
            if instr.src in ctx.reg_origin:
                ctx.reg_origin[instr.target] = ctx.reg_origin[instr.src]
            src_text = self._operand_expr_text(ctx, instr.src)
            if src_text and instr.target.storage == StorageKind.TEMPORARY:
                ctx.reg_expr_text[instr.target] = src_text
            self._write_reg(ctx, instr.target, src_vals)
            return

        if isinstance(instr, WrapExceptionGroup):
            exc_vals = self._read_reg(ctx, instr.exc) or {UNKNOWN_VALUE}
            self._write_reg(ctx, instr.target, exc_vals)
            return

        if isinstance(instr, GuardNarrow):
            src_vals = self._read_reg(ctx, instr.src)
            narrowed = self._apply_guard_fact_values(ctx, src_vals, instr.guard)
            if instr.src in ctx.reg_origin:
                ctx.reg_origin[instr.target] = ctx.reg_origin[instr.src]
            self._write_reg(ctx, instr.target, narrowed, update_slot=False)
            return

        if isinstance(instr, AllocSequence):
            container = self._new_container(
                instr.kind.value, ctx.scope, ctx.scope_context, instr.span
            )
            elements_bucket = self.container_elements[container.name]
            key_map = self.container_key_values[container.name]
            pos_idx: Optional[int] = 0
            text_parts: List[str] = []
            for el_op, is_starred in instr.elements:
                raw_vals = self._read_operand(ctx, el_op)
                if is_starred:
                    expanded = self._iterable_members(
                        raw_vals,
                        scope=ctx.scope,
                        scope_context=ctx.scope_context,
                        env=ctx.env_slots,
                        callees=ctx.callees,
                        input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                        span=instr.span,
                    )
                    if expanded and self._merge_value_set(
                        elements_bucket, expanded, preserve_callables=True
                    ):
                        self._note_container_state_changed(container.name, "*")
                    pos_idx = None
                else:
                    if raw_vals and self._merge_value_set(
                        elements_bucket, raw_vals, preserve_callables=True
                    ):
                        self._note_container_state_changed(container.name, "*")
                    if pos_idx is not None:
                        key = f"#{pos_idx}"
                        if raw_vals and self._merge_value_set(
                            key_map[key], raw_vals, preserve_callables=True
                        ):
                            self._note_container_state_changed(container.name, key)
                        pos_idx += 1
                    el_text = self._operand_expr_text(ctx, el_op)
                    if el_text is not None:
                        text_parts.append(el_text)
            if pos_idx is not None:
                self._record_container_length(container.name, pos_idx)
            if len(text_parts) == len(instr.elements):
                if instr.kind is ContainerKind.TUPLE:
                    ctx.reg_expr_text[instr.target] = "(" + ", ".join(text_parts) + ")"
                elif instr.kind is ContainerKind.LIST:
                    ctx.reg_expr_text[instr.target] = "[" + ", ".join(text_parts) + "]"
            static_empty_check = None if any(s for _, s in instr.elements) else bool(instr.elements)
            self._merge_reg_truth(ctx.reg_truth, instr.target, static_empty_check)
            self._write_reg(ctx, instr.target, {container})
            return

        if isinstance(instr, AllocDict):
            container = self._new_container("dict", ctx.scope, ctx.scope_context, instr.span)
            elements_bucket = self.container_elements[container.name]
            key_map = self.container_key_values[container.name]
            has_unpack = False
            for key_op, val_op in instr.entries:
                v_vals = self._read_operand(ctx, val_op)
                if key_op is None:
                    has_unpack = True
                    for val in v_vals:
                        if val.kind != CONTAINER_KIND:
                            continue
                        self._register_container_read(val.name)
                        if self._merge_value_set(
                            elements_bucket,
                            set(self.container_elements.get(val.name, set())),
                            preserve_callables=True,
                        ):
                            self._note_container_state_changed(container.name, "*")
                        for src_k, src_v in self.container_key_values.get(val.name, {}).items():
                            if self._merge_value_set(
                                key_map[src_k], set(src_v), preserve_callables=True
                            ):
                                self._note_container_state_changed(container.name, src_k)
                    continue
                k_vals = self._read_operand(ctx, key_op)
                if v_vals and self._merge_value_set(
                    elements_bucket, v_vals, preserve_callables=True
                ):
                    self._note_container_state_changed(container.name, "*")
                for key_name in self._string_constants(k_vals):
                    if v_vals and self._merge_value_set(
                        key_map[key_name], v_vals, preserve_callables=True
                    ):
                        self._note_container_state_changed(container.name, key_name)
            self._merge_reg_truth(
                ctx.reg_truth, instr.target, None if has_unpack else bool(instr.entries)
            )
            self._write_reg(ctx, instr.target, {container})
            return

        if isinstance(instr, AllocSlice):
            bounds: List[Optional[int]] = []
            for bound_op in (instr.lower, instr.upper, instr.step):
                if bound_op is None:
                    bounds.append(None)
                    continue
                self._read_operand(ctx, bound_op)
                is_c, val = self._operand_const(ctx, bound_op)
                if is_c and isinstance(val, int) and not isinstance(val, bool):
                    bounds.append(val)
                else:
                    bounds.append(None)
            ctx.reg_slice[instr.target] = (bounds[0], bounds[1], bounds[2])
            self._write_reg(ctx, instr.target, {UNKNOWN_VALUE})
            return

        if isinstance(instr, FormatString):
            pieces: List[List[str]] = []
            exact = True
            for part in instr.parts:
                if part.format_spec is not None:
                    self._read_operand(ctx, part.format_spec)
                if isinstance(part.value, ConstOperand) and isinstance(part.value.value, str):
                    if exact:
                        pieces.append([part.value.value])
                    continue
                evaluated = self._read_operand(ctx, part.value)
                if not exact:
                    continue
                strings = sorted(self._string_constants(evaluated))
                if not strings:
                    exact = False
                else:
                    pieces.append(strings)
            if not exact:
                self._write_reg(ctx, instr.target, {make_string("<joined>")})
                return
            if not pieces:
                self._write_reg(ctx, instr.target, {make_string("")})
                return
            comb_count = 1
            comb_cap = max(1, int(self.options.max_values_per_binding))
            for strings in pieces:
                comb_count *= len(strings)
                if comb_count > comb_cap:
                    self._write_reg(ctx, instr.target, {make_string("<joined>")})
                    return
            result: Set[AbstractValue] = set()
            max_len = max(1, int(self.options.max_concrete_string_length))
            for parts_tuple in product(*pieces):
                combined = "".join(parts_tuple)
                if not self.options.strict_precision_mode and len(combined) > max_len:
                    result.add(UNKNOWN_VALUE)
                else:
                    result.add(make_string(combined))
            if len(result) == 1:
                only = next(iter(result))
                if only.kind == STRING_KIND:
                    self._merge_reg_const(ctx.reg_const, instr.target, True, only.name)
            self._write_reg(ctx, instr.target, result)
            return

        if isinstance(instr, LoadAttr):
            self._eval_load_attr(ctx, instr)
            return

        if isinstance(instr, StoreAttr):
            base_vals = self._read_operand(ctx, instr.base)
            val_vals = self._read_operand(ctx, instr.value)
            root = self._root_var_name(ctx, instr.base)
            is_self = (
                ctx.scope.method_self_param is not None and root == ctx.scope.method_self_param
            )
            is_cls = ctx.scope.method_cls_param is not None and root == ctx.scope.method_cls_param
            self._store_attribute_values(
                ctx.scope,
                base_vals,
                instr.attr,
                val_vals,
                is_self_param=is_self,
                is_cls_param=is_cls,
                annotation_text=instr.annotation_text,
                changed_instance_fields=ctx.changed_instance_fields,
                changed_class_fields=ctx.changed_class_fields,
            )
            return

        if isinstance(instr, DeleteAttr):
            base_vals = self._read_operand(ctx, instr.base)
            self._mark_attribute_maybe_missing(base_vals, {instr.attr})
            return

        if isinstance(instr, LoadSubscr):
            self._eval_load_subscr(ctx, instr)
            return

        if isinstance(instr, StoreSubscr):
            base_vals = self._read_operand(ctx, instr.base)
            idx_vals = self._read_operand(ctx, instr.index)
            val_vals = self._read_operand(ctx, instr.value)
            keys, per_container_keys = self._resolve_index_keys_for_values(
                ctx, base_vals, instr.index, idx_vals
            )
            if per_container_keys:
                for base_val in base_vals:
                    self._store_subscript_values(
                        ctx.scope,
                        {base_val},
                        per_container_keys.get(base_val.name, keys),
                        val_vals,
                        annotation_text=instr.annotation_text,
                    )
            else:
                self._store_subscript_values(
                    ctx.scope,
                    base_vals,
                    keys,
                    val_vals,
                    annotation_text=instr.annotation_text,
                )
            return

        if isinstance(instr, DeleteSubscr):
            base_vals = self._read_operand(ctx, instr.base)
            idx_vals = self._read_operand(ctx, instr.index)
            keys, per_container_keys = self._resolve_index_keys_for_values(
                ctx, base_vals, instr.index, idx_vals
            )
            if per_container_keys:
                for base_val in base_vals:
                    self._mark_container_key_maybe_missing(
                        {base_val}, per_container_keys.get(base_val.name, keys)
                    )
            else:
                self._mark_container_key_maybe_missing(base_vals, keys)
            return

        if isinstance(instr, UnaryOp):
            operand_vals = self._read_operand(ctx, instr.operand)
            if instr.op is UnaryOpKind.NOT:
                origin = (
                    ctx.reg_origin.get(instr.operand) if isinstance(instr.operand, Reg) else None
                )
                if not isinstance(
                    origin,
                    (_TypeCheckOrigin, _CallableCheckOrigin, _HasAttrOrigin, _IsNoneOrigin),
                ):
                    self._eval_truth_test_values(ctx, operand_vals, instr.span)
                ctx.reg_origin[instr.target] = _NotOrigin(instr.operand)
                inner_truth = self._operand_truth(ctx, instr.operand)
                if inner_truth is not None:
                    self._merge_reg_truth(ctx.reg_truth, instr.target, not inner_truth)
                    self._merge_reg_const(ctx.reg_const, instr.target, True, not inner_truth)
                self._write_reg(ctx, instr.target, {BOOL_VALUE})
                return
            out = self._eval_operator_protocol_values(
                ctx, operand_vals, instr.op.value, (), instr.span
            )
            is_c, cval = self._operand_const(ctx, instr.operand)
            if is_c and isinstance(cval, int) and not isinstance(cval, bool):
                folded: Optional[int] = None
                if instr.op is UnaryOpKind.NEG:
                    folded = -cval
                elif instr.op is UnaryOpKind.POS:
                    folded = +cval
                elif instr.op is UnaryOpKind.INVERT:
                    folded = ~cval
                if folded is not None:
                    self._merge_reg_const(ctx.reg_const, instr.target, True, folded)
                    self._merge_reg_truth(ctx.reg_truth, instr.target, bool(folded))
                    out.add(make_string(f"#{folded}"))
            self._write_reg(ctx, instr.target, out or {UNKNOWN_VALUE})
            return

        if isinstance(instr, BinaryOp):
            left_vals = self._read_operand(ctx, instr.left)
            right_vals = self._read_operand(ctx, instr.right)
            method_name = instr.op.value
            reflected_name = f"__r{method_name[2:]}" if method_name.startswith("__") else None
            out: Set[AbstractValue] = set()
            out.update(
                self._eval_operator_protocol_values(
                    ctx, left_vals, method_name, (right_vals,), instr.span
                )
            )
            if reflected_name is not None:
                out.update(
                    self._eval_operator_protocol_values(
                        ctx, right_vals, reflected_name, (left_vals,), instr.span
                    )
                )
            if instr.op is BinaryOpKind.ADD:
                out.update(self._combine_string_values(left_vals, right_vals))
            if instr.op is BinaryOpKind.BITOR:
                ltext = self._operand_expr_text(ctx, instr.left)
                rtext = self._operand_expr_text(ctx, instr.right)
                if ltext and rtext:
                    ctx.reg_expr_text[instr.target] = f"{ltext} | {rtext}"
            self._write_reg(ctx, instr.target, out or {UNKNOWN_VALUE})
            return

        if isinstance(instr, CompareOp):
            left_vals = self._read_operand(ctx, instr.left)
            right_vals = self._read_operand(ctx, instr.right)
            if instr.op in {CompareOpKind.IS, CompareOpKind.IS_NOT}:
                positive_is = instr.op is CompareOpKind.IS
                is_lc, lval = self._operand_const(ctx, instr.left)
                is_rc, rval = self._operand_const(ctx, instr.right)
                if is_rc and rval is None:
                    ctx.reg_origin[instr.target] = _IsNoneOrigin(instr.left, positive_is)
                elif is_lc and lval is None:
                    ctx.reg_origin[instr.target] = _IsNoneOrigin(instr.right, positive_is)
                pair_out: Set[AbstractValue] = {BOOL_VALUE}
            elif instr.op in {CompareOpKind.IN, CompareOpKind.NOT_IN}:
                self._eval_operator_protocol_values(
                    ctx, right_vals, "__contains__", (left_vals,), instr.span
                )
                pair_out = {BOOL_VALUE}
            else:
                direct_name, reflected_name = _COMPARE_DUNDER_METHODS.get(
                    instr.op, ("__eq__", "__eq__")
                )
                pair_out = set()
                pair_out.update(
                    self._eval_operator_protocol_values(
                        ctx, left_vals, direct_name, (right_vals,), instr.span
                    )
                )
                pair_out.update(
                    self._eval_operator_protocol_values(
                        ctx, right_vals, reflected_name, (left_vals,), instr.span
                    )
                )
                if not pair_out:
                    pair_out = {BOOL_VALUE}

            is_lc, lval = self._operand_const(ctx, instr.left)
            is_rc, rval = self._operand_const(ctx, instr.right)
            if is_lc and is_rc and len(left_vals) <= 1 and len(right_vals) <= 1:
                fn = _COMPARE_OPERATIONS.get(instr.op)
                if fn is not None:
                    try:
                        cmp_truth = bool(fn(lval, rval))
                    except (TypeError, ValueError):
                        cmp_truth = None
                    if cmp_truth is not None:
                        self._merge_reg_truth(ctx.reg_truth, instr.target, cmp_truth)
                        self._merge_reg_const(ctx.reg_const, instr.target, True, cmp_truth)
            self._write_reg(ctx, instr.target, pair_out)
            return

        if isinstance(instr, TruthCheck):
            vals = self._read_operand(ctx, instr.value)
            origin = ctx.reg_origin.get(instr.value) if isinstance(instr.value, Reg) else None
            if not isinstance(
                origin,
                (_TypeCheckOrigin, _CallableCheckOrigin, _HasAttrOrigin, _IsNoneOrigin),
            ):
                self._eval_truth_test_values(ctx, vals, instr.span)
            if instr.target is not None:
                self._merge_reg_truth(
                    ctx.reg_truth, instr.target, self._operand_truth(ctx, instr.value)
                )
                if isinstance(instr.value, Reg) and instr.value in ctx.reg_origin:
                    ctx.reg_origin[instr.target] = ctx.reg_origin[instr.value]
                self._write_reg(ctx, instr.target, {BOOL_VALUE})
            return

        if isinstance(instr, Call):
            self._eval_call_instr(
                ctx,
                instr,
                decorator_operands=decorator_operands,
                call_ordinals=call_ordinals,
            )
            return

        if isinstance(instr, Await):
            awaited_values = self._read_operand(ctx, instr.value)
            materialized = self._materialize_suspended_values(
                awaited_values,
                expected_kind=COROUTINE_KIND,
                caller_scope=ctx.scope,
                caller_context=ctx.scope_context,
                env=ctx.env_slots,
                input_changed_scope_contexts=ctx.input_changed_scope_contexts,
            )
            self._write_reg(ctx, instr.target, materialized or awaited_values or {UNKNOWN_VALUE})
            return

        if isinstance(instr, Yield):
            if instr.value is None:
                yielded = {UNKNOWN_VALUE}
            elif not instr.is_yield_from:
                yielded = self._read_operand(ctx, instr.value)
            else:
                raw_vals = self._read_operand(ctx, instr.value)
                iterated = self._iterable_members(
                    raw_vals,
                    scope=ctx.scope,
                    scope_context=ctx.scope_context,
                    env=ctx.env_slots,
                    callees=ctx.callees,
                    input_changed_scope_contexts=ctx.input_changed_scope_contexts,
                    span=instr.span,
                )
                yielded = iterated or raw_vals or {UNKNOWN_VALUE}
            ctx.returns.update(yielded)
            self._write_reg(ctx, instr.target, yielded)
            return

        if isinstance(instr, ImportModule):
            imported = self._bind_import_instr(
                instr,
                ctx.scope.module,
                env=ctx.env_slots if instr.is_star else None,
            )
            self._write_reg(ctx, instr.target, imported)
            return

        if isinstance(instr, Annotate):
            if instr.has_value and instr.annotation_text and self.options.use_type_hints:
                vals = self._read_reg(ctx, instr.target)
                self._seed_container_elements_from_annotation(
                    ctx.scope.module, instr.annotation_text, vals
                )
                filtered = self._filter_values_by_annotation(
                    ctx.scope.module, instr.annotation_text, vals
                )
                self._write_reg(ctx, instr.target, filtered)
            return

        if isinstance(instr, DeleteVar):
            # A may-analysis does not kill variable bindings.
            return
