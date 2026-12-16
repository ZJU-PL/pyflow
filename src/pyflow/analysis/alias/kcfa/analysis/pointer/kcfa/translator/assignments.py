"""Assignment, literal, copy, delete, guard, yield/await, attribute, and subscript translation (Phase D)."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    AssignConst,
    Await,
    Call,
    ConstOperand,
    ContainerKind,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    FormatString,
    GuardNarrow,
    IRInstr,
    LoadAttr,
    LoadSubscr,
    Phi,
    Reg,
    StoreAttr,
    StoreSubscr,
    WrapExceptionGroup,
    Yield,
)
from pyflow.ir.canonical.frame_slots import (
    CAUGHT_EXCEPT_SENTINEL,
    CAUGHT_EXC_VAR,
    GENERATOR_VAR,
    SENT_FIELD,
    YIELD_FROM_DELEGATE_FIELD,
    YIELD_FROM_RETURN_FIELD,
)

from ..constraints import (
    AllocConstraint,
    AttrDeleteConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    AwaitConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
    GuardNarrowConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
    YieldConstraint,
)
from ..context import CallSite
from ..heap_model import SEQUENCE_POSITION_LIMIT, attr, dict_keys, elem, elem_only, key
from ..object import AllocKind, AllocSite
from ..stable_key import stable_token
from ..variable import Variable

logger = logging.getLogger(__name__)

_CONTAINER_TO_ALLOC_KIND = {
    ContainerKind.LIST: AllocKind.LIST,
    ContainerKind.TUPLE: AllocKind.TUPLE,
    ContainerKind.SET: AllocKind.SET,
}


class _AssignmentsTranslationMixin:
    """AST-free canonical instruction translation for assignments and memory ops."""

    def _translate_assign_const(self, instr: AssignConst) -> List[Constraint]:
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._scope_const_values[instr.target] = instr.value.value
        self._record_class_member_var(target_var)
        return [
            AllocConstraint(
                target=target_var,
                alloc_site=AllocSite.constant(
                    instr.value.value,
                    token=f"{target_var.name}@{stable_token(instr)}",
                    site=instr,
                ),
            )
        ]

    def _translate_copy(self, instr: Copy) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        if instr.src.name == CAUGHT_EXCEPT_SENTINEL:
            source_var = self._make_variable(CAUGHT_EXC_VAR)
        else:
            source_var = self._var_from_reg(instr.src)
        constraints.append(CopyConstraint(source=source_var, target=target_var))
        g = self._current_graph
        if (
            instr.src.name == "__class__"
            and g is not None
            and g.lexical.kind == "function"
            and g.func_meta is not None
        ):
            first_params = [p for p in g.func_meta.params if p.kind in ("posonly", "pos_or_kw")]
            if first_params:
                self_var = self._make_variable(first_params[0].name)
                constraints.append(
                    AttrReadConstraint(
                        base=self_var,
                        attr="__class__",
                        target=target_var,
                        call_site=CallSite(
                            statement=instr, scope_name=self._get_current_scope_label()
                        ),
                    )
                )
        self._record_class_member_var(target_var)
        return constraints

    def _translate_phi(self, instr: Phi) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        for idx, (_pred_bid, op) in enumerate(instr.incoming):
            src_var = self._operand_var(op, constraints, instr, f"phi{idx}")
            constraints.append(CopyConstraint(source=src_var, target=target_var))
        self._record_class_member_var(target_var)
        return constraints

    def _translate_guard_narrow(self, instr: GuardNarrow) -> List[Constraint]:
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._record_class_member_var(target_var)
        if not getattr(self.config, "flow_sensitive_ssa", True):
            return [CopyConstraint(source=self._var_from_reg(instr.src), target=target_var)]
        guard = instr.guard
        return [
            GuardNarrowConstraint(
                source=self._var_from_reg(guard.var),
                target=target_var,
                exclude_none=guard.exclude_none,
                type_vars=tuple(self._var_from_reg(t) for t in guard.include_types),
                require_callable=guard.require_callable,
                site=instr,
                excluded_type_vars=tuple(self._var_from_reg(t) for t in guard.exclude_types),
            )
        ]

    def _translate_wrap_exc_group(self, instr: WrapExceptionGroup) -> List[Constraint]:
        source_var = self._var_from_reg(instr.exc)
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        tok = stable_token(instr)
        group_var = self._make_variable(f"$trystar_group@{tok}")
        exceptions_var = self._make_variable(f"$trystar_exceptions@{tok}")
        self._record_class_member_var(target_var)
        return [
            AllocConstraint(
                target=group_var,
                alloc_site=AllocSite.synthetic(
                    AllocKind.OBJECT, ("trystar-group", tok), site=instr
                ),
            ),
            AllocConstraint(
                target=exceptions_var,
                alloc_site=AllocSite.synthetic(
                    AllocKind.TUPLE,
                    ("trystar-exceptions", tok),
                    site=instr,
                    positions_complete=False,
                ),
            ),
            StoreConstraint(base=exceptions_var, field=elem(), source=source_var),
            StoreConstraint(base=exceptions_var, field=elem_only(), source=source_var),
            StoreConstraint(base=group_var, field=attr("exceptions"), source=exceptions_var),
            CopyConstraint(source=source_var, target=target_var),
            CopyConstraint(source=group_var, target=target_var),
        ]

    def _emit_starred_literal_elements(
        self,
        site_instr: IRInstr,
        index: int,
        source_var: Variable,
        target_var: Variable,
        *,
        iterator: Optional[Variable] = None,
    ) -> Tuple[Variable, List[Constraint]]:
        """Unpack ``*source`` inside sequences or slice writes via unshadowable ``iter()``."""
        tok = f"{stable_token(site_instr)}_{index}"
        iter_builtin = self._make_variable(f"$star_lit_iter_builtin@{tok}")
        iter_obj = iterator or self._make_variable(f"$star_lit_iter_obj@{tok}")
        elem_var = self._make_variable(f"$star_elem@{tok}")
        next_fn = self._make_variable(f"$optional_callee@star_lit_next@{tok}")
        site = CallSite(statement=site_instr, scope_name=self._get_current_scope_label())
        constraints: List[Constraint] = [
            AllocConstraint(
                target=iter_builtin,
                alloc_site=AllocSite.builtin("iter", token=iter_builtin.name, site=site_instr),
            ),
            CallConstraint(
                callee=iter_builtin,
                args=(source_var,),
                kwargs=(),
                target=iter_obj,
                call_site=site,
            ),
            LoadConstraint(base=iter_obj, field=elem(), target=elem_var),
            AttrReadConstraint(base=iter_obj, attr="__next__", target=next_fn, call_site=site),
            CallConstraint(
                callee=next_fn,
                args=(),
                kwargs=(),
                target=elem_var,
                call_site=site,
                iteration_owner=iterator,
            ),
            StoreConstraint(base=target_var, field=elem(), source=elem_var),
        ]
        return elem_var, constraints

    def _translate_alloc_sequence(self, instr: AllocSequence) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        alloc_kind = _CONTAINER_TO_ALLOC_KIND[instr.kind]
        has_starred = any(is_starred for _, is_starred in instr.elements)
        is_ordered = alloc_kind in (AllocKind.LIST, AllocKind.TUPLE)
        positions_complete: Optional[bool] = (not has_starred) if is_ordered else None
        literal_length: Optional[int] = (
            len(instr.elements) if (is_ordered and not has_starred) else None
        )
        alloc_site = AllocSite.from_ir_node(
            instr,
            alloc_kind,
            literal_length=literal_length,
            positions_complete=positions_complete,
        )
        constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
        seen_starred = False
        for i, (elt_op, is_starred) in enumerate(instr.elements):
            if is_starred:
                seen_starred = True
                src_var = self._operand_var(elt_op, constraints, instr, f"star{i}")
                _, star_constraints = self._emit_starred_literal_elements(
                    instr, i, src_var, target_var
                )
                constraints.extend(star_constraints)
            else:
                elt_var = self._operand_var(elt_op, constraints, instr, f"elt{i}")
                if (
                    is_ordered
                    and self.config.index_sensitive
                    and not seen_starred
                    and i < SEQUENCE_POSITION_LIMIT
                ):
                    constraints.append(
                        StoreConstraint(base=target_var, field=key(i), source=elt_var)
                    )
                constraints.append(StoreConstraint(base=target_var, field=elem(), source=elt_var))
        self._record_class_member_var(target_var)
        return constraints

    def _resolve_const_operand(self, op: object) -> Tuple[bool, object]:
        if isinstance(op, ConstOperand):
            return True, op.value
        if isinstance(op, Reg) and op in self._scope_const_values:
            return True, self._scope_const_values[op]
        return False, None

    def _translate_alloc_dict(self, instr: AllocDict) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        positions_complete = all(k is not None for k, _ in instr.entries)
        lit_keys_list: List[str] = []
        all_str_keys = positions_complete
        for k_op, _ in instr.entries:
            if k_op is None:
                all_str_keys = False
                break
            has_const, const_val = self._resolve_const_operand(k_op)
            if not has_const or not isinstance(const_val, str):
                all_str_keys = False
                break
            lit_keys_list.append(const_val)
        alloc_site = AllocSite.from_ir_node(
            instr,
            AllocKind.DICT,
            positions_complete=positions_complete,
            literal_keys=tuple(lit_keys_list) if all_str_keys else None,
        )
        constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
        tok_base = stable_token(instr)
        for i, (k_op, v_op) in enumerate(instr.entries):
            if k_op is None:
                source_var = self._operand_var(v_op, constraints, instr, f"dmerge{i}")
                tok = f"{tok_base}_{i}"
                elem_var = self._make_variable(f"$dict_merge_elem@{tok}")
                keys_var = self._make_variable(f"$dict_merge_keys@{tok}")
                upd_fn = self._make_variable(f"$optional_callee@dict_merge_upd@{tok}")
                merge_site = CallSite(
                    statement=instr, scope_name=self._get_current_scope_label(), index=i
                )
                constraints.extend(
                    [
                        LoadConstraint(base=source_var, field=elem(), target=elem_var),
                        StoreConstraint(base=target_var, field=elem(), source=elem_var),
                        LoadConstraint(base=source_var, field=dict_keys(), target=keys_var),
                        StoreConstraint(base=target_var, field=dict_keys(), source=keys_var),
                        AttrReadConstraint(
                            base=target_var, attr="update", target=upd_fn, call_site=merge_site
                        ),
                        CallConstraint(
                            callee=upd_fn,
                            args=(source_var,),
                            kwargs=(),
                            target=None,
                            call_site=merge_site,
                        ),
                    ]
                )
                continue

            val_var = self._operand_var(v_op, constraints, instr, f"dval{i}")
            if self.config.index_sensitive:
                if isinstance(k_op, ConstOperand):
                    constraints.append(
                        StoreConstraint(base=target_var, field=key(k_op.value), source=val_var)
                    )
                    key_name = f"$dict_key_{tok_base}_{i}"
                    key_var = self._make_variable(key_name)
                    constraints.append(
                        AllocConstraint(
                            target=key_var,
                            alloc_site=AllocSite.constant(k_op.value, token=key_name, site=instr),
                        )
                    )
                    constraints.append(
                        StoreConstraint(base=target_var, field=dict_keys(), source=key_var)
                    )
                else:
                    key_var = self._operand_var(k_op, constraints, instr, f"dkey{i}")
                    constraints.append(
                        StoreSubscrConstraint(base=target_var, index=key_var, source=val_var)
                    )
            constraints.append(StoreConstraint(base=target_var, field=elem(), source=val_var))

        self._record_class_member_var(target_var)
        return constraints

    def _translate_alloc_slice(self, instr: AllocSlice) -> List[Constraint]:
        constraints: List[Constraint] = []
        self._scope_slices[instr.target] = instr
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        tok = stable_token(instr)
        site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
        for label, bound_op in (
            ("start", instr.lower),
            ("stop", instr.upper),
            ("step", instr.step),
        ):
            if not isinstance(bound_op, Reg):
                # Constant and omitted bounds are available directly on the
                # allocation site. Materialize them only on attribute access.
                continue
            bound_var = self._var_from_reg(bound_op)
            constraints.append(
                StoreConstraint(base=target_var, field=attr(label), source=bound_var)
            )
            idx_fn = self._make_variable(f"$optional_callee@slice_index_{label}@{tok}")
            constraints.extend(
                [
                    AttrReadConstraint(
                        base=bound_var, attr="__index__", target=idx_fn, call_site=site
                    ),
                    CallConstraint(callee=idx_fn, args=(), kwargs=(), target=None, call_site=site),
                ]
            )
        constraints.append(
            AllocConstraint(
                target=target_var,
                alloc_site=AllocSite.from_ir_node(instr, AllocKind.SLICE),
            )
        )
        self._record_class_member_var(target_var)
        return constraints

    def _translate_format_string(self, instr: FormatString) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        constraints.append(
            AllocConstraint(
                target=target_var, alloc_site=AllocSite.from_ir_node(instr, AllocKind.STRING)
            )
        )
        call_site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
        empty_spec_var: Optional[Variable] = None
        tok = stable_token(instr)
        for idx, part in enumerate(instr.parts):
            val_var = self._operand_var(part.value, constraints, instr, f"fstr{idx}")
            # A conversion (!s, !r, !a) precedes formatting. Its return may be
            # a str subclass with its own __format__ and observable attributes.
            if part.conversion in (114, 97, 115):
                converted = self._make_variable(f"$fstr_converted@{tok}_{idx}")
                hooks = ("__str__", "__repr__") if part.conversion == 115 else ("__repr__",)
                for hook in hooks:
                    fn = self._make_variable(f"$optional_callee@fstr_convert_{hook}:{tok}_{idx}")
                    constraints.extend(
                        [
                            AttrReadConstraint(
                                base=val_var, attr=hook, target=fn, call_site=call_site
                            ),
                            CallConstraint(
                                callee=fn, args=(), kwargs=(), target=converted, call_site=call_site
                            ),
                        ]
                    )
                val_var = converted
            for dunder in ("__format__", "__str__", "__repr__"):
                callee_var = self._make_variable(f"$optional_callee@fstr_{dunder}:{tok}_{idx}")
                constraints.append(
                    AttrReadConstraint(
                        base=val_var, attr=dunder, target=callee_var, call_site=call_site
                    )
                )
                args: Tuple[Variable, ...] = ()
                if dunder == "__format__":
                    if part.format_spec is not None:
                        args = (
                            self._operand_var(part.format_spec, constraints, instr, f"fspec{idx}"),
                        )
                    else:
                        if empty_spec_var is None:
                            empty_spec_name = "$fstr_spec_empty"
                            empty_spec_var = self._make_variable(empty_spec_name)
                            constraints.append(
                                AllocConstraint(
                                    target=empty_spec_var,
                                    alloc_site=AllocSite.constant(
                                        "", token=empty_spec_name, site=instr
                                    ),
                                )
                            )
                        args = (empty_spec_var,)
                constraints.append(
                    CallConstraint(
                        callee=callee_var,
                        args=args,
                        kwargs=(),
                        # A single field can return the exact string object;
                        # concatenating multiple parts creates a new string.
                        target=target_var if len(instr.parts) == 1 else None,
                        call_site=call_site,
                    )
                )
        self._record_class_member_var(target_var)
        return constraints

    def _translate_load_attr(self, instr: LoadAttr) -> List[Constraint]:
        constraints: List[Constraint] = []
        base_var = self._operand_var(instr.base, constraints, instr, "attr_base")
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._record_class_member_var(target_var)
        attr_value = instr.attr if instr.attr else "<unknown>"
        type_only = False
        if attr_value in {"__enter__", "__exit__", "__aenter__", "__aexit__"}:
            # Only implicit with-protocol lookups bypass the instance.
            # An explicit obj.__enter__() still uses ordinary attribute reads.
            graph = self._current_graph
            if graph is not None:
                if graph not in self._optional_callees:
                    self._optional_callees[graph] = {
                        op.callee
                        for _, op in graph.iter_instrs()
                        if isinstance(op, Call) and op.is_optional and isinstance(op.callee, Reg)
                    }
                type_only = instr.target in self._optional_callees[graph]
        constraints.append(
            AttrReadConstraint(
                base=base_var,
                attr=attr_value,
                target=target_var,
                call_site=CallSite(statement=instr, scope_name=self._get_current_scope_label()),
                type_only=type_only,
            )
        )
        return constraints

    def _translate_store_attr(self, instr: StoreAttr) -> List[Constraint]:
        constraints: List[Constraint] = []
        base_var = self._operand_var(instr.base, constraints, instr, "attr_base")
        source_var = self._operand_var(instr.value, constraints, instr, "attr_val")
        attr_value = instr.attr if instr.attr else "<unknown>"
        constraints.append(
            AttrWriteConstraint(
                base=base_var,
                attr=attr_value,
                source=source_var,
                call_site=CallSite(statement=instr, scope_name=self._get_current_scope_label()),
            )
        )
        return constraints

    def _translate_delete_attr(self, instr: DeleteAttr) -> List[Constraint]:
        constraints: List[Constraint] = []
        base_var = self._operand_var(instr.base, constraints, instr, "del_base")
        constraints.append(
            AttrDeleteConstraint(
                base=base_var,
                attr=instr.attr,
                call_site=CallSite(statement=instr, scope_name=self._get_current_scope_label()),
            )
        )
        return constraints

    def _translate_load_subscr(self, instr: LoadSubscr) -> List[Constraint]:
        constraints: List[Constraint] = []
        container_var = self._operand_var(instr.base, constraints, instr, "sub_base")
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._record_class_member_var(target_var)

        is_slice = isinstance(instr.index, Reg) and instr.index in self._scope_slices
        if is_slice and not self.config.index_sensitive:
            constraints.append(
                AllocConstraint(
                    target=target_var, alloc_site=AllocSite.from_ir_node(instr, AllocKind.LIST)
                )
            )
            elem_var = self._make_variable(f"$slice_elem@{stable_token(instr)}")
            constraints.append(LoadConstraint(base=container_var, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=target_var, field=elem(), source=elem_var))

        index_var = self._operand_var(instr.index, constraints, instr, "sub_idx")
        if self.config.index_sensitive:
            constraints.append(
                LoadSubscrConstraint(
                    base=container_var, index=index_var, target=target_var, site=instr
                )
            )
        # Precision ablation: retain specialized objects, key facts and
        # protocol calls, but let every element reach an indexed read.
        if not self.config.index_sensitive or (self.config.merge_subscript_reads and not is_slice):
            constraints.append(LoadConstraint(base=container_var, field=elem(), target=target_var))

        getitem_var = self._make_variable(f"$optional_callee@getitem:{stable_token(instr)}")
        call_site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
        constraints.extend(
            [
                AttrReadConstraint(
                    base=container_var,
                    attr="__getitem__",
                    target=getitem_var,
                    call_site=call_site,
                    type_only=True,
                ),
                CallConstraint(
                    callee=getitem_var,
                    args=(index_var,),
                    kwargs=(),
                    target=target_var,
                    call_site=call_site,
                ),
            ]
        )
        return constraints

    def _translate_store_subscr(self, instr: StoreSubscr) -> List[Constraint]:
        constraints: List[Constraint] = []
        container_var = self._operand_var(instr.base, constraints, instr, "sub_base")
        value_var = self._operand_var(instr.value, constraints, instr, "sub_val")
        call_site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
        is_slice = isinstance(instr.index, Reg) and instr.index in self._scope_slices
        tok = stable_token(instr)

        if is_slice:
            index_var = self._operand_var(instr.index, constraints, instr, "sub_idx")
            _, star_constraints = self._emit_starred_literal_elements(
                instr, 0, value_var, container_var
            )
            constraints.extend(star_constraints)
            slice_elem_var = self._make_variable(f"$slice_store_elem@{tok}")
            existing_elem_var = self._make_variable(f"$slice_existing_elem@{tok}")
            constraints.extend(
                [
                    LoadConstraint(base=value_var, field=elem(), target=slice_elem_var),
                    StoreConstraint(base=container_var, field=elem(), source=slice_elem_var),
                    StoreConstraint(base=container_var, field=elem_only(), source=slice_elem_var),
                    LoadConstraint(base=container_var, field=elem(), target=existing_elem_var),
                    StoreConstraint(
                        base=container_var, field=elem_only(), source=existing_elem_var
                    ),
                ]
            )
        else:
            index_var = self._operand_var(instr.index, constraints, instr, "sub_idx")
            constraints.append(
                StoreSubscrConstraint(
                    base=container_var, index=index_var, source=value_var, site=instr
                )
            )
            if not self.config.index_sensitive:
                constraints.append(
                    StoreConstraint(base=container_var, field=elem(), source=value_var)
                )

        setitem_var = self._make_variable(f"$optional_callee@setitem:{tok}")
        constraints.extend(
            [
                AttrReadConstraint(
                    base=container_var,
                    attr="__setitem__",
                    target=setitem_var,
                    call_site=call_site,
                    type_only=True,
                ),
                CallConstraint(
                    callee=setitem_var,
                    args=(index_var, value_var),
                    kwargs=(),
                    target=None,
                    call_site=call_site,
                ),
            ]
        )
        return constraints

    def _translate_delete_subscr(self, instr: DeleteSubscr) -> List[Constraint]:
        constraints: List[Constraint] = []
        container_var = self._operand_var(instr.base, constraints, instr, "del_base")
        index_var = self._operand_var(instr.index, constraints, instr, "del_idx")
        call_site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
        delitem_var = self._make_variable(f"$optional_callee@delitem:{stable_token(instr)}")
        constraints.extend(
            [
                AttrReadConstraint(
                    base=container_var,
                    attr="__delitem__",
                    target=delitem_var,
                    call_site=call_site,
                    type_only=True,
                ),
                CallConstraint(
                    callee=delitem_var,
                    args=(index_var,),
                    kwargs=(),
                    target=None,
                    call_site=call_site,
                ),
            ]
        )
        return constraints

    def _translate_yield(self, instr: Yield) -> List[Constraint]:
        constraints: List[Constraint] = []
        generator_var = self._make_variable(GENERATOR_VAR)
        tok = stable_token(instr)

        if instr.is_yield_from and instr.value is not None:
            iterable = self._operand_var(instr.value, constraints, instr, "yield_from")
            # Delegate to iter(expr), which may be distinct from expr itself.
            delegated_var = self._make_variable(f"$yf_iterator@{tok}")
            sent_tmp = self._make_variable(f"$yf_sent@{tok}")
            constraints.extend(
                [
                    LoadConstraint(base=generator_var, field=attr(SENT_FIELD), target=sent_tmp),
                    StoreConstraint(base=delegated_var, field=attr(SENT_FIELD), source=sent_tmp),
                    StoreConstraint(
                        base=generator_var, field=attr("gi_yieldfrom"), source=delegated_var
                    ),
                    StoreConstraint(
                        base=generator_var,
                        field=attr(YIELD_FROM_DELEGATE_FIELD),
                        source=delegated_var,
                    ),
                ]
            )
            elem_var, iter_constraints = self._emit_starred_literal_elements(
                instr, 0, iterable, generator_var, iterator=delegated_var
            )
            constraints.extend(iter_constraints)
            constraints.append(
                YieldConstraint(value=elem_var, target=None, generator_var=generator_var)
            )
            if instr.target is not None:
                target_var = self._var_from_reg(instr.target)
                self._register_local_var(target_var)
                self._record_class_member_var(target_var)
                constraints.extend(
                    [
                        AllocConstraint(
                            target=target_var,
                            alloc_site=AllocSite.constant(None, token=f"yf_none@{tok}", site=instr),
                        ),
                        LoadConstraint(
                            base=delegated_var,
                            field=attr(YIELD_FROM_RETURN_FIELD),
                            target=target_var,
                        ),
                    ]
                )
            return constraints

        value_var: Optional[Variable] = None
        if instr.value is not None:
            value_var = self._operand_var(instr.value, constraints, instr, "yield_val")
            constraints.append(StoreConstraint(base=generator_var, field=elem(), source=value_var))

        target_var: Optional[Variable] = None
        if instr.target is not None:
            target_var = self._var_from_reg(instr.target)
            self._register_local_var(target_var)
            self._record_class_member_var(target_var)
            constraints.append(
                LoadConstraint(base=generator_var, field=attr(SENT_FIELD), target=target_var)
            )

        constraints.append(
            YieldConstraint(value=value_var, target=target_var, generator_var=generator_var)
        )
        return constraints

    def _translate_await(self, instr: Await) -> List[Constraint]:
        constraints: List[Constraint] = []
        awaitable_var = self._operand_var(instr.value, constraints, instr, "await_val")
        target_var: Optional[Variable] = None
        if instr.target is not None:
            target_var = self._var_from_reg(instr.target)
            self._register_local_var(target_var)
            self._record_class_member_var(target_var)
        constraints.append(AwaitConstraint(awaitable=awaitable_var, target=target_var, site=instr))
        return constraints
