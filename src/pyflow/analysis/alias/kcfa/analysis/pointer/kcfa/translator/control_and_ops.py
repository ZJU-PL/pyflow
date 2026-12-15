"""Call, return, raise, truthiness, and unary/binary operator translation (Phase D)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Union

from pyflow.ir.canonical import (
    BinaryOp,
    BinaryOpKind,
    Call,
    CompareOp,
    CompareOpKind,
    ConstOperand,
    Copy,
    IRInstr,
    IRScopeGraph,
    LoadAttr,
    Raise,
    Reg,
    Return,
    StorageKind,
    UnaryOp,
    UnaryOpKind,
)
from pyflow.ir.canonical.frame_slots import (
    AWAIT_RESULT_FIELD,
    CAUGHT_EXC_VAR,
    COROUTINE_VAR,
    GENERATOR_VAR,
    RAISED_EXC_VAR,
    RETURN_VAR,
    YIELD_FROM_RETURN_FIELD,
)
from pyflow.ir.canonical.source_span import SourceSpan

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
    LoadConstraint,
    RaiseConstraint,
    SemanticGapConstraint,
    StoreConstraint,
)
from ..context import CallSite
from ..heap_model import attr
from ..object import AllocKind, AllocSite
from ..stable_key import stable_token
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)

BINOP_TABLE: Dict[Union[BinaryOpKind, CompareOpKind], str] = {
    BinaryOpKind.ADD: "__add__",
    BinaryOpKind.SUB: "__sub__",
    BinaryOpKind.MULT: "__mul__",
    BinaryOpKind.DIV: "__truediv__",
    BinaryOpKind.FLOORDIV: "__floordiv__",
    BinaryOpKind.MOD: "__mod__",
    BinaryOpKind.POW: "__pow__",
    BinaryOpKind.LSHIFT: "__lshift__",
    BinaryOpKind.RSHIFT: "__rshift__",
    BinaryOpKind.BITOR: "__or__",
    BinaryOpKind.BITXOR: "__xor__",
    BinaryOpKind.BITAND: "__and__",
    BinaryOpKind.MATMULT: "__matmul__",
    CompareOpKind.EQ: "__eq__",
    CompareOpKind.NE: "__ne__",
    CompareOpKind.LT: "__lt__",
    CompareOpKind.LE: "__le__",
    CompareOpKind.GT: "__gt__",
    CompareOpKind.GE: "__ge__",
    CompareOpKind.IN: "__contains__",
    CompareOpKind.NOT_IN: "__contains__",
}

REFLECTED_BINOP_TABLE: Dict[Union[BinaryOpKind, CompareOpKind], str] = {
    BinaryOpKind.ADD: "__radd__",
    BinaryOpKind.SUB: "__rsub__",
    BinaryOpKind.MULT: "__rmul__",
    BinaryOpKind.DIV: "__rtruediv__",
    BinaryOpKind.FLOORDIV: "__rfloordiv__",
    BinaryOpKind.MOD: "__rmod__",
    BinaryOpKind.POW: "__rpow__",
    BinaryOpKind.LSHIFT: "__rlshift__",
    BinaryOpKind.RSHIFT: "__rrshift__",
    BinaryOpKind.BITOR: "__ror__",
    BinaryOpKind.BITXOR: "__rxor__",
    BinaryOpKind.BITAND: "__rand__",
    BinaryOpKind.MATMULT: "__rmatmul__",
    CompareOpKind.EQ: "__eq__",
    CompareOpKind.NE: "__ne__",
    CompareOpKind.LT: "__gt__",
    CompareOpKind.LE: "__ge__",
    CompareOpKind.GT: "__lt__",
    CompareOpKind.GE: "__le__",
}

UNARYOP_TABLE: Dict[UnaryOpKind, str] = {
    UnaryOpKind.POS: "__pos__",
    UnaryOpKind.NEG: "__neg__",
    UnaryOpKind.NOT: "__bool__",
    UnaryOpKind.INVERT: "__invert__",
}


class _ControlAndOpsTranslationMixin:
    """Call, return, raise, truthiness, and unary/binary operator translation."""

    def _get_current_scope_label(self) -> str:
        if self._current_graph is not None:
            return self._current_graph.qualname
        if self._current_scope is None:
            return "<unknown>"
        return getattr(self._current_scope, "get_qualname", lambda: repr(self._current_scope))()

    def _parent_of_scope(self, scope: Optional[object]) -> Optional[object]:
        if scope is None:
            return None
        parent = self.scope_manager.father.get(scope)
        if parent is not None:
            return parent
        return self._subscope_parents.get(scope)

    def _is_in_class_method(self) -> bool:
        g = self._current_graph
        if g is None or g.lexical.kind != "function":
            return False
        parent = self._parent_of_scope(self._current_scope)
        if parent is None and g is not None:
            parent = self._subscope_parents.get(g)
        parent_g = self._get_canonical_graph(parent) if parent is not None else None
        return parent_g is not None and parent_g.lexical.kind == "class"

    def _resolve_enclosing_variable_kind(self, name: str) -> Optional[VariableKind]:
        cur = self._current_scope if self._current_scope is not None else self._current_graph
        seen: Set[object] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            parent = self._parent_of_scope(cur)
            if parent is None and cur is self._current_scope and self._current_graph is not None:
                parent = self._subscope_parents.get(self._current_graph)
            if parent is None:
                break
            parent_g = self._get_canonical_graph(parent)
            if parent_g is None:
                cur = parent
                continue
            if parent_g.lexical.kind == "function":
                if name in parent_g.lexical.globals:
                    return VariableKind.GLOBAL
                if name in parent_g.lexical.nonlocals:
                    return VariableKind.NONLOCAL
                if name in parent_g.lexical.locals or name in parent_g.lexical.arg_names:
                    return VariableKind.CELL
                if name in parent_g.lexical.cell_vars or name in parent_g.lexical.free_vars:
                    return VariableKind.CELL
            elif parent_g.lexical.kind == "class":
                cur_g = self._current_graph
                if (
                    cur_g is not None
                    and cur_g.lexical.kind == "class"
                    and name in parent_g.lexical.locals
                ):
                    return VariableKind.LOCAL
            elif parent_g.lexical.kind == "module":
                if name in parent_g.lexical.locals or name in parent_g.lexical.globals:
                    return VariableKind.GLOBAL
            cur = parent
        return None

    def _record_class_member_var(self, target_var: Variable) -> None:
        if (
            self._current_graph is not None
            and self._current_graph.lexical.kind == "class"
            and not target_var.is_temporary
        ):
            self.used_variables.append(target_var)

    def _translate_truthiness(self, value: Variable, site: object) -> List[Constraint]:
        # Python invokes truth hooks directly; a user binding named bool
        # affects explicit bool(x) calls only. Keep the normal builtin
        # binding when it is known to be unshadowed.
        graph = self._current_graph
        builtin = self._truth_builtins.get(graph)
        if builtin is None:
            builtin = self._make_variable("bool")
            module = self._enclosing_module()
            module_ir = self._get_canonical_graph(module) if module is not None else None
            if (
                builtin.kind is not VariableKind.GLOBAL
                or module_ir is None
                or "bool" in module_ir.lexical.locals
                or "bool" in module_ir.lexical.globals
            ):
                builtin = self._make_variable("$implicit_bool")
            self._truth_builtins[graph] = builtin
        constraints = []
        if builtin.is_temporary:
            constraints.append(
                AllocConstraint(target=builtin, alloc_site=AllocSite.builtin("bool"))
            )
        constraints.append(
            CallConstraint(
                callee=builtin,
                args=(value,),
                kwargs=(),
                target=None,
                call_site=CallSite(statement=site, scope_name=self._get_current_scope_label()),
            )
        )

        return constraints

    def _translate_call(self, instr: Call) -> List[Constraint]:
        constraints: List[Constraint] = []
        callee_var = self._operand_var(instr.callee, constraints, instr, "callee")
        if instr.is_optional and not callee_var.name.startswith("$optional_callee@"):
            opt_var = self._make_variable(f"$optional_callee@call:{stable_token(instr)}")
            constraints.append(CopyConstraint(source=callee_var, target=opt_var))
            callee_var = opt_var

        arg_vars = []
        starred = []
        for idx, (arg_op, is_starred) in enumerate(instr.pos_args):
            arg_vars.append(self._operand_var(arg_op, constraints, instr, f"arg{idx}"))
            starred.append(is_starred)

        # Canonical with-cleanup calls carry (None, $caught_exception, None).
        # Join the normal (None, None, None) and exceptional argument triples
        # without putting a synthetic None into the ambient exception channel.
        cleanup = instr.is_optional and len(arg_vars) == 3 and arg_vars[1].name == CAUGHT_EXC_VAR
        if cleanup:
            caught = arg_vars[1]
            token = stable_token(instr)
            none = arg_vars[0]
            arg_vars[0] = self._make_variable(f"$exit_type@{token}")
            arg_vars[1] = self._make_variable(f"$exit_value@{token}")
            type_fn = self._make_variable(f"$exit_builtin_type@{token}")
            constraints.extend(
                [
                    CopyConstraint(source=none, target=arg_vars[0]),
                    CopyConstraint(source=caught, target=arg_vars[1]),
                    CopyConstraint(source=none, target=arg_vars[1]),
                    AllocConstraint(
                        target=type_fn,
                        alloc_site=AllocSite.builtin("type", token=type_fn.name, site=instr),
                    ),
                    CallConstraint(
                        callee=type_fn,
                        args=(caught,),
                        kwargs=(),
                        target=arg_vars[0],
                        call_site=CallSite(
                            statement=instr, scope_name=self._get_current_scope_label(), index=1
                        ),
                    ),
                    LoadConstraint(base=caught, field=attr("__traceback__"), target=arg_vars[2]),
                ]
            )

        kw_vars = tuple(
            (kw_name, self._operand_var(kw_op, constraints, instr, f"kw{idx}"))
            for idx, (kw_name, kw_op) in enumerate(instr.kw_args)
        )

        target_var = self._var_from_reg(instr.target) if instr.target is not None else None
        if target_var is not None:
            self._register_local_var(target_var)
            self._record_class_member_var(target_var)

        constraints.append(
            CallConstraint(
                callee=callee_var,
                args=tuple(arg_vars),
                kwargs=kw_vars,
                target=target_var,
                call_site=CallSite(statement=instr, scope_name=self._get_current_scope_label()),
                starred=tuple(starred),
            )
        )
        return constraints

    def _translate_return(self, term: Return) -> List[Constraint]:
        g = self._current_graph
        constraints: List[Constraint] = []
        val_op = term.value
        ret_var = (
            self._operand_var(val_op, constraints, term, "ret") if val_op is not None else None
        )
        if (
            isinstance(val_op, Reg)
            and val_op.name == "__class__"
            and ret_var is not None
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
                        target=ret_var,
                        call_site=CallSite(
                            statement=term, scope_name=self._get_current_scope_label()
                        ),
                    )
                )

        if g is not None and g.is_generator:
            gen_ret_var = ret_var
            if gen_ret_var is None:
                none_name = f"$yield_from_none@{stable_token(term)}"
                gen_ret_var = self._make_variable(none_name)
                constraints.append(
                    AllocConstraint(
                        target=gen_ret_var,
                        alloc_site=AllocSite.constant(None, token=none_name, site=term),
                    )
                )
            constraints.append(
                StoreConstraint(
                    base=self._make_variable(GENERATOR_VAR),
                    field=attr(YIELD_FROM_RETURN_FIELD),
                    source=gen_ret_var,
                )
            )
            ret_var = gen_ret_var

        if ret_var is None:
            return constraints

        if g is not None and g.is_async:
            coro_var = self._make_variable(COROUTINE_VAR)
            constraints.append(
                StoreConstraint(base=coro_var, field=attr(AWAIT_RESULT_FIELD), source=ret_var)
            )

        return_var = self._make_variable(RETURN_VAR)
        constraints.append(CopyConstraint(source=ret_var, target=return_var))
        return constraints

    def _translate_raise(self, term: Raise) -> List[Constraint]:
        raised_var = self._make_variable(RAISED_EXC_VAR)
        caught_var = self._make_variable(CAUGHT_EXC_VAR)
        constraints: List[Constraint] = []
        site_label = self._get_current_scope_label()

        if term.exc is None:
            constraints.append(CopyConstraint(source=caught_var, target=raised_var))
        elif isinstance(term.exc, Reg):
            exc_var = self._var_from_reg(term.exc)
            if term.exc.storage is StorageKind.TEMPORARY:
                if self._temp_reg_may_be_class(term.exc):
                    constraints.extend(
                        [
                            CopyConstraint(source=exc_var, target=raised_var),
                            CallConstraint(
                                callee=exc_var,
                                args=(),
                                kwargs=(),
                                target=raised_var,
                                call_site=CallSite(statement=term, scope_name=site_label),
                            ),
                            SemanticGapConstraint(
                                target=raised_var,
                                kind="ambiguous_raise_value",
                                message=(
                                    f"raised expression {term.exc.name!r} may be an exception class or instance"
                                ),
                            ),
                        ]
                    )
                else:
                    constraints.append(CopyConstraint(source=exc_var, target=raised_var))
            elif self._is_known_exception_class(term.exc.name):
                constraints.append(
                    CallConstraint(
                        callee=exc_var,
                        args=(),
                        kwargs=(),
                        target=raised_var,
                        call_site=CallSite(statement=term, scope_name=site_label),
                    )
                )
            elif self._raise_name_may_be_a_class(term.exc.name):
                constraints.extend(
                    [
                        CopyConstraint(source=exc_var, target=raised_var),
                        CallConstraint(
                            callee=exc_var,
                            args=(),
                            kwargs=(),
                            target=raised_var,
                            call_site=CallSite(statement=term, scope_name=site_label),
                        ),
                        SemanticGapConstraint(
                            target=raised_var,
                            kind="ambiguous_raise_value",
                            message=(
                                f"raised name {term.exc.name!r} may be an exception class or instance"
                            ),
                        ),
                    ]
                )
            else:
                constraints.append(CopyConstraint(source=exc_var, target=raised_var))
        else:
            exc_var = self._operand_var(term.exc, constraints, term, "exc")
            constraints.append(CopyConstraint(source=exc_var, target=raised_var))

        constraints.append(CopyConstraint(source=raised_var, target=caught_var))
        cause_var = (
            self._operand_var(term.cause, constraints, term, "cause")
            if term.cause is not None
            else None
        )
        if cause_var is not None:
            constraints.append(
                AttrWriteConstraint(
                    base=raised_var,
                    attr="__cause__",
                    source=cause_var,
                    call_site=CallSite(statement=term, scope_name=site_label),
                )
            )
        if term.exc is not None:
            constraints.append(
                AttrWriteConstraint(
                    base=raised_var,
                    attr="__context__",
                    source=caught_var,
                    call_site=CallSite(statement=term, scope_name=site_label),
                )
            )
        constraints.append(RaiseConstraint(exception=raised_var, cause=cause_var, site=term))
        return constraints

    def _is_known_exception_class(self, name: str, seen: Optional[Set[str]] = None) -> bool:
        if seen is None:
            seen = set()
        if name in seen:
            return False
        seen.add(name)
        if name in BUILTIN_EXCEPTION_NAMES:
            return True
        if name in self._import_aliases:
            return False
        return any(
            getattr(scope, "lexical", None) is not None
            and scope.lexical.kind == "class"
            and scope.name == name
            for scope in self._subscope_graphs.values()
        )

    def _temp_reg_may_be_class(self, reg: Reg) -> bool:
        g = self._current_graph
        if g is None:
            return False
        cur: Optional[Reg] = reg
        seen: Set[Reg] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            found = False
            for _, ins in g.iter_instrs():
                if getattr(ins, "target", None) != cur:
                    continue
                if isinstance(ins, LoadAttr):
                    return ins.attr[:1].isupper()
                if isinstance(ins, Copy) and isinstance(ins.src, Reg):
                    cur = ins.src
                    found = True
                    break
                return False
            if not found:
                return False
        return False

    def _raise_name_may_be_a_class(self, name: str, seen: Optional[Set[str]] = None) -> bool:
        if seen is None:
            seen = set()
        if name in seen:
            return False
        seen.add(name)
        if self._is_known_exception_class(name, seen):
            return True
        g = self._current_graph
        if g is not None and name in g.lexical.arg_names:
            return True
        alias = self._import_aliases.get(name)
        if alias is not None and alias.rsplit(".", 1)[-1] in BUILTIN_EXCEPTION_NAMES:
            return True
        return name[:1].isupper()

    def _emit_binary_dunder_pair(
        self,
        left_var: Variable,
        right_var: Variable,
        target_var: Variable,
        op_kind: Union[BinaryOpKind, CompareOpKind],
    ) -> List[Constraint]:
        constraints: List[Constraint] = []
        op_name = BINOP_TABLE.get(op_kind)
        if not op_name:
            return constraints

        token = stable_token(left_var)
        method_var = self._make_variable(f"$optional_callee@binop:{op_name}@{token}")
        call_site = CallSite(
            statement=SourceSpan(label=f"{op_name}(_right)"),
            scope_name=self._get_current_scope_label(),
        )
        constraints.extend(
            [
                AttrReadConstraint(
                    base=left_var,
                    attr=op_name,
                    target=method_var,
                    call_site=call_site,
                    type_only=True,
                ),
                CallConstraint(
                    callee=method_var,
                    args=(right_var,),
                    kwargs=(),
                    target=target_var,
                    call_site=call_site,
                ),
            ]
        )
        rop_name = REFLECTED_BINOP_TABLE.get(op_kind)
        if rop_name is not None:
            rtoken = stable_token(right_var)
            rmethod_var = self._make_variable(f"$optional_callee@rbinop:{rop_name}@{rtoken}")
            rcall_site = CallSite(
                statement=SourceSpan(label=f"{rop_name}(_left)"),
                scope_name=self._get_current_scope_label(),
            )
            constraints.extend(
                [
                    AttrReadConstraint(
                        base=right_var,
                        attr=rop_name,
                        target=rmethod_var,
                        call_site=rcall_site,
                        type_only=True,
                    ),
                    CallConstraint(
                        callee=rmethod_var,
                        args=(left_var,),
                        kwargs=(),
                        target=target_var,
                        call_site=rcall_site,
                    ),
                ]
            )
        self._record_class_member_var(target_var)
        return constraints

    def _translate_binary_op_instr(self, instr: BinaryOp) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        left_var = self._operand_var(instr.left, constraints, instr, "left")
        right_var = self._operand_var(instr.right, constraints, instr, "right")
        constraints.append(
            AllocConstraint(
                target=target_var,
                alloc_site=AllocSite.from_ir_node(instr, AllocKind.UNKNOWN),
            )
        )
        constraints.extend(self._emit_binary_dunder_pair(left_var, right_var, target_var, instr.op))
        return constraints

    def _translate_compare_op_instr(self, instr: CompareOp) -> List[Constraint]:
        constraints: List[Constraint] = []
        target_var = self._var_from_reg(instr.target)
        left_var = self._operand_var(instr.left, constraints, instr, "left")
        right_var = self._operand_var(instr.right, constraints, instr, "right")

        constraints.append(
            AllocConstraint(
                target=target_var,
                alloc_site=AllocSite.from_ir_node(instr, AllocKind.UNKNOWN),
            )
        )
        if instr.op in (CompareOpKind.IS, CompareOpKind.IS_NOT):
            self._record_class_member_var(target_var)
            return constraints

        dunder_left, dunder_right = left_var, right_var
        if instr.op in (CompareOpKind.IN, CompareOpKind.NOT_IN):
            dunder_left, dunder_right = right_var, left_var
        constraints.extend(
            self._emit_binary_dunder_pair(dunder_left, dunder_right, target_var, instr.op)
        )
        if instr.op is CompareOpKind.NE:
            eq_fallback = self._make_variable(f"$ne_eq_fallback@{stable_token(instr)}")
            constraints.extend(
                self._emit_binary_dunder_pair(
                    dunder_left, dunder_right, eq_fallback, CompareOpKind.EQ
                )
            )
        if instr.op in (CompareOpKind.IN, CompareOpKind.NOT_IN):
            tok = stable_token(instr)
            iter_site = CallSite(statement=instr, scope_name=self._get_current_scope_label())
            in_iter_fn = self._make_variable(f"$optional_callee@in_iter@{tok}")
            in_iter_obj = self._make_variable(f"$in_iter_obj@{tok}")
            in_next_fn = self._make_variable(f"$optional_callee@in_next@{tok}")
            in_gi_fn = self._make_variable(f"$optional_callee@in_getitem@{tok}")
            in_gi_idx = self._make_variable(f"$in_getitem_idx@{tok}")
            constraints.extend(
                [
                    AttrReadConstraint(
                        base=dunder_left,
                        attr="__iter__",
                        target=in_iter_fn,
                        call_site=iter_site,
                        type_only=True,
                    ),
                    CallConstraint(
                        callee=in_iter_fn,
                        args=(),
                        kwargs=(),
                        target=in_iter_obj,
                        call_site=iter_site,
                    ),
                    AttrReadConstraint(
                        base=in_iter_obj,
                        attr="__next__",
                        target=in_next_fn,
                        call_site=iter_site,
                        type_only=True,
                    ),
                    CallConstraint(
                        callee=in_next_fn, args=(), kwargs=(), target=None, call_site=iter_site
                    ),
                    AllocConstraint(
                        target=in_gi_idx,
                        alloc_site=AllocSite.constant(0, token=in_gi_idx.name, site=instr),
                    ),
                    AttrReadConstraint(
                        base=dunder_left,
                        attr="__getitem__",
                        target=in_gi_fn,
                        call_site=iter_site,
                        type_only=True,
                    ),
                    CallConstraint(
                        callee=in_gi_fn,
                        args=(in_gi_idx,),
                        kwargs=(),
                        target=None,
                        call_site=iter_site,
                    ),
                ]
            )
        return constraints

    def _translate_unary_op(
        self,
        operand_var: Variable,
        target_var: Variable,
        op: UnaryOpKind,
        site: object,
        *,
        const_operand: Optional[ConstOperand] = None,
    ) -> List[Constraint]:
        constraints: List[Constraint] = []
        if op is UnaryOpKind.NOT:
            constraints.extend(self._translate_truthiness(operand_var, site))
            outcomes = (
                (not bool(const_operand.value),) if const_operand is not None else (False, True)
            )
            for outcome in outcomes:
                constraints.append(
                    AllocConstraint(
                        target=target_var,
                        alloc_site=AllocSite.constant(
                            outcome, token=("not-op", stable_token(site)), site=site
                        ),
                    )
                )
            self._record_class_member_var(target_var)
            return constraints

        op_name = UNARYOP_TABLE.get(op)
        if not op_name:
            return constraints

        token = stable_token(operand_var)
        method_var = self._make_variable(f"$optional_callee@unaryop:{op_name}@{token}")
        call_site = CallSite(
            statement=SourceSpan(label=f"{op_name}()"),
            scope_name=self._get_current_scope_label(),
        )
        constraints.extend(
            [
                AllocConstraint(
                    target=target_var,
                    alloc_site=AllocSite.from_ir_node(site, AllocKind.UNKNOWN),
                ),
                AttrReadConstraint(
                    base=operand_var,
                    attr=op_name,
                    target=method_var,
                    call_site=call_site,
                    type_only=True,
                ),
                CallConstraint(
                    callee=method_var,
                    args=(),
                    kwargs=(),
                    target=target_var,
                    call_site=call_site,
                ),
            ]
        )
        self._record_class_member_var(target_var)
        return constraints

    def _translate_unary_op_instr(self, instr: UnaryOp) -> List[Constraint]:
        constraints: List[Constraint] = []
        operand_var = self._operand_var(instr.operand, constraints, instr, "operand")
        target_var = self._var_from_reg(instr.target)
        const_op = instr.operand if isinstance(instr.operand, ConstOperand) else None
        constraints.extend(
            self._translate_unary_op(
                operand_var, target_var, instr.op, instr, const_operand=const_op
            )
        )
        return constraints
