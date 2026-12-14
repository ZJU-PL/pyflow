"""Assignment, literal, copy, delete, yield/await, attribute, and subscript translation."""

from __future__ import annotations

import ast
import copy
import logging
from typing import List, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.frame_slots import (
    CAUGHT_EXCEPT_SENTINEL,
    CAUGHT_EXC_VAR,
    GENERATOR_VAR,
    SENT_FIELD,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRAssign,
    IRAwait,
    IRClass,
    IRCopy,
    IRDel,
    IRFunc,
    IRLoadAttr,
    IRLoadSubscr,
    IRStoreAttr,
    IRStoreSubscr,
    IRYield,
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
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
    YieldConstraint,
)
from ..context import CallSite
from ..heap_model import attr, dict_keys, elem, elem_only, key
from ..object import AllocKind, AllocSite
from ..stable_key import stable_token
from ..variable import Variable

logger = logging.getLogger(__name__)


class _AssignmentsTranslationMixin:
    """Assignment, literal, copy, delete, yield/await, attribute, and subscript translation."""

    def _translate_delete(self, stmt: IRDel) -> List["Constraint"]:
        """Lower attribute deletion through Python's descriptor protocol."""
        target = stmt.value
        if isinstance(target, ast.Name):
            # Inclusion-based local points-to sets cannot retract prior
            # bindings.  Retaining them is the sound flow-insensitive result.
            return []
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            return [
                AttrDeleteConstraint(
                    base=self._make_variable(target.value.id),
                    attr=target.attr,
                    call_site=CallSite(
                        statement=stmt,
                        scope_name=self._get_current_scope_label(),
                    ),
                )
            ]
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            container_var = self._make_variable(target.value.id)
            index_expr = target.slice
            constraints = []
            if hasattr(index_expr, "id"):
                index_var = self._make_variable(index_expr.id)
            else:
                index_name = f"$index_{stable_token(stmt)}"
                index_var = self._make_variable(index_name)
                if isinstance(index_expr, ast.Constant):
                    const_assign = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=index_name, ctx=ast.Store())],
                            value=index_expr,
                        )
                    )
                    const_alloc = AllocSite.from_ir_node(const_assign, AllocKind.CONSTANT)
                    constraints.append(AllocConstraint(target=index_var, alloc_site=const_alloc))
            delitem_method_var = self._make_variable(
                f"$optional_callee@delitem:{stable_token(stmt)}"
            )
            call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
            constraints.append(
                AttrReadConstraint(
                    base=container_var,
                    attr="__delitem__",
                    target=delitem_method_var,
                    call_site=call_site,
                )
            )
            constraints.append(
                CallConstraint(
                    callee=delitem_method_var,
                    args=(index_var,),
                    kwargs=(),
                    target=None,
                    call_site=call_site,
                )
            )
            return constraints
        return []

    def _translate_copy(self, stmt: IRCopy) -> List["Constraint"]:
        """Translate IRCopy: target = source"""
        constraints = []

        lval = stmt.get_lval().id
        rval = stmt.get_rval().id
        self._register_local_var(lval)
        target_var = self._make_variable(lval, for_store=True)
        source_var = self._make_variable(CAUGHT_EXC_VAR if rval == CAUGHT_EXCEPT_SENTINEL else rval)
        constraints.append(CopyConstraint(source=source_var, target=target_var))
        if rval == "__class__" and isinstance(self._current_scope, IRFunc):
            first_params = [
                *(getattr(self._current_scope.args, "posonlyargs", ()) or ()),
                *self._current_scope.args.args,
            ]
            if first_params:
                self_var = self._make_variable(first_params[0].arg)
                constraints.append(
                    AttrReadConstraint(
                        base=self_var,
                        attr="__class__",
                        target=target_var,
                        call_site=CallSite(
                            statement=stmt,
                            scope_name=self._get_current_scope_label(),
                        ),
                    )
                )

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints

    def _translate_yield(self, stmt: IRYield) -> List["Constraint"]:
        """Translate IRYield: [target =] yield value.

        Yields store values to the generator object's elem() field, enabling
        iteration via next()/for-loops. If a target is present (target = yield value),
        the sent value flows into the target from the generator's $sent field.

        Design:
        - Yielded values -> generator.$elem via StoreConstraint
        - Sent values -> target via LoadConstraint from generator.$sent (future)
        - Generator object tracked via special $generator variable in scope
        """
        constraints = []

        # Get or create the generator variable for this scope
        generator_var = self._make_variable(GENERATOR_VAR)

        # If there's a value being yielded, store it to generator.elem()
        if stmt.value is not None:
            value_var = self._make_variable(stmt.value.id)
            constraints.append(StoreConstraint(base=generator_var, field=elem(), source=value_var))

        # If there's a target (target = yield value), it receives sent values
        # For now, we model send() conservatively by loading from a $sent field
        if stmt.target is not None and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            self._register_local_var(target_name)
            target_var = self._make_variable(target_name, for_store=True)
            # Load from generator.$sent field (populated by generator.send())
            constraints.append(
                LoadConstraint(base=generator_var, field=attr(SENT_FIELD), target=target_var)
            )

        constraints.append(
            YieldConstraint(
                value=(
                    self._make_variable(stmt.value.id) if isinstance(stmt.value, ast.Name) else None
                ),
                target=(
                    self._make_variable(stmt.target.id, for_store=True)
                    if isinstance(stmt.target, ast.Name)
                    else None
                ),
                generator_var=generator_var,
            )
        )

        return constraints

    def _translate_await(self, stmt: IRAwait) -> List["Constraint"]:
        """Translate IRAwait: [target =] await value.

        Awaiting loads the result from the awaitable's $await_result field.
        The async function's return statement stores to this field.

        Design:
        - await coro -> Load coro.$await_result into target
        - For soundness, also copy the awaitable directly (handles non-coroutine awaitables)
        """
        constraints = []

        # Get the awaitable variable
        awaitable_expr = stmt.get_value()
        if not isinstance(awaitable_expr, ast.Name):
            return constraints

        awaitable_var = self._make_variable(awaitable_expr.id)

        target = stmt.get_target()
        target_var = None
        if target is not None and isinstance(target, ast.Name):
            target_name = target.id
            self._register_local_var(target_name)
            target_var = self._make_variable(target_name, for_store=True)
        constraints.append(AwaitConstraint(awaitable=awaitable_var, target=target_var, site=stmt))

        return constraints

    def _emit_starred_literal_elements(
        self, stmt: IRAssign, index: int, source_var: Variable, target_var: Variable
    ) -> List[Constraint]:
        """Unpack ``*source`` inside list/tuple/set literals via unshadowable ``iter()``."""
        tok = f"{stable_token(stmt)}_{index}"
        iter_builtin = self._make_variable(f"$star_lit_iter_builtin@{tok}")
        iter_obj = self._make_variable(f"$star_lit_iter_obj@{tok}")
        elem_var = self._make_variable(f"$star_elem@{tok}")
        next_fn = self._make_variable(f"$optional_callee@star_lit_next@{tok}")
        site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
        iter_assign = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=iter_builtin.name, ctx=ast.Store())],
                value=ast.Name(id="iter", ctx=ast.Load()),
            )
        )
        return [
            AllocConstraint(
                target=iter_builtin,
                alloc_site=AllocSite.from_ir_node(iter_assign, AllocKind.BUILTIN),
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
            CallConstraint(callee=next_fn, args=(), kwargs=(), target=elem_var, call_site=site),
            StoreConstraint(base=target_var, field=elem(), source=elem_var),
        ]

    def _translate_assign(self, stmt: IRAssign) -> List["Constraint"]:
        """Translate IRAssign: may allocate objects"""
        constraints = []
        lval = stmt.get_lval()
        rval = stmt.get_rval()

        self._register_local_var(lval.id)
        target_var = self._make_variable(lval.id, for_store=True)

        if isinstance(rval, ast.List):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.LIST)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            precise_positions = self.config.index_sensitive
            if hasattr(rval, "elts"):
                for i, elt_expr in enumerate(rval.elts):
                    if isinstance(elt_expr, ast.Name):
                        elem_var = self._make_variable(elt_expr.id)
                        if self.config.index_sensitive:
                            # Store at specific position field
                            constraints.append(
                                StoreConstraint(base=target_var, field=key(i), source=elem_var)
                            )
                        # Also store at generic elem() for soundness
                        constraints.append(
                            StoreConstraint(base=target_var, field=elem(), source=elem_var)
                        )
                    elif isinstance(elt_expr, ast.Starred) and isinstance(elt_expr.value, ast.Name):
                        # ``[*source]`` contributes every element of ``source``
                        # at a statically unknown position.
                        precise_positions = False
                        source_var = self._make_variable(elt_expr.value.id)
                        constraints.extend(
                            self._emit_starred_literal_elements(stmt, i, source_var, target_var)
                        )
                    else:
                        precise_positions = False
        elif isinstance(rval, ast.Name):
            # ``@caught_except`` is an IR-only name assigned by the exception
            # lowering pass.  Map it to the per-scope exception flow variable
            # populated by ``_translate_raise`` rather than treating it as an
            # unresolved module global.
            source_var = self._make_variable(
                CAUGHT_EXC_VAR if rval.id == CAUGHT_EXCEPT_SENTINEL else rval.id
            )
            constraints.append(CopyConstraint(source=source_var, target=target_var))
            if rval.id == CAUGHT_EXCEPT_SENTINEL and getattr(stmt.stmt, "_pyflow_trystar", False):
                # ``except*`` wraps non-group exceptions in an ExceptionGroup
                # whose ``.exceptions`` tuple holds the caught exception.
                stmt_tok = stable_token(stmt)
                group_var = self._make_variable(f"$trystar_group@{stmt_tok}")
                exceptions_var = self._make_variable(f"$trystar_exceptions@{stmt_tok}")
                group_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=group_var.name, ctx=ast.Store())],
                        value=ast.Constant(value=None),
                    )
                )
                exceptions_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=exceptions_var.name, ctx=ast.Store())],
                        value=ast.Constant(value=None),
                    )
                )
                constraints.extend(
                    [
                        AllocConstraint(
                            target=group_var,
                            alloc_site=AllocSite.from_ir_node(group_assign, AllocKind.OBJECT),
                        ),
                        AllocConstraint(
                            target=exceptions_var,
                            alloc_site=AllocSite.from_ir_node(exceptions_assign, AllocKind.TUPLE),
                        ),
                        StoreConstraint(base=exceptions_var, field=elem(), source=source_var),
                        StoreConstraint(base=exceptions_var, field=elem_only(), source=source_var),
                        StoreConstraint(
                            base=group_var, field=attr("exceptions"), source=exceptions_var
                        ),
                        CopyConstraint(source=group_var, target=target_var),
                    ]
                )
            if (
                rval.id == "__class__"
                and isinstance(self._current_scope, IRFunc)
                and self._current_scope.args.args
            ):
                # A bare ``__class__`` read inside a method denotes the
                # defining class.  Without this it resolved to an empty module
                # global; ``self.__class__`` is a sound over-approximation
                # (it may be a subclass at runtime).
                self_var = self._make_variable(self._current_scope.args.args[0].arg)
                constraints.append(
                    AttrReadConstraint(
                        base=self_var,
                        attr="__class__",
                        target=target_var,
                        call_site=CallSite(
                            statement=stmt,
                            scope_name=self._get_current_scope_label(),
                        ),
                    )
                )

        elif isinstance(rval, ast.BinOp):
            lvar = self._make_variable(rval.left.id)
            rvar = self._make_variable(rval.right.id)
            target = self._make_variable(lval.id, for_store=True)
            constraints.extend(self._translate_binary_op(lvar, rvar, target, rval.op))

        elif isinstance(rval, ast.UnaryOp):
            operand = self._make_variable(rval.operand.id)
            target = self._make_variable(lval.id, for_store=True)
            constraints.extend(self._translate_unary_op(operand, target, rval.op, stmt))

        elif (
            isinstance(rval, ast.Compare)
            and len(rval.ops) == 1
            and isinstance(rval.left, ast.Name)
            and isinstance(rval.comparators[0], ast.Name)
        ):
            # Comparisons can return arbitrary user objects through rich
            # comparison methods, so retain both the conservative boolean
            # fallback and any result produced by the operand's dunder.
            constraints.append(
                AllocConstraint(
                    target=target_var,
                    alloc_site=AllocSite.from_ir_node(stmt, AllocKind.UNKNOWN),
                )
            )
            left = self._make_variable(rval.left.id)
            right = self._make_variable(rval.comparators[0].id)
            if isinstance(rval.ops[0], (ast.In, ast.NotIn)):
                # Python looks up ``__contains__`` on the container (right
                # operand), passing the searched value as its argument.
                left, right = right, left
            constraints.extend(
                self._translate_binary_op(
                    left,
                    right,
                    target_var,
                    rval.ops[0],
                )
            )
            if isinstance(rval.ops[0], ast.NotEq):
                # In Python 3, ``a != b`` falls back to ``not (a == b)`` when
                # ``__ne__`` is not overridden; dispatch ``__eq__`` into a
                # throwaway variable so custom ``__eq__`` hooks are reached.
                eq_fallback_var = self._make_variable(f"$ne_eq_fallback@{stable_token(stmt)}")
                constraints.extend(
                    self._translate_binary_op(left, right, eq_fallback_var, ast.Eq())
                )
            if isinstance(rval.ops[0], (ast.In, ast.NotIn)):
                # When ``__contains__`` is absent, Python falls back to
                # iterating the container via ``__iter__`` (and ``__next__``),
                # or via the legacy sequence protocol ``__getitem__(0)``.
                tok = stable_token(stmt)
                iter_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
                in_iter_fn = self._make_variable(f"$optional_callee@in_iter@{tok}")
                in_iter_obj = self._make_variable(f"$in_iter_obj@{tok}")
                in_next_fn = self._make_variable(f"$optional_callee@in_next@{tok}")
                in_gi_fn = self._make_variable(f"$optional_callee@in_getitem@{tok}")
                in_gi_idx = self._make_variable(f"$in_getitem_idx@{tok}")
                in_gi_idx_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=in_gi_idx.name, ctx=ast.Store())],
                        value=ast.Constant(value=0),
                    )
                )
                constraints.append(
                    AttrReadConstraint(
                        base=left, attr="__iter__", target=in_iter_fn, call_site=iter_site
                    )
                )
                constraints.append(
                    CallConstraint(
                        callee=in_iter_fn,
                        args=(),
                        kwargs=(),
                        target=in_iter_obj,
                        call_site=iter_site,
                    )
                )
                constraints.append(
                    AttrReadConstraint(
                        base=in_iter_obj, attr="__next__", target=in_next_fn, call_site=iter_site
                    )
                )
                constraints.append(
                    CallConstraint(
                        callee=in_next_fn, args=(), kwargs=(), target=None, call_site=iter_site
                    )
                )
                constraints.append(
                    AllocConstraint(
                        target=in_gi_idx,
                        alloc_site=AllocSite.from_ir_node(in_gi_idx_assign, AllocKind.CONSTANT),
                    )
                )
                constraints.append(
                    AttrReadConstraint(
                        base=left, attr="__getitem__", target=in_gi_fn, call_site=iter_site
                    )
                )
                constraints.append(
                    CallConstraint(
                        callee=in_gi_fn,
                        args=(in_gi_idx,),
                        kwargs=(),
                        target=None,
                        call_site=iter_site,
                    )
                )

        elif isinstance(rval, ast.Dict):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.DICT)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            precise_keys = self.config.index_sensitive
            if hasattr(rval, "keys") and hasattr(rval, "values"):
                for i, (key_expr, val_expr) in enumerate(zip(rval.keys, rval.values)):
                    if key_expr is None:
                        precise_keys = False
                        # ``{**mapping}``: copy the source mapping's values (and
                        # keys), including custom mappings via ``dict.update``.
                        if isinstance(val_expr, ast.Name):
                            source_var = self._make_variable(val_expr.id)
                            tok = f"{stable_token(stmt)}_{i}"
                            elem_var = self._make_variable(f"$dict_merge_elem@{tok}")
                            constraints.append(
                                LoadConstraint(base=source_var, field=elem(), target=elem_var)
                            )
                            constraints.append(
                                StoreConstraint(base=target_var, field=elem(), source=elem_var)
                            )
                            keys_var = self._make_variable(f"$dict_merge_keys@{tok}")
                            constraints.append(
                                LoadConstraint(base=source_var, field=dict_keys(), target=keys_var)
                            )
                            constraints.append(
                                StoreConstraint(base=target_var, field=dict_keys(), source=keys_var)
                            )
                            upd_fn = self._make_variable(f"$optional_callee@dict_merge_upd@{tok}")
                            merge_site = CallSite(
                                statement=stmt,
                                scope_name=self._get_current_scope_label(),
                                index=i,
                            )
                            constraints.append(
                                AttrReadConstraint(
                                    base=target_var,
                                    attr="update",
                                    target=upd_fn,
                                    call_site=merge_site,
                                )
                            )
                            constraints.append(
                                CallConstraint(
                                    callee=upd_fn,
                                    args=(source_var,),
                                    kwargs=(),
                                    target=None,
                                    call_site=merge_site,
                                )
                            )
                        continue
                    if isinstance(val_expr, ast.Name):
                        val_var = self._make_variable(val_expr.id)
                        # Handle both constant keys and name keys (from TAC transformation)
                        if isinstance(key_expr, ast.Constant) and self.config.index_sensitive:
                            # Direct constant key
                            field = key(key_expr.value)
                            constraints.append(
                                StoreConstraint(base=target_var, field=field, source=val_var)
                            )
                            # Keep the key object itself for keys()/items().
                            key_name = f"$dict_key_{stable_token(stmt)}_{i}"
                            key_var = self._make_variable(key_name)
                            key_assign = IRAssign(
                                ast.Assign(
                                    targets=[ast.Name(id=key_name, ctx=ast.Store())],
                                    value=key_expr,
                                )
                            )
                            constraints.append(
                                AllocConstraint(
                                    target=key_var,
                                    alloc_site=AllocSite.from_ir_node(
                                        key_assign, AllocKind.CONSTANT
                                    ),
                                )
                            )
                            constraints.append(
                                StoreConstraint(base=target_var, field=dict_keys(), source=key_var)
                            )
                        elif isinstance(key_expr, ast.Name) and self.config.index_sensitive:
                            # Key is a name (e.g., from TAC: $const_1 = "a"; d = {$const_1: v})
                            # Use StoreSubscrConstraint for dynamic resolution
                            key_var = self._make_variable(key_expr.id)
                            constraints.append(
                                StoreSubscrConstraint(
                                    base=target_var, index=key_var, source=val_var
                                )
                            )
                        # Always add elem() constraint for soundness
                        constraints.append(
                            StoreConstraint(base=target_var, field=elem(), source=val_var)
                        )
                    else:
                        precise_keys = False
        # Tuple uses position-based fields for precise tracking
        elif isinstance(rval, ast.Tuple):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.TUPLE)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            precise_positions = self.config.index_sensitive
            if hasattr(rval, "elts"):
                for i, elt_expr in enumerate(rval.elts):
                    if isinstance(elt_expr, ast.Name):
                        elem_var = self._make_variable(elt_expr.id)
                        if self.config.index_sensitive:
                            # Store at specific position field
                            constraints.append(
                                StoreConstraint(base=target_var, field=key(i), source=elem_var)
                            )
                        # Also store at generic elem() for soundness
                        constraints.append(
                            StoreConstraint(base=target_var, field=elem(), source=elem_var)
                        )
                    elif isinstance(elt_expr, ast.Starred) and isinstance(elt_expr.value, ast.Name):
                        precise_positions = False
                        source_var = self._make_variable(elt_expr.value.id)
                        constraints.extend(
                            self._emit_starred_literal_elements(stmt, i, source_var, target_var)
                        )
                    else:
                        precise_positions = False
        elif isinstance(rval, ast.Set):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.SET)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            if hasattr(rval, "elts"):
                for i, elt_expr in enumerate(rval.elts):
                    if isinstance(elt_expr, ast.Name):
                        elem_var = self._make_variable(elt_expr.id)
                        constraints.append(
                            StoreConstraint(base=target_var, field=elem(), source=elem_var)
                        )
                    elif isinstance(elt_expr, ast.Starred) and isinstance(elt_expr.value, ast.Name):
                        source_var = self._make_variable(elt_expr.value.id)
                        constraints.extend(
                            self._emit_starred_literal_elements(stmt, i, source_var, target_var)
                        )

        elif isinstance(rval, ast.JoinedStr):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.STRING)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
            empty_spec_var = None
            pending_fvalues = [
                part for part in getattr(rval, "values", ()) if isinstance(part, ast.FormattedValue)
            ]
            fvalues: List[ast.FormattedValue] = []
            while pending_fvalues:
                part = pending_fvalues.pop(0)
                fvalues.append(part)
                spec = getattr(part, "format_spec", None)
                if isinstance(spec, ast.JoinedStr):
                    pending_fvalues.extend(
                        nested
                        for nested in getattr(spec, "values", ())
                        if isinstance(nested, ast.FormattedValue)
                    )
            for idx, part in enumerate(fvalues):
                if not isinstance(part.value, ast.Name):
                    continue
                val_var = self._make_variable(part.value.id)
                if part.conversion in (114, 97):
                    dunders = ("__repr__",)
                elif part.conversion == 115:
                    dunders = ("__str__", "__repr__")
                else:
                    dunders = ("__format__", "__str__", "__repr__")
                for dunder in dunders:
                    callee_var = self._make_variable(
                        f"$optional_callee@fstr_{dunder}:{stable_token(stmt)}_{idx}"
                    )
                    constraints.append(
                        AttrReadConstraint(
                            base=val_var,
                            attr=dunder,
                            target=callee_var,
                            call_site=call_site,
                        )
                    )
                    args: Tuple[Variable, ...] = ()
                    if dunder == "__format__":
                        if empty_spec_var is None:
                            empty_spec_name = "$fstr_spec_empty"
                            empty_spec_var = self._make_variable(empty_spec_name)
                            spec_assign = IRAssign(
                                ast.Assign(
                                    targets=[ast.Name(id=empty_spec_name, ctx=ast.Store())],
                                    value=ast.Constant(value=""),
                                )
                            )
                            constraints.append(
                                AllocConstraint(
                                    target=empty_spec_var,
                                    alloc_site=AllocSite.from_ir_node(
                                        spec_assign, AllocKind.CONSTANT
                                    ),
                                )
                            )
                        args = (empty_spec_var,)
                    constraints.append(
                        CallConstraint(
                            callee=callee_var,
                            args=args,
                            kwargs=(),
                            target=None,
                            call_site=call_site,
                        )
                    )

        elif isinstance(rval, ast.Constant):
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.CONSTANT)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))

        else:
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.UNKNOWN)
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints

    def _translate_load_attr(self, stmt: IRLoadAttr) -> List["Constraint"]:
        """Translate IRLoadAttr: target = base.attr"""
        lval = stmt.get_lval().id
        obj_name = stmt.get_obj().id
        attr_name = stmt.get_attr()

        self._register_local_var(lval)
        base_var = self._make_variable(obj_name)
        target_var = self._make_variable(lval, for_store=True)
        attr_value = attr_name if attr_name else "<unknown>"
        call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())

        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return [
            AttrReadConstraint(
                base=base_var, attr=attr_value, target=target_var, call_site=call_site
            )
        ]

    def _translate_store_attr(self, stmt: IRStoreAttr) -> List["Constraint"]:
        """Translate IRStoreAttr: base.attr = source"""
        obj_name = stmt.get_obj().id
        attr_name = stmt.get_attr()
        value_name = stmt.get_rval().id

        base_var = self._make_variable(obj_name)
        source_var = self._make_variable(value_name)
        attr_value = attr_name if attr_name else "<unknown>"
        call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())

        return [
            AttrWriteConstraint(
                base=base_var, attr=attr_value, source=source_var, call_site=call_site
            )
        ]

    def _emit_slice_index_hooks(self, stmt, slc: ast.Slice) -> List[Constraint]:
        """Dispatch ``__index__`` on non-None slice bounds (``xs[a:b:c]``)."""
        constraints: List[Constraint] = []
        tok = stable_token(stmt)
        site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
        for label, bound_expr in (("lower", slc.lower), ("upper", slc.upper), ("step", slc.step)):
            if not isinstance(bound_expr, ast.Name):
                continue
            bound_var = self._make_variable(bound_expr.id)
            idx_fn = self._make_variable(f"$optional_callee@slice_index_{label}@{tok}")
            constraints.append(
                AttrReadConstraint(base=bound_var, attr="__index__", target=idx_fn, call_site=site)
            )
            constraints.append(
                CallConstraint(callee=idx_fn, args=(), kwargs=(), target=None, call_site=site)
            )
        return constraints

    def _translate_load_subscr(self, stmt: IRLoadSubscr) -> List["Constraint"]:
        """Translate IRLoadSubscr: target = container[index]"""
        lval = stmt.get_lval().id
        container_name = stmt.get_obj().id

        subslice = stmt.get_slice()
        self._register_local_var(lval)
        container_var = self._make_variable(container_name)
        target_var = self._make_variable(lval, for_store=True)

        constraints = []

        if isinstance(subslice, ast.Slice) and not self.config.index_sensitive:
            constraints.extend(self._emit_slice_index_hooks(stmt, subslice))
            constraints.append(
                AllocConstraint(
                    target=target_var,
                    alloc_site=AllocSite.from_ir_node(stmt, AllocKind.LIST),
                )
            )
            elem_var = self._make_variable(f"$slice_elem@{stable_token(stmt)}")
            constraints.append(LoadConstraint(base=container_var, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=target_var, field=elem(), source=elem_var))
            return constraints

        # Extract index variable for dynamic field resolution
        if isinstance(subslice, ast.Slice):
            constraints.extend(self._emit_slice_index_hooks(stmt, subslice))
            index_name = f"$index_{stable_token(stmt)}"
            index_var = self._make_variable(index_name)
            slice_assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=index_name, ctx=ast.Store())],
                    value=ast.Constant(value=None),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=index_var,
                    alloc_site=AllocSite.from_ir_node(slice_assign, AllocKind.SLICE),
                )
            )
        elif hasattr(subslice, "id"):
            index_var = self._make_variable(subslice.id)
        else:
            # For non-name indexes (constants, etc.), create a temporary
            index_name = f"$index_{stable_token(stmt)}"
            index_var = self._make_variable(index_name)
            if isinstance(subslice, ast.Constant):
                const_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=index_name, ctx=ast.Store())],
                        value=subslice,
                    )
                )
                const_alloc = AllocSite.from_ir_node(const_assign, AllocKind.CONSTANT)
                constraints.append(AllocConstraint(target=index_var, alloc_site=const_alloc))

        # Generate LoadSubscrConstraint with index variable for dynamic resolution
        if self.config.index_sensitive:
            constraints.append(
                LoadSubscrConstraint(
                    base=container_var, index=index_var, target=target_var, site=stmt
                )
            )
        else:
            constraints.append(LoadConstraint(base=container_var, field=elem(), target=target_var))

        # Also generate __getitem__ call for custom container types
        getitem_method_var = self._make_variable(f"$optional_callee@getitem:{stable_token(stmt)}")
        call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=container_var,
                attr="__getitem__",
                target=getitem_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=getitem_method_var,
                args=(index_var,),
                kwargs=(),
                target=target_var,
                call_site=call_site,
            )
        )

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints

    def _translate_store_subscr(self, stmt: IRStoreSubscr) -> List["Constraint"]:
        """Translate IRStoreSubscr: container[index] = value"""
        container_name = stmt.get_obj().id
        value_name = stmt.get_rval().id

        container_var = self._make_variable(container_name)
        value_var = self._make_variable(value_name)

        constraints = []

        # Extract index variable for dynamic field resolution
        index_expr = stmt.get_slice()
        call_site = CallSite(statement=stmt, scope_name=self._get_current_scope_label())
        if isinstance(index_expr, ast.Slice):
            constraints.extend(self._emit_slice_index_hooks(stmt, index_expr))
            # A slice assignment writes elements of ``value_var`` at arbitrary
            # positions in ``container_var``, rather than storing the RHS
            # container itself.  Mirror the element transfer into both
            # ``elem()`` and ``elem_only()`` so positional reads remain sound.
            index_name = f"$slice_index_{stable_token(stmt)}"
            index_var = self._make_variable(index_name)
            slice_assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=index_name, ctx=ast.Store())],
                    value=ast.Constant(value=None),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=index_var,
                    alloc_site=AllocSite.from_ir_node(slice_assign, AllocKind.SLICE),
                )
            )
            constraints.extend(
                self._emit_starred_literal_elements(stmt, 0, value_var, container_var)
            )
            slice_elem_var = self._make_variable(f"$slice_store_elem@{stable_token(stmt)}")
            existing_elem_var = self._make_variable(f"$slice_existing_elem@{stable_token(stmt)}")
            constraints.append(LoadConstraint(base=value_var, field=elem(), target=slice_elem_var))
            constraints.append(
                StoreConstraint(base=container_var, field=elem(), source=slice_elem_var)
            )
            constraints.append(
                StoreConstraint(base=container_var, field=elem_only(), source=slice_elem_var)
            )
            constraints.append(
                LoadConstraint(base=container_var, field=elem(), target=existing_elem_var)
            )
            constraints.append(
                StoreConstraint(base=container_var, field=elem_only(), source=existing_elem_var)
            )
        else:
            if hasattr(index_expr, "id"):
                index_var = self._make_variable(index_expr.id)
            else:
                # For non-name indexes (constants, etc.), create a temporary
                index_name = f"$index_{stable_token(stmt)}"
                index_var = self._make_variable(index_name)
                if isinstance(index_expr, ast.Constant):
                    const_assign = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=index_name, ctx=ast.Store())],
                            value=index_expr,
                        )
                    )
                    const_alloc = AllocSite.from_ir_node(const_assign, AllocKind.CONSTANT)
                    constraints.append(AllocConstraint(target=index_var, alloc_site=const_alloc))

            # Generate StoreSubscrConstraint with index variable for dynamic resolution
            constraints.append(
                StoreSubscrConstraint(
                    base=container_var, index=index_var, source=value_var, site=stmt
                )
            )
            if not self.config.index_sensitive:
                constraints.append(
                    StoreConstraint(base=container_var, field=elem(), source=value_var)
                )

        # Also generate __setitem__ call for custom container types
        setitem_method_var = self._make_variable(f"$optional_callee@setitem:{stable_token(stmt)}")
        constraints.append(
            AttrReadConstraint(
                base=container_var,
                attr="__setitem__",
                target=setitem_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=setitem_method_var,
                args=(index_var, value_var),
                kwargs=(),
                target=None,
                call_site=call_site,
            )
        )

        return constraints
