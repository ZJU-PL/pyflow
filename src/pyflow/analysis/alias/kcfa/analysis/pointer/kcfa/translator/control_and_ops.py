"""Call, return, raise, context-manager, iteration, and unary/binary operator translation."""

from __future__ import annotations

import ast
import logging
from typing import List, Optional, Set, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRAssign,
    IRCall,
    IRClass,
    IRCopy,
    IRFunc,
    IRImport,
    IRLoadAttr,
    IRModule,
    IRRaise,
    IRReturn,
    IRStatement,
    IRYield,
)

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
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

BINOP_TABLE = {
    ast.Add: "__add__",  # +
    ast.Sub: "__sub__",  # -
    ast.Mult: "__mul__",  # *
    ast.Div: "__truediv__",  # /
    ast.FloorDiv: "__floordiv__",  # //
    ast.Mod: "__mod__",  # %
    ast.Pow: "__pow__",  # **
    ast.LShift: "__lshift__",  # <<
    ast.RShift: "__rshift__",  # >>
    ast.BitOr: "__or__",  # |
    ast.BitXor: "__xor__",  # ^
    ast.BitAnd: "__and__",  # &
    ast.MatMult: "__matmul__",  # @ (矩阵乘法)
    ast.Eq: "__eq__",  # ==
    ast.NotEq: "__ne__",  # !=
    ast.Lt: "__lt__",  # <
    ast.LtE: "__le__",  # <=
    ast.Gt: "__gt__",  # >
    ast.GtE: "__ge__",  # >=
    ast.In: "__contains__",  # in
    ast.NotIn: "__contains__",  # not in
}

REFLECTED_BINOP_TABLE = {
    ast.Add: "__radd__",
    ast.Sub: "__rsub__",
    ast.Mult: "__rmul__",
    ast.Div: "__rtruediv__",
    ast.FloorDiv: "__rfloordiv__",
    ast.Mod: "__rmod__",
    ast.Pow: "__rpow__",
    ast.LShift: "__rlshift__",
    ast.RShift: "__rrshift__",
    ast.BitOr: "__ror__",
    ast.BitXor: "__rxor__",
    ast.BitAnd: "__rand__",
    ast.MatMult: "__rmatmul__",
    ast.Eq: "__eq__",
    ast.NotEq: "__ne__",
    ast.Lt: "__gt__",
    ast.LtE: "__ge__",
    ast.Gt: "__lt__",
    ast.GtE: "__le__",
}

UNARYOP_TABLE = {
    ast.UAdd: "__pos__",  # +x
    ast.USub: "__neg__",  # -x
    ast.Not: "__bool__",  # not x
    ast.Invert: "__invert__",  # ~x
}


class _ControlAndOpsTranslationMixin:
    """Call, return, raise, context-manager, iteration, and unary/binary operator translation."""

    def _translate_truthiness(self, value: "Variable", site: "IRStatement") -> List["Constraint"]:
        """Use builtin bool dispatch to model __bool__/__len__ on user objects."""
        if self._scope_binds_name("bool"):
            return [
                SemanticGapConstraint(
                    kind="shadowed_truth_builtin",
                    message="truth protocol could not be resolved because bool is shadowed",
                )
            ]
        call_site = CallSite(statement=site, scope_name=self._get_current_scope_label())
        return [
            CallConstraint(
                callee=self._make_variable("bool"),
                args=(value,),
                kwargs=(),
                target=None,
                call_site=call_site,
            )
        ]

    def _translate_call(self, stmt: IRCall) -> List["Constraint"]:
        """Translate IRCall: target = callee(args...)"""
        # TODO all conditions of arguments should be translated to constraints
        constraints = []

        lval = stmt.get_target()
        callee_expr = stmt.get_func_name()
        args = stmt.get_args()

        callee_var = self._make_variable(callee_expr)
        arg_vars = []
        starred = []
        for idx, (arg, is_starred) in enumerate(args):
            if arg.startswith("<Constant: ") and arg.endswith(">"):
                value_str = arg[len("<Constant: ") : -1]
                try:
                    const_value = ast.literal_eval(value_str)
                except Exception:
                    const_value = value_str
                const_name = f"$const_{stable_token(stmt)}_{idx}"
                const_var = self._make_variable(const_name)
                const_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=const_name, ctx=ast.Store())],
                        value=ast.Constant(value=const_value),
                    )
                )
                const_alloc = AllocSite.from_ir_node(const_assign, AllocKind.CONSTANT)
                constraints.append(AllocConstraint(target=const_var, alloc_site=const_alloc))
                arg_vars.append(const_var)
            else:
                arg_vars.append(self._make_variable(arg))
            starred.append(is_starred)
        arg_vars = tuple(arg_vars)

        target_var = None
        if lval:
            self._register_local_var(lval)
            target_var = self._make_variable(lval, for_store=True)

        call_site_scope = self._get_current_scope_label()
        call_site = CallSite(statement=stmt, scope_name=call_site_scope)
        keyword_vars = tuple(
            (kw_name, self._make_variable(kw_val)) for kw_name, kw_val in stmt.get_keywords()
        )
        constraints.append(
            CallConstraint(
                callee=callee_var,
                args=arg_vars,
                kwargs=keyword_vars,
                target=target_var,
                call_site=call_site,
                starred=tuple(starred),
            )
        )

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass)
            and target_var is not None
            and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints

    def _get_current_scope_label(self) -> str:
        """Return a stable string label for the current scope.

        Ensures that the entry module is always labeled '__main__' so tests
        expecting module-level calls from __main__ succeed, while other modules
        retain their qualified names.
        """
        if self._current_scope is None:
            return "<unknown>"

        try:
            entry_module = getattr(self.world, "entry_module", None)
        # except AttributeError:
        #     entry_module = None
        finally:
            ...

        if isinstance(self._current_scope, IRModule):
            if entry_module is None or self._current_scope is entry_module:
                return "__main__"
            return self._current_scope.get_qualname()

        if hasattr(self._current_scope, "get_qualname"):
            return self._current_scope.get_qualname()

        if hasattr(self._current_scope, "name"):
            return self._current_scope.name

        return str(self._current_scope)

    def _enclosing_func_binders(self, func_ir: IRFunc) -> Set[str]:
        """Collect variable names locally bound in ``func_ir``."""
        cached = self._func_binders_cache.get(func_ir)
        if cached is not None:
            return cached
        binders: Set[str] = set(getattr(func_ir, "arg_names", ()))
        for stmt in self.scope_manager.get_ir(func_ir, "ir") or ():
            if isinstance(stmt, IRImport):
                if stmt.asname is not None:
                    binders.add(stmt.asname)
                elif stmt.name and stmt.name != "*":
                    binders.add(stmt.name)
            elif isinstance(stmt, (IRFunc, IRClass)):
                binders.add(stmt.name)
            else:
                get_stores = getattr(stmt, "get_stores", None)
                if callable(get_stores):
                    binders.update(get_stores())
        binders.difference_update(func_ir.get_global_vars())
        binders.difference_update(func_ir.get_nonlocal_vars())
        result = {name for name in binders if name and name.isidentifier()}
        self._func_binders_cache[func_ir] = result
        return result

    def _resolve_enclosing_variable_kind(self, name: str) -> Optional[VariableKind]:
        """Infer variable kind from enclosing scopes when closure metadata is missing."""
        if self._current_scope is None:
            return None

        father_map = getattr(self.scope_manager, "father", {})
        parent = father_map.get(self._current_scope)

        while parent is not None:
            locals_in_parent = self._local_vars.get(parent, set())
            if isinstance(parent, IRFunc):
                arg_names = getattr(parent, "arg_names", set())
                if name in parent.get_global_vars():
                    return VariableKind.GLOBAL
                if name in parent.get_nonlocal_vars():
                    return VariableKind.CELL
                if (
                    name in locals_in_parent
                    or name in arg_names
                    or name in self._enclosing_func_binders(parent)
                ):
                    return VariableKind.CELL
            elif isinstance(parent, IRClass):
                if not isinstance(self._current_scope, IRFunc) and name in locals_in_parent:
                    return VariableKind.NONLOCAL
            elif isinstance(parent, IRModule):
                return VariableKind.GLOBAL
            parent = father_map.get(parent)

        return None

    def _translate_return(self, stmt: IRReturn) -> List["Constraint"]:
        """Translate IRReturn: return value.

        For regular functions: stores to $return variable.
        For async functions: stores to $coroutine.$await_result field.
        For generators, retain the value used by ``yield from``'s
        ``StopIteration.value`` as well as the ordinary return flow.
        """
        rval = stmt.get_value()
        constraints = []
        source_var = self._make_variable(rval) if rval else None
        if (
            getattr(rval, "id", rval) == "__class__"
            and source_var is not None
            and isinstance(self._current_scope, IRFunc)
            and self._current_scope.args.args
        ):
            # ``return __class__`` in a method denotes the defining class.
            self_var = self._make_variable(self._current_scope.args.args[0].arg)
            constraints.append(
                AttrReadConstraint(
                    base=self_var,
                    attr="__class__",
                    target=source_var,
                    call_site=CallSite(
                        statement=stmt,
                        scope_name=self._get_current_scope_label(),
                    ),
                )
            )

        is_generator = False
        if isinstance(self._current_scope, IRFunc):
            body = self.scope_manager.get_ir(self._current_scope, "ir") or ()
            is_generator = any(isinstance(item, IRYield) for item in body)
        if is_generator:
            if source_var is None:
                none_name = f"$yield_from_none@{stable_token(stmt)}"
                source_var = self._make_variable(none_name)
                none_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=none_name, ctx=ast.Store())],
                        value=ast.Constant(value=None),
                    )
                )
                constraints.append(
                    AllocConstraint(
                        target=source_var,
                        alloc_site=AllocSite.from_ir_node(none_assign, AllocKind.CONSTANT),
                    )
                )
            constraints.append(
                StoreConstraint(
                    base=self._make_variable("$generator"),
                    field=attr("$yield_from_return"),
                    source=source_var,
                )
            )

        if source_var is None:
            return constraints

        # Check if we're in an async function
        is_async = isinstance(self._current_scope, IRFunc) and self._current_scope.is_async

        if is_async:
            # For async functions, store to coroutine's $await_result field
            coroutine_var = self._make_variable("$coroutine")
            constraints.append(
                StoreConstraint(base=coroutine_var, field=attr("$await_result"), source=source_var)
            )

        # Always copy to $return for normal call handling
        return_var = self._make_variable("$return")
        constraints.append(CopyConstraint(source=source_var, target=return_var))

        return constraints

    def _translate_raise(self, stmt: IRRaise) -> List["Constraint"]:
        """Propagate raised values into the exception-handler flow variable."""
        raised_var = self._make_variable("$raised_exception")
        caught_var = self._make_variable("$caught_exception")
        constraints = []

        if isinstance(stmt.exc, ast.Name):
            exception = self._make_variable(stmt.exc.id)
            if self._is_known_exception_class(stmt.exc.id):
                constraints.append(
                    CallConstraint(
                        callee=exception,
                        args=(),
                        kwargs=(),
                        target=raised_var,
                        call_site=CallSite(
                            statement=stmt,
                            scope_name=self._get_current_scope_label(),
                        ),
                    )
                )
            elif self._raise_name_may_be_a_class(stmt.exc.id):
                constraints.append(CopyConstraint(source=exception, target=raised_var))
                constraints.append(
                    CallConstraint(
                        callee=exception,
                        args=(),
                        kwargs=(),
                        target=raised_var,
                        call_site=CallSite(
                            statement=stmt,
                            scope_name=self._get_current_scope_label(),
                        ),
                    )
                )
                constraints.append(
                    SemanticGapConstraint(
                        target=raised_var,
                        kind="ambiguous_raise_value",
                        message=(
                            f"raised name {stmt.exc.id!r} may be an exception class or instance"
                        ),
                    )
                )
            else:
                constraints.append(CopyConstraint(source=exception, target=raised_var))
        elif isinstance(stmt.exc, ast.Call) and isinstance(stmt.exc.func, ast.Name):
            # A direct ``raise ExceptionType(...)`` is not otherwise lowered
            # to an IRCall.  Route it through the usual call translator so
            # builtin and project exception constructors get their normal
            # points-to model.
            assignment = ast.Assign(
                targets=[ast.Name(id="$raised_exception_call", ctx=ast.Store())],
                value=stmt.exc,
            )
            ast.copy_location(assignment, stmt.get_ast())
            constraints.extend(self._translate_call(IRCall(assignment)))
            constraints.append(
                CopyConstraint(
                    source=self._make_variable("$raised_exception_call"), target=raised_var
                )
            )
        elif stmt.exc is None:
            # Bare ``raise`` re-raises the active handler exception.
            constraints.append(CopyConstraint(source=caught_var, target=raised_var))
        else:
            constraints.append(
                SemanticGapConstraint(
                    target=caught_var,
                    kind="unsupported_raise_expression",
                    message=(
                        "raised exception expression was not modeled: " f"{ast.unparse(stmt.exc)}"
                    ),
                )
            )

        constraints.append(CopyConstraint(source=raised_var, target=caught_var))
        cause = self._make_variable(stmt.cause.id) if isinstance(stmt.cause, ast.Name) else None
        if cause is not None:
            constraints.append(
                AttrWriteConstraint(
                    base=raised_var,
                    attr="__cause__",
                    source=cause,
                    call_site=CallSite(
                        statement=stmt,
                        scope_name=self._get_current_scope_label(),
                    ),
                )
            )
        if stmt.exc is not None:
            constraints.append(
                AttrWriteConstraint(
                    base=raised_var,
                    attr="__context__",
                    source=caught_var,
                    call_site=CallSite(
                        statement=stmt,
                        scope_name=self._get_current_scope_label(),
                    ),
                )
            )
        constraints.append(RaiseConstraint(exception=raised_var, cause=cause))
        return constraints

    def _is_known_exception_class(self, name: str, seen: Optional[Set[str]] = None) -> bool:
        """Whether a bare raised name denotes a class that must be instantiated."""
        if seen is None:
            seen = set()
        if name in seen:
            return False
        seen.add(name)
        if name in BUILTIN_EXCEPTION_NAMES:
            return True
        if name in self._import_aliases and name[:1].isupper():
            return True
        if any(
            isinstance(scope, IRClass) and scope.name == name for scope in self.scope_manager.father
        ):
            return True
        scopes = {self._current_scope, self._enclosing_module()}
        for scope in scopes:
            if scope is None:
                continue
            for stmt in self.scope_manager.get_ir(scope, "ir") or ():
                if not isinstance(stmt, (IRAssign, IRCopy)):
                    continue
                target = stmt.get_lval()
                value = stmt.get_rval()
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(value, ast.Name)
                    and self._is_known_exception_class(value.id, seen)
                ):
                    return True
        return False

    def _raise_name_may_be_a_class(self, name: str, seen: Optional[Set[str]] = None) -> bool:
        """Whether name-based raise semantics depend on an unknown runtime type."""
        if seen is None:
            seen = set()
        if name in seen:
            return False
        seen.add(name)
        if name in self._import_aliases:
            return True
        if isinstance(self._current_scope, IRFunc) and name in self._current_scope.arg_names:
            return True
        for scope in {self._current_scope, self._enclosing_module()}:
            if scope is None:
                continue
            for stmt in self.scope_manager.get_ir(scope, "ir") or ():
                if (
                    isinstance(stmt, IRLoadAttr)
                    and stmt.get_lval().id == name
                    and stmt.get_attr()[:1].isupper()
                ):
                    return True
                if not isinstance(stmt, (IRAssign, IRCopy)):
                    continue
                target = stmt.get_lval()
                value = stmt.get_rval()
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(value, ast.Name)
                    and self._raise_name_may_be_a_class(value.id, seen)
                ):
                    return True
        return False

    def _translate_with_enter(
        self, context_manager_var: "Variable", target_var: "Variable"
    ) -> List["Constraint"]:
        """Generate constraints for context manager __enter__.
        Used for: with obj as target: ...
        Generates: temp = obj.__enter__; target = temp()
        """
        constraints = []

        enter_method_var = self._make_variable(
            f"$optional_callee@enter:{stable_token(context_manager_var)}"
        )
        call_stmt = IRCall(ast.parse(f"[{target_var}] = {context_manager_var}.__enter__()").body[0])
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=context_manager_var,
                attr="__enter__",
                target=enter_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=enter_method_var, args=(), kwargs=(), target=target_var, call_site=call_site
            )
        )

        return constraints

    def _translate_with_exit(self, context_manager_var: "Variable") -> List["Constraint"]:
        """Generate constraints for context manager __exit__.
        Used for: with obj: ... (at exit)
        Generates: temp = obj.__exit__; temp(None, None, None)
        """
        constraints = []

        exit_method_var = self._make_variable(
            f"$optional_callee@exit:{stable_token(context_manager_var)}"
        )
        call_stmt = IRCall(
            ast.parse(f"{context_manager_var}.__exit__(None, None, None)").body[0].value
        )
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=context_manager_var,
                attr="__exit__",
                target=exit_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=exit_method_var, args=(), kwargs=(), target=None, call_site=call_site
            )
        )

        return constraints

    def _translate_iter(
        self, iterable_var: "Variable", target_var: "Variable"
    ) -> List["Constraint"]:
        """Generate constraints for iterator creation.
        Used for: for item in obj: ...
        Generates: iter_temp = obj.__iter__; target = iter_temp()
        """
        constraints = []

        iter_method_var = self._make_variable(f"$optional_callee@iter:{stable_token(iterable_var)}")
        call_stmt = IRCall(ast.parse(f"[{target_var}] = {iterable_var}.__iter__()").body[0])
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=iterable_var,
                attr="__iter__",
                target=iter_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=iter_method_var, args=(), kwargs=(), target=target_var, call_site=call_site
            )
        )

        return constraints

    def _translate_next(
        self, iterator_var: "Variable", target_var: "Variable"
    ) -> List["Constraint"]:
        """Generate constraints for iterator next."""
        constraints = []

        next_method_var = self._make_variable(f"$optional_callee@next:{stable_token(iterator_var)}")
        call_stmt = IRCall(ast.parse(f"[{target_var}] = {iterator_var}.__next__()").body[0])
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=iterator_var,
                attr="__next__",
                target=next_method_var,
                call_site=call_site,
            )
        )

        constraints.append(
            CallConstraint(
                callee=next_method_var, args=(), kwargs=(), target=target_var, call_site=call_site
            )
        )

        return constraints

    def _translate_binary_op(
        self, left_var: "Variable", right_var: "Variable", target_var: "Variable", op: ast.operator
    ) -> List["Constraint"]:
        constraints = []

        # ``BINOP_TABLE`` is keyed by AST *classes*; look up with ``type(op)``
        # (previously this compared a class against an instance and therefore
        # never matched, so ``a / b`` and friends were never modelled as dunder
        # calls -- which silently broke e.g. ``Path(a) / b``).
        op_name = BINOP_TABLE.get(type(op), None)
        if not op_name:
            return constraints

        # Optional protocol hook: an operand without this dunder (``int + int``)
        # is not an analysis gap, so do not emit unknown-callee diagnostics.
        token = stable_token(left_var)
        method_var = self._make_variable(f"$optional_callee@binop:{op_name}@{token}")

        # Syntactic placeholder only: three-address temporaries such as
        # ``$tmp_0`` are not valid Python identifiers, and IRCall requires a
        # bare-name callee, so the rendered call uses neutral names.
        call_stmt = IRCall(
            ast.Call(
                func=ast.Name(id=op_name, ctx=ast.Load()),
                args=[ast.Name(id="_right", ctx=ast.Load())],
                keywords=[],
            )
        )
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=left_var,
                attr=op_name,
                target=method_var,
                call_site=call_site,
            )
        )
        constraints.append(
            CallConstraint(
                callee=method_var,
                args=(right_var,),
                kwargs=(),
                target=target_var,
                call_site=call_site,
            )
        )

        rop_name = REFLECTED_BINOP_TABLE.get(type(op), None)
        if rop_name is not None:
            rtoken = stable_token(right_var)
            rmethod_var = self._make_variable(f"$optional_callee@rbinop:{rop_name}@{rtoken}")
            rcall_stmt = IRCall(
                ast.Call(
                    func=ast.Name(id=rop_name, ctx=ast.Load()),
                    args=[ast.Name(id="_left", ctx=ast.Load())],
                    keywords=[],
                )
            )
            rcall_site = CallSite(statement=rcall_stmt, scope_name=self._get_current_scope_label())
            constraints.append(
                AttrReadConstraint(
                    base=right_var,
                    attr=rop_name,
                    target=rmethod_var,
                    call_site=rcall_site,
                )
            )
            constraints.append(
                CallConstraint(
                    callee=rmethod_var,
                    args=(left_var,),
                    kwargs=(),
                    target=target_var,
                    call_site=rcall_site,
                )
            )

        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints

    def _translate_unary_op(
        self,
        operand_var: "Variable",
        target_var: "Variable",
        op: ast.unaryop,
        stmt: "IRAssign",
    ) -> List["Constraint"]:
        constraints = []

        if isinstance(op, ast.Not):
            constraints.extend(self._translate_truthiness(operand_var, stmt))
            rval = stmt.get_rval()
            if isinstance(rval, ast.UnaryOp) and isinstance(rval.operand, ast.Constant):
                outcomes = (not bool(rval.operand.value),)
            else:
                outcomes = (False, True)
            for outcome in outcomes:
                bool_assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=target_var.name, ctx=ast.Store())],
                        value=ast.Constant(value=outcome),
                    )
                )
                constraints.append(
                    AllocConstraint(
                        target=target_var,
                        alloc_site=AllocSite.from_ir_node(bool_assign, AllocKind.CONSTANT),
                    )
                )
            return constraints

        op_name = UNARYOP_TABLE.get(type(op), None)
        if not op_name:
            return constraints

        token = stable_token(operand_var)
        method_var = self._make_variable(f"$optional_callee@unaryop:{op_name}@{token}")
        call_stmt = IRCall(
            ast.Call(func=ast.Name(id=op_name, ctx=ast.Load()), args=[], keywords=[])
        )
        call_site = CallSite(statement=call_stmt, scope_name=self._get_current_scope_label())
        constraints.append(
            AttrReadConstraint(
                base=operand_var,
                attr=op_name,
                target=method_var,
                call_site=call_site,
            )
        )
        constraints.append(
            CallConstraint(
                callee=method_var, args=(), kwargs=(), target=target_var, call_site=call_site
            )
        )

        if (
            isinstance(self._current_scope, IRClass) and not target_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(target_var)

        return constraints
