"""Core IR-to-constraint translator coordinating SSA, scopes, and statement dispatch."""

from __future__ import annotations

import ast
import logging
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING, Union

from pyflow.analysis.alias.kcfa.ir.frame_slots import CAUGHT_EXC_VAR, RAISED_EXC_VAR
from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRAssign,
    IRAwait,
    IRCall,
    IRCatchException,
    IRClass,
    IRCopy,
    IRDel,
    IRFunc,
    IRImport,
    IRLoadAttr,
    IRLoadSubscr,
    IRModule,
    IRRaise,
    IRReturn,
    IRScope,
    IRStatement,
    IRStoreAttr,
    IRStoreSubscr,
    IRYield,
    JumpIfFalse,
    JumpIfTrue,
    Label,
)

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..config import Config
from ..constraints import (
    AllocConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
    GuardNarrowConstraint,
    SemanticGapConstraint,
)
from ..context import CallSite
from ..heap_model import attr
from ..object import AllocKind, AllocSite
from ..ssa_builder import may_raise_implicitly
from ..stable_key import stable_token
from ..variable import Variable, VariableFactory, VariableKind

from .assignments import _AssignmentsTranslationMixin
from .definitions import _DefinitionsTranslationMixin
from .control_and_ops import _ControlAndOpsTranslationMixin

logger = logging.getLogger(__name__)
__all__ = ["IRTranslator"]


class IRTranslator(
    _AssignmentsTranslationMixin,
    _DefinitionsTranslationMixin,
    _ControlAndOpsTranslationMixin,
):
    """Translates IR to pointer constraints."""

    _ENUM_BASE_NAMES = {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}

    def __init__(self, config: "Config"):
        self.config = config
        self._var_factory = VariableFactory()
        self._current_scope: Optional["IRScope"] = None
        self._current_module: Optional["IRModule"] = None
        self._scope_constraints: Dict[IRScope, List["Constraint"]] = {}
        self._import_depth = 0  # Track import depth for recursion limit
        self._local_vars: Dict[IRScope, Set[str]] = defaultdict(set)
        self._class_used_variables: Dict[IRClass, List["Variable"]] = {}
        self._class_base_variables: Dict[IRClass, Tuple["Variable", ...]] = {}
        self._class_metaclass_variables: Dict[IRClass, Tuple["Variable", ...]] = {}
        self._class_keyword_variables: Dict[
            IRClass, Tuple[Tuple[Optional[str], "Variable"], ...]
        ] = {}
        self._enum_value_variables: Dict[Tuple[IRClass, str], str] = {}
        self._import_aliases_by_module: Dict[Optional["IRScope"], Dict[str, str]] = defaultdict(
            dict
        )
        self._active_ssa_reads: Dict[str, Variable] = {}
        self._active_ssa_writes: Dict[str, Variable] = {}
        self._active_ssa_eligible: Set[str] = set()
        self._ssa_live_variables: Dict[IRScope, Dict[str, Tuple[Variable, ...]]] = {}
        self._func_binders_cache: Dict[IRFunc, Set[str]] = {}

        from pyflow.analysis.alias.kcfa.world import World

        self.world = World()
        if not hasattr(self.world, "scope_manager"):
            self.world.setup()
        self.scope_manager = self.world.scope_manager
        self.namespace_manager = self.world.namespace_manager

    @property
    def _import_aliases(self) -> Dict[str, str]:
        module = self._enclosing_module() or self._current_scope
        return self._import_aliases_by_module[module]

    def translate_function(self, func: IRFunc) -> List["Constraint"]:
        constraints = []

        # avoid infinite recursion
        if func in self._scope_constraints:
            return self._scope_constraints[func]

        self._current_scope = func
        locals_set = self._local_vars.setdefault(func, set())
        locals_set.update(func.get_arg_names())
        outer_nonlocals = set(func.get_nonlocal_vars())
        outer_globals = set(func.get_global_vars())
        for child in self.scope_manager.get_subscopes(func):
            if isinstance(child, IRFunc):
                for nl_name in child.get_nonlocal_vars():
                    if nl_name not in outer_nonlocals and nl_name not in outer_globals:
                        locals_set.add(nl_name)
        stmts = self.scope_manager.get_ir(func, "ir")
        if stmts is not None:
            locals_set.update(self._collect_scope_binders(stmts, func))
            self._translate_scope_with_ssa(func, list(stmts), constraints)

        self._scope_constraints[func] = constraints
        return constraints

    def translate_module(
        self, module: IRModule, import_stmt: Optional["IRImport"] = None
    ) -> List["Constraint"]:
        assert isinstance(module, IRModule), f"Module is not an IRModule: {type(module)}"

        # avoid infinite recursion
        if module in self._scope_constraints:
            return self._scope_constraints[module]

        constraints = []
        ir = self.scope_manager.get_ir(module, "ir")

        if ir is not None:
            self._current_scope = module
            self._current_module = module
            self._translate_scope_with_ssa(module, list(ir), constraints)

            self._scope_constraints[module] = constraints

        return constraints

    def get_ssa_live_variables(self, ir_scope: IRScope) -> Dict[str, Tuple[Variable, ...]]:
        """Return recorded exit/live SSA bindings per source name for ``ir_scope``."""
        return self._ssa_live_variables.get(ir_scope, {})

    def _translate_scope_with_ssa(
        self,
        scope: Union[IRFunc, IRModule],
        statements: List["IRStatement"],
        constraints: List["Constraint"],
    ) -> None:
        if not getattr(self.config, "flow_sensitive_ssa", True):
            self._translate_statements(statements, constraints)
            return

        from ..ssa_builder import build_ssa_scope_plan

        plan = build_ssa_scope_plan(
            scope=scope,
            statements=statements,
            scope_manager=self.scope_manager,
            variable_factory=self._var_factory,
            resolve_kind=self._resolve_variable_kind,
        )
        if plan is None:
            self._translate_statements(statements, constraints)
            return

        if plan.live_variables:
            self._ssa_live_variables[scope] = {
                name: tuple(vars_set) for name, vars_set in plan.live_variables.items()
            }

        prev_eligible = self._active_ssa_eligible
        prev_reads = self._active_ssa_reads
        prev_writes = self._active_ssa_writes
        self._active_ssa_eligible = set(plan.eligible_vars)
        try:
            for stmt_idx, stmt in plan.reachable_stmts:
                self._active_ssa_reads = plan.stmt_reads.get(stmt_idx, {})
                self._active_ssa_writes = plan.stmt_writes.get(stmt_idx, {})
                constraints.extend(self._process_stmt(stmt))
        finally:
            self._active_ssa_eligible = prev_eligible
            self._active_ssa_reads = prev_reads
            self._active_ssa_writes = prev_writes

        for src_var, tgt_var, site in plan.phi_copies:
            constraints.append(CopyConstraint(source=src_var, target=tgt_var, site=site))
        for (
            src_var,
            tgt_var,
            excl_none,
            type_vars,
            req_callable,
            excl_type_vars,
            site,
        ) in plan.guard_copies:
            constraints.append(
                GuardNarrowConstraint(
                    source=src_var,
                    target=tgt_var,
                    exclude_none=excl_none,
                    type_vars=type_vars,
                    require_callable=req_callable,
                    site=site,
                    excluded_type_vars=excl_type_vars,
                )
            )
        for src_var, tgt_var, site in plan.module_publish_copies:
            constraints.append(CopyConstraint(source=src_var, target=tgt_var, site=site))

        self._connect_exception_handlers(statements, constraints)

    def _connect_exception_handlers(
        self, statements: List["IRStatement"], constraints: List["Constraint"]
    ) -> None:
        """Connect try bodies to explicit ``except`` handlers (skipping ``finally`` cleanup)."""
        positions = {
            stmt: index for index, stmt in enumerate(statements) if isinstance(stmt, Label)
        }
        handlers = [
            stmt
            for stmt in statements
            if isinstance(stmt, IRCatchException)
            and (stmt.exception is not None or stmt.exception_ast is not None)
        ]
        if not handlers:
            return
        caught = self._make_variable(CAUGHT_EXC_VAR)
        raised = self._make_variable(RAISED_EXC_VAR)
        for handler in handlers:
            start = positions.get(handler.from_label)
            end = positions.get(handler.to_label)
            if start is None or end is None or end <= start:
                continue
            body = statements[start + 1 : end]
            for stmt in body:
                if isinstance(stmt, IRRaise) or may_raise_implicitly(stmt):
                    constraints.append(CopyConstraint(source=raised, target=caught))
            implicit_operations = (
                []
                if getattr(handler.exception_ast, "_pyflow_with_cleanup", False)
                else [stmt for stmt in body if may_raise_implicitly(stmt)]
            )
            if implicit_operations:
                constraints.append(
                    AllocConstraint(
                        target=caught,
                        alloc_site=AllocSite.from_ir_node(
                            implicit_operations[0], AllocKind.UNKNOWN
                        ),
                    )
                )
                inferred_types = self._infer_implicit_exception_names(
                    implicit_operations, handler.exception
                )
                for exc_name in inferred_types:
                    constraints.append(
                        CallConstraint(
                            callee=Variable(exc_name, VariableKind.GLOBAL),
                            args=(),
                            kwargs=(),
                            target=caught,
                            call_site=CallSite(
                                statement=implicit_operations[0],
                                scope_name=self._get_current_scope_label(),
                            ),
                        )
                    )
                constraints.append(
                    SemanticGapConstraint(
                        target=caught,
                        kind="implicit_exceptions_unmodeled",
                        message="implicit exception values are not modeled for this handler",
                    )
                )

    @staticmethod
    def _infer_implicit_exception_names(
        implicit_operations: Sequence[IRStatement],
        caught_types: Optional[Sequence[str]],
    ) -> Tuple[str, ...]:
        """Infer plausible built-in exception classes for implicit-raising statements."""
        candidates: List[str] = []
        for stmt in implicit_operations:
            if isinstance(stmt, IRLoadAttr):
                candidates.append("AttributeError")
            elif isinstance(stmt, IRLoadSubscr):
                candidates.extend(("KeyError", "IndexError", "TypeError"))
            elif isinstance(stmt, IRClass):
                candidates.append("TypeError")
            else:
                candidates.extend(
                    (
                        "ValueError",
                        "TypeError",
                        "RuntimeError",
                        "OSError",
                        "ZeroDivisionError",
                        "StopIteration",
                    )
                )
        deduped = [name for name in dict.fromkeys(candidates) if name in BUILTIN_EXCEPTION_NAMES]
        if caught_types:
            explicit = [
                name
                for name in caught_types
                if isinstance(name, str) and name in BUILTIN_EXCEPTION_NAMES
            ]
            narrowed = [name for name in deduped if name in explicit]
            if narrowed:
                return tuple(narrowed)
            if explicit and not any(
                name in {"Exception", "BaseException", "LookupError", "ArithmeticError"}
                for name in explicit
            ):
                return tuple(explicit)
        return tuple(deduped[:4])

    def _class_has_enum_base(self, cls_stmt: IRClass) -> bool:
        """Recognize ``class C(Enum)`` even when the base is a temporary."""
        module = self._enclosing_module()
        module_ir = self.scope_manager.get_ir(module, "ir") if module is not None else ()
        loads = {}
        for statement in module_ir or ():
            if isinstance(statement, IRLoadAttr):
                loads[statement.get_lval().id] = statement.get_attr()
        for base in cls_stmt.get_bases():
            name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
            if name in self._ENUM_BASE_NAMES:
                return True
            if name in loads and loads[name] in self._ENUM_BASE_NAMES:
                return True
        return False

    def _translate_statements(
        self, statements: List["IRStatement"], constraints: List["Constraint"]
    ) -> None:
        """Translate statements and connect try bodies to their handler bindings."""
        for stmt in statements:
            constraints.extend(self._process_stmt(stmt))

        self._connect_exception_handlers(statements, constraints)

    def translate_class(self, cls_stmt: IRClass) -> Tuple[Variable, List["Constraint"]]:
        """Translate class definition: allocate class object and bind methods."""
        assert isinstance(cls_stmt, IRClass), f"Class is not an IRClass: {type(cls_stmt)}"

        if cls_stmt in self._scope_constraints:
            return self._scope_constraints[cls_stmt]

        constraints = []
        old_used_variables = getattr(self, "used_variables", [])
        self.used_variables = []
        irs = self.scope_manager.get_ir(cls_stmt, "ir")

        if irs is not None:
            old_scope = self._current_scope
            self._current_scope = cls_stmt
            self._local_vars.setdefault(cls_stmt, set()).update(
                self._collect_scope_binders(irs, cls_stmt)
            )
            is_enum = self._class_has_enum_base(cls_stmt)
            class_statements = []
            for stmt in irs:
                if is_enum and isinstance(stmt, (IRCopy, IRAssign)):
                    lval = stmt.get_lval()
                    member_name = getattr(lval, "id", None)
                    if (
                        member_name
                        and member_name.isidentifier()
                        and not member_name.startswith("_")
                    ):
                        # Enum members are created by the solver's enum
                        # model; keeping the raw class-body value in the class
                        # namespace makes ``E.A`` also point to ``1``.
                        # Translate the value into a synthetic variable so the
                        # enum model can still pass it to __init__/__new__.
                        synthetic = f"$enum_value@{stable_token(cls_stmt)}:{member_name}"
                        original = stmt.get_ast()
                        renamed = ast.Assign(
                            targets=[ast.Name(id=synthetic, ctx=ast.Store())],
                            value=original.value,
                        )
                        class_statements.append(
                            IRAssign(renamed) if isinstance(stmt, IRAssign) else IRCopy(renamed)
                        )
                        self._enum_value_variables[(cls_stmt, member_name)] = synthetic
                        continue
                class_statements.append(stmt)
            self._translate_statements(class_statements, constraints)
            self._current_scope = old_scope

            self._class_used_variables[cls_stmt] = list(self.used_variables)
            self.used_variables = old_used_variables
            self._scope_constraints[cls_stmt] = constraints

        return constraints

    def get_enum_value_variable(self, cls_stmt: IRClass, member_name: str) -> Optional[str]:
        return self._enum_value_variables.get((cls_stmt, member_name))

    def get_class_used_variables(self, cls_stmt: IRClass) -> List["Variable"]:
        return self._class_used_variables.get(cls_stmt, [])

    def get_class_base_variables(self, cls_stmt: IRClass) -> Tuple["Variable", ...]:
        return self._class_base_variables.get(cls_stmt, ())

    def get_class_metaclass_variables(self, cls_stmt: IRClass) -> Tuple["Variable", ...]:
        return self._class_metaclass_variables.get(cls_stmt, ())

    def get_class_keyword_variables(
        self, cls_stmt: IRClass
    ) -> Tuple[Tuple[Optional[str], "Variable"], ...]:
        return self._class_keyword_variables.get(cls_stmt, ())

    def _resolve_variable_kind(self, name: str) -> VariableKind:
        if self._current_scope is None:
            raise RuntimeError("No active scope for variable creation")

        # Check for temporary variables first (applies to all scopes)
        if name.startswith("$"):
            kind = VariableKind.TEMPORARY
        elif isinstance(self._current_scope, IRModule):
            kind = VariableKind.GLOBAL
        elif isinstance(self._current_scope, IRFunc):
            if name == "__class__" and isinstance(
                self.scope_manager.father.get(self._current_scope), IRClass
            ):
                return VariableKind.CELL
            locals_in_scope = self._local_vars.get(self._current_scope, set())
            if name in self._current_scope.get_nonlocal_vars():
                kind = VariableKind.NONLOCAL
            elif name in self._current_scope.get_global_vars():
                kind = VariableKind.GLOBAL
            elif name in locals_in_scope or name in self._current_scope.arg_names:
                kind = VariableKind.LOCAL
            else:
                enclosing_kind = self._resolve_enclosing_variable_kind(name)
                if enclosing_kind is not None:
                    kind = enclosing_kind
                elif name in self._current_scope.get_cell_vars():
                    kind = VariableKind.CELL
                else:
                    # Treat unresolved names as globals (module-level)
                    kind = VariableKind.GLOBAL
        elif isinstance(self._current_scope, IRClass):
            locals_in_scope = self._local_vars.get(self._current_scope, set())
            if name in locals_in_scope:
                kind = VariableKind.LOCAL
            else:
                enclosing_kind = self._resolve_enclosing_variable_kind(name)
                if enclosing_kind is not None:
                    kind = enclosing_kind
                else:
                    kind = VariableKind.GLOBAL
        elif name in self._current_scope.get_nonlocal_vars():
            kind = VariableKind.NONLOCAL
        elif name in self._current_scope.get_global_vars():
            kind = VariableKind.GLOBAL
        else:
            kind = VariableKind.LOCAL
        return kind

    def _make_variable(self, name: str, *, for_store: bool = False) -> "Variable":
        if for_store and name in self._active_ssa_writes:
            return self._active_ssa_writes[name]
        if not for_store and name in self._active_ssa_reads:
            return self._active_ssa_reads[name]
        return self._var_factory.make_variable(name=name, kind=self._resolve_variable_kind(name))

    @staticmethod
    def _collect_scope_binders(stmts, scope: IRScope) -> Set[str]:
        """Collect variable names locally bound by statements in ``scope``."""
        binders: Set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, IRFunc):
                binders.add(stmt.name)
                if stmt.name.startswith("$func_"):
                    binders.update(stmt.get_nonlocal_vars())
            elif isinstance(stmt, IRClass):
                binders.add(stmt.name)
            elif isinstance(stmt, IRImport):
                if stmt.asname is not None:
                    binders.add(stmt.asname)
                elif stmt.name and stmt.name != "*":
                    binders.add(stmt.name.split(".", 1)[0])
            else:
                binders.update(stmt.get_stores())
        if isinstance(scope, IRFunc):
            binders.difference_update(scope.get_global_vars())
            binders.difference_update(scope.get_nonlocal_vars())
        return {name for name in binders if name and name.isidentifier()}

    def _register_local_var(self, name_or_var: Optional[Union[str, "Variable"]]) -> None:
        if not name_or_var:
            return
        if not isinstance(self._current_scope, (IRFunc, IRClass)):
            return
        if isinstance(name_or_var, str):
            name = name_or_var
            is_temporary = not name.isidentifier()
        else:
            name = name_or_var.name
            is_temporary = name_or_var.is_temporary
        if not name:
            return
        if is_temporary:
            return
        locals_set = self._local_vars.setdefault(self._current_scope, set())
        locals_set.add(name)

    def _scope_binds_name(self, name: str) -> bool:
        scope = self._current_scope
        if isinstance(scope, IRFunc):
            if (
                name in scope.arg_names
                or name in scope.get_global_vars()
                or name in scope.get_nonlocal_vars()
            ):
                return True
            return name in self._local_vars.get(scope, set())
        if isinstance(scope, IRClass) and name in self._local_vars.get(scope, set()):
            return True
        if scope is not None and hasattr(self.scope_manager, "scope_ir"):
            return any(
                name in (stmt.get_stores() or ())
                for stmt in self.scope_manager.get_ir(scope, "ir") or ()
            )
        return False

    def _process_stmt(self, stmt: IRStatement) -> List["Constraint"]:
        ret = []

        if isinstance(stmt, IRCopy):
            ret = self._translate_copy(stmt)
        elif isinstance(stmt, IRAssign):
            ret = self._translate_assign(stmt)
        elif isinstance(stmt, IRLoadAttr):
            ret = self._translate_load_attr(stmt)
        elif isinstance(stmt, IRStoreAttr):
            ret = self._translate_store_attr(stmt)
        elif isinstance(stmt, IRCall):
            ret = self._translate_call(stmt)
        elif isinstance(stmt, IRReturn):
            ret = self._translate_return(stmt)
        elif isinstance(stmt, IRRaise):
            ret = self._translate_raise(stmt)
        elif isinstance(stmt, (JumpIfTrue, JumpIfFalse)):
            test = stmt.test
            while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test = test.operand
            if isinstance(test, ast.Name):
                if test.id.startswith("$nondet_"):
                    return ret
                ret.extend(self._translate_truthiness(self._make_variable(test.id), stmt))
            else:
                ret.append(
                    SemanticGapConstraint(
                        kind="truthiness_test_unmodeled",
                        message=f"branch truthiness test was not modeled: {ast.unparse(stmt.test)}",
                    )
                )
        elif isinstance(stmt, IRDel):
            ret = self._translate_delete(stmt)
        elif isinstance(stmt, IRLoadSubscr):
            ret = self._translate_load_subscr(stmt)
        elif isinstance(stmt, IRStoreSubscr):
            ret = self._translate_store_subscr(stmt)
        elif isinstance(stmt, IRFunc):
            _, ret = self._translate_function_def(stmt)
        elif isinstance(stmt, IRClass):
            _, ret = self._translate_class_def(stmt)
        elif isinstance(stmt, IRImport):
            ret = self._translate_import(stmt)
        elif isinstance(stmt, IRYield):
            ret = self._translate_yield(stmt)
        elif isinstance(stmt, IRAwait):
            ret = self._translate_await(stmt)

        for c in ret:
            assert isinstance(
                c, Constraint
            ), f"Constraint is not a constraint: {type(c)}, stmt: {stmt}"

        # Calls and descriptor-aware attribute operations already retain a
        # CallSite.  The simpler Andersen constraints historically discarded
        # their originating IR instruction, which made precise security
        # diagnostics impossible.  Attach it centrally so constraints created
        # by helpers and protocol lowering receive the same provenance.
        ret = [
            replace(c, site=stmt) if hasattr(c, "site") and getattr(c, "site") is None else c
            for c in ret
        ]

        return ret
