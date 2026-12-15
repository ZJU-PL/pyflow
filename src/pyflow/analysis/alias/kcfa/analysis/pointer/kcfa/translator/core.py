"""AST-free canonical IR-to-constraint translator (Phase D)."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AllocSlice,
    Annotate,
    AssignConst,
    Await,
    BinaryOp,
    Branch,
    Call,
    CompareOp,
    ConstOperand,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    DeleteVar,
    Exit,
    FormatString,
    GuardNarrow,
    IRInstr,
    IRScopeGraph,
    ImportModule,
    LoadAttr,
    LoadSubscr,
    MakeClass,
    MakeFunc,
    Operand,
    Phi,
    Raise,
    Reg,
    Return,
    StorageKind,
    StoreAttr,
    StoreSubscr,
    Terminator,
    TruthCheck,
    UnaryOp,
    WrapExceptionGroup,
    Yield,
)
from pyflow.ir.canonical.frame_slots import CAUGHT_EXC_VAR, RAISED_EXC_VAR

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..config import Config
from ..constraints import (
    AllocConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
    SemanticGapConstraint,
)
from ..context import CallSite
from ..object import AllocKind, AllocSite
from ..stable_key import stable_token
from ..variable import Variable, VariableFactory, VariableKind
from .assignments import _AssignmentsTranslationMixin
from .control_and_ops import _ControlAndOpsTranslationMixin
from .definitions import _DefinitionsTranslationMixin

logger = logging.getLogger(__name__)
__all__ = ["IRTranslator"]

_IMPLICIT_RAISING_INSTRS = (
    Await,
    BinaryOp,
    Call,
    CompareOp,
    Copy,
    DeleteAttr,
    DeleteSubscr,
    ImportModule,
    LoadAttr,
    LoadSubscr,
    MakeClass,
    MakeFunc,
    StoreAttr,
    StoreSubscr,
    Yield,
)


class IRTranslator(
    _AssignmentsTranslationMixin,
    _DefinitionsTranslationMixin,
    _ControlAndOpsTranslationMixin,
):
    """Translates AST-free canonical ``IRScopeGraph`` scopes to pointer constraints."""

    _ENUM_BASE_NAMES = frozenset({"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"})

    def __init__(self, config: "Config"):
        self.config = config
        self._var_factory = VariableFactory()
        self._current_scope: Optional[object] = None
        self._current_module: Optional[object] = None
        self._current_graph: Optional[IRScopeGraph] = None
        self._scope_constraints: Dict[object, List[Constraint]] = {}
        self._materialized_graphs: Dict[str, IRScopeGraph] = {}
        self._local_vars: Dict[object, Set[str]] = defaultdict(set)
        self._subscope_graphs: Dict[str, IRScopeGraph] = {}
        self._subscope_parents: Dict[object, object] = {}
        self._scope_const_values: Dict[Reg, object] = {}
        self._scope_slices: Dict[Reg, AllocSlice] = {}
        self._truth_builtins: Dict[IRScopeGraph, Variable] = {}
        self._optional_callees: Dict[IRScopeGraph, Set[Reg]] = {}

        self._class_used_variables: Dict[object, List[Variable]] = {}
        self._class_base_variables: Dict[object, Tuple[Variable, ...]] = {}
        self._class_metaclass_variables: Dict[object, Tuple[Variable, ...]] = {}
        self._class_keyword_variables: Dict[object, Tuple[Tuple[Optional[str], Variable], ...]] = {}
        self._enum_value_variables: Dict[Tuple[object, str], str] = {}
        self._import_aliases_by_module: Dict[Optional[object], Dict[str, str]] = defaultdict(dict)
        self._ssa_live_variables: Dict[object, Dict[str, Tuple[Variable, ...]]] = {}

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

    def _bind_materialized_subscopes(
        self, parent_key: object, scope_graph: IRScopeGraph, session: object
    ) -> None:
        for sub in scope_graph.subscopes:
            self._subscope_graphs[sub.qualname] = sub
            self._subscope_parents[sub] = parent_key
            self.scope_manager.set_ir(sub, "canonical_ir", sub)
            self.scope_manager.set_ir(sub, "lexical_info", sub.lexical)
            self.scope_manager.set_ir(sub, "lowering_session", session)
            self.scope_manager.father.setdefault(sub, parent_key)
            self.scope_manager.scopes.add(sub)
            self.scope_manager.names2scope[sub.qualname] = sub
            self.scope_manager.subscope_idx[(parent_key, sub.name)] = sub
            children = self.scope_manager.subscopes.setdefault(parent_key, [])
            if sub not in children:
                children.append(sub)
            self._bind_materialized_subscopes(sub, sub, session)

    def _get_canonical_graph(self, scope: object) -> Optional[IRScopeGraph]:
        if isinstance(scope, IRScopeGraph):
            graph = scope
        else:
            graph = self.scope_manager.get_ir(scope, "canonical_ir")
        if not isinstance(graph, IRScopeGraph):
            return None
        if not graph.deferred:
            return graph
        cached = self._materialized_graphs.get(graph.qualname)
        if cached is not None:
            return cached
        session = self.scope_manager.get_ir(scope, "lowering_session")
        if session is None:
            return graph
        materialized = session.materialize(graph.qualname)
        if not isinstance(materialized, IRScopeGraph) or materialized.deferred:
            return graph
        self._materialized_graphs[graph.qualname] = materialized
        self.scope_manager.set_ir(scope, "canonical_ir", materialized)
        self.scope_manager.set_ir(materialized, "canonical_ir", materialized)
        self.scope_manager.set_ir(materialized, "lowering_session", session)
        self._subscope_graphs[materialized.qualname] = materialized
        parent = self._subscope_parents.get(scope) or self.scope_manager.father.get(scope)
        if parent is not None:
            self._subscope_parents[materialized] = parent
        self._bind_materialized_subscopes(scope, materialized, session)
        return materialized

    def _register_subscopes(self, graph: IRScopeGraph) -> None:
        self._subscope_graphs[graph.qualname] = graph
        for sub in graph.subscopes:
            self._subscope_parents[sub] = graph
            self._register_subscopes(sub)

    def _var_from_reg(self, reg: Reg, graph: Optional[IRScopeGraph] = None) -> Variable:
        g = graph or self._current_graph
        ssa_enabled = bool(getattr(self.config, "flow_sensitive_ssa", True))
        if reg.storage is StorageKind.TEMPORARY:
            return self._var_factory.make_variable(reg.name, VariableKind.TEMPORARY)
        if reg.storage is StorageKind.GLOBAL_SLOT:
            return self._var_factory.make_variable(reg.name, VariableKind.GLOBAL)
        if reg.storage is StorageKind.PARAM:
            return self._var_factory.make_variable(reg.name, VariableKind.LOCAL, ssa_version=None)
        if reg.storage is StorageKind.LOCAL_SSA:
            base_kind = (
                VariableKind.GLOBAL
                if (g is not None and g.lexical.kind == "module")
                else VariableKind.LOCAL
            )
            ver = reg.version if ssa_enabled else None
            return self._var_factory.make_variable(reg.name, base_kind, ssa_version=ver)
        if reg.storage is StorageKind.CLASS_SLOT:
            self._register_local_var(reg.name)
            return self._var_factory.make_variable(reg.name, VariableKind.LOCAL)
        # StorageKind.CELL_SLOT
        if g is not None:
            if reg.name in g.lexical.nonlocals:
                return self._var_factory.make_variable(reg.name, VariableKind.NONLOCAL)
            if reg.name in g.lexical.locals:
                return self._var_factory.make_variable(reg.name, VariableKind.LOCAL)
            enclosing_kind = self._resolve_enclosing_variable_kind(reg.name)
            if enclosing_kind is not None:
                return self._var_factory.make_variable(reg.name, enclosing_kind)
        return self._var_factory.make_variable(reg.name, VariableKind.CELL)

    def _make_variable(self, name: str, *, for_store: bool = False) -> Variable:
        if name.startswith("$"):
            return self._var_factory.make_variable(name, VariableKind.TEMPORARY)
        g = self._current_graph
        if g is not None:
            if name in g.lexical.globals or g.lexical.kind == "module":
                return self._var_factory.make_variable(name, VariableKind.GLOBAL)
            if name in g.lexical.nonlocals:
                return self._var_factory.make_variable(name, VariableKind.NONLOCAL)
            if name in g.lexical.locals or name in g.lexical.arg_names:
                return self._var_factory.make_variable(name, VariableKind.LOCAL)
            if name == "__class__" and self._is_in_class_method():
                return self._var_factory.make_variable(name, VariableKind.CELL)
            enclosing_kind = self._resolve_enclosing_variable_kind(name)
            if enclosing_kind is not None:
                return self._var_factory.make_variable(name, enclosing_kind)
            if name in g.lexical.free_vars or name in g.lexical.cell_vars:
                return self._var_factory.make_variable(name, VariableKind.CELL)
        return self._var_factory.make_variable(name, VariableKind.GLOBAL)

    def _operand_var(
        self,
        op: Operand,
        constraints: List[Constraint],
        site: object,
        tag: str,
    ) -> Variable:
        if isinstance(op, Reg):
            return self._var_from_reg(op)
        assert isinstance(op, ConstOperand)
        const_name = f"$const_{stable_token(site)}_{tag}"
        const_var = self._var_factory.make_variable(const_name, VariableKind.TEMPORARY)
        constraints.append(
            AllocConstraint(
                target=const_var,
                alloc_site=AllocSite.constant(op.value, token=const_name, site=site),
            )
        )
        return const_var

    def _record_ssa_live_for_scope(self, scope: object, graph: IRScopeGraph) -> None:
        if not getattr(self.config, "flow_sensitive_ssa", True):
            return
        if not graph.exit_live_regs:
            return
        live_map: Dict[str, List[Variable]] = defaultdict(list)
        if graph.lexical.kind == "module":
            for reg in graph.exit_live_regs:
                canon = self._var_factory.make_variable(
                    reg.name, VariableKind.GLOBAL, ssa_version=None
                )
                if canon not in live_map[reg.name]:
                    live_map[reg.name].append(canon)
        else:
            for reg in graph.exit_live_regs:
                var = self._var_from_reg(reg, graph)
                if var not in live_map[reg.name]:
                    live_map[reg.name].append(var)
        self._ssa_live_variables[scope] = {
            name: tuple(vars_list) for name, vars_list in live_map.items()
        }

    def get_ssa_live_variables(self, ir_scope: object) -> Dict[str, Tuple[Variable, ...]]:
        """Return recorded exit/live SSA bindings per source name for ``ir_scope``."""
        return self._ssa_live_variables.get(ir_scope, {})

    def translate_function(self, func: object) -> List[Constraint]:
        if func in self._scope_constraints:
            return self._scope_constraints[func]
        graph = self._get_canonical_graph(func)
        constraints: List[Constraint] = []
        if graph is None:
            self._scope_constraints[func] = constraints
            return constraints

        self._register_subscopes(graph)
        prev_scope, prev_graph = self._current_scope, self._current_graph
        self._current_scope = func
        self._current_graph = graph
        locals_set = self._local_vars.setdefault(func, set())
        locals_set.update(graph.lexical.locals)
        locals_set.update(graph.lexical.arg_names)
        self._scope_const_values = {}
        self._scope_slices = {}
        try:
            self._record_ssa_live_for_scope(func, graph)
            self._translate_graph_body(graph, constraints)
        finally:
            self._current_scope = prev_scope
            self._current_graph = prev_graph

        self._scope_constraints[func] = constraints
        return constraints

    def translate_module(
        self, module: object, import_stmt: Optional[object] = None
    ) -> List[Constraint]:
        if module in self._scope_constraints:
            return self._scope_constraints[module]
        graph = self._get_canonical_graph(module)
        constraints: List[Constraint] = []
        if graph is None:
            return constraints

        self._register_subscopes(graph)
        prev_scope, prev_mod, prev_graph = (
            self._current_scope,
            self._current_module,
            self._current_graph,
        )
        self._current_scope = module
        self._current_module = module
        self._current_graph = graph
        self._local_vars.setdefault(module, set()).update(graph.lexical.locals)
        self._scope_const_values = {}
        self._scope_slices = {}
        try:
            self._record_ssa_live_for_scope(module, graph)
            self._translate_graph_body(graph, constraints)
        finally:
            self._current_scope = prev_scope
            self._current_module = prev_mod
            self._current_graph = prev_graph

        self._scope_constraints[module] = constraints
        return constraints

    def translate_class(self, cls_stmt: object) -> List[Constraint]:
        if cls_stmt in self._scope_constraints:
            return self._scope_constraints[cls_stmt]
        graph = self._get_canonical_graph(cls_stmt)
        constraints: List[Constraint] = []
        if graph is None:
            return constraints

        self._register_subscopes(graph)
        old_used = getattr(self, "used_variables", [])
        self.used_variables: List[Variable] = []
        prev_scope, prev_graph = self._current_scope, self._current_graph
        self._current_scope = cls_stmt
        self._current_graph = graph
        self._local_vars.setdefault(cls_stmt, set()).update(graph.lexical.locals)
        self._scope_const_values = {}
        self._scope_slices = {}
        is_enum = self._class_has_enum_base(cls_stmt, graph)
        try:
            for blk in graph.blocks:
                for instr in blk.instrs:
                    translated_instr = self._rewrite_enum_target_if_needed(
                        cls_stmt, graph, instr, is_enum
                    )
                    constraints.extend(self._process_instr(translated_instr))
                constraints.extend(self._process_terminator(blk.terminator))
            self._connect_exception_edges(graph, constraints)
        finally:
            self._current_scope = prev_scope
            self._current_graph = prev_graph

        self._class_used_variables[cls_stmt] = list(self.used_variables)
        self.used_variables = old_used
        self._scope_constraints[cls_stmt] = constraints
        return constraints

    def translate_graph(
        self, graph: IRScopeGraph, *, target_scope: Optional[object] = None
    ) -> List[Constraint]:
        """Translate a standalone ``IRScopeGraph`` (used for dynamic ``eval``/``exec``)."""
        constraints: List[Constraint] = []
        self._register_subscopes(graph)
        prev_scope, prev_graph = self._current_scope, self._current_graph
        if target_scope is not None:
            self._current_scope = target_scope
        elif self._current_scope is None:
            self._current_scope = graph
        self._current_graph = graph
        self._scope_const_values = {}
        self._scope_slices = {}
        try:
            self._translate_graph_body(graph, constraints)
        finally:
            self._current_scope = prev_scope
            self._current_graph = prev_graph
        return constraints

    def _translate_graph_body(self, graph: IRScopeGraph, constraints: List[Constraint]) -> None:
        for blk in graph.blocks:
            for instr in blk.instrs:
                constraints.extend(self._process_instr(instr))
            constraints.extend(self._process_terminator(blk.terminator))
        self._connect_exception_edges(graph, constraints)

    def _rewrite_enum_target_if_needed(
        self,
        cls_stmt: object,
        graph: IRScopeGraph,
        instr: IRInstr,
        is_enum: bool,
    ) -> IRInstr:
        if not is_enum or isinstance(instr, Annotate):
            return instr
        tgt = getattr(instr, "target", None)
        if not isinstance(tgt, Reg) or tgt.storage is not StorageKind.CLASS_SLOT:
            return instr
        member_name = tgt.name
        if not (member_name and member_name.isidentifier() and not member_name.startswith("_")):
            return instr
        # Preserve raw enum value in synthetic temporary while letting solver build EnumMemberObject.
        synthetic = f"$enum_value@{stable_token(cls_stmt)}:{member_name}"
        self._enum_value_variables[(cls_stmt, member_name)] = synthetic
        self._enum_value_variables[(graph, member_name)] = synthetic
        new_tgt = Reg(synthetic, version=None, storage=StorageKind.TEMPORARY)
        return replace(instr, target=new_tgt)

    def _class_has_enum_base(self, cls_stmt: object, graph: IRScopeGraph) -> bool:
        meta = graph.class_meta
        if meta is None:
            return False
        for base_op, _ in meta.bases:
            if isinstance(base_op, Reg) and base_op.name in self._ENUM_BASE_NAMES:
                return True
        parent = self.scope_manager.father.get(cls_stmt) if cls_stmt is not None else None
        parent_graph = self._get_canonical_graph(parent) if parent is not None else None
        if parent_graph is not None:
            loads: Dict[Reg, str] = {}
            for _, ins in parent_graph.iter_instrs():
                if isinstance(ins, LoadAttr):
                    loads[ins.target] = ins.attr
            for base_op, _ in meta.bases:
                if isinstance(base_op, Reg) and loads.get(base_op) in self._ENUM_BASE_NAMES:
                    return True
        return False

    def get_enum_value_variable(self, cls_stmt: object, member_name: str) -> Optional[str]:
        return self._enum_value_variables.get((cls_stmt, member_name))

    def get_class_used_variables(self, cls_stmt: object) -> List[Variable]:
        return self._class_used_variables.get(cls_stmt, [])

    def get_class_base_variables(self, cls_stmt: object) -> Tuple[Variable, ...]:
        return self._class_base_variables.get(cls_stmt, ())

    def get_class_metaclass_variables(self, cls_stmt: object) -> Tuple[Variable, ...]:
        return self._class_metaclass_variables.get(cls_stmt, ())

    def get_class_keyword_variables(
        self, cls_stmt: object
    ) -> Tuple[Tuple[Optional[str], Variable], ...]:
        return self._class_keyword_variables.get(cls_stmt, ())

    def _register_local_var(self, name_or_var: Optional[Union[str, Variable]]) -> None:
        if not name_or_var:
            return
        g = self._current_graph
        if g is None or g.lexical.kind not in ("function", "class"):
            return
        name = name_or_var if isinstance(name_or_var, str) else name_or_var.name
        is_temp = (
            not name.isidentifier() if isinstance(name_or_var, str) else name_or_var.is_temporary
        )
        if not name or is_temp:
            return
        if self._current_scope is not None:
            self._local_vars.setdefault(self._current_scope, set()).add(name)

    def _connect_exception_edges(self, graph: IRScopeGraph, constraints: List[Constraint]) -> None:
        if not graph.exception_edges:
            return
        bmap = graph.block_map()
        handlers = []
        for edge in graph.exception_edges:
            if edge.is_with_cleanup:
                # Suppression tests the exit result (after awaiting an
                # asynchronous exit), never the coroutine object itself.
                block = bmap[edge.handler_block]
                result = None
                for ins in block.instrs:
                    if isinstance(ins, Call) and ins.is_optional and len(ins.pos_args) == 3:
                        result = ins.target
                    elif isinstance(ins, Await) and ins.value == result:
                        result = ins.target
                if result is not None:
                    constraints.extend(
                        self._translate_truthiness(self._var_from_reg(result), block.terminator)
                    )
            elif not edge.is_finally:
                handlers.append(edge)
        if not handlers:
            return
        caught = self._make_variable(CAUGHT_EXC_VAR)
        raised = self._make_variable(RAISED_EXC_VAR)
        for edge in handlers:
            implicit_ops: List[IRInstr] = []
            has_raise_or_implicit = False
            for bid in sorted(edge.protected_blocks):
                blk = bmap.get(bid)
                if blk is None:
                    continue
                if isinstance(blk.terminator, Raise):
                    has_raise_or_implicit = True
                    implicit_ops.append(blk.terminator)
                for ins in blk.instrs:
                    if isinstance(ins, _IMPLICIT_RAISING_INSTRS):
                        has_raise_or_implicit = True
                        implicit_ops.append(ins)
            if has_raise_or_implicit:
                constraints.append(CopyConstraint(source=raised, target=caught))
            if implicit_ops:
                constraints.append(
                    AllocConstraint(
                        target=caught,
                        alloc_site=AllocSite.from_ir_node(implicit_ops[0], AllocKind.UNKNOWN),
                    )
                )
                caught_names = tuple(
                    op.name for op in edge.exc_types if isinstance(op, Reg) and op.name
                )
                for exc_name in self._infer_implicit_exception_names(implicit_ops, caught_names):
                    constraints.append(
                        CallConstraint(
                            callee=Variable(exc_name, VariableKind.GLOBAL),
                            args=(),
                            kwargs=(),
                            target=caught,
                            call_site=CallSite(
                                statement=implicit_ops[0],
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
        implicit_operations: Sequence[IRInstr],
        caught_types: Optional[Sequence[str]],
    ) -> Tuple[str, ...]:
        candidates: List[str] = []
        for ins in implicit_operations:
            if isinstance(ins, LoadAttr):
                candidates.append("AttributeError")
            elif isinstance(ins, LoadSubscr):
                candidates.extend(("KeyError", "IndexError", "TypeError"))
            elif isinstance(ins, MakeClass):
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

    def _finalize_instr_constraints(
        self, instr: object, constraints: List[Constraint]
    ) -> List[Constraint]:
        out: List[Constraint] = []
        for c in constraints:
            assert isinstance(c, Constraint), f"Constraint is not a constraint: {type(c)}"
            out.append(
                replace(c, site=instr) if hasattr(c, "site") and getattr(c, "site") is None else c
            )
        return out

    def _process_instr(self, instr: IRInstr) -> List[Constraint]:
        ret: List[Constraint]
        if isinstance(instr, AssignConst):
            ret = self._translate_assign_const(instr)
        elif isinstance(instr, Copy):
            ret = self._translate_copy(instr)
        elif isinstance(instr, Phi):
            ret = self._translate_phi(instr)
        elif isinstance(instr, GuardNarrow):
            ret = self._translate_guard_narrow(instr)
        elif isinstance(instr, WrapExceptionGroup):
            ret = self._translate_wrap_exc_group(instr)
        elif isinstance(instr, AllocSequence):
            ret = self._translate_alloc_sequence(instr)
        elif isinstance(instr, AllocDict):
            ret = self._translate_alloc_dict(instr)
        elif isinstance(instr, AllocSlice):
            ret = self._translate_alloc_slice(instr)
        elif isinstance(instr, FormatString):
            ret = self._translate_format_string(instr)
        elif isinstance(instr, LoadAttr):
            ret = self._translate_load_attr(instr)
        elif isinstance(instr, StoreAttr):
            ret = self._translate_store_attr(instr)
        elif isinstance(instr, DeleteAttr):
            ret = self._translate_delete_attr(instr)
        elif isinstance(instr, LoadSubscr):
            ret = self._translate_load_subscr(instr)
        elif isinstance(instr, StoreSubscr):
            ret = self._translate_store_subscr(instr)
        elif isinstance(instr, DeleteSubscr):
            ret = self._translate_delete_subscr(instr)
        elif isinstance(instr, DeleteVar):
            ret = []
        elif isinstance(instr, UnaryOp):
            ret = self._translate_unary_op_instr(instr)
        elif isinstance(instr, BinaryOp):
            ret = self._translate_binary_op_instr(instr)
        elif isinstance(instr, CompareOp):
            ret = self._translate_compare_op_instr(instr)
        elif isinstance(instr, TruthCheck):
            val_var = self._operand_var(instr.value, ret := [], instr, "truth")
            ret.extend(self._translate_truthiness(val_var, instr))
        elif isinstance(instr, Call):
            ret = self._translate_call(instr)
        elif isinstance(instr, Yield):
            ret = self._translate_yield(instr)
        elif isinstance(instr, Await):
            ret = self._translate_await(instr)
        elif isinstance(instr, MakeFunc):
            ret = self._translate_make_func(instr)
        elif isinstance(instr, MakeClass):
            ret = self._translate_make_class(instr)
        elif isinstance(instr, ImportModule):
            ret = self._translate_import(instr)
        elif isinstance(instr, Annotate):
            ret = []
        else:
            ret = []
        return self._finalize_instr_constraints(instr, ret)

    def _process_terminator(self, term: Terminator) -> List[Constraint]:
        ret: List[Constraint]
        if isinstance(term, Return):
            ret = self._translate_return(term)
        elif isinstance(term, Raise):
            ret = self._translate_raise(term)
        elif isinstance(term, Branch):
            if term.is_nondet or not isinstance(term.cond, Reg):
                ret = []
            else:
                cond_var = self._var_from_reg(term.cond)
                ret = self._translate_truthiness(cond_var, term)
        elif isinstance(term, Exit):
            ret = []
        else:
            ret = []
        return self._finalize_instr_constraints(term, ret)
