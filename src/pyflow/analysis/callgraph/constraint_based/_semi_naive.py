"""Semi-naive propagation for the constraint callgraph's relational core."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import DefaultDict, Iterable, Optional

from pyflow.ir.canonical.graph import (
    BlockId,
    Branch,
    Call,
    ConstOperand,
    Copy,
    GuardNarrow,
    IRScopeGraph,
    Jump,
    LoadAttr,
    MakeClass,
    MakeFunc,
    Operand,
    Phi,
    Reg,
    Return,
    StorageKind,
)

from .model import (
    AbstractValue,
    CLASS_KIND,
    FUNC_KIND,
    GLOBAL_CONTEXT,
    make_class,
    make_func,
)

BindingKey = tuple[str, str]


@dataclass(frozen=True)
class CopyConstraint:
    owner: str
    source: BindingKey
    target: BindingKey


@dataclass(frozen=True)
class CallConstraint:
    owner: str
    target: Optional[BindingKey]
    fixed_targets: frozenset[AbstractValue]
    arguments: tuple[Optional[BindingKey], ...]
    destination: Optional[BindingKey]
    is_synthetic: bool = False


class SemiNaiveConstraintSolver:
    """Compile simple value-flow facts from canonical IR and propagate deltas.

    Unsupported Python constructs are deliberately ignored here and remain the
    responsibility of the full abstract interpreter. Every emitted fact is a
    monotone may-fact, so using this solver as a pre-pass cannot remove an edge.
    """

    def __init__(self, builder) -> None:
        self.builder = builder
        self.facts: DefaultDict[BindingKey, set[AbstractValue]] = defaultdict(set)
        self.dependents: DefaultDict[BindingKey, set[CopyConstraint | CallConstraint]] = (
            defaultdict(set)
        )
        self.constraints_by_owner: DefaultDict[str, set[CopyConstraint | CallConstraint]] = (
            defaultdict(set)
        )
        self.queue: deque[tuple[BindingKey, frozenset[AbstractValue]]] = deque()
        self.activation_queue: deque[str] = deque()
        self.active_scopes: set[str] = set()
        self.compiled_scopes: set[str] = set()
        self.resolved_calls: set[tuple[CallConstraint, str]] = set()
        self.edges: DefaultDict[str, set[str]] = defaultdict(set)
        self.constraints = 0
        self.propagated_facts = 0

    @staticmethod
    def _return_key(scope_name: str) -> BindingKey:
        return scope_name, "<return>"

    def _add(self, key: BindingKey, values: Iterable[AbstractValue]) -> bool:
        incoming = set(values) - self.facts[key]
        if not incoming:
            return False
        self.facts[key].update(incoming)
        self.propagated_facts += len(incoming)
        self.queue.append((key, frozenset(incoming)))
        return True

    def _register_copy(self, constraint: CopyConstraint) -> None:
        if constraint in self.dependents[constraint.source]:
            return
        self.dependents[constraint.source].add(constraint)
        self.constraints_by_owner[constraint.owner].add(constraint)
        self.constraints += 1
        if constraint.owner in self.active_scopes:
            self._add(constraint.target, self.facts[constraint.source])

    def _register_call(self, constraint: CallConstraint) -> None:
        if constraint in self.constraints_by_owner[constraint.owner]:
            return
        self.constraints_by_owner[constraint.owner].add(constraint)
        if constraint.target is not None:
            self.dependents[constraint.target].add(constraint)
        self.constraints += 1
        if constraint.owner in self.active_scopes:
            targets = set(constraint.fixed_targets)
            if constraint.target is not None:
                targets.update(self.facts[constraint.target])
            self._resolve_call(constraint, targets)

    def _activate(self, scope_name: str) -> None:
        if scope_name in self.active_scopes or scope_name not in self.builder.scopes:
            return
        self.active_scopes.add(scope_name)
        self.activation_queue.append(scope_name)

    def _materialize_activation(self, scope_name: str) -> None:
        self._compile_scope(scope_name)
        scope_key = (scope_name, GLOBAL_CONTEXT)
        for name, values in self.builder.scope_inputs.get(scope_key, {}).items():
            self._add((scope_name, name), values)
        for constraint in tuple(self.constraints_by_owner.get(scope_name, ())):
            if isinstance(constraint, CopyConstraint):
                self._add(constraint.target, self.facts[constraint.source])
            else:
                targets = set(constraint.fixed_targets)
                if constraint.target is not None:
                    targets.update(self.facts[constraint.target])
                self._resolve_call(constraint, targets)

    def _resolve_call(
        self, constraint: CallConstraint, target_delta: Iterable[AbstractValue]
    ) -> None:
        for value in target_delta:
            if value.kind != FUNC_KIND or value.name not in self.builder.scopes:
                continue
            function_info = self.builder.functions.get(value.name)
            decorator_labels = (
                function_info.func_meta.decorator_labels
                if function_info is not None and function_info.func_meta is not None
                else ()
            )
            is_singledispatch = any(
                label == "singledispatch" or label.endswith(".singledispatch")
                for label in decorator_labels
            )
            if value.name in self.builder.singledispatch_functions or is_singledispatch:
                continue
            marker = (constraint, value.name)
            if marker in self.resolved_calls:
                continue
            self.resolved_calls.add(marker)
            self.edges[constraint.owner].add(value.name)
            self._activate(value.name)
            callee = self.builder.scopes[value.name]
            positional = [*callee.posonly_params, *callee.pos_or_kw_params]
            for source, parameter in zip(constraint.arguments, positional):
                if source is None:
                    continue
                self._register_copy(
                    CopyConstraint(
                        constraint.owner,
                        source,
                        (value.name, parameter),
                    )
                )
            # Calling an async function creates a coroutine object and
            # calling a generator function creates a generator; neither runs
            # the callee body, so the body's return value does not flow to the
            # call destination. The full interpreter models `await` / yield.
            if (
                constraint.destination is not None
                and not callee.is_async
                and not callee.is_generator
            ):
                self._register_copy(
                    CopyConstraint(
                        constraint.owner,
                        self._return_key(value.name),
                        constraint.destination,
                    )
                )

    def _scope_lexical(self, scope):
        if scope.graph is not None:
            return scope.graph.lexical
        fn = self.builder.functions.get(scope.name)
        if fn is not None:
            return fn.lexical
        cls = self.builder.classes.get(scope.name)
        if cls is not None:
            return cls.lexical
        mod = self.builder.modules.get(scope.module)
        if mod is not None and mod.graph is not None and scope.name == scope.module:
            return mod.graph.lexical
        return None

    def _scope_local_names(self, scope) -> set[str]:
        module_bindings = self.builder.module_bindings.get(scope.module, {})
        enclosing_locals: set[str] = set()
        current = getattr(scope, "parent_scope", None)
        while current is not None and current in self.builder.scopes:
            parent = self.builder.scopes[current]
            enclosing_locals.update(parent.params)
            parent_lex = self._scope_lexical(parent)
            if parent_lex is not None:
                enclosing_locals.update(parent_lex.locals)
                enclosing_locals.update(parent_lex.cell_vars)
            current = getattr(parent, "parent_scope", None)

        actual_closure_vars = {
            name
            for name in scope.closure_vars
            if name in enclosing_locals or name not in module_bindings
        }
        names = set(scope.params) | actual_closure_vars
        lex = self._scope_lexical(scope)
        if lex is not None:
            names.update(lex.locals)
        names.difference_update(scope.global_names)
        return names

    @staticmethod
    def _name_key(scope, local_names: set[str], name: str) -> BindingKey:
        if name in local_names:
            return scope.name, name
        return scope.module, name

    def _operand_key(self, scope, local_names: set[str], operand: Operand) -> Optional[BindingKey]:
        if isinstance(operand, ConstOperand):
            return None
        if not isinstance(operand, Reg):
            return None
        if operand.storage == StorageKind.TEMPORARY:
            return scope.name, f"%reg:{operand.name}@{operand.version}"
        return self._name_key(scope, local_names, operand.name)

    def _static_operand_values(
        self,
        scope,
        local_names: set[str],
        operand: Operand,
        static_regs: dict[Reg, set[AbstractValue]],
    ) -> set[AbstractValue]:
        if not isinstance(operand, Reg):
            return set()
        if operand in static_regs:
            return static_regs[operand]
        if operand.storage != StorageKind.TEMPORARY and operand.name not in local_names:
            return set(self.builder.module_bindings.get(scope.module, {}).get(operand.name, set()))
        return set()

    @staticmethod
    def _mandatory_blocks(graph: IRScopeGraph) -> set[BlockId]:
        """Return CFG blocks that execute unconditionally from entry on normal paths."""
        if not graph.blocks:
            return set()
        blocks_by_id = {blk.block_id: blk for blk in graph.blocks}
        entry_id = graph.blocks[0].block_id
        reachable: set[BlockId] = {entry_id}
        queue: deque[BlockId] = deque([entry_id])
        succs: dict[BlockId, list[BlockId]] = {}
        while queue:
            blk_id = queue.popleft()
            blk = blocks_by_id.get(blk_id)
            if blk is None:
                continue
            out_succs: list[BlockId] = []
            term = blk.terminator
            if isinstance(term, Jump):
                out_succs.append(term.target)
            elif isinstance(term, Branch):
                out_succs.append(term.true_target)
                if term.false_target != term.true_target:
                    out_succs.append(term.false_target)
            succs[blk_id] = [s for s in out_succs if s in blocks_by_id]
            for s in succs[blk_id]:
                if s not in reachable:
                    reachable.add(s)
                    queue.append(s)

        pdom: dict[BlockId, set[BlockId]] = {
            blk_id: ({blk_id} if not succs.get(blk_id) else set(reachable)) for blk_id in reachable
        }
        changed = True
        while changed:
            changed = False
            for blk_id in reachable:
                out_succs = succs.get(blk_id, [])
                if not out_succs:
                    continue
                inter = set.intersection(*(pdom[s] for s in out_succs))
                updated = inter | {blk_id}
                if updated != pdom[blk_id]:
                    pdom[blk_id] = updated
                    changed = True
        return pdom.get(entry_id, {entry_id})

    def _compile_ir_graph(self, scope, local_names: set[str], graph: IRScopeGraph) -> None:
        mandatory = self._mandatory_blocks(graph)
        static_regs: dict[Reg, set[AbstractValue]] = {}
        for block in graph.blocks:
            if block.block_id not in mandatory:
                continue
            for instr in block.instrs:
                if isinstance(instr, MakeFunc):
                    if not instr.decorators and instr.scope_qualname in self.builder.functions:
                        dst = self._operand_key(scope, local_names, instr.target)
                        if dst is not None:
                            self._add(dst, {make_func(instr.scope_qualname)})
                    continue

                if isinstance(instr, MakeClass):
                    if not instr.decorators and instr.scope_qualname in self.builder.classes:
                        dst = self._operand_key(scope, local_names, instr.target)
                        if dst is not None:
                            self._add(dst, {make_class(instr.scope_qualname)})
                    continue

                if isinstance(instr, Copy):
                    src_static = self._static_operand_values(
                        scope, local_names, instr.src, static_regs
                    )
                    if src_static and instr.target.storage == StorageKind.TEMPORARY:
                        static_regs[instr.target] = set(src_static)
                    src_key = self._operand_key(scope, local_names, instr.src)
                    dst_key = self._operand_key(scope, local_names, instr.target)
                    if src_key is not None and dst_key is not None and src_key != dst_key:
                        self._register_copy(CopyConstraint(scope.name, src_key, dst_key))
                    continue

                if isinstance(instr, Phi):
                    dst_key = self._operand_key(scope, local_names, instr.target)
                    if dst_key is None:
                        continue
                    for _pred, in_op in instr.incoming:
                        src_key = self._operand_key(scope, local_names, in_op)
                        if src_key is not None and src_key != dst_key:
                            self._register_copy(CopyConstraint(scope.name, src_key, dst_key))
                    continue

                if isinstance(instr, GuardNarrow):
                    src_key = self._operand_key(scope, local_names, instr.src)
                    dst_key = self._operand_key(scope, local_names, instr.target)
                    if src_key is not None and dst_key is not None and src_key != dst_key:
                        self._register_copy(CopyConstraint(scope.name, src_key, dst_key))
                    continue

                if isinstance(instr, LoadAttr):
                    base_vals = self._static_operand_values(
                        scope, local_names, instr.base, static_regs
                    )
                    if base_vals:
                        resolved = self.builder._resolve_attribute(base_vals, instr.attr)
                        if resolved and instr.target.storage == StorageKind.TEMPORARY:
                            static_regs[instr.target] = resolved
                        dst_key = self._operand_key(scope, local_names, instr.target)
                        func_or_cls = {
                            value for value in resolved if value.kind in {FUNC_KIND, CLASS_KIND}
                        }
                        if dst_key is not None and func_or_cls:
                            self._add(dst_key, func_or_cls)
                    continue

                if isinstance(instr, Call):
                    if instr.is_synthetic or instr.kw_args:
                        continue
                    target_key = self._operand_key(scope, local_names, instr.callee)
                    fixed_targets = frozenset(
                        self._static_operand_values(scope, local_names, instr.callee, static_regs)
                    )
                    if target_key is None and not fixed_targets:
                        continue
                    arguments = []
                    for arg_op, starred in instr.pos_args:
                        if starred:
                            break
                        arguments.append(self._operand_key(scope, local_names, arg_op))
                    destination = (
                        self._operand_key(scope, local_names, instr.target)
                        if instr.target is not None
                        else None
                    )
                    self._register_call(
                        CallConstraint(
                            scope.name,
                            target_key,
                            fixed_targets,
                            tuple(arguments),
                            destination,
                            is_synthetic=instr.is_synthetic,
                        )
                    )
                    continue

            term = block.terminator
            if isinstance(term, Return) and term.value is not None:
                src_key = self._operand_key(scope, local_names, term.value)
                if src_key is not None:
                    self._register_copy(
                        CopyConstraint(scope.name, src_key, self._return_key(scope.name))
                    )

    def _compile_scope(self, scope_name: str) -> None:
        if scope_name in self.compiled_scopes:
            return
        self.compiled_scopes.add(scope_name)
        scope = self.builder.scopes[scope_name]
        local_names = self._scope_local_names(scope)
        for name in local_names:
            if name in scope.params or name in scope.closure_vars:
                continue
            module_values = self.builder.module_bindings.get(scope.module, {}).get(name, set())
            if module_values:
                self._add((scope.name, name), module_values)
        graph = self.builder._materialize_ir_scope(scope)
        self._compile_ir_graph(scope, local_names, graph)

    def solve(self) -> None:
        for module_name, bindings in self.builder.module_bindings.items():
            for name, values in bindings.items():
                self._add((module_name, name), values)

        for scope_name, scope in self.builder.scopes.items():
            if self.builder.options.analyze_reachable_only:
                seed = scope_name == self.builder.entry_module_name or (
                    self.builder.options.seed_entry_file_scopes
                    and scope.module == self.builder.entry_module_name
                )
            else:
                function = self.builder.functions.get(scope_name)
                klass = self.builder.classes.get(scope_name)
                seed = (
                    scope_name in self.builder.modules
                    or (function is not None and function.parent_scope is None)
                    or (klass is not None and klass.parent_scope is None)
                )
            if seed:
                self._activate(scope_name)

        while self.activation_queue or self.queue:
            if self.builder._fixpoint_time_exhausted():
                break
            if self.activation_queue:
                self._materialize_activation(self.activation_queue.popleft())
                continue
            key, delta = self.queue.popleft()
            for constraint in tuple(self.dependents.get(key, ())):
                if constraint.owner not in self.active_scopes:
                    continue
                if isinstance(constraint, CopyConstraint):
                    self._add(constraint.target, delta)
                else:
                    self._resolve_call(constraint, delta)

        for (scope_name, name), values in self.facts.items():
            if scope_name not in self.builder.scopes:
                continue
            scope = self.builder.scopes[scope_name]
            scope_key = (scope_name, GLOBAL_CONTEXT)
            if name == "<return>":
                self.builder._merge_value_set(
                    self.builder.scope_returns[scope_key], set(values), True
                )
            elif name in scope.params or name in scope.closure_vars:
                inputs = self.builder.scope_inputs.setdefault(
                    scope_key, {parameter: set() for parameter in scope.params}
                )
                self.builder._merge_value_set(inputs.setdefault(name, set()), set(values), True)
        for caller, callees in self.edges.items():
            caller_key = (caller, GLOBAL_CONTEXT)
            self.builder.scope_callees[caller_key].update(callees)
            for callee in callees:
                self.builder.call_dependents[(callee, GLOBAL_CONTEXT)].add(caller_key)


def run_semi_naive_presolve(builder) -> SemiNaiveConstraintSolver:
    solver = SemiNaiveConstraintSolver(builder)
    solver.solve()
    return solver


__all__ = ["SemiNaiveConstraintSolver", "run_semi_naive_presolve"]
