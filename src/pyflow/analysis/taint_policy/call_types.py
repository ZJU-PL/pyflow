"""Small, explicit factory return models for security call resolution.

These models establish receiver identity; a method name alone never does.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Callable, Mapping

if TYPE_CHECKING:
    from pyflow.ir.canonical import IRScopeGraph

CALL_RETURN_TYPES = {
    "pypika.functions.Cast": "pypika.terms.Term",
    "tarfile.open": "tarfile.TarFile",
    "sqlite3.connect": "sqlite3.Connection",
    "sqlite3.Connection": "sqlite3.Connection",
    "sqlite3.Connection.cursor": "sqlite3.Cursor",
    "sqlite3.Cursor": "sqlite3.Cursor",
    "psycopg2.connect": "psycopg2.connection",
    "psycopg2.connection.cursor": "psycopg2.cursor",
    "MySQLdb.connect": "MySQLdb.connection",
    "MySQLdb.connection.cursor": "MySQLdb.cursor",
    "pymysql.connect": "pymysql.Connection",
    "pymysql.Connection.cursor": "pymysql.cursor",
}


def _analyze_scope_bindings(
    ir_graph: "IRScopeGraph",
    imports: Mapping[str, str],
    factory_returns: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], Callable[[object], str | None], Callable[[object], object | None]]:
    """Compute unambiguous receiver bindings and operand resolvers for one ``IRScopeGraph``."""
    from pyflow.ir.canonical import (
        Call,
        Copy,
        DeleteVar,
        GuardNarrow,
        ImportModule,
        LoadAttr,
        Reg,
        StorageKind,
    )
    from pyflow.language.modules.module_graph import resolve_relative_module
    from pyflow.language.modules.project_resolution import infer_module_identity

    writes: dict[str, list[object | None]] = defaultdict(list)
    def_by_reg: dict[Reg, object | None] = {}

    func_meta = getattr(ir_graph, "func_meta", None)
    if func_meta is not None:
        for param in func_meta.params:
            writes[param.name].append(None)

    for block in ir_graph.blocks:
        for instr in block.instrs:
            if isinstance(instr, GuardNarrow):
                def_by_reg[instr.target] = instr
                continue
            if isinstance(instr, DeleteVar):
                writes[instr.name].append(None)
                continue

            target = getattr(instr, "target", None)
            if not isinstance(target, Reg):
                continue

            is_copy_of_cell_param = (
                isinstance(instr, Copy)
                and target.storage is StorageKind.CELL_SLOT
                and isinstance(instr.src, Reg)
                and instr.src.storage is StorageKind.PARAM
                and instr.src.name == target.name
            )
            is_module_publish_copy = (
                isinstance(instr, Copy)
                and target.storage is StorageKind.GLOBAL_SLOT
                and isinstance(instr.src, Reg)
                and instr.src.storage is StorageKind.LOCAL_SSA
                and instr.src.name == target.name
            )
            if is_copy_of_cell_param or is_module_publish_copy:
                continue

            tracked = instr if isinstance(instr, (Copy, LoadAttr, Call, ImportModule)) else None
            if target.storage is StorageKind.TEMPORARY:
                def_by_reg[target] = tracked
            else:
                writes[target.name].append(tracked)
                def_by_reg[target] = tracked

    bindings = {name: value for name, value in imports.items() if name not in writes}
    filename = getattr(ir_graph, "filename", "") or ""
    inferred_module, inferred_package = (
        infer_module_identity(filename)
        if filename and not filename.startswith("<")
        else ("", False)
    )

    def resolve_import_instr(instr: ImportModule) -> str | None:
        if instr.is_star or not instr.names:
            return None
        imported_name, asname = instr.names[0]
        if instr.module is None and instr.level == 0:
            return imported_name if asname is not None else imported_name.split(".", 1)[0]
        if instr.level > 0 and inferred_module:
            target_module = resolve_relative_module(
                inferred_module, instr.module, instr.level, is_package=inferred_package
            )
        else:
            target_module = instr.module or ""
        return f"{target_module}.{imported_name}" if target_module else imported_name

    def resolve_operand(
        operand: object,
        active_vars: frozenset[str],
        seen_temps: frozenset[Reg],
    ) -> str | None:
        if not isinstance(operand, Reg):
            return None
        if operand.storage is StorageKind.TEMPORARY:
            if operand in seen_temps:
                return None
            return resolve_instr(def_by_reg.get(operand), active_vars, seen_temps | {operand})
        if operand.name in bindings:
            return bindings[operand.name]
        values = writes.get(operand.name, ())
        if operand.name in active_vars or len(values) != 1:
            return None
        return resolve_instr(values[0], active_vars | {operand.name}, seen_temps)

    def resolve_instr(
        instr: object | None,
        active_vars: frozenset[str],
        seen_temps: frozenset[Reg],
    ) -> str | None:
        if instr is None:
            return None
        if isinstance(instr, (Copy, GuardNarrow)):
            return resolve_operand(instr.src, active_vars, seen_temps)
        if isinstance(instr, LoadAttr):
            base = resolve_operand(instr.base, active_vars, seen_temps)
            return f"{base}.{instr.attr}" if base else None
        if isinstance(instr, ImportModule):
            return resolve_import_instr(instr)
        if isinstance(instr, Call):
            callee = resolve_operand(instr.callee, active_vars, seen_temps)
            if (
                callee is None
                and isinstance(instr.callee, Reg)
                and instr.callee.storage is not StorageKind.TEMPORARY
                and instr.callee.name not in writes
            ):
                local_type = (factory_returns or {}).get(instr.callee.name)
                if local_type is not None:
                    return local_type
            return CALL_RETURN_TYPES.get(callee or "")
        return None

    def unwrap_named_reg(operand: object) -> Reg | None:
        seen: set[Reg] = set()
        current = operand
        while isinstance(current, Reg) and current.storage is StorageKind.TEMPORARY:
            if current in seen:
                return None
            seen.add(current)
            defining = def_by_reg.get(current)
            if isinstance(defining, (Copy, GuardNarrow)):
                current = defining.src
            else:
                return None
        if isinstance(current, Reg) and current.storage is not StorageKind.TEMPORARY:
            return current
        return None

    def unwrap_defining_instr(operand: object) -> object | None:
        seen: set[Reg] = set()
        current = operand
        while isinstance(current, Reg) and current.storage is StorageKind.TEMPORARY:
            if current in seen:
                return None
            seen.add(current)
            defining = def_by_reg.get(current)
            if isinstance(defining, (Copy, GuardNarrow)):
                current = defining.src
                continue
            return defining
        return None

    receiver_methods = {
        "tarfile.TarFile.getnames": "tarfile.TarFile",
        "tarfile.TarFile.getmembers": "tarfile.TarFile",
    }
    for block in ir_graph.blocks:
        for instr in block.instrs:
            if not isinstance(instr, Call) or not instr.pos_args:
                continue
            first_arg, is_starred = instr.pos_args[0]
            if is_starred:
                continue
            arg_reg = unwrap_named_reg(first_arg)
            if arg_reg is None:
                continue
            receiver_type = receiver_methods.get(
                resolve_operand(instr.callee, frozenset(), frozenset()) or ""
            )
            if receiver_type and writes.get(arg_reg.name) == [None]:
                bindings[arg_reg.name] = receiver_type

    for name, values in writes.items():
        if len(values) != 1 or values[0] is None:
            continue
        value = resolve_instr(values[0], frozenset({name}), frozenset())
        if value:
            bindings[name] = value

    def resolve_call_result(operand: object) -> str | None:
        defining = unwrap_defining_instr(operand)
        if not isinstance(defining, Call):
            return None
        return resolve_instr(defining, frozenset(), frozenset())

    return bindings, unwrap_named_reg, resolve_call_result


def canonical_factory_return_types(
    module_graph: "IRScopeGraph",
    imports: Mapping[str, str],
) -> dict[str, str]:
    """Infer simple module-level factory wrappers from canonical ``IRScopeGraph`` scopes.

    Only unambiguous, undecorated synchronous functions with a single exit-free
    ``Return`` path are accepted so conditional or decorated factories never
    leak spurious receiver evidence.
    """
    from pyflow.ir.canonical import Exit, Return

    returns: dict[str, str] = {}
    definitions = [
        scope
        for scope in module_graph.subscopes
        if scope.lexical.kind == "function"
        and not scope.deferred
        and scope.func_meta is not None
        and not scope.func_meta.is_async
        and not scope.func_meta.is_lambda
        and not scope.func_meta.is_generator
        and not scope.func_meta.decorator_labels
        and not scope.name.startswith("<")
    ]
    name_counts = Counter(scope.name for scope in definitions)
    for scope in definitions:
        if name_counts[scope.name] != 1:
            continue
        has_exit = any(isinstance(block.terminator, Exit) for block in scope.blocks)
        if has_exit:
            continue
        return_terms = [
            block.terminator for block in scope.blocks if isinstance(block.terminator, Return)
        ]
        if len(return_terms) != 1:
            continue
        result = return_terms[0].value
        if result is None:
            continue
        bindings, unwrap_named_reg, resolve_call_result = _analyze_scope_bindings(scope, imports)
        named = unwrap_named_reg(result)
        if named is not None:
            result_type = bindings.get(named.name)
        else:
            result_type = resolve_call_result(result)
        if result_type:
            returns[scope.name] = result_type
    return returns


def canonical_receiver_bindings(
    ir_graph: "IRScopeGraph",
    imports: Mapping[str, str],
    factory_returns: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve unambiguous local factories over canonical ``IRScopeGraph`` SSA blocks.

    Nested scopes remain isolated in ``ir_graph.subscopes``, and multiple writes
    or parameter shadowing deliberately invalidate a local receiver binding.
    """
    bindings, _, _ = _analyze_scope_bindings(ir_graph, imports, factory_returns)
    return bindings


__all__ = [
    "CALL_RETURN_TYPES",
    "canonical_factory_return_types",
    "canonical_receiver_bindings",
]
