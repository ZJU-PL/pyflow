"""Small, explicit factory return models for security call resolution.

These models establish receiver identity; a method name alone never does.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from typing import Mapping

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


def ast_factory_return_types(module: ast.Module, imports: Mapping[str, str]) -> dict[str, str]:
    """Infer simple local wrappers around known library factories.

    Only a single, final return is accepted. Other return paths and decorators
    can change the result and must not be used as receiver type evidence.
    """
    returns: dict[str, str] = {}
    definitions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    name_counts = Counter(node.name for node in definitions)
    for function in definitions:
        if name_counts[function.name] != 1 or function.decorator_list:
            continue
        if not function.body or not isinstance(function.body[-1], ast.Return):
            continue
        if any(
            isinstance(node, ast.Return)
            for statement in function.body[:-1]
            for node in ast.walk(statement)
        ):
            continue
        bindings = ast_receiver_bindings(function, imports)
        result = function.body[-1].value
        if isinstance(result, ast.Name):
            result_type = bindings.get(result.id)
        elif isinstance(result, ast.Call):

            def call_name(expression: ast.AST) -> str | None:
                if isinstance(expression, ast.Name):
                    return bindings.get(expression.id)
                if isinstance(expression, ast.Attribute):
                    base = call_name(expression.value)
                    return f"{base}.{expression.attr}" if base else None
                return None

            result_type = CALL_RETURN_TYPES.get(call_name(result.func) or "")
        else:
            result_type = None
        if result_type:
            returns[function.name] = result_type
    return returns


def ast_receiver_bindings(
    function: ast.AST,
    imports: Mapping[str, str],
    factory_returns: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve unambiguous local factories without guessing parameter types.

    Multiple writes and parameter shadowing deliberately invalidate a binding.
    Nested functions have independent locals and are not traversed.
    """
    writes: dict[str, list[ast.AST | None]] = defaultdict(list)

    def bound_names(target: ast.AST):
        if isinstance(target, ast.Name):
            yield target.id
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                yield from bound_names(element)
        elif isinstance(target, ast.Starred):
            yield from bound_names(target.value)

    def visit(node: ast.AST) -> None:
        if node is not function and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            if hasattr(node, "name"):
                writes[node.name].append(None)
            return
        if isinstance(node, ast.arg):
            writes[node.arg].append(None)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in bound_names(target):
                    writes[name].append(node.value if isinstance(target, ast.Name) else None)
            if node.value is not None:
                visit(node.value)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            writes[node.id].append(None)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(function)
    bindings = {name: value for name, value in imports.items() if name not in writes}

    def resolve(expr: ast.AST | None, active: frozenset[str]) -> str | None:
        if isinstance(expr, ast.Name):
            if expr.id in bindings:
                return bindings[expr.id]
            values = writes.get(expr.id, ())
            if expr.id in active or len(values) != 1:
                return None
            return resolve(values[0], active | {expr.id})
        if isinstance(expr, ast.Attribute):
            base = resolve(expr.value, active)
            return f"{base}.{expr.attr}" if base else None
        if isinstance(expr, ast.Call):
            callee = resolve(expr.func, active)
            if callee is None and isinstance(expr.func, ast.Name) and expr.func.id not in writes:
                local_type = (factory_returns or {}).get(expr.func.id)
                if local_type is not None:
                    return local_type
            return CALL_RETURN_TYPES.get(callee or "")
        return None

    # An unbound library method call carries receiver type evidence for its
    # explicit first argument (e.g. TarFile.getnames(archive)).
    receiver_methods = {
        "tarfile.TarFile.getnames": "tarfile.TarFile",
        "tarfile.TarFile.getmembers": "tarfile.TarFile",
    }
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Name):
            receiver_type = receiver_methods.get(resolve(node.func, frozenset()) or "")
            name = node.args[0].id
            if receiver_type and writes.get(name) == [None]:
                bindings[name] = receiver_type

    for name in writes:
        value = resolve(ast.Name(id=name), frozenset())
        if value:
            bindings[name] = value
    return bindings


def canonical_receiver_bindings(
    ir_graph: object,
    imports: Mapping[str, str],
    factory_returns: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve unambiguous local factories over canonical ``IRScopeGraph`` SSA blocks.

    Mirrors :func:`ast_receiver_bindings` without re-walking CPython ASTs: nested
    scopes stay isolated in ``ir_graph.subscopes``, and multiple writes or parameter
    shadowing deliberately invalidate a local receiver binding.
    """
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
            if is_copy_of_cell_param:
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
    return bindings
