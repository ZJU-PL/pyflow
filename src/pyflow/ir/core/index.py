"""Deterministically index existing Python IR into the shared IR catalog."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import TypeVar

from pyflow.language.asttools.origin import SourceOrigin as LegacySourceOrigin
from pyflow.language.python import ast

from .catalog import IRCatalog
from .ids import SourceAnchor, SymbolId
from .source import SourceOrigin, SourceSpan, SyntheticOrigin
from .symbols import SymbolKind


def _iter_children(node: object):
    if isinstance(node, (list, tuple)):
        yield from node
        return
    children = getattr(node, "children", None)
    if children is not None:
        yield from children()


def _flatten(items: Iterable[object]):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        elif item is not None:
            yield item


T = TypeVar("T")


def _identity_unique(items: Iterable[T]) -> list[T]:
    """Return objects once by identity, independent of structural equality."""
    result: list[T] = []
    seen: set[int] = set()
    for item in items:
        marker = id(item)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(item)
    return result


def _origins(node: object) -> tuple[object, ...]:
    origin = getattr(getattr(node, "annotation", None), "origin", ()) or ()
    if isinstance(origin, (tuple, list)):
        return tuple(origin)
    return (origin,)


def _source_origin(node: object, inherited: object | None = None):
    origins = getattr(getattr(node, "annotation", None), "origin", ()) or ()
    if not isinstance(origins, (tuple, list)):
        origins = (origins,)
    if len(origins) == 1:
        origin = origins[0]
        if isinstance(origin, (LegacySourceOrigin, SourceOrigin)):
            return origin
    for origin in origins:
        if isinstance(origin, (LegacySourceOrigin, SourceOrigin)):
            return origin
        if all(hasattr(origin, field) for field in ("filename", "lineno", "col")):
            return origin
    for origin in origins:
        if isinstance(origin, str) and origin.startswith("source(") and origin.endswith(")"):
            payload = origin[len("source(") : -1]
            filename, separator, line = payload.rpartition(":")
            if separator and filename:
                try:
                    parsed_line = int(line)
                except ValueError:
                    parsed_line = 0
                return SourceOrigin(SourceSpan(filename, parsed_line, 0))
    if inherited is not None:
        return inherited
    for origin in origins:
        if isinstance(origin, str):
            return SyntheticOrigin(origin)
    return inherited


def _source_anchor(code: ast.Code, fallback_filename: str | None) -> SourceAnchor:
    for origin in _origins(code):
        filename = getattr(origin, "filename", None)
        line = getattr(origin, "lineno", None)
        column = getattr(origin, "col", None)
        if filename:
            return SourceAnchor(str(filename), int(line or 0), int(column or 0))
        if isinstance(origin, str) and origin.startswith("source(") and origin.endswith(")"):
            payload = origin[len("source(") : -1]
            filename, separator, line = payload.rpartition(":")
            if separator and filename:
                try:
                    parsed_line = int(line)
                except ValueError:
                    parsed_line = 0
                return SourceAnchor(filename, parsed_line, 0)
    return SourceAnchor(fallback_filename or "", 0, 0)


def _symbol_kind(name: str) -> SymbolKind:
    if name.startswith(("__pyflow_tmp_", "$tmp_", "%tmp")):
        return SymbolKind.TEMPORARY
    return SymbolKind.LOCAL


def _procedure_metadata(code: ast.Code):
    tags = {str(origin) for origin in _origins(code)}
    construct_kind = next(
        (tag.split("(", 1)[0] for tag in sorted(tags) if tag.startswith("synthetic_module(")),
        None,
    )
    return {
        "is_async": "converted_async_function" in tags,
        "is_generator": any(tag in {"converted_generator", "converted_genexpr"} for tag in tags),
        "construct_kind": construct_kind,
    }


def index_code(
    catalog: IRCatalog,
    code: ast.Code,
    *,
    module: str,
    qualname: str | None = None,
    filename: str | None = None,
    seen_codes: set[int] | None = None,
) -> None:
    """Register one code object, all local occurrences, and nested code."""
    if seen_codes is None:
        seen_codes = set()
    code_marker = id(code)
    if code_marker in seen_codes:
        return
    seen_codes.add(code_marker)

    first_index = not catalog.is_procedure_indexed(code)
    procedure = catalog.register_code(
        code,
        module=module,
        qualname=qualname or code.codeName(),
        anchor=_source_anchor(code, filename),
        **_procedure_metadata(code),
    )
    code.ir_catalog = catalog
    scope = procedure.root_scope
    catalog.semantics.invalidate(procedure.code_id)

    parameter_ids: dict[str, SymbolId] = {}
    bound_references: set[int] = set()
    declared_symbols: set[SymbolId] = set()
    parameters = code.codeparameters
    declared_parameters = [
        parameters.selfparam,
        *parameters.posonlyparams,
        *parameters.params,
        parameters.vparam,
        parameters.kparam,
    ]
    for local in declared_parameters:
        if not isinstance(local, ast.Local):
            continue
        if local.name is None:
            if not first_index and catalog.has_symbol(local, code):
                bound_references.add(id(local))
                continue
            ordinal = len(catalog.symbols)
            symbol = catalog.symbols.fresh(
                scope,
                f"param{ordinal}",
                SymbolKind.PARAMETER,
                declaration_origin=_source_origin(local),
            )
        else:
            symbol = catalog.symbols.intern(
                scope,
                local.name,
                SymbolKind.PARAMETER,
                declaration_origin=_source_origin(local),
            )
            parameter_ids[local.name] = symbol.id
        catalog.bind_symbol(local, symbol.id, invalidate_semantics=False)
        bound_references.add(id(local))
        catalog.source_map.set_declaration(symbol.id, symbol.declaration_origin)
        if symbol.declaration_origin is not None:
            declared_symbols.add(symbol.id)

    return_ids: dict[str, SymbolId] = {}
    for local in parameters.returnparams:
        if not isinstance(local, ast.Local):
            continue
        if local.name is None:
            if not first_index and catalog.has_symbol(local, code):
                bound_references.add(id(local))
                continue
            ordinal = len(catalog.symbols)
            symbol = catalog.symbols.fresh(scope, f"ret{ordinal}", SymbolKind.RETURN)
        else:
            symbol = catalog.symbols.intern(scope, local.name, SymbolKind.RETURN)
            return_ids[local.name] = symbol.id
        catalog.bind_symbol(local, symbol.id, invalidate_semantics=False)
        bound_references.add(id(local))

    def bind_local(local: ast.Local, origin: object | None) -> None:
        reference_marker = id(local)
        if reference_marker in bound_references:
            return
        if not first_index and catalog.has_symbol(local, code):
            bound_references.add(reference_marker)
            return
        name = local.name
        if name is None:
            ordinal = len(catalog.symbols)
            symbol = catalog.symbols.fresh(
                scope,
                f"tmp{ordinal}",
                SymbolKind.TEMPORARY,
                declaration_origin=origin,
            )
        elif name in parameter_ids:
            symbol = catalog.symbols[parameter_ids[name]]
        elif name in return_ids:
            symbol = catalog.symbols[return_ids[name]]
        else:
            symbol = catalog.symbols.intern(
                scope,
                name,
                _symbol_kind(name),
                declaration_origin=origin,
            )
        catalog.bind_symbol(local, symbol.id, invalidate_semantics=False)
        bound_references.add(reference_marker)
        if first_index:
            missing_declaration = symbol.id not in declared_symbols
        else:
            missing_declaration = catalog.source_map.declaration(symbol.id) is None
        if missing_declaration:
            catalog.source_map.set_declaration(symbol.id, origin)
            if origin is not None:
                declared_symbols.add(symbol.id)

    seen_nodes: set[int] = set()
    pending: list[tuple[object, object | None]] = [(code, None)]
    while pending:
        node, inherited_origin = pending.pop()
        if node is None or isinstance(node, ast.leafTypes):
            continue
        if isinstance(node, (list, tuple)):
            for item in reversed(node):
                pending.append((item, inherited_origin))
            continue
        if not isinstance(node, ast.PythonASTNode):
            continue
        node_marker = id(node)
        if node_marker in seen_nodes:
            continue
        seen_nodes.add(node_marker)

        origin = _source_origin(node, inherited_origin)
        if isinstance(node, ast.Code) and node is not code:
            nested_name = node.codeName()
            nested_qualname = (
                nested_name
                if "." in nested_name
                else f"{qualname or code.codeName()}.<locals>.{nested_name}"
            )
            index_code(
                catalog,
                node,
                module=module,
                qualname=nested_qualname,
                filename=filename,
                seen_codes=seen_codes,
            )
            continue
        if first_index:
            catalog.register_new_node(
                procedure.code_id,
                node,
                origin=origin,
                invalidate_semantics=False,
            )
        else:
            catalog.register_node(
                procedure.code_id,
                node,
                origin=origin,
                invalidate_semantics=False,
            )
        if isinstance(node, ast.Local):
            bind_local(node, origin)
            continue
        if isinstance(node, ast.Cell):
            symbol = catalog.symbols.intern(
                scope,
                node.name,
                SymbolKind.CELL,
                declaration_origin=origin,
            )
            catalog.bind_symbol(node, symbol.id, invalidate_semantics=False)
            if catalog.source_map.declaration(symbol.id) is None:
                catalog.source_map.set_declaration(symbol.id, origin)
            continue
        for child in reversed(node.children()):
            pending.append((child, origin))
    catalog.mark_procedure_indexed(procedure.code_id)


def _program_live_code(program, filename: str | None) -> list[ast.Code]:
    candidate_codes = list(getattr(program, "liveCode", ()))
    candidate_codes.extend(
        code
        for entry_point in getattr(program, "entryPoints", ())
        for code in (getattr(entry_point, "code", None),)
        if isinstance(code, ast.Code)
    )
    interface = getattr(program, "interface", None)
    if interface is not None:
        candidate_codes.extend(
            code
            for entry_point in getattr(interface, "entryPoint", ())
            for code in (getattr(entry_point, "code", None),)
            if isinstance(code, ast.Code)
        )
    return sorted(
        _identity_unique(candidate_codes),
        key=lambda code: (
            _source_anchor(code, filename),
            code.codeName(),
        ),
    )


def _code_module(code: ast.Code, module: str, filename: str | None) -> tuple[str, SourceAnchor]:
    code_module = module
    anchor = _source_anchor(code, filename)
    if anchor.filename and module == "__main__":
        stem = os.path.splitext(os.path.basename(anchor.filename))[0]
        if stem and stem != "__init__":
            code_module = stem
    return code_module, anchor


def register_program_procedures(
    program,
    *,
    module: str = "__main__",
    filename: str | None = None,
) -> IRCatalog:
    """Register stable procedure identities without indexing every IR node."""
    catalog = getattr(program, "ir", None)
    if catalog is None:
        catalog = IRCatalog()
        program.ir = catalog
    seen_codes: set[int] = set()

    def register_tree(
        code: ast.Code,
        *,
        code_module: str,
        qualname: str,
        fallback_filename: str | None,
    ) -> None:
        marker = id(code)
        if marker in seen_codes:
            return
        seen_codes.add(marker)
        catalog.register_code(
            code,
            module=code_module,
            qualname=qualname,
            anchor=_source_anchor(code, fallback_filename),
            **_procedure_metadata(code),
        )
        code.ir_catalog = catalog

        from pyflow.language.python.ir_metadata import code_child_codes

        direct_children = code_child_codes(code)
        if direct_children is not None:
            for child in direct_children:
                if isinstance(child, ast.Code) and child is not code:
                    nested_name = child.codeName()
                    nested_qualname = (
                        nested_name if "." in nested_name else f"{qualname}.<locals>.{nested_name}"
                    )
                    register_tree(
                        child,
                        code_module=code_module,
                        qualname=nested_qualname,
                        fallback_filename=fallback_filename,
                    )
            return

        pending: list[object] = [code]
        while pending:
            node = pending.pop()
            if node is None or isinstance(node, ast.leafTypes):
                continue
            if isinstance(node, (list, tuple)):
                pending.extend(reversed(node))
                continue
            if not isinstance(node, ast.PythonASTNode):
                continue
            if isinstance(node, ast.Code) and node is not code:
                nested_name = node.codeName()
                nested_qualname = (
                    nested_name if "." in nested_name else f"{qualname}.<locals>.{nested_name}"
                )
                register_tree(
                    node,
                    code_module=code_module,
                    qualname=nested_qualname,
                    fallback_filename=fallback_filename,
                )
                continue
            pending.extend(reversed(node.children()))

    for code in _program_live_code(program, filename):
        code_module, anchor = _code_module(code, module, filename)
        register_tree(
            code,
            code_module=code_module,
            qualname=code.codeName(),
            fallback_filename=anchor.filename or filename,
        )
    return catalog


def index_program(
    program,
    *,
    module: str = "__main__",
    filename: str | None = None,
) -> IRCatalog:
    """Index every live procedure in deterministic source/name order."""
    catalog = getattr(program, "ir", None)
    if catalog is None:
        catalog = IRCatalog()
        program.ir = catalog
    seen_codes: set[int] = set()
    for code in _program_live_code(program, filename):
        code_module, _anchor = _code_module(code, module, filename)
        index_code(
            catalog,
            code,
            module=code_module,
            qualname=code.codeName(),
            filename=filename,
            seen_codes=seen_codes,
        )
    return catalog


def rebuild_program_ir(
    program,
    *,
    module: str = "__main__",
    filename: str | None = None,
    provenance_seeds=(),
) -> IRCatalog:
    """Replace the catalog after a structural program transformation."""
    previous = getattr(program, "ir", None)
    retained = []
    if previous is not None:
        for node_id, node in previous.nodes():
            retained.append(
                (
                    previous.code(node_id.code),
                    node,
                    previous.source_map.origin(node_id),
                    previous.source_map.provenance(node_id),
                )
            )
    revision = previous.revision.next() if previous is not None else None
    program.ir = IRCatalog(revision) if revision is not None else IRCatalog()
    program.ir.import_source_metadata_from(previous)
    catalog = index_program(program, module=module, filename=filename)
    from .build_semantics import build_semantics
    from .source import TransformationFrame

    for code, node, origin, provenance in retained:
        if not catalog.has_procedure(code) or not catalog.has_node(node, code):
            continue
        node_id = catalog.node_id(node, code)
        catalog.source_map.set_origin(node_id, origin)
        catalog.source_map.set_provenance(node_id, provenance)

    for seed in provenance_seeds:
        if not catalog.has_procedure(seed.code) or not catalog.has_node(seed.node, seed.code):
            continue
        node_id = catalog.node_id(seed.node, seed.code)
        catalog.source_map.set_origin(node_id, seed.origin)
        catalog.source_map.append_provenance(
            node_id,
            TransformationFrame(
                seed.transform,
                inputs=seed.inputs,
                source=seed.origin,
                detail=seed.detail,
            ),
        )
        if isinstance(seed.node, (ast.Local, ast.Cell)) and catalog.has_symbol(
            seed.node, seed.code
        ):
            catalog.source_map.set_declaration(catalog.symbol_id(seed.node, seed.code), seed.origin)

    build_semantics(catalog)
    return catalog


def ensure_code_indexed(code: ast.Code, *, rebuild_semantics: bool = True) -> IRCatalog:
    """Return the mandatory catalog for a standalone code object."""
    catalog = getattr(code, "ir_catalog", None)
    if isinstance(catalog, IRCatalog):
        if catalog.is_procedure_indexed(code):
            return catalog
        procedure = catalog.procedure(code)
        index_code(
            catalog,
            code,
            module=procedure.code_id.module,
            qualname=procedure.code_id.qualname,
            filename=procedure.code_id.anchor.filename or None,
        )
        if rebuild_semantics:
            from .build_semantics import build_semantics

            build_semantics(catalog, codes=(procedure.code_id,))
        return catalog
    catalog = IRCatalog()
    index_code(
        catalog,
        code,
        module="__standalone__",
        qualname=code.codeName(),
    )
    if rebuild_semantics:
        from .build_semantics import build_semantics

        build_semantics(catalog)
    return catalog


def ensure_codes_indexed(codes: Iterable[ast.Code], *, rebuild_semantics: bool = True) -> IRCatalog:
    """Return one catalog spanning a related set of procedures.

    Program-extracted procedures already share their program catalog.  Ad-hoc
    CFG clients often construct each ``Code`` independently; those are indexed
    together here so equal-looking IDs from separate catalogs can never collide.
    """
    ordered_codes = tuple(_identity_unique(codes))
    if not ordered_codes:
        return IRCatalog()

    catalogs: set[IRCatalog] = {
        catalog
        for code in ordered_codes
        for catalog in (getattr(code, "ir_catalog", None),)
        if isinstance(catalog, IRCatalog)
    }
    if len(catalogs) == 1:
        catalog = next(iter(catalogs))
        try:
            for code in ordered_codes:
                catalog.procedure(code)
        except KeyError:
            pass
        else:
            # Analyses and normalization passes may have reconstructed AST
            # operations since the catalog was first created.  Refresh node
            # and symbol bindings before returning the shared catalog.
            seen_codes: set[int] = set()
            for code in ordered_codes:
                procedure = catalog.procedure(code)
                index_code(
                    catalog,
                    code,
                    module=procedure.code_id.module,
                    qualname=procedure.code_id.qualname,
                    filename=procedure.code_id.anchor.filename or None,
                    seen_codes=seen_codes,
                )
            if rebuild_semantics:
                from .build_semantics import build_semantics

                build_semantics(catalog)
            return catalog

    catalog = IRCatalog()
    for existing in catalogs:
        catalog.import_source_metadata_from(existing)
    seen_codes = set()
    for code in ordered_codes:
        index_code(
            catalog,
            code,
            module="__standalone__",
            qualname=code.codeName(),
            seen_codes=seen_codes,
        )
    if rebuild_semantics:
        from .build_semantics import build_semantics

        build_semantics(catalog)
    return catalog


def index_cfg(catalog: IRCatalog, cfg, *, rebuild_semantics: bool = True) -> None:
    """Index AST operations introduced or cloned by CFG transformations."""
    from collections import deque

    from pyflow.ir.cfg import graph as cfg_graph

    code = cfg.code
    procedure = catalog.procedure(code)
    scope = procedure.root_scope
    mutated_semantics = False

    def bind_reference(reference, origin):
        nonlocal mutated_semantics
        if catalog.has_symbol(reference, code):
            return
        mutated_semantics = True
        name = getattr(reference, "name", None)
        kind = SymbolKind.CELL if isinstance(reference, ast.Cell) else _symbol_kind(name or "")
        symbol = None
        if name:
            symbol = catalog.symbols.find(
                scope,
                name,
                (
                    SymbolKind.PARAMETER,
                    SymbolKind.LOCAL,
                    SymbolKind.RETURN,
                    SymbolKind.TEMPORARY,
                    SymbolKind.CELL,
                    SymbolKind.EXCEPTION,
                    SymbolKind.PATTERN,
                ),
            )
        if symbol is None:
            if name:
                symbol = catalog.symbols.intern(
                    scope,
                    name,
                    kind,
                    declaration_origin=origin,
                )
            else:
                symbol = catalog.symbols.fresh(
                    scope,
                    f"tmp{len(catalog.symbols)}",
                    SymbolKind.TEMPORARY,
                    declaration_origin=origin,
                )
        catalog.bind_symbol(reference, symbol.id)

    seen_ast: set[int] = set()

    def visit_ast(root, inherited_origin=None):
        nonlocal mutated_semantics
        # Explicit worklist: node registration must not recurse once per AST
        # level (deeply nested expressions are legal).
        worklist = [(root, inherited_origin)]
        while worklist:
            node, inherited = worklist.pop()
            if node is None or isinstance(node, ast.leafTypes):
                continue
            if isinstance(node, (list, tuple)):
                for item in reversed(node):
                    worklist.append((item, inherited))
                continue
            if not isinstance(node, ast.PythonASTNode) or id(node) in seen_ast:
                continue
            seen_ast.add(id(node))
            if isinstance(node, ast.Code) and node is not code:
                continue
            origin = _source_origin(node, inherited)
            if not catalog.has_node(node, procedure.code_id):
                mutated_semantics = True
                catalog.register_node(procedure.code_id, node, origin=origin)
            if isinstance(node, (ast.Local, ast.Cell)):
                bind_reference(node, origin)
                continue
            for child in reversed(list(_flatten(_iter_children(node)))):
                worklist.append((child, origin))

    visited_blocks = set()
    terminals = (
        cfg.entryTerminal,
        cfg.normalTerminal,
        cfg.failTerminal,
        cfg.errorTerminal,
    )
    pending = deque([cfg.entryTerminal])
    ordered_blocks = []
    while pending:
        block = pending.popleft()
        if block in visited_blocks:
            continue
        visited_blocks.add(block)
        ordered_blocks.append(block)
        if isinstance(block, cfg_graph.Suite):
            visit_ast(block.ops)
        elif isinstance(block, cfg_graph.Switch):
            visit_ast(block.condition)
        elif isinstance(block, cfg_graph.TypeSwitch):
            visit_ast(block.original)
        elif isinstance(block, cfg_graph.ForIter):
            visit_ast(block.iterator)
            visit_ast(block.index)
        elif isinstance(block, cfg_graph.Merge):
            visit_ast(block.phi)
        pending.extend(
            target for _label, target in sorted(block.next.items(), key=lambda item: str(item[0]))
        )

    for terminal in terminals:
        if terminal not in visited_blocks:
            ordered_blocks.append(terminal)
    edge_specs = []
    for block in ordered_blocks:
        occurrences: dict[str, int] = {}
        for label, target in sorted(block.next.items(), key=lambda item: str(item[0])):
            label_key = str(label)
            occurrence = occurrences.get(label_key, 0)
            occurrences[label_key] = occurrence + 1
            edge_specs.append((block, label, target, occurrence))
    catalog.synchronize_cfg(
        procedure.code_id,
        tuple(ordered_blocks),
        tuple(edge_specs),
    )

    semantics_up_to_date = (
        catalog.semantics.ready and procedure.code_id not in catalog.semantics.dirty_codes
    )
    if rebuild_semantics and (mutated_semantics or not semantics_up_to_date):
        from .build_semantics import build_semantics

        # Only this procedure's CFG changed; rebuilding the whole program's
        # semantics here made every per-function transform O(program).
        build_semantics(catalog, codes=(procedure.code_id,))
