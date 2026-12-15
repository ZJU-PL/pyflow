"""Single-pass lexical symbol binding and closure capture analysis (Pass C1)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Literal, Optional, Sequence, Set, Tuple

from pyflow.ir.canonical import ClassFieldSpec, ScopeLexicalInfo, SourceSpan

_DYNAMIC_EXEC_NAMES: FrozenSet[str] = frozenset({"exec", "eval", "locals", "globals", "vars"})

_BASE_BUILTIN_TYPES = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "set",
        "str",
        "tuple",
    }
)


def safe_unparse(node: Optional[ast.AST]) -> Optional[str]:
    """Safely unparse an AST node into stripped Python source text."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        # Preserve string annotations verbatim inside outer quotes so downstream
        # forward-ref detection matches Python AST unparse output.
        return repr(node.value)
    try:
        return ast.unparse(node).strip()
    except Exception:
        return None


def is_stub_body_stmts(stmts: Sequence[ast.stmt]) -> bool:
    """Return True when a function body consists solely of ``...`` / ``pass`` placeholders."""
    if not stmts:
        return False
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        return False
    return True


def _iter_target_names(target: Optional[ast.AST]) -> List[str]:
    names: List[str] = []
    if target is None:
        return names
    stack: List[ast.AST] = [target]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name):
            names.append(cur.id)
        elif isinstance(cur, (ast.Tuple, ast.List)):
            stack.extend(reversed(cur.elts))
        elif isinstance(cur, ast.Starred):
            stack.append(cur.value)
    return names


def _collect_match_pattern_names(pattern: ast.AST) -> List[str]:
    names: List[str] = []
    stack: List[ast.AST] = [pattern]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.MatchAs):
            if cur.name:
                names.append(cur.name)
            if cur.pattern is not None:
                stack.append(cur.pattern)
        elif isinstance(cur, ast.MatchStar):
            if cur.name:
                names.append(cur.name)
        elif isinstance(cur, ast.MatchMapping):
            if cur.rest:
                names.append(cur.rest)
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchSequence):
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchClass):
            stack.extend(reversed(cur.kwd_patterns))
            stack.extend(reversed(cur.patterns))
        elif isinstance(cur, ast.MatchOr):
            stack.extend(reversed(cur.patterns))
    return names


def _dataclass_annotation_terminal(annotation: Optional[ast.expr]) -> Optional[str]:
    cur = annotation
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    if isinstance(cur, ast.Attribute):
        return cur.attr
    return None


def _is_overload_decorator(
    dec: ast.expr,
    typing_mod_names: Set[str],
    overload_names: Set[str],
) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id == "overload" or dec.id in overload_names
    if isinstance(dec, ast.Attribute) and dec.attr == "overload":
        if isinstance(dec.value, ast.Name):
            return (
                dec.value.id in ("typing", "typing_extensions") or dec.value.id in typing_mod_names
            )
    return False


def shadowed_overload_indices(
    stmts: Sequence[ast.stmt],
    typing_mod_names: Optional[Set[str]] = None,
    overload_names: Optional[Set[str]] = None,
) -> FrozenSet[int]:
    """Return statement indices of ``@overload`` stubs overridden by concrete definitions."""
    mod_names = set(typing_mod_names or ())
    ovl_names = set(overload_names or ())
    overload_idx: Dict[str, List[int]] = {}
    last_concrete: Dict[str, int] = {}
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in ("typing", "typing_extensions") and "." not in alias.name:
                    mod_names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level == 0 and stmt.module in ("typing", "typing_extensions"):
                for alias in stmt.names:
                    if alias.name == "overload":
                        ovl_names.add(alias.asname or alias.name)
                    elif alias.name == "*":
                        ovl_names.add("overload")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_ovl = any(
                _is_overload_decorator(dec, mod_names, ovl_names) for dec in stmt.decorator_list
            )
            if is_ovl:
                overload_idx.setdefault(stmt.name, []).append(idx)
            else:
                last_concrete[stmt.name] = idx
    skipped: Set[int] = set()
    for name, indices in overload_idx.items():
        concrete_idx = last_concrete.get(name, -1)
        for idx in indices:
            if idx < concrete_idx:
                skipped.add(idx)
    return frozenset(skipped)


def _compute_definitely_declared_names(stmts: Sequence[ast.stmt]) -> FrozenSet[str]:
    """Return names bound on every normal exit from ``stmts``."""

    def analyze_block(statements: Sequence[ast.stmt], incoming: Set[str]) -> Set[str]:
        present = set(incoming)
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                present.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    present.update(_iter_target_names(target))
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    present.update(_iter_target_names(stmt.target))
            elif isinstance(stmt, ast.AugAssign):
                present.update(_iter_target_names(stmt.target))
            elif isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    present.difference_update(_iter_target_names(target))
            elif isinstance(stmt, ast.If):
                body = analyze_block(stmt.body, present)
                alternative = analyze_block(stmt.orelse, present)
                present = body & alternative
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                body = analyze_block(stmt.body, present)
                alternative = analyze_block(stmt.orelse, present)
                present &= body & alternative
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                body = analyze_block(stmt.body, present)
                present &= body
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                exits = [analyze_block(stmt.body, present)]
                exits.extend(analyze_block(handler.body, present) for handler in stmt.handlers)
                if stmt.orelse:
                    exits[0] = analyze_block(stmt.orelse, exits[0])
                present = set.intersection(*exits) if exits else present
                present = analyze_block(stmt.finalbody, present)
            elif isinstance(stmt, ast.Match):
                exits = [analyze_block(case.body, present) for case in stmt.cases]
                exits.append(present)
                present = set.intersection(*exits)
        return present

    return frozenset(analyze_block(stmts, set()))


def _expr_terminal_name(expr: Optional[ast.expr]) -> Optional[str]:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _is_dataclass_decorator(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call):
        expr = expr.func
    return _expr_terminal_name(expr) == "dataclass"


_TYPING_ONLY_BASES = frozenset({"Generic", "Protocol", "NamedTuple", "TypedDict"})


def _is_namedtuple_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "NamedTuple" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "NamedTuple"
    )


def _is_protocol_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "Protocol" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "Protocol"
    )


def _is_typeddict_base(base: ast.expr, alias_names: FrozenSet[str] = frozenset()) -> bool:
    if isinstance(base, ast.Subscript):
        base = base.value
    return (isinstance(base, ast.Name) and (base.id == "TypedDict" or base.id in alias_names)) or (
        isinstance(base, ast.Attribute) and base.attr == "TypedDict"
    )


def _extract_class_metadata(
    cls_node: ast.ClassDef,
    *,
    typing_namedtuple_names: FrozenSet[str] = frozenset(),
    typing_typeddict_names: FrozenSet[str] = frozenset(),
    typing_protocol_names: FrozenSet[str] = frozenset(),
) -> Tuple[bool, bool, bool, bool, bool, Tuple[ClassFieldSpec, ...], Optional[Tuple[str, ...]]]:
    is_dataclass = any(_is_dataclass_decorator(dec) for dec in cls_node.decorator_list)
    is_namedtuple = any(
        _is_namedtuple_base(base, typing_namedtuple_names) for base in cls_node.bases
    )
    is_typeddict = any(_is_typeddict_base(base, typing_typeddict_names) for base in cls_node.bases)
    is_protocol = any(_is_protocol_base(base, typing_protocol_names) for base in cls_node.bases)
    defines_init = any(
        isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__"
        for stmt in cls_node.body
    )

    match_args: Optional[Tuple[str, ...]] = None
    assigned_values: Dict[str, ast.expr] = {}
    enum_order: List[str] = []
    enum_aliases: Dict[str, Optional[str]] = {}
    enum_tuple_lens: Dict[str, Optional[int]] = {}
    ann_specs: Dict[str, ClassFieldSpec] = {}
    ann_order: List[str] = []

    for stmt in cls_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigned_values[target.id] = stmt.value
                    if target.id == "__match_args__":
                        val = stmt.value
                        if isinstance(val, (ast.Tuple, ast.List)) and all(
                            isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            for elt in val.elts
                        ):
                            match_args = tuple(elt.value for elt in val.elts)
                    if not target.id.startswith("_"):
                        if target.id not in enum_aliases:
                            enum_order.append(target.id)
                        alias_target = (
                            stmt.value.id
                            if isinstance(stmt.value, ast.Name) and stmt.value.id in enum_aliases
                            else None
                        )
                        enum_aliases[target.id] = alias_target
                        enum_tuple_lens[target.id] = (
                            len(stmt.value.elts)
                            if isinstance(stmt.value, ast.Tuple)
                            and not any(isinstance(e, ast.Starred) for e in stmt.value.elts)
                            else None
                        )

    for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        name = stmt.target.id
        if name == "__match_args__" and isinstance(stmt.value, (ast.Tuple, ast.List)):
            if all(
                isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                for elt in stmt.value.elts
            ):
                match_args = tuple(elt.value for elt in stmt.value.elts)
        if name in ann_specs:
            continue
        terminal = _dataclass_annotation_terminal(stmt.annotation)
        is_classvar = terminal == "ClassVar"
        is_initvar = terminal == "InitVar"
        value = stmt.value if stmt.value is not None else assigned_values.get(name)

        has_default = value is not None
        has_factory_call = False
        factory_name: Optional[str] = None
        default_name: Optional[str] = None
        init = True
        kw_only = False
        has_default_const = False
        default_const_value = None

        if isinstance(value, ast.Constant):
            has_default_const = True
            default_const_value = value.value
        elif isinstance(value, ast.Name):
            default_name = value.id
        elif isinstance(value, ast.Call) and _expr_terminal_name(value.func) == "field":
            has_factory_call = not bool(value.args)
            for kw in value.keywords:
                if kw.arg is None:
                    has_factory_call = False
                elif kw.arg == "default_factory":
                    factory_name = _expr_terminal_name(kw.value)
                    has_default = True
                elif kw.arg == "default":
                    if isinstance(kw.value, ast.Constant):
                        has_default_const = True
                        default_const_value = kw.value.value
                    elif isinstance(kw.value, ast.Name):
                        default_name = kw.value.id
                    has_default = True
                elif (
                    kw.arg == "init"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, bool)
                ):
                    init = kw.value.value
                elif (
                    kw.arg == "kw_only"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, bool)
                ):
                    kw_only = kw.value.value

        ann_order.append(name)
        ann_specs[name] = ClassFieldSpec(
            name=name,
            has_annotation=True,
            is_classvar=is_classvar,
            is_initvar=is_initvar,
            has_default=has_default,
            has_factory_call=has_factory_call,
            init=init,
            kw_only=kw_only,
            factory_name=factory_name,
            default_name=default_name,
            has_default_const=has_default_const,
            default_const_value=default_const_value,
        )

    fields_out: List[ClassFieldSpec] = [ann_specs[n] for n in ann_order]
    for name in enum_order:
        if name not in ann_specs:
            fields_out.append(
                ClassFieldSpec(
                    name=name,
                    alias_of=enum_aliases.get(name),
                    enum_value_tuple_len=enum_tuple_lens.get(name),
                )
            )

    return (
        is_dataclass,
        is_namedtuple,
        is_typeddict,
        is_protocol,
        defines_init,
        tuple(fields_out),
        match_args,
    )


@dataclass
class BoundScope:
    """Mutable lexical binding summary built in Pass C1 and frozen into ``ScopeLexicalInfo``."""

    node: Optional[ast.AST]
    qualname: str
    name: str
    kind: Literal["module", "function", "class"]
    span: SourceSpan
    parent: Optional["BoundScope"] = None
    arg_names: Tuple[str, ...] = ()
    param_kinds: Tuple[
        Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]], ...
    ] = ()
    type_param_names: Tuple[str, ...] = ()
    is_async: bool = False
    is_generator: bool = False
    is_lambda: bool = False
    is_method: bool = False
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_property_getter: bool = False
    is_property_setter: bool = False
    is_property_deleter: bool = False
    is_stub_body: bool = False
    param_annotation_texts: Dict[str, str] = field(default_factory=dict)
    return_annotation_text: Optional[str] = None
    raw_base_texts: Tuple[str, ...] = ()
    metaclass_text: Optional[str] = None
    decorator_labels: Tuple[str, ...] = ()
    bound_names: Set[str] = field(default_factory=set)
    loaded_names: Set[str] = field(default_factory=set)
    non_descriptor_loaded_names: Set[str] = field(default_factory=set)
    deleted_names: Set[str] = field(default_factory=set)
    globals: Set[str] = field(default_factory=set)
    nonlocals: Set[str] = field(default_factory=set)
    locals: Set[str] = field(default_factory=set)
    cell_vars: Set[str] = field(default_factory=set)
    free_vars: Set[str] = field(default_factory=set)
    definitely_declared_names: Set[str] = field(default_factory=set)
    has_dynamic_exec: bool = False
    docstring: Optional[str] = None
    has_star_import: bool = False
    subscope_mutated_globals: Set[str] = field(default_factory=set)
    subscope_read_globals: Set[str] = field(default_factory=set)
    implicit_globals: Set[str] = field(default_factory=set)
    write_counts: Dict[str, int] = field(default_factory=dict)
    is_dataclass: bool = False
    is_namedtuple: bool = False
    is_typeddict: bool = False
    is_protocol: bool = False
    is_overload: bool = False
    defines_init: bool = False
    class_fields: Tuple[ClassFieldSpec, ...] = ()
    match_args: Optional[Tuple[str, ...]] = None
    typing_module_names: Set[str] = field(default_factory=set)
    typing_overload_names: Set[str] = field(default_factory=set)
    type_checking_names: Set[str] = field(default_factory=set)
    typing_base_names: Set[str] = field(default_factory=set)
    typing_namedtuple_names: Set[str] = field(default_factory=set)
    typing_typeddict_names: Set[str] = field(default_factory=set)
    typing_protocol_names: Set[str] = field(default_factory=set)
    children: List["BoundScope"] = field(default_factory=list)
    node_map: Dict[int, "BoundScope"] = field(default_factory=dict)

    def single_write_globals(self) -> FrozenSet[str]:
        if self.kind != "module":
            return frozenset()
        return frozenset(
            name
            for name, cnt in self.write_counts.items()
            if cnt == 1
            and name not in self.subscope_read_globals
            and name not in self.subscope_mutated_globals
            and name not in self.globals
        )

    def to_lexical_info(self) -> ScopeLexicalInfo:
        return ScopeLexicalInfo(
            qualname=self.qualname,
            name=self.name,
            kind=self.kind,
            span=self.span,
            arg_names=frozenset(self.arg_names),
            locals=frozenset(self.locals),
            globals=frozenset(self.globals),
            nonlocals=frozenset(self.nonlocals),
            cell_vars=frozenset(self.cell_vars),
            free_vars=frozenset(self.free_vars),
            definitely_declared_names=frozenset(self.definitely_declared_names),
            single_write_globals=self.single_write_globals(),
            implicit_globals=frozenset(self.implicit_globals),
            has_dynamic_exec=self.has_dynamic_exec,
            docstring=self.docstring,
            loaded_names=frozenset(self.loaded_names),
            non_descriptor_loaded_names=frozenset(self.non_descriptor_loaded_names),
        )


def _extract_param_specs(
    args_node: Optional[ast.arguments],
) -> Tuple[
    Tuple[str, ...],
    Tuple[Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]], ...],
]:
    if args_node is None:
        return (), ()
    names: List[str] = []
    specs: List[Tuple[str, Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"]]] = []
    for arg in args_node.posonlyargs:
        names.append(arg.arg)
        specs.append((arg.arg, "posonly"))
    for arg in args_node.args:
        names.append(arg.arg)
        specs.append((arg.arg, "pos_or_kw"))
    if args_node.vararg is not None:
        names.append(args_node.vararg.arg)
        specs.append((args_node.vararg.arg, "vararg"))
    for arg in args_node.kwonlyargs:
        names.append(arg.arg)
        specs.append((arg.arg, "kwonly"))
    if args_node.kwarg is not None:
        names.append(args_node.kwarg.arg)
        specs.append((args_node.kwarg.arg, "varkw"))
    return tuple(names), tuple(specs)


class _ScopeBinder:
    """Internal walker constructing ``BoundScope`` trees in one AST traversal."""

    def __init__(self, filename: str, parent_lexical: Optional[ScopeLexicalInfo] = None) -> None:
        self.filename = filename
        self.root_parent_lexical = parent_lexical
        self.used_qualnames: Set[str] = set()
        self.node_map: Dict[int, BoundScope] = {}
        self._cf_depth: int = 0

    def _record_module_write(self, scope: BoundScope, name: str) -> None:
        if scope.kind == "module" and name and not name.startswith("$"):
            inc = 2 if self._cf_depth > 0 else 1
            scope.write_counts[name] = scope.write_counts.get(name, 0) + inc

    def _unique_qualname(self, base_qualname: str) -> str:
        candidate = base_qualname
        if candidate not in self.used_qualnames:
            self.used_qualnames.add(candidate)
            return candidate
        suffix = 2
        while f"{base_qualname}#{suffix}" in self.used_qualnames:
            suffix += 1
        candidate = f"{base_qualname}#{suffix}"
        self.used_qualnames.add(candidate)
        return candidate

    def bind_module(self, tree: ast.Module, qualname: str, name: str) -> BoundScope:
        span = SourceSpan(filename=self.filename, lineno=1, col_offset=0, qualname=qualname)
        root = BoundScope(
            node=tree,
            qualname=qualname,
            name=name,
            kind="module",
            span=span,
            docstring=ast.get_docstring(tree),
        )
        self.used_qualnames.add(qualname)
        self.node_map[id(tree)] = root
        self._scan_stmt_list(tree.body, root, comp_targets=frozenset())
        root.definitely_declared_names = set(_compute_definitely_declared_names(tree.body))
        self._finalize_tree(root)
        root.node_map = self.node_map
        return root

    def bind_statements(
        self,
        stmts: Sequence[ast.stmt],
        qualname: str,
        name: str,
        kind: Literal["module", "function", "class"],
    ) -> BoundScope:
        first_node = stmts[0] if stmts else None
        span = SourceSpan.from_node(first_node, filename=self.filename, qualname=qualname)
        root = BoundScope(
            node=None,
            qualname=qualname,
            name=name,
            kind=kind,
            span=span,
        )
        if self.root_parent_lexical is not None:
            root.globals.update(self.root_parent_lexical.globals)
            root.nonlocals.update(self.root_parent_lexical.nonlocals)
        self.used_qualnames.add(qualname)
        self._scan_stmt_list(stmts, root, comp_targets=frozenset())
        root.definitely_declared_names = set(_compute_definitely_declared_names(stmts))
        self._finalize_tree(root)
        root.node_map = self.node_map
        return root

    @staticmethod
    def _walrus_target_scope(scope: BoundScope) -> BoundScope:
        # GeneratorExp creates a nested function scope, so PEP 572 bindings target the enclosing non-genexpr scope.
        cur = scope
        while cur.parent is not None and cur.name == "<genexpr>":
            cur = cur.parent
        return cur

    @staticmethod
    def _type_checking_constant(node: ast.expr, scope: BoundScope) -> Optional[bool]:
        if isinstance(node, ast.Name) and node.id in scope.type_checking_names:
            return False
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "TYPE_CHECKING"
            and isinstance(node.value, ast.Name)
            and node.value.id in scope.typing_module_names
        ):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sub = _ScopeBinder._type_checking_constant(node.operand, scope)
            return None if sub is None else not sub
        return None

    def _scan_expr(
        self,
        expr: Optional[ast.expr],
        scope: BoundScope,
        *,
        comp_targets: FrozenSet[str],
        in_bare_descriptor_decorator: bool = False,
    ) -> None:
        if expr is None:
            return
        if isinstance(expr, ast.Name):
            if expr.id in _DYNAMIC_EXEC_NAMES and expr.id not in comp_targets:
                scope.has_dynamic_exec = True
            if isinstance(expr.ctx, ast.Load):
                if expr.id not in comp_targets:
                    scope.loaded_names.add(expr.id)
                    if not in_bare_descriptor_decorator:
                        scope.non_descriptor_loaded_names.add(expr.id)
            elif isinstance(expr.ctx, ast.Store):
                if expr.id not in comp_targets:
                    scope.bound_names.add(expr.id)
            elif isinstance(expr.ctx, ast.Del):
                if expr.id not in comp_targets:
                    scope.deleted_names.add(expr.id)
                    scope.bound_names.add(expr.id)
            return
        if isinstance(expr, ast.Constant):
            return
        if isinstance(expr, ast.NamedExpr):
            self._scan_expr(expr.value, scope, comp_targets=comp_targets)
            if isinstance(expr.target, ast.Name):
                walrus_owner = self._walrus_target_scope(scope)
                walrus_owner.bound_names.add(expr.target.id)
                self._record_module_write(walrus_owner, expr.target.id)
                if walrus_owner is not scope:
                    if walrus_owner.kind in ("function", "class"):
                        scope.nonlocals.add(expr.target.id)
                    else:
                        scope.globals.add(expr.target.id)
            return
        if isinstance(expr, ast.Lambda):
            for default_expr in expr.args.defaults:
                self._scan_expr(default_expr, scope, comp_targets=comp_targets)
            for kw_default in expr.args.kw_defaults:
                self._scan_expr(kw_default, scope, comp_targets=comp_targets)
            line = getattr(expr, "lineno", 0)
            col = getattr(expr, "col_offset", 0)
            qual = self._unique_qualname(f"{scope.qualname}.<lambda>@{line}:{col}")
            arg_names, param_kinds = _extract_param_specs(expr.args)
            child = BoundScope(
                node=expr,
                qualname=qual,
                name="<lambda>",
                kind="function",
                span=SourceSpan.from_node(expr, filename=self.filename, qualname=qual),
                parent=scope,
                arg_names=arg_names,
                param_kinds=param_kinds,
                is_lambda=True,
                typing_module_names=set(scope.typing_module_names),
                typing_overload_names=set(scope.typing_overload_names),
                type_checking_names=set(scope.type_checking_names),
            )
            scope.children.append(child)
            self.node_map[id(expr)] = child
            self._scan_expr(expr.body, child, comp_targets=frozenset())
            return
        if isinstance(expr, ast.GeneratorExp):
            if expr.generators:
                self._scan_expr(expr.generators[0].iter, scope, comp_targets=comp_targets)
            line = getattr(expr, "lineno", 0)
            col = getattr(expr, "col_offset", 0)
            qual = self._unique_qualname(f"{scope.qualname}.<genexpr>@{line}:{col}")
            is_async = any(getattr(gen, "is_async", 0) for gen in expr.generators) or any(
                isinstance(sub, ast.Await)
                for root in [expr.elt, *(cond for g in expr.generators for cond in g.ifs)]
                for sub in ast.walk(root)
            )
            child = BoundScope(
                node=expr,
                qualname=qual,
                name="<genexpr>",
                kind="function",
                span=SourceSpan.from_node(expr, filename=self.filename, qualname=qual),
                parent=scope,
                is_async=is_async,
                is_generator=True,
                typing_module_names=set(scope.typing_module_names),
                typing_overload_names=set(scope.typing_overload_names),
                type_checking_names=set(scope.type_checking_names),
            )
            scope.children.append(child)
            self.node_map[id(expr)] = child
            inner_targets: Set[str] = set()
            for idx, comp in enumerate(expr.generators):
                if idx > 0:
                    self._scan_expr(comp.iter, child, comp_targets=frozenset(inner_targets))
                inner_targets.update(_iter_target_names(comp.target))
                child.bound_names.update(inner_targets)
                for cond in comp.ifs:
                    self._scan_expr(cond, child, comp_targets=frozenset(inner_targets))
            self._scan_expr(expr.elt, child, comp_targets=frozenset(inner_targets))
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp)):
            local_targets = set(comp_targets)
            for idx, comp in enumerate(expr.generators):
                self._scan_expr(comp.iter, scope, comp_targets=frozenset(local_targets))
                local_targets.update(_iter_target_names(comp.target))
                for cond in comp.ifs:
                    self._scan_expr(cond, scope, comp_targets=frozenset(local_targets))
            if isinstance(expr, ast.DictComp):
                self._scan_expr(expr.key, scope, comp_targets=frozenset(local_targets))
                self._scan_expr(expr.value, scope, comp_targets=frozenset(local_targets))
            else:
                self._scan_expr(expr.elt, scope, comp_targets=frozenset(local_targets))
            return
        if isinstance(expr, ast.Attribute):
            if expr.attr in _DYNAMIC_EXEC_NAMES:
                scope.has_dynamic_exec = True
            self._scan_expr(expr.value, scope, comp_targets=comp_targets)
            return
        if isinstance(expr, (ast.Yield, ast.YieldFrom)):
            scope.is_generator = True
            if expr.value is not None:
                self._scan_expr(expr.value, scope, comp_targets=comp_targets)
            return
        for child_node in ast.iter_child_nodes(expr):
            self._scan_expr(child_node, scope, comp_targets=comp_targets)

    def _scan_stmt_list(
        self,
        stmts: Sequence[ast.stmt],
        scope: BoundScope,
        *,
        comp_targets: FrozenSet[str],
    ) -> None:
        skipped = shadowed_overload_indices(
            stmts, scope.typing_module_names, scope.typing_overload_names
        )
        for idx, stmt in enumerate(stmts):
            if idx in skipped:
                continue
            self._scan_stmt(stmt, scope, comp_targets=comp_targets)

    def _scan_stmt(
        self,
        stmt: ast.stmt,
        scope: BoundScope,
        *,
        comp_targets: FrozenSet[str],
    ) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope.bound_names.add(stmt.name)
            self._record_module_write(scope, stmt.name)
            descriptor_names = {"classmethod", "staticmethod", "property"}
            accessor_attrs = {"getter", "setter", "deleter"}
            all_descriptor_decorators = bool(stmt.decorator_list) and all(
                (isinstance(d, ast.Name) and d.id in descriptor_names)
                or (isinstance(d, ast.Attribute) and d.attr in accessor_attrs)
                for d in stmt.decorator_list
            )
            for dec in stmt.decorator_list:
                self._scan_expr(
                    dec,
                    scope,
                    comp_targets=comp_targets,
                    in_bare_descriptor_decorator=(
                        all_descriptor_decorators
                        and isinstance(dec, ast.Name)
                        and dec.id in descriptor_names
                    ),
                )
            for default_expr in stmt.args.defaults:
                self._scan_expr(default_expr, scope, comp_targets=comp_targets)
            for kw_default in stmt.args.kw_defaults:
                self._scan_expr(kw_default, scope, comp_targets=comp_targets)
            for arg in (
                list(stmt.args.posonlyargs)
                + list(stmt.args.args)
                + list(stmt.args.kwonlyargs)
                + ([stmt.args.vararg] if stmt.args.vararg else [])
                + ([stmt.args.kwarg] if stmt.args.kwarg else [])
            ):
                if getattr(arg, "annotation", None) is not None:
                    self._scan_expr(arg.annotation, scope, comp_targets=comp_targets)
            if stmt.returns is not None:
                self._scan_expr(stmt.returns, scope, comp_targets=comp_targets)

            type_params = getattr(stmt, "type_params", ()) or ()
            tp_names: List[str] = []
            for tp in type_params:
                tp_names.append(tp.name)
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets=comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets=comp_targets)

            base_qual = f"{scope.qualname}.{stmt.name}"
            is_getter = is_setter = is_deleter = False
            for dec in stmt.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr in {"setter", "getter", "deleter"}:
                    base_qual = f"{base_qual}.{dec.attr}"
                    if dec.attr == "getter":
                        is_getter = True
                    elif dec.attr == "setter":
                        is_setter = True
                    elif dec.attr == "deleter":
                        is_deleter = True
                    break
            qual = self._unique_qualname(base_qual)
            arg_names, param_kinds = _extract_param_specs(stmt.args)
            param_annotation_texts: Dict[str, str] = {}
            for arg in (
                list(stmt.args.posonlyargs)
                + list(stmt.args.args)
                + list(stmt.args.kwonlyargs)
                + ([stmt.args.vararg] if stmt.args.vararg else [])
                + ([stmt.args.kwarg] if stmt.args.kwarg else [])
            ):
                if getattr(arg, "annotation", None) is not None:
                    ann_text = safe_unparse(arg.annotation)
                    if ann_text is not None:
                        param_annotation_texts[arg.arg] = ann_text
            return_annotation_text = safe_unparse(stmt.returns)
            is_stub_body = is_stub_body_stmts(stmt.body)
            has_non_descriptor_decorator = any(
                not (
                    isinstance(d, ast.Name) and d.id in {"staticmethod", "classmethod", "property"}
                )
                and not (isinstance(d, ast.Attribute) and d.attr in {"getter", "setter", "deleter"})
                for d in stmt.decorator_list
            )
            is_staticmethod = not has_non_descriptor_decorator and any(
                isinstance(d, ast.Name) and d.id == "staticmethod" for d in stmt.decorator_list
            )
            is_classmethod = not has_non_descriptor_decorator and (
                any(isinstance(d, ast.Name) and d.id == "classmethod" for d in stmt.decorator_list)
                or (
                    scope.kind == "class"
                    and stmt.name in {"__class_getitem__", "__init_subclass__"}
                )
            )
            is_property_getter = is_getter or (
                not has_non_descriptor_decorator
                and any(isinstance(d, ast.Name) and d.id == "property" for d in stmt.decorator_list)
            )
            is_overload = any(
                (isinstance(d, ast.Name) and d.id in scope.typing_overload_names)
                or (
                    isinstance(d, ast.Attribute)
                    and d.attr == "overload"
                    and isinstance(d.value, ast.Name)
                    and d.value.id in scope.typing_module_names
                )
                for d in stmt.decorator_list
            )
            child = BoundScope(
                node=stmt,
                qualname=qual,
                name=stmt.name,
                kind="function",
                span=SourceSpan.from_node(stmt, filename=self.filename, qualname=qual),
                parent=scope,
                docstring=ast.get_docstring(stmt),
                arg_names=arg_names,
                param_kinds=param_kinds,
                type_param_names=tuple(tp_names),
                is_async=isinstance(stmt, ast.AsyncFunctionDef),
                is_method=scope.kind == "class",
                is_staticmethod=is_staticmethod,
                is_classmethod=is_classmethod,
                is_property_getter=is_property_getter,
                is_property_setter=is_setter,
                is_property_deleter=is_deleter,
                is_overload=is_overload,
                is_stub_body=is_stub_body,
                param_annotation_texts=param_annotation_texts,
                return_annotation_text=return_annotation_text,
                decorator_labels=tuple(safe_unparse(d) or "" for d in stmt.decorator_list),
                typing_module_names=set(scope.typing_module_names),
                typing_overload_names=set(scope.typing_overload_names),
                type_checking_names=set(scope.type_checking_names),
                typing_base_names=set(scope.typing_base_names),
                typing_namedtuple_names=set(scope.typing_namedtuple_names),
                typing_typeddict_names=set(scope.typing_typeddict_names),
                typing_protocol_names=set(scope.typing_protocol_names),
            )
            scope.children.append(child)
            self.node_map[id(stmt)] = child
            self._scan_stmt_list(stmt.body, child, comp_targets=frozenset())
            return

        if isinstance(stmt, ast.ClassDef):
            scope.bound_names.add(stmt.name)
            self._record_module_write(scope, stmt.name)
            for dec in stmt.decorator_list:
                self._scan_expr(dec, scope, comp_targets=comp_targets)
            for base in stmt.bases:
                self._scan_expr(base, scope, comp_targets=comp_targets)
            for kw in stmt.keywords:
                self._scan_expr(kw.value, scope, comp_targets=comp_targets)

            type_params = getattr(stmt, "type_params", ()) or ()
            tp_names = []
            for tp in type_params:
                tp_names.append(tp.name)
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets=comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets=comp_targets)

            qual = self._unique_qualname(f"{scope.qualname}.{stmt.name}")
            raw_base_texts = tuple(
                text for base in stmt.bases if (text := safe_unparse(base)) is not None
            )
            metaclass_text = next(
                (safe_unparse(kw.value) for kw in stmt.keywords if kw.arg == "metaclass"),
                None,
            )
            is_dc, is_nt, is_td, is_proto, defines_init, fields, match_args = (
                _extract_class_metadata(
                    stmt,
                    typing_namedtuple_names=frozenset(scope.typing_namedtuple_names),
                    typing_typeddict_names=frozenset(scope.typing_typeddict_names),
                    typing_protocol_names=frozenset(scope.typing_protocol_names),
                )
            )
            child = BoundScope(
                node=stmt,
                qualname=qual,
                name=stmt.name,
                kind="class",
                span=SourceSpan.from_node(stmt, filename=self.filename, qualname=qual),
                parent=scope,
                docstring=ast.get_docstring(stmt),
                type_param_names=tuple(tp_names),
                definitely_declared_names=set(_compute_definitely_declared_names(stmt.body)),
                is_dataclass=is_dc,
                is_namedtuple=is_nt,
                is_typeddict=is_td,
                is_protocol=is_proto,
                defines_init=defines_init,
                class_fields=fields,
                match_args=match_args,
                raw_base_texts=raw_base_texts,
                metaclass_text=metaclass_text,
                decorator_labels=tuple(safe_unparse(d) or "" for d in stmt.decorator_list),
                typing_module_names=set(scope.typing_module_names),
                typing_overload_names=set(scope.typing_overload_names),
                type_checking_names=set(scope.type_checking_names),
                typing_base_names=set(scope.typing_base_names),
                typing_namedtuple_names=set(scope.typing_namedtuple_names),
                typing_typeddict_names=set(scope.typing_typeddict_names),
                typing_protocol_names=set(scope.typing_protocol_names),
            )
            scope.children.append(child)
            self.node_map[id(stmt)] = child
            self._scan_stmt_list(stmt.body, child, comp_targets=frozenset())
            return

        if isinstance(stmt, ast.Global):
            scope.globals.update(stmt.names)
            return

        if isinstance(stmt, ast.Nonlocal):
            scope.nonlocals.update(stmt.names)
            return

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.asname:
                    bound = alias.asname
                else:
                    bound = alias.name.split(".", 1)[0]
                scope.bound_names.add(bound)
                self._record_module_write(scope, bound)
                if alias.name in ("typing", "typing_extensions") and "." not in alias.name:
                    scope.typing_module_names.add(alias.asname or alias.name)
            return

        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    scope.has_star_import = True
                else:
                    bound = alias.asname or alias.name
                    scope.bound_names.add(bound)
                    self._record_module_write(scope, bound)
                if stmt.level == 0 and stmt.module in ("typing", "typing_extensions"):
                    bound = alias.asname or alias.name
                    if alias.name == "TYPE_CHECKING":
                        scope.type_checking_names.add(bound)
                    elif alias.name == "overload":
                        scope.typing_overload_names.add(bound)
                    if alias.name in _TYPING_ONLY_BASES:
                        scope.typing_base_names.add(bound)
                    if alias.name == "NamedTuple":
                        scope.typing_namedtuple_names.add(bound)
                    elif alias.name == "TypedDict":
                        scope.typing_typeddict_names.add(bound)
                    elif alias.name == "Protocol":
                        scope.typing_protocol_names.add(bound)
                    if alias.name == "*":
                        scope.type_checking_names.add("TYPE_CHECKING")
                        scope.typing_overload_names.add("overload")
                        scope.typing_base_names.update(_TYPING_ONLY_BASES)
                        scope.typing_namedtuple_names.add("NamedTuple")
                        scope.typing_typeddict_names.add("TypedDict")
                        scope.typing_protocol_names.add("Protocol")
            return

        if isinstance(stmt, ast.Assign):
            self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            for target in stmt.targets:
                self._scan_target(target, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            self._scan_expr(stmt.annotation, scope, comp_targets=comp_targets)
            if isinstance(stmt.target, ast.Name):
                scope.bound_names.add(stmt.target.id)
                if stmt.value is not None:
                    self._record_module_write(scope, stmt.target.id)
            else:
                self._scan_target(stmt.target, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                scope.loaded_names.add(stmt.target.id)
                scope.non_descriptor_loaded_names.add(stmt.target.id)
                scope.bound_names.add(stmt.target.id)
                self._record_module_write(scope, stmt.target.id)
            else:
                self._scan_target(stmt.target, scope, comp_targets=comp_targets)
            self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            return

        if hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            scope.bound_names.add(stmt.name.id)
            self._record_module_write(scope, stmt.name.id)
            for tp in getattr(stmt, "type_params", ()) or ():
                if getattr(tp, "bound", None) is not None:
                    self._scan_expr(tp.bound, scope, comp_targets=comp_targets)
                if getattr(tp, "default_value", None) is not None:
                    self._scan_expr(tp.default_value, scope, comp_targets=comp_targets)
            self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                self._scan_target(target, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._scan_expr(stmt.iter, scope, comp_targets=comp_targets)
            self._cf_depth += 1
            try:
                self._scan_target(stmt.target, scope, comp_targets=comp_targets)
                self._scan_stmt_list(stmt.body, scope, comp_targets=comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets=comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if isinstance(stmt, ast.While):
            self._scan_expr(stmt.test, scope, comp_targets=comp_targets)
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets=comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets=comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if isinstance(stmt, ast.If):
            cur_if: Optional[ast.If] = stmt
            while cur_if is not None:
                tc_val = self._type_checking_constant(cur_if.test, scope)
                if tc_val is not None:
                    chosen = cur_if.body if tc_val else cur_if.orelse
                    if len(chosen) == 1 and isinstance(chosen[0], ast.If):
                        cur_if = chosen[0]
                        continue
                    self._scan_stmt_list(chosen, scope, comp_targets=comp_targets)
                    return
                self._scan_expr(cur_if.test, scope, comp_targets=comp_targets)
                self._cf_depth += 1
                try:
                    self._scan_stmt_list(cur_if.body, scope, comp_targets=comp_targets)
                finally:
                    self._cf_depth -= 1
                if len(cur_if.orelse) == 1 and isinstance(cur_if.orelse[0], ast.If):
                    cur_if = cur_if.orelse[0]
                    continue
                self._cf_depth += 1
                try:
                    self._scan_stmt_list(cur_if.orelse, scope, comp_targets=comp_targets)
                finally:
                    self._cf_depth -= 1
                return
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._scan_expr(item.context_expr, scope, comp_targets=comp_targets)
                if item.optional_vars is not None:
                    self._scan_target(item.optional_vars, scope, comp_targets=comp_targets)
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets=comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if isinstance(stmt, (ast.Try, ast.TryStar)):
            self._cf_depth += 1
            try:
                self._scan_stmt_list(stmt.body, scope, comp_targets=comp_targets)
                for handler in stmt.handlers:
                    if handler.type is not None:
                        self._scan_expr(handler.type, scope, comp_targets=comp_targets)
                    if handler.name:
                        scope.bound_names.add(handler.name)
                        self._record_module_write(scope, handler.name)
                    self._scan_stmt_list(handler.body, scope, comp_targets=comp_targets)
                self._scan_stmt_list(stmt.orelse, scope, comp_targets=comp_targets)
                self._scan_stmt_list(stmt.finalbody, scope, comp_targets=comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            self._scan_expr(stmt.subject, scope, comp_targets=comp_targets)
            self._cf_depth += 1
            try:
                for case in stmt.cases:
                    matched_names = _collect_match_pattern_names(case.pattern)
                    scope.bound_names.update(matched_names)
                    for mname in matched_names:
                        self._record_module_write(scope, mname)
                    self._scan_match_pattern_exprs(case.pattern, scope, comp_targets=comp_targets)
                    if case.guard is not None:
                        self._scan_expr(case.guard, scope, comp_targets=comp_targets)
                    self._scan_stmt_list(case.body, scope, comp_targets=comp_targets)
            finally:
                self._cf_depth -= 1
            return

        if isinstance(stmt, ast.Return):
            self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.Raise):
            self._scan_expr(stmt.exc, scope, comp_targets=comp_targets)
            self._scan_expr(stmt.cause, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.Assert):
            self._scan_expr(stmt.test, scope, comp_targets=comp_targets)
            self._scan_expr(stmt.msg, scope, comp_targets=comp_targets)
            return

        if isinstance(stmt, ast.Expr):
            self._scan_expr(stmt.value, scope, comp_targets=comp_targets)
            return

    def _scan_target(
        self,
        target: ast.AST,
        scope: BoundScope,
        *,
        comp_targets: FrozenSet[str],
    ) -> None:
        if isinstance(target, ast.Name):
            if target.id not in comp_targets:
                scope.bound_names.add(target.id)
                if isinstance(target.ctx, ast.Del):
                    scope.deleted_names.add(target.id)
                else:
                    self._record_module_write(scope, target.id)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._scan_target(elt, scope, comp_targets=comp_targets)
            return
        if isinstance(target, ast.Starred):
            self._scan_target(target.value, scope, comp_targets=comp_targets)
            return
        if isinstance(target, ast.Attribute):
            self._scan_expr(target.value, scope, comp_targets=comp_targets)
            return
        if isinstance(target, ast.Subscript):
            self._scan_expr(target.value, scope, comp_targets=comp_targets)
            self._scan_expr(target.slice, scope, comp_targets=comp_targets)
            return

    def _scan_match_pattern_exprs(
        self,
        pattern: ast.AST,
        scope: BoundScope,
        *,
        comp_targets: FrozenSet[str],
    ) -> None:
        if isinstance(pattern, ast.MatchValue):
            self._scan_expr(pattern.value, scope, comp_targets=comp_targets)
        elif isinstance(pattern, ast.MatchClass):
            scope.loaded_names.add("isinstance")
            self._scan_expr(pattern.cls, scope, comp_targets=comp_targets)
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets=comp_targets)
            for p in pattern.kwd_patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets=comp_targets)
        elif isinstance(pattern, ast.MatchMapping):
            for k in pattern.keys:
                self._scan_expr(k, scope, comp_targets=comp_targets)
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets=comp_targets)
        elif isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
            for p in pattern.patterns:
                self._scan_match_pattern_exprs(p, scope, comp_targets=comp_targets)
        elif isinstance(pattern, ast.MatchAs) and pattern.pattern is not None:
            self._scan_match_pattern_exprs(pattern.pattern, scope, comp_targets=comp_targets)

    def _finalize_tree(self, root: BoundScope) -> None:
        all_scopes: List[BoundScope] = []
        stack = [root]
        while stack:
            cur = stack.pop()
            all_scopes.append(cur)
            cur.locals = (cur.bound_names | set(cur.arg_names) | set(cur.type_param_names)) - (
                cur.globals | cur.nonlocals
            )
            if cur is not root:
                root.subscope_mutated_globals.update(cur.globals)
                if cur.has_dynamic_exec:
                    root.has_dynamic_exec = True
            stack.extend(reversed(cur.children))

        # Bottom-up free/cell variable propagation respecting Python class-body exclusion.
        for scope in reversed(all_scopes):
            if scope.parent is None:
                continue
            referenced = (
                (scope.loaded_names | scope.bound_names | scope.deleted_names | scope.nonlocals)
                - scope.locals
                - scope.globals
            )
            referenced.update(scope.nonlocals)
            for name in referenced:
                is_nonlocal = name in scope.nonlocals
                anc = scope.parent
                path: List[BoundScope] = []
                owner: Optional[BoundScope] = None
                while anc is not None:
                    if name in anc.globals and not is_nonlocal:
                        break
                    if anc.kind == "function" and name in anc.locals:
                        owner = anc
                        break
                    path.append(anc)
                    anc = anc.parent
                if owner is not None:
                    owner.cell_vars.add(name)
                    scope.free_vars.add(name)
                    for mid in path:
                        if mid.kind != "class":
                            mid.free_vars.add(name)
                elif not is_nonlocal:
                    root.subscope_read_globals.add(name)
                    scope.implicit_globals.add(name)
            root.subscope_read_globals.update(scope.globals)
            # Propagate nested child's already-resolved free variables upwards if not locally bound here.
            for name in list(scope.free_vars):
                if name in scope.locals or name in scope.globals:
                    continue
                if scope.parent is not None and scope.parent.kind == "function":
                    if name in scope.parent.locals:
                        scope.parent.cell_vars.add(name)
                    elif name not in scope.parent.globals:
                        scope.parent.free_vars.add(name)


def bind_module_scopes(
    tree: ast.Module,
    *,
    qualname: str,
    name: Optional[str] = None,
    filename: str = "<module>",
) -> BoundScope:
    """Run Pass C1 lexical scope binding over a module AST."""
    mod_name = name if name is not None else qualname.rsplit(".", 1)[-1]
    return _ScopeBinder(filename).bind_module(tree, qualname, mod_name)


def bind_statements_scope(
    stmts: Sequence[ast.stmt],
    *,
    qualname: str,
    filename: str = "<dynamic>",
    kind: Literal["module", "function", "class"] = "module",
    parent_lexical: Optional[ScopeLexicalInfo] = None,
) -> BoundScope:
    """Run Pass C1 lexical scope binding over dynamic ``eval``/``exec`` statements."""
    return _ScopeBinder(filename, parent_lexical=parent_lexical).bind_statements(
        stmts, qualname, qualname.rsplit(".", 1)[-1], kind
    )
