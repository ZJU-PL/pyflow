"""Symbol discovery and scope initialization for constraint call analysis."""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict, deque
from typing import DefaultDict, Dict, Iterable, Optional, Sequence, Set, List

from pyflow.language.asttools import contains_yield, extract_decorator_name

from .model import (
    AbstractValue,
    CLASS_KIND,
    ClassInfo,
    FunctionInfo,
    ScopeInfo,
    make_class,
    make_func,
    make_instance,
    make_string,
    copy_env,
)

# Builtins resolve through the global/builtin fallback, not as closure vars.
_BUILTIN_NAMES = frozenset(dir(builtins))


_TRY_TYPES: tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
_AST_LEAF_SKIP = (
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)


class _FunctionLocalNameVisitor(ast.NodeVisitor):
    __slots__ = ("local_names", "loaded_names", "global_names", "nonlocal_names")

    def __init__(self, local_names: set[str]) -> None:
        self.local_names = local_names
        self.loaded_names: Set[str] = set()
        self.global_names: Set[str] = set()
        self.nonlocal_names: Set[str] = set()

    def visit_Name(self, inner: ast.Name) -> None:
        if isinstance(inner.ctx, ast.Load):
            self.loaded_names.add(inner.id)
        elif isinstance(inner.ctx, (ast.Store, ast.Del)):
            self.local_names.add(inner.id)

    def visit_FunctionDef(self, inner: ast.FunctionDef) -> None:
        self.local_names.add(inner.name)

    def visit_AsyncFunctionDef(self, inner: ast.AsyncFunctionDef) -> None:
        self.local_names.add(inner.name)

    def visit_ClassDef(self, inner: ast.ClassDef) -> None:
        self.local_names.add(inner.name)

    def visit_Global(self, inner: ast.Global) -> None:
        self.global_names.update(inner.names)

    def visit_Nonlocal(self, inner: ast.Nonlocal) -> None:
        self.nonlocal_names.update(inner.names)


class _ClassBodyVisitor(ast.NodeVisitor):
    __slots__ = ("local_names", "loaded_names")

    def __init__(self) -> None:
        self.local_names: set[str] = set()
        self.loaded_names: Set[str] = set()

    def visit_Name(self, inner: ast.Name) -> None:
        if isinstance(inner.ctx, ast.Load):
            self.loaded_names.add(inner.id)
        elif isinstance(inner.ctx, (ast.Store, ast.Del)):
            self.local_names.add(inner.id)

    def visit_FunctionDef(self, inner: ast.FunctionDef) -> None:
        self.local_names.add(inner.name)
        for decorator in inner.decorator_list:
            self.visit(decorator)
        for default in inner.args.defaults:
            self.visit(default)
        for default in inner.args.kw_defaults:
            if default is not None:
                self.visit(default)
        if inner.returns is not None:
            self.visit(inner.returns)

    def visit_AsyncFunctionDef(self, inner: ast.AsyncFunctionDef) -> None:
        self.local_names.add(inner.name)
        for decorator in inner.decorator_list:
            self.visit(decorator)
        for default in inner.args.defaults:
            self.visit(default)
        for default in inner.args.kw_defaults:
            if default is not None:
                self.visit(default)
        if inner.returns is not None:
            self.visit(inner.returns)

    def visit_ClassDef(self, inner: ast.ClassDef) -> None:
        self.local_names.add(inner.name)
        for base in inner.bases:
            self.visit(base)
        for keyword in inner.keywords:
            self.visit(keyword.value)
        for decorator in inner.decorator_list:
            self.visit(decorator)

    def visit_Import(self, inner: ast.Import) -> None:
        for alias in inner.names:
            self.local_names.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, inner: ast.ImportFrom) -> None:
        for alias in inner.names:
            if alias.name == "*":
                continue
            self.local_names.add(alias.asname or alias.name)


class _SymbolAnalysisMixin:
    """Collects functions, classes, and scopes from loaded modules."""

    def _iter_statement_bodies(self, stmt: ast.stmt):
        """Yield nested statement lists that may contain nested function defs."""
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            yield stmt.body
            yield stmt.orelse
        elif isinstance(stmt, _TRY_TYPES):
            yield stmt.body
            for handler in stmt.handlers:
                yield handler.body
            yield stmt.orelse
            yield stmt.finalbody
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield stmt.body
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield case.body

    def _infer_function_scope_info(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[set[str], set[str], set[str], bool]:
        """Infer `(global_names, nonlocal_names, closure_vars, is_generator)` in a single pass."""
        args = node.args
        local_names: set[str] = {arg.arg for arg in args.posonlyargs}
        if args.args:
            local_names.update(arg.arg for arg in args.args)
        if args.kwonlyargs:
            local_names.update(arg.arg for arg in args.kwonlyargs)
        if args.vararg:
            local_names.add(args.vararg.arg)
        if args.kwarg:
            local_names.add(args.kwarg.arg)

        loaded_names: Set[str] = set()
        global_names: Set[str] = set()
        nonlocal_names: Set[str] = set()
        is_generator = False

        name_type = ast.Name
        load_type = ast.Load
        store_del_types = (ast.Store, ast.Del)
        fn_cls_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        yield_types = (ast.Yield, ast.YieldFrom)
        leaf_skip = _AST_LEAF_SKIP
        ast_type = ast.AST

        stack: list[ast.AST] = list(node.body)
        while stack:
            inner = stack.pop()
            if isinstance(inner, name_type):
                if isinstance(inner.ctx, load_type):
                    loaded_names.add(inner.id)
                elif isinstance(inner.ctx, store_del_types):
                    local_names.add(inner.id)
                continue
            if isinstance(inner, fn_cls_types):
                local_names.add(inner.name)
                continue
            if isinstance(inner, ast.Global):
                global_names.update(inner.names)
                continue
            if isinstance(inner, ast.Nonlocal):
                nonlocal_names.update(inner.names)
                continue
            if isinstance(inner, leaf_skip):
                continue
            if isinstance(inner, yield_types):
                is_generator = True
            for fname in inner._fields:
                val = getattr(inner, fname, None)
                if isinstance(val, ast_type):
                    stack.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast_type):
                            stack.append(item)

        closure = {
            name
            for name in loaded_names
            if name not in local_names and name not in global_names and name not in _BUILTIN_NAMES
        }
        closure.update(nonlocal_names)
        return global_names, nonlocal_names, closure, is_generator

    def _infer_function_scope_vars(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[set[str], set[str], set[str]]:
        """Infer `(global_names, nonlocal_names, closure_vars)` in a single pass."""
        global_names, nonlocal_names, closure, _ = self._infer_function_scope_info(node)
        return global_names, nonlocal_names, closure

    def _infer_closure_vars(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        """
        Infer free variables referenced by a function body.

        This is a lightweight lexical pass; runtime rebinding is handled later
        by the fixpoint when closure inputs are bound.
        """
        _, _, closure = self._infer_function_scope_vars(node)
        return closure

    def _infer_lambda_closure_vars(self, node: ast.Lambda) -> set[str]:
        """Lambda variant of free-variable inference."""
        args = node.args
        local_names: set[str] = {arg.arg for arg in args.posonlyargs}
        if args.args:
            local_names.update(arg.arg for arg in args.args)
        if args.kwonlyargs:
            local_names.update(arg.arg for arg in args.kwonlyargs)
        if args.vararg:
            local_names.add(args.vararg.arg)
        if args.kwarg:
            local_names.add(args.kwarg.arg)

        loaded_names: set[str] = set()
        name_type = ast.Name
        load_type = ast.Load
        store_del_types = (ast.Store, ast.Del)
        leaf_skip = _AST_LEAF_SKIP
        ast_type = ast.AST
        stack: list[ast.AST] = [node.body]
        while stack:
            inner = stack.pop()
            if isinstance(inner, name_type):
                if isinstance(inner.ctx, load_type):
                    loaded_names.add(inner.id)
                elif isinstance(inner.ctx, store_del_types):
                    local_names.add(inner.id)
                continue
            if isinstance(inner, leaf_skip):
                continue
            for fname in inner._fields:
                val = getattr(inner, fname, None)
                if isinstance(val, ast_type):
                    stack.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast_type):
                            stack.append(item)
        return {
            name for name in loaded_names if name not in local_names and name not in _BUILTIN_NAMES
        }

    def _infer_scope_directives(self, statements: Sequence[ast.stmt]) -> tuple[set[str], set[str]]:
        """Collect direct-scope `global` and `nonlocal` declarations."""
        global_names: Set[str] = set()
        nonlocal_names: Set[str] = set()
        stack: list[Sequence[ast.stmt]] = [statements]
        while stack:
            block = stack.pop()
            for stmt in block:
                if isinstance(stmt, ast.Global):
                    global_names.update(stmt.names)
                elif isinstance(stmt, ast.Nonlocal):
                    nonlocal_names.update(stmt.names)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    if stmt.body:
                        stack.append(stmt.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                elif isinstance(stmt, _TRY_TYPES):
                    if stmt.body:
                        stack.append(stmt.body)
                    for handler in stmt.handlers:
                        if handler.body:
                            stack.append(handler.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                    if stmt.finalbody:
                        stack.append(stmt.finalbody)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    if stmt.body:
                        stack.append(stmt.body)
                elif isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        if case.body:
                            stack.append(case.body)
        return global_names, nonlocal_names

    def _infer_global_nonlocal_names(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[set[str], set[str]]:
        """Collect `global` and `nonlocal` declarations in direct function body."""
        return self._infer_scope_directives(node.body)

    def _infer_class_closure_vars(
        self,
        node: ast.ClassDef,
        *,
        global_names: Optional[set[str]] = None,
        nonlocal_names: Optional[set[str]] = None,
    ) -> set[str]:
        """Infer outer-scope names read while executing a class body."""
        if global_names is None or nonlocal_names is None:
            global_names, nonlocal_names = self._infer_scope_directives(node.body)

        local_names: Set[str] = set()
        loaded_names: Set[str] = set()
        name_type = ast.Name
        load_type = ast.Load
        store_del_types = (ast.Store, ast.Del)
        fn_types = (ast.FunctionDef, ast.AsyncFunctionDef)
        leaf_skip = _AST_LEAF_SKIP
        ast_type = ast.AST

        stack: list[ast.AST] = list(node.body)
        while stack:
            inner = stack.pop()
            if isinstance(inner, name_type):
                if isinstance(inner.ctx, load_type):
                    loaded_names.add(inner.id)
                elif isinstance(inner.ctx, store_del_types):
                    local_names.add(inner.id)
                continue
            if isinstance(inner, fn_types):
                local_names.add(inner.name)
                stack.extend(inner.decorator_list)
                stack.extend(inner.args.defaults)
                for default in inner.args.kw_defaults:
                    if default is not None:
                        stack.append(default)
                if inner.returns is not None:
                    stack.append(inner.returns)
                continue
            if isinstance(inner, ast.ClassDef):
                local_names.add(inner.name)
                stack.extend(inner.bases)
                for keyword in inner.keywords:
                    stack.append(keyword.value)
                stack.extend(inner.decorator_list)
                continue
            if isinstance(inner, ast.Import):
                for alias in inner.names:
                    local_names.add(alias.asname or alias.name.split(".")[0])
                continue
            if isinstance(inner, ast.ImportFrom):
                for alias in inner.names:
                    if alias.name != "*":
                        local_names.add(alias.asname or alias.name)
                continue
            if isinstance(inner, leaf_skip):
                continue
            for fname in inner._fields:
                val = getattr(inner, fname, None)
                if isinstance(val, ast_type):
                    stack.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast_type):
                            stack.append(item)

        closure = {
            name
            for name in loaded_names
            if name not in local_names and name not in global_names and name not in _BUILTIN_NAMES
        }
        closure.update(nonlocal_names)
        return closure

    def _collect_nested_functions(
        self,
        module_name: str,
        parent_qualname: str,
        statements: Sequence[ast.stmt],
    ) -> None:
        """Recursively collect nested function definitions under `parent_qualname`."""
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_qualname = f"{parent_qualname}.{stmt.name}"
                global_names, nonlocal_names, closure_vars, is_generator = (
                    self._infer_function_scope_info(stmt)
                )
                self.functions[nested_qualname] = self._build_function_info(
                    module_name,
                    nested_qualname,
                    stmt,
                    is_method=False,
                    is_staticmethod=False,
                    is_classmethod=False,
                    owner_class=None,
                    parent_scope=parent_qualname,
                    global_names=global_names,
                    nonlocal_names=nonlocal_names,
                    closure_vars=closure_vars,
                    is_generator=is_generator,
                )
                self._collect_nested_functions(module_name, nested_qualname, stmt.body)
            elif isinstance(stmt, ast.ClassDef):
                nested_qualname = f"{parent_qualname}.{stmt.name}"
                self._collect_class_symbol(
                    module_name,
                    stmt,
                    nested_qualname,
                    parent_scope=parent_qualname,
                    parent_class_qualname=(
                        parent_qualname if parent_qualname in self.classes else None
                    ),
                )

            for body in self._iter_statement_bodies(stmt):
                self._collect_nested_functions(module_name, parent_qualname, body)

    def _collect_class_symbol(
        self,
        module_name: str,
        node: ast.ClassDef,
        class_qualname: str,
        parent_scope: Optional[str] = None,
        parent_class_qualname: Optional[str] = None,
    ) -> None:
        """
        Collect class metadata, methods, and nested classes.

        Nested classes are also published into parent class fields so attribute
        access like `A.B` can resolve.
        """
        global_names, nonlocal_names = self._infer_scope_directives(node.body)
        class_info = ClassInfo(
            qualname=class_qualname,
            module=module_name,
            node=node,
            parent_scope=parent_scope,
            global_names=global_names,
            nonlocal_names=nonlocal_names,
            closure_vars=self._infer_class_closure_vars(
                node,
                global_names=global_names,
                nonlocal_names=nonlocal_names,
            ),
            bases_raw=list(node.bases),
            metaclass_raw=next(
                (keyword.value for keyword in node.keywords if keyword.arg == "metaclass"),
                None,
            ),
            bases=[],
            metaclass=None,
            methods={},
            static_methods=set(),
            class_methods=set(),
        )
        self.classes[class_qualname] = class_info
        if parent_class_qualname is not None:
            self.class_fields[parent_class_qualname][node.name].add(make_class(class_qualname))
            if node.name in ("__getattribute__", "__getattr__"):
                self._written_hook_owners[node.name].add(parent_class_qualname)

        for child in node.body:
            if isinstance(child, ast.ClassDef):
                nested_qualname = f"{class_qualname}.{child.name}"
                self._collect_class_symbol(
                    module_name,
                    child,
                    nested_qualname,
                    parent_scope=class_qualname,
                    parent_class_qualname=class_qualname,
                )
                continue
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            method_qualname = f"{class_qualname}.{child.name}"
            decorator_names = {extract_decorator_name(deco) for deco in child.decorator_list}
            is_staticmethod = (
                "staticmethod" in decorator_names or "builtins.staticmethod" in decorator_names
            )
            is_classmethod = (
                "classmethod" in decorator_names
                or "builtins.classmethod" in decorator_names
                or child.name == "__init_subclass__"
            )
            global_names, nonlocal_names, closure_vars, is_generator = (
                self._infer_function_scope_info(child)
            )
            self.functions[method_qualname] = self._build_function_info(
                module_name,
                method_qualname,
                child,
                is_method=True,
                is_staticmethod=is_staticmethod,
                is_classmethod=is_classmethod,
                owner_class=class_qualname,
                parent_scope=None,
                global_names=global_names,
                nonlocal_names=nonlocal_names,
                closure_vars=closure_vars,
                is_generator=is_generator,
            )
            class_info.methods[child.name] = method_qualname
            if is_staticmethod:
                class_info.static_methods.add(child.name)
            if is_classmethod:
                class_info.class_methods.add(child.name)
            self._collect_nested_functions(module_name, method_qualname, child.body)

    def _module_source_text(self, module_name: str, module_info) -> Optional[str]:
        if module_name == self.entry_module_name:
            return self.source_code
        if module_info.path:
            source = self.additional_sources.get(module_info.path)
            if source is not None:
                return source
            return self.project_context.source_files.get(module_info.path)
        return None

    def _collect_symbols(self) -> None:
        """Collect top-level functions/classes and bootstrap module exports."""
        for module_name, module_info in self.modules.items():
            exports: DefaultDict[str, Set[AbstractValue]] = defaultdict(set)
            for node in module_info.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualname = f"{module_name}.{node.name}"
                    global_names, nonlocal_names, closure_vars, is_generator = (
                        self._infer_function_scope_info(node)
                    )
                    self.functions[qualname] = self._build_function_info(
                        module_name,
                        qualname,
                        node,
                        is_method=False,
                        is_staticmethod=False,
                        is_classmethod=False,
                        owner_class=None,
                        parent_scope=None,
                        global_names=global_names,
                        nonlocal_names=nonlocal_names,
                        closure_vars=closure_vars,
                        is_generator=is_generator,
                    )
                    exports[node.name].add(make_func(qualname))
                    self._collect_nested_functions(module_name, qualname, node.body)
                elif isinstance(node, ast.ClassDef):
                    class_qualname = f"{module_name}.{node.name}"
                    self._collect_class_symbol(
                        module_name,
                        node,
                        class_qualname,
                        parent_scope=None,
                    )
                    exports[node.name].add(make_class(class_qualname))

            source_text = self._module_source_text(module_name, module_info)
            if source_text is None or "lambda" in source_text:
                self._collect_lambdas(module_name, module_info.tree)

            self._propagate_top_level_aliases(module_info, exports)

            self.module_bindings[module_name] = {
                name: set(values) for name, values in exports.items()
            }

    def _propagate_top_level_aliases(
        self,
        module_info,
        bindings: Dict[str, Set[AbstractValue]],
    ) -> bool:
        """Propagate simple top-level ``x = y`` and ``x = <literal>`` aliases."""
        changed = False
        for node in module_info.tree.body:
            if not isinstance(node, ast.Assign):
                continue
            assigned_values: Set[AbstractValue] = set()
            if isinstance(node.value, ast.Name):
                assigned_values.update(bindings.get(node.value.id, set()))
            elif isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str):
                    assigned_values.add(make_string(node.value.value))
                elif isinstance(node.value.value, int):
                    assigned_values.add(make_string(f"#{node.value.value}"))
            if not assigned_values:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    target_set = bindings.setdefault(target.id, set())
                    if not assigned_values.issubset(target_set):
                        target_set.update(assigned_values)
                        changed = True
        return changed

    def _resolve_module_annotated_bindings(self) -> None:
        """Resolve module-level ``AnnAssign`` targets after imports and classes are collected."""
        if not self.options.use_type_hints:
            return
        changed_modules: List[str] = []
        for module_name, module_info in self.modules.items():
            bindings = self.module_bindings.setdefault(module_name, {})
            module_changed = False
            for node in module_info.tree.body:
                if (
                    not isinstance(node, ast.AnnAssign)
                    or not isinstance(node.target, ast.Name)
                    or node.target.id.startswith("_")
                ):
                    continue
                if bindings.get(node.target.id):
                    continue
                annotated_values = self._resolve_type_expression_values(
                    node.annotation,
                    module_name,
                    env=bindings,
                )
                if not annotated_values:
                    continue
                target_values = bindings.setdefault(node.target.id, set())
                is_type_obj = self._return_annotation_is_type_object(node.annotation)
                if is_type_obj:
                    new_vals = annotated_values
                else:
                    new_vals = {
                        make_instance(value.name) if value.kind == CLASS_KIND else value
                        for value in annotated_values
                    }
                if not new_vals.issubset(target_values):
                    target_values.update(new_vals)
                    module_changed = True
            if module_changed:
                self._propagate_top_level_aliases(module_info, bindings)
                changed_modules.append(module_name)

        if not changed_modules:
            return
        imports = getattr(self, "_import_from_nodes_by_module", None)
        dependents = getattr(self, "_import_dependents", None)
        if not imports or not dependents:
            return
        queue = deque()
        pending: Set[str] = set()
        for changed_mod in changed_modules:
            for dependent in sorted(dependents.get(changed_mod, ())):
                if dependent not in pending:
                    queue.append(dependent)
                    pending.add(dependent)
        while queue:
            module_name = queue.popleft()
            pending.remove(module_name)
            env = copy_env(self.module_bindings[module_name])
            for node in imports[module_name]:
                self._bind_import_from(node, module_name, env)
            if self._merge_bindings(self.module_bindings[module_name], env):
                self._propagate_top_level_aliases(
                    self.modules[module_name], self.module_bindings[module_name]
                )
                for dependent in sorted(dependents[module_name] - pending):
                    queue.append(dependent)
                    pending.add(dependent)

    def _collect_lambdas(self, module_name: str, module_tree: ast.Module) -> None:
        """Collect lambda expressions with stable per-scope synthetic names."""
        scope_stack: List[str] = [module_name]
        lambda_counters: Dict[str, int] = {}

        def _register_lambda(node: ast.Lambda) -> None:
            parent_scope = scope_stack[-1]
            line = getattr(node, "lineno", -1)
            col = getattr(node, "col_offset", -1)
            lambda_counters[parent_scope] = lambda_counters.get(parent_scope, 0) + 1
            base_name = f"<lambda{lambda_counters[parent_scope]}>"
            qualname = f"{parent_scope}.{base_name}"
            suffix = 1
            while qualname in self.functions:
                suffix += 1
                qualname = f"{parent_scope}.{base_name}#{suffix}"

            self.functions[qualname] = self._build_function_info(
                module_name=module_name,
                qualname=qualname,
                node=node,
                is_method=False,
                is_staticmethod=False,
                is_classmethod=False,
                owner_class=None,
                parent_scope=parent_scope,
                global_names=set(),
                nonlocal_names=set(),
                closure_vars=self._infer_lambda_closure_vars(node),
            )
            self.lambda_functions[(parent_scope, line, col)] = qualname
            self.lambda_functions_by_node[id(node)] = qualname

        scope_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        lambda_type = ast.Lambda
        skip_types = (ast.Name, *_AST_LEAF_SKIP)
        ast_type = ast.AST
        # Traverse AST iteratively in exact DFS pre-order so `<lambdaN>` numbering matches.
        work: List[tuple[ast.AST, bool]] = [(module_tree, False)]
        while work:
            cur, is_exit = work.pop()
            if is_exit:
                scope_stack.pop()
                continue
            if isinstance(cur, scope_types):
                scope_stack.append(f"{scope_stack[-1]}.{cur.name}")
                work.append((cur, True))
            elif isinstance(cur, lambda_type):
                _register_lambda(cur)
            elif isinstance(cur, skip_types):
                continue
            children: List[ast.AST] = []
            for fname in cur._fields:
                val = getattr(cur, fname, None)
                if isinstance(val, ast_type):
                    children.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast_type):
                            children.append(item)
            for child in reversed(children):
                if not isinstance(child, skip_types):
                    work.append((child, False))

    def _build_function_info(
        self,
        module_name: str,
        qualname: str,
        node: ast.AST,
        is_method: bool,
        is_staticmethod: bool,
        is_classmethod: bool,
        owner_class: Optional[str],
        parent_scope: Optional[str],
        global_names: Set[str],
        nonlocal_names: Set[str],
        closure_vars: Set[str],
        is_generator: Optional[bool] = None,
    ) -> FunctionInfo:
        """Build a normalized `FunctionInfo` record from a function-like AST node."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            posonly_params = [arg.arg for arg in node.args.posonlyargs]
            pos_or_kw_params = [arg.arg for arg in node.args.args]
            kwonly_params = [arg.arg for arg in node.args.kwonlyargs]
            params = [*posonly_params, *pos_or_kw_params, *kwonly_params]
            vararg = node.args.vararg.arg if node.args.vararg else None
            kwarg = node.args.kwarg.arg if node.args.kwarg else None
            param_annotations: Dict[str, ast.expr] = {}
            for arg in node.args.posonlyargs:
                if arg.annotation is not None:
                    param_annotations[arg.arg] = arg.annotation
            for arg in node.args.args:
                if arg.annotation is not None:
                    param_annotations[arg.arg] = arg.annotation
            for arg in node.args.kwonlyargs:
                if arg.annotation is not None:
                    param_annotations[arg.arg] = arg.annotation
            if node.args.vararg and node.args.vararg.annotation is not None:
                param_annotations[node.args.vararg.arg] = node.args.vararg.annotation
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                param_annotations[node.args.kwarg.arg] = node.args.kwarg.annotation
            return_annotation = (
                node.returns if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            )
        else:
            raise TypeError(f"Unsupported function node type: {type(node)!r}")
        if is_generator is None:
            is_generator = contains_yield(node)
        return FunctionInfo(
            qualname=qualname,
            module=module_name,
            node=node,
            posonly_params=posonly_params,
            pos_or_kw_params=pos_or_kw_params,
            kwonly_params=kwonly_params,
            params=params,
            vararg=vararg,
            kwarg=kwarg,
            is_method=is_method,
            is_staticmethod=is_staticmethod,
            is_classmethod=is_classmethod,
            owner_class=owner_class,
            global_names=set(global_names),
            nonlocal_names=set(nonlocal_names),
            parent_scope=parent_scope,
            closure_vars=set(closure_vars),
            param_annotations=param_annotations,
            return_annotation=return_annotation,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_generator=is_generator,
        )

    def _resolve_import_bindings(self) -> None:
        """Propagate re-exports to a fixed point independent of load order."""
        imports = {}
        dependents = defaultdict(set)
        for module_name, module_info in self.modules.items():
            self._register_imported_module_chain(module_name)
            bindings = self.module_bindings.setdefault(module_name, {})
            imports[module_name] = []
            for node in module_info.tree.body:
                if isinstance(node, ast.Import):
                    self._bind_import(node, module_name, bindings)
                elif isinstance(node, ast.ImportFrom):
                    imports[module_name].append(node)
                    source = self._resolve_import_module_name(module_name, node.module, node.level)
                    if source in self.modules:
                        dependents[source].add(module_name)

        self._import_from_nodes_by_module = imports
        self._import_dependents = dependents
        queue = deque(self.modules)
        pending = set(queue)
        while queue:
            module_name = queue.popleft()
            pending.remove(module_name)
            env = copy_env(self.module_bindings[module_name])
            for node in imports[module_name]:
                self._bind_import_from(node, module_name, env)
            if self._merge_bindings(self.module_bindings[module_name], env):
                for dependent in sorted(dependents[module_name] - pending):
                    queue.append(dependent)
                    pending.add(dependent)

    def _shadowed_class_names_in_module(self, module_name: str) -> Set[str]:
        """Return class short names in *module_name* with an import or prior class binding."""
        module_info = self.modules.get(module_name)
        if module_info is None:
            return set()
        imported_or_redefined: Set[str] = set()
        seen_classes: Set[str] = set()
        stack: list[ast.stmt] = list(module_info.tree.body)
        while stack:
            stmt = stack.pop()
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    imported_or_redefined.add(alias.asname or alias.name.split(".", 1)[0])
                continue
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        imported_or_redefined.add(alias.asname or alias.name)
                continue
            if isinstance(stmt, ast.ClassDef):
                if stmt.name in seen_classes:
                    imported_or_redefined.add(stmt.name)
                else:
                    seen_classes.add(stmt.name)
            for attr in ("body", "orelse", "finalbody"):
                nested = getattr(stmt, attr, None)
                if nested:
                    stack.extend(nested)
            handlers = getattr(stmt, "handlers", None)
            if handlers:
                for handler in handlers:
                    if handler.body:
                        stack.extend(handler.body)
            cases = getattr(stmt, "cases", None)
            if cases:
                for case in cases:
                    if case.body:
                        stack.extend(case.body)
        return imported_or_redefined

    def _resolve_class_bases(self) -> None:
        """Resolve class base expressions to qualnames used by MRO lookup."""
        self._mro_cache.clear()
        shadowed_by_module = {
            module_name: self._shadowed_class_names_in_module(module_name)
            for module_name in self.modules
        }
        for class_info in self.classes.values():
            bindings = self.module_bindings.get(class_info.module, {})
            shadowed_names = shadowed_by_module.get(class_info.module, ())
            class_short_name = class_info.qualname.rsplit(".", 1)[-1]
            resolved: list[str] = []
            candidates = []
            for base_expr in class_info.bases_raw:
                if isinstance(base_expr, ast.Subscript):
                    # `Base[T]` is the base class `Base`; the subscript only supplies
                    # type arguments, so resolve the subscripted value as the base.
                    base_expr = base_expr.value
                values = self._eval_expr_static(base_expr, bindings)
                names = set()
                for value in values:
                    if value.kind == CLASS_KIND:
                        names.add(value.name)
                    elif value.kind == "func" and "." in value.name:
                        names.add(value.name)
                if class_info.qualname in names and (
                    len(names) > 1 or class_short_name in shadowed_names
                ):
                    # A flow-insensitive binding for a class shadowing an imported
                    # or fallback base with the same name (e.g. ``from _impl import Foo;
                    # class Foo(Foo):`` or ``except ImportError: class BaseModel: ...;
                    # class BaseModel(BaseModel):``) includes itself instead of the prior binding.
                    names.discard(class_info.qualname)
                candidates.append(names)
                resolved.extend(sorted(names))
            self._class_base_candidates[class_info.qualname] = candidates
            class_info.bases = resolved
            metaclass_values = (
                self._eval_expr_static(class_info.metaclass_raw, bindings)
                if class_info.metaclass_raw is not None
                else set()
            )
            resolved_metaclass = next(
                (value.name for value in metaclass_values if value.kind == CLASS_KIND),
                None,
            )
            if resolved_metaclass is None:
                for base_name in resolved:
                    base_info = self.classes.get(base_name)
                    if base_info and base_info.metaclass:
                        resolved_metaclass = base_info.metaclass
                        break
            class_info.metaclass = resolved_metaclass or "type"
        self._prune_redundant_generic_bases()

    _PEP560_GENERIC_BASES = frozenset({"typing.Generic", "typing_extensions.Generic"})
    _PEP560_PROTOCOL_OR_GENERIC_BASES = frozenset(
        {
            "typing.Generic",
            "typing_extensions.Generic",
            "typing.Protocol",
            "typing_extensions.Protocol",
        }
    )

    def _base_inherits_generic(self, class_name: str, visited: Optional[Set[str]] = None) -> bool:
        if class_name in self._PEP560_PROTOCOL_OR_GENERIC_BASES:
            return True
        class_info = self.classes.get(class_name)
        if class_info is None:
            return False
        seen = set() if visited is None else visited
        if class_name in seen:
            return False
        seen.add(class_name)
        return any(self._base_inherits_generic(base, seen) for base in class_info.bases)

    def _prune_redundant_generic_bases(self, class_names: Optional[Iterable[str]] = None) -> None:
        """Drop ``Generic`` when another base inherits ``Generic``/``Protocol`` (PEP 560)."""
        targets = (
            [self.classes[name] for name in class_names if name in self.classes]
            if class_names is not None
            else list(self.classes.values())
        )
        for class_info in targets:
            if len(class_info.bases) <= 1 or not any(
                base in self._PEP560_GENERIC_BASES for base in class_info.bases
            ):
                continue
            if any(
                base not in self._PEP560_GENERIC_BASES and self._base_inherits_generic(base)
                for base in class_info.bases
            ):
                class_info.bases = [
                    base for base in class_info.bases if base not in self._PEP560_GENERIC_BASES
                ]
                candidates = self._class_base_candidates.get(class_info.qualname)
                if candidates is not None:
                    self._class_base_candidates[class_info.qualname] = [
                        names - self._PEP560_GENERIC_BASES
                        for names in candidates
                        if names - self._PEP560_GENERIC_BASES
                    ]

    def _initialize_scopes(self) -> None:
        """Convert collected symbols into executable `ScopeInfo` records."""
        for module_name, module_info in self.modules.items():
            self.scopes[module_name] = ScopeInfo(
                name=module_name,
                module=module_name,
                body=list(module_info.tree.body),
                posonly_params=[],
                pos_or_kw_params=[],
                kwonly_params=[],
                params=[],
                vararg=None,
                kwarg=None,
                method_self_param=None,
                method_cls_param=None,
                global_names=set(),
                nonlocal_names=set(),
                parent_scope=None,
                closure_vars=set(),
                param_annotations={},
                class_owner=None,
                is_async=False,
                is_generator=False,
            )

        for class_info in self.classes.values():
            self.scopes[class_info.qualname] = ScopeInfo(
                name=class_info.qualname,
                module=class_info.module,
                body=list(class_info.node.body),
                posonly_params=[],
                pos_or_kw_params=[],
                kwonly_params=[],
                params=[],
                vararg=None,
                kwarg=None,
                method_self_param=None,
                method_cls_param=None,
                global_names=set(class_info.global_names),
                nonlocal_names=set(class_info.nonlocal_names),
                parent_scope=class_info.parent_scope,
                closure_vars=set(class_info.closure_vars),
                param_annotations={},
                class_owner=class_info.qualname,
                is_async=False,
                is_generator=False,
            )

        for function_info in self.functions.values():
            method_self = None
            method_cls = None
            positional_method_params = [
                *function_info.posonly_params,
                *function_info.pos_or_kw_params,
            ]
            if (
                function_info.is_method
                and isinstance(function_info.node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and positional_method_params
            ):
                if function_info.is_classmethod:
                    method_cls = positional_method_params[0]
                elif not function_info.is_staticmethod:
                    method_self = positional_method_params[0]

            if isinstance(function_info.node, ast.Lambda):
                body = [ast.Return(value=function_info.node.body)]
            else:
                body = list(function_info.node.body)

            self.scopes[function_info.qualname] = ScopeInfo(
                name=function_info.qualname,
                module=function_info.module,
                body=body,
                posonly_params=list(function_info.posonly_params),
                pos_or_kw_params=list(function_info.pos_or_kw_params),
                kwonly_params=list(function_info.kwonly_params),
                params=list(function_info.params),
                vararg=function_info.vararg,
                kwarg=function_info.kwarg,
                method_self_param=method_self,
                method_cls_param=method_cls,
                global_names=set(function_info.global_names),
                nonlocal_names=set(function_info.nonlocal_names),
                parent_scope=function_info.parent_scope,
                closure_vars=set(function_info.closure_vars),
                param_annotations=dict(function_info.param_annotations),
                class_owner=None,
                is_async=function_info.is_async,
                is_generator=function_info.is_generator,
                referenced_names=None,
                referenced_names_computed=False,
            )

    def _collect_scope_referenced_names(
        self, function_info: FunctionInfo
    ) -> Optional[frozenset[str]]:
        """Collect identifiers referenced anywhere inside a function/lambda subtree.

        Returns ``None`` if dynamic ``eval``/``exec`` calls require full module globals.
        """
        names: set[str] = set(function_info.params)
        names.update(function_info.closure_vars)
        names.update(function_info.global_names)
        names.update(function_info.nonlocal_names)
        stack: List[ast.AST] = [function_info.node]
        name_type = ast.Name
        fn_cls_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        match_as = getattr(ast, "MatchAs", ())
        match_star = getattr(ast, "MatchStar", ())
        match_map = getattr(ast, "MatchMapping", ())
        leaf_skip = _AST_LEAF_SKIP
        ast_type = ast.AST
        while stack:
            node = stack.pop()
            if isinstance(node, name_type):
                ident = node.id
                if ident in ("eval", "exec"):
                    return None
                names.add(ident)
                continue
            if isinstance(node, fn_cls_types):
                names.add(node.name)
            elif isinstance(node, ast.ExceptHandler):
                if node.name:
                    names.add(node.name)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                names.update(node.names)
                continue
            elif match_as and isinstance(node, (match_as, match_star)):
                if node.name:
                    names.add(node.name)
            elif match_map and isinstance(node, match_map):
                if node.rest:
                    names.add(node.rest)
            elif isinstance(node, leaf_skip):
                continue
            for fname in node._fields:
                val = getattr(node, fname, None)
                if isinstance(val, ast_type):
                    stack.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast_type):
                            stack.append(item)
        return frozenset(names)
