"""
Focused AST visitors for common pattern-detection tasks.

Provides small, single-responsibility visitors that answer specific
questions about an AST subtree without pulling in heavy analysis logic:

* Whether a function contains ``yield`` / ``yield from`` (generator).
* Whether a function contains ``return`` / bare ``return``.
* Whether a function contains ``assert`` statements.
"""

from __future__ import annotations

import ast

__all__ = [
    "YieldVisitor",
    "ReturnVisitor",
    "AssertVisitor",
    "contains_yield",
    "get_return_info",
    "contains_assert",
]


class YieldVisitor(ast.NodeVisitor):
    """Visitor that detects ``yield`` and ``yield from`` statements.

    By default it does **not** recurse into nested functions or classes,
    which is the correct behaviour when checking whether *this* function
    is itself a generator.
    """

    def __init__(self) -> None:
        self.found_yield: bool = False
        self.found_yield_from: bool = False

    def visit_Yield(self, node: ast.Yield) -> None:  # noqa: N802
        self.found_yield = True

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:  # noqa: N802
        self.found_yield_from = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        pass  # Don't recurse into nested functions.

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        pass

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        pass


class ReturnVisitor(ast.NodeVisitor):
    """Visitor that detects ``return`` statements.

    Also identifies bare (value-less) returns.
    Does **not** recurse into nested functions or classes.
    """

    def __init__(self) -> None:
        self.has_return: bool = False
        self.has_empty_return: bool = False

    def visit_Return(self, node: ast.Return) -> None:  # noqa: N802
        self.has_return = True
        if node.value is None:
            self.has_empty_return = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        pass

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        pass


class AssertVisitor(ast.NodeVisitor):
    """Visitor that detects ``assert`` statements.

    Does **not** recurse into nested functions or classes.
    """

    def __init__(self) -> None:
        self.asserts: list[ast.Assert] = []

    def visit_Assert(self, node: ast.Assert) -> None:  # noqa: N802
        self.asserts.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        pass

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        pass


# ---- High-level convenience helpers ---------------------------------------


_SKIP_YIELD_LEAVES = (
    ast.Name,
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)
_NESTED_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def contains_yield(node: ast.AST) -> bool:
    """Check whether *node* (typically a function def) contains a yield expression.

    Does not descend into nested function/class bodies, so this determines
    whether the outer function is a generator.
    """
    if isinstance(node, ast.Lambda):
        stack: list[ast.AST] = [node.body]
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not node.body:
            return False
        stack = list(node.body)
    else:
        stack = [node]

    yield_types = (ast.Yield, ast.YieldFrom)
    nested_types = _NESTED_SCOPE_NODES
    skip_leaves = _SKIP_YIELD_LEAVES
    ast_type = ast.AST
    while stack:
        cur = stack.pop()
        if isinstance(cur, yield_types):
            return True
        if isinstance(cur, (nested_types, skip_leaves)):
            continue
        for fname in cur._fields:
            val = getattr(cur, fname, None)
            if isinstance(val, ast_type):
                stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast_type):
                        stack.append(item)
    return False


def get_return_info(
    node: ast.AST,
) -> tuple[bool, bool]:
    """Return ``(has_return, has_empty_return)`` for *node*.

    Does not descend into nested function/class bodies.
    """
    if isinstance(node, ast.Lambda):
        stack: list[ast.AST] = [node.body]
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not node.body:
            return False, False
        stack = list(node.body)
    else:
        stack = [node]

    has_return = False
    has_empty_return = False
    nested_types = _NESTED_SCOPE_NODES
    expr_type = ast.expr
    ast_type = ast.AST
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Return):
            has_return = True
            if cur.value is None:
                has_empty_return = True
                return True, True
            continue
        if isinstance(cur, (nested_types, expr_type)):
            continue
        for fname in cur._fields:
            val = getattr(cur, fname, None)
            if isinstance(val, ast_type):
                stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast_type):
                        stack.append(item)
    return has_return, has_empty_return


def contains_assert(node: ast.AST) -> bool:
    """Check whether *node* contains ``assert`` statements.

    Does not descend into nested function/class bodies.
    """
    if isinstance(node, ast.Lambda):
        return False
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not node.body:
            return False
        stack: list[ast.AST] = list(node.body)
    else:
        stack = [node]

    nested_types = _NESTED_SCOPE_NODES
    expr_type = ast.expr
    ast_type = ast.AST
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Assert):
            return True
        if isinstance(cur, (nested_types, expr_type)):
            continue
        for fname in cur._fields:
            val = getattr(cur, fname, None)
            if isinstance(val, ast_type):
                stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast_type):
                        stack.append(item)
    return False


# ---- Internal helpers -----------------------------------------------------


def _visit_top_level(visitor: ast.NodeVisitor, node: ast.AST) -> None:
    """Drive the visitor over the top-level statements of *node*.

    Handles ``ast.FunctionDef``, ``ast.AsyncFunctionDef``, and
    ``ast.Lambda`` specially by visiting their body/expression directly
    so that the visitor's ``visit_FunctionDef`` / ``visit_ClassDef``
    guards prevent descending into nested scopes.
    """
    if isinstance(node, ast.Lambda):
        visitor.visit(node.body)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for stmt in node.body:
            visitor.visit(stmt)
    else:
        visitor.visit(node)
