"""Expose expression types and nearby guards without deciding diagnostics."""

from __future__ import annotations

import ast

from pyflow.language.modules.workspace import parse_source_cached
from ..inference._engine.state import _span
from ..inference.models import ModuleInferenceResult, SourceSpan
from ..publication import type_fact_from_abstract_value


class OperandEvidence:
    """Look up builtin operand types by exact operation span within one module.

    Use the very same source text as the provided inference result. An
    operation and its first operand can share a start coordinate, so
    expression_value(line, column) is insufficient here.
    """

    def __init__(self, source: str, inferred: ModuleInferenceResult):
        self.module_name = inferred.module_name
        self._inferred = inferred
        tree = parse_source_cached(source, filename=self.module_name)
        self._parents = {}
        self._sites = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self._parents[child] = node
            if isinstance(node, ast.BinOp):
                args = (node.left, node.right)
            elif isinstance(node, ast.Compare) and len(node.ops) == 1:
                args = (node.left, node.comparators[0])
            elif isinstance(node, ast.UnaryOp):
                args = (node.operand,)
            else:
                continue
            for index, arg in enumerate(args):
                self._sites[_span(node), index] = node, arg

    def names(self, span: SourceSpan, index: int) -> frozenset[str]:
        """Concrete builtin heads only. Unknown alternatives may still exist."""
        pair = self._sites.get((_span(span), index))
        if pair is None or not self._inferred.converged:
            return frozenset()
        value = self._inferred.expressions.get(_span(pair[1]))
        fact = type_fact_from_abstract_value(value)
        if fact is None:
            return frozenset()
        names = {t.removeprefix("builtins.") for t in fact.type_names if t.startswith("builtins.")}
        if fact.is_optional:
            names.add("NoneType")
        return frozenset(names)

    def guarded(self, span: SourceSpan, index: int) -> bool:
        """A syntactic hint only: repeated attribute reads can observe changes."""
        pair = self._sites.get((_span(span), index))
        return pair is not None and _guarded(*pair, self._parents)


def _guarded(node, operand, parents):
    """Only use an adjacent test of the same name or simple member."""
    if not (
        isinstance(operand, ast.Name)
        or isinstance(operand, ast.Attribute)
        and isinstance(operand.value, ast.Name)
    ):
        return False
    parent = parents.get(node)
    if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
        index = parent.values.index(node)
        if index:
            return _excludes_none(parent.values[index - 1], operand)
    # A truth test immediately enclosing the first statement of a branch.
    if isinstance(parent, (ast.Return, ast.If, ast.While, ast.Expr, ast.Assign)):
        outer = parents.get(parent)
        if isinstance(outer, ast.If) and outer.body[0] is parent:
            return _excludes_none(outer.test, operand)
    return False


def _excludes_none(test, operand):
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.IsNot):
        if isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None:
            test = test.left
    return ast.dump(test) == ast.dump(operand)
