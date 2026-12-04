import copy
from typing import Tuple
import ast
from ast import NodeTransformer

__all__ = ["RenameTransformer"]


class RenameTransformer(NodeTransformer):
    old_name: str
    new_name: str
    ctxs: Tuple

    def __init__(self, old_name, new_name, ctxs):
        self.old_name = old_name
        self.new_name = new_name
        self.ctxs = ctxs

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, self.ctxs) and node.id == self.old_name:
            renamed = ast.Name(id=self.new_name, ctx=node.ctx)
            ast.copy_location(renamed, node)
            return renamed
        return node

    def visit_alias(self, node):
        if ast.Store in self.ctxs or isinstance(ast.Store(), self.ctxs):
            if node.asname == self.old_name or (node.asname is None and node.name == self.old_name):
                renamed = ast.alias(name=node.name, asname=self.new_name)
                ast.copy_location(renamed, node)
                return renamed
        return node
