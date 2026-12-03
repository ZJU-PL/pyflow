from ast import (
    AST,
    AsyncFunctionDef,
    ClassDef,
    Constant,
    Del,
    FunctionDef,
    Load,
    Name,
    NodeVisitor,
    Store,
    alias,
    arg,
    expr_context,
)
from typing import Dict, Tuple

_SKIP_LEAF_TYPES = (Constant, Load, Store, Del)


class VarCollector(NodeVisitor):
    var_map: Dict[str, int]
    ctx: Tuple
    next_idx: int

    def __init__(self, ctx=""):
        self.reset(ctx)

    def reset(self, ctx: str = ""):
        self.next_idx = 0
        self.var_map = {}
        if ctx == "store":
            self.ctx = (Store,)
        elif ctx == "no_store":
            self.ctx = (Load, Del)
        elif ctx == "load":
            self.ctx = (Load,)
        elif ctx == "del":
            self.ctx = (Del,)
        else:
            self.ctx = (Store, Load, Del)

    def find(self, name):
        if isinstance(name, Name):
            return self.var_map.get(name.id, default=None)
        if isinstance(name, str):
            return self.var_map.get(name, default=None)
        return None

    def get_vars(self):
        return set(self.var_map.keys())

    def size(self):
        return len(self.var_map)

    def visit(self, node):
        if not isinstance(node, AST):
            return super().visit(node)
        ctx_types = self.ctx
        has_store = Store in ctx_types
        var_map = self.var_map
        stack = [node]
        while stack:
            cur = stack.pop()
            cur_type = type(cur)
            if cur_type is Name:
                if isinstance(cur.ctx, ctx_types):
                    name_id = cur.id
                    if name_id not in var_map:
                        var_map[name_id] = self.next_idx
                        self.next_idx += 1
                continue
            if cur_type in _SKIP_LEAF_TYPES:
                continue
            if cur_type is FunctionDef or cur_type is AsyncFunctionDef or cur_type is ClassDef:
                if has_store and cur.name not in var_map:
                    var_map[cur.name] = self.next_idx
                    self.next_idx += 1
                continue
            if cur_type is arg:
                if has_store and cur.arg not in var_map:
                    var_map[cur.arg] = self.next_idx
                    self.next_idx += 1
                continue
            if cur_type is alias:
                if has_store and cur.name != "*" and cur.name not in var_map:
                    var_map[cur.name] = self.next_idx
                    self.next_idx += 1
                continue
            fields = cur._fields
            if not fields:
                continue
            # Push in reverse order so left-to-right DFS order matches NodeVisitor.
            for field in reversed(fields):
                val = getattr(cur, field, None)
                if isinstance(val, AST):
                    stack.append(val)
                elif isinstance(val, list):
                    for item in reversed(val):
                        if isinstance(item, AST):
                            stack.append(item)

    def visit_Name(self, node):
        if isinstance(node.ctx, self.ctx):
            if node.id not in self.var_map:
                self.var_map[node.id] = self.next_idx
                self.next_idx += 1
        self.generic_visit(node)

    def visit_alias(self, node):
        if isinstance(Store(), self.ctx):
            if node.name != "*" and (node.name not in self.var_map):
                self.var_map[node.name] = self.next_idx
                self.next_idx += 1
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        if isinstance(Store(), self.ctx) and node.name not in self.var_map:
            self.var_map[node.name] = self.next_idx
            self.next_idx += 1

    def visit_FunctionDef(self, node):
        if isinstance(Store(), self.ctx) and node.name not in self.var_map:
            self.var_map[node.name] = self.next_idx
            self.next_idx += 1

    def visit_AsyncFunctionDef(self, node):
        if isinstance(Store(), self.ctx) and node.name not in self.var_map:
            self.var_map[node.name] = self.next_idx
            self.next_idx += 1

    def visit_arg(self, node):
        if isinstance(Store(), self.ctx) and node.arg not in self.var_map:
            self.var_map[node.arg] = self.next_idx
            self.next_idx += 1
