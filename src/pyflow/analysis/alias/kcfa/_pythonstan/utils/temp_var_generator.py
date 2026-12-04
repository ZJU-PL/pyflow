import copy
import ast
from typing import Dict

TEMP_VAR_TEMPLATE = "$tmp_%d"
_LOAD_CTX = ast.Load()
_STORE_CTX = ast.Store()
_DEL_CTX = ast.Del()
_DEFAULT_CTXS = (_LOAD_CTX, _STORE_CTX)
_CTX_NAME_MAP = {
    ast.Load: "Load",
    ast.Store: "Store",
    ast.Del: "Del",
}


def destructable(node):
    return isinstance(node, ast.Tuple) or isinstance(node, ast.List)


def update_ctx(node, ctx):
    if type(node) is ast.Name:
        new_node = ast.Name(id=node.id, ctx=ctx)
        lineno = getattr(node, "lineno", None)
        if lineno is not None:
            new_node.lineno = lineno
            new_node.col_offset = node.col_offset
            end_lineno = getattr(node, "end_lineno", None)
            if end_lineno is not None:
                new_node.end_lineno = end_lineno
                new_node.end_col_offset = node.end_col_offset
        return new_node
    new_node = copy.deepcopy(node)
    if hasattr(node, "ctx"):
        new_node.ctx = ctx
    return new_node


class TempVarGenerator:
    next_idx: int
    template: str
    var_dict: Dict[str, Dict[str, ast.Name]]

    @staticmethod
    def get_ctx_name(ctx):
        return _CTX_NAME_MAP.get(type(ctx), ctx.__class__.__name__)

    def __init__(self, next_idx=0, template=TEMP_VAR_TEMPLATE):
        self.reset(next_idx, template)

    def reset(self, next_idx=0, template=TEMP_VAR_TEMPLATE):
        self.next_idx = next_idx
        self.template = template
        self._is_default_template = template == TEMP_VAR_TEMPLATE
        self.var_dict = {"Store": {}, "Load": {}, "Del": {}}

    def gen(self, idx=None, ctxs=None):
        if idx is None:
            idx = self.next_idx
            self.next_idx = idx + 1
        var_name = f"$tmp_{idx}" if self._is_default_template else self.template % (idx,)
        if ctxs is None:
            return (ast.Name(id=var_name, ctx=_LOAD_CTX), ast.Name(id=var_name, ctx=_STORE_CTX))
        ret = []
        for ctx in ctxs:
            cname = _CTX_NAME_MAP.get(type(ctx), ctx.__class__.__name__)
            var = ast.Name(id=var_name, ctx=ctx)
            self.var_dict[cname][var_name] = var
            ret.append(var)
        return ret

    def __call__(self, *args, **kwargs):
        return self.gen(*args, **kwargs)

    def gen_idx(self):
        idx = self.next_idx
        self.next_idx += 1
        return idx

    def get(self, var, ctx):
        if isinstance(var.ctx, ctx.__class__):
            return var
        id = var.id
        cname = self.get_ctx_name(ctx)
        if id not in self.var_dict[cname]:
            self.var_dict[cname][id] = ast.Name(id=id, ctx=ctx)
        return self.var_dict[cname][id]
