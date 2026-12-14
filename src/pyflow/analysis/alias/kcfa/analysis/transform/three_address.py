import ast
from ast import NodeTransformer, Store, Load
import copy
from typing import *
from .transform import Transform

from pyflow.analysis.alias.kcfa.utils import update_ctx, destructable, TempVarGenerator
from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.analysis.alias.kcfa.world import World
from ..analysis import AnalysisConfig

__all__ = ["ThreeAddress", "ThreeAddressTransformer"]
FUNC_TEMPLATE = "$func_%d"
CONST_TEMPLATE = "$const_%d"
VAR_TEMPLATE = "$tmp_%d"


_SKIP_LOCATION_AST_TYPES = (
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)


class ThreeAddress(Transform):
    transformer: "ThreeAddressTransformer"

    def __init__(self, config: AnalysisConfig):
        super().__init__(config)
        self.transformer = ThreeAddressTransformer()

    def transform(self, module: IRModule):
        tac = module.stmt
        for _ in range(1):
            tac = self.transformer.visit(tac)
        # three_address_form = self.transformer.visit(module.ast)
        World().scope_manager.set_ir(module, "three address form", tac)


class ConstCollector:
    next_idx: int
    consts: Dict[Any, int]

    def __init__(self, init_idx: int = 0, template: str = CONST_TEMPLATE):
        self.next_idx = init_idx
        self.consts = {}
        self.template = template

    def to_name(self, idx: int) -> str:
        return self.template % idx

    def load(self, c) -> ast.Name:
        # ``False == 0`` and ``True == 1`` in Python's value-based dict keys.
        # Include the value type so a boolean constant cannot alias an index
        # constant (which made ``values[0]`` read key ``"False"``).
        key = (type(c), c)
        if key in self.consts:
            idx = self.consts[key]
        else:
            c_idx = self.next_idx
            self.next_idx += 1
            self.consts[key] = c_idx
            idx = c_idx
        return ast.Name(id=self.to_name(idx), ctx=ast.Load())

    def dump(self) -> List[Tuple[str, Any]]:
        ret = [(index, value) for (_, value), index in self.consts.items()]
        ret.sort(key=lambda x: x[0])
        return [(self.to_name(index), value) for index, value in ret]


class ThreeAddressTransformer(NodeTransformer):
    tmp_gen: TempVarGenerator
    tmp_func_gen: TempVarGenerator
    const_colle: ConstCollector
    import_stmts: Set[ast.stmt]

    def __init__(self):
        self.reset()

    def not_temp(self, exp):
        if isinstance(exp, ast.Name) and "$" in exp.id:
            return False
        return True

    def reset(self, v_tmpl=VAR_TEMPLATE, fn_tmpl=FUNC_TEMPLATE, c_tmpl=CONST_TEMPLATE):
        self.tmp_gen = TempVarGenerator(template=v_tmpl)
        self.tmp_func_gen = TempVarGenerator(template=fn_tmpl)
        self.const_colle = ConstCollector(template=c_tmpl)
        self.import_stmts = {*()}
        self.type_checking_names = set()
        self.typing_module_names = set()
        #: Local aliases of ``typing`` bases that only contribute
        #: ``__mro_entries__`` (``from typing import Generic as G``).
        self.typing_base_names = set()
        self.typing_namedtuple_names = set()
        self.typing_typeddict_names = set()
        self.typing_protocol_names = set()
        self.typing_overload_names = set()
        self._func_depth = 0
        self._comp_var_counter = 0

    def resolve_single_Assign(self, tgt, value, stmt):
        """
        Converts a Python assignment statement to three-address code form.

        This method handles various assignment patterns including:
        - Simple assignments (x = y)
        - Tuple/list unpacking (a, b = x, y)
        - Starred expressions (a, *b, c = some_list)
        - Complex RHS expressions requiring temporary variables

        Parameters:
        ----------
        tgt : ast.AST
            The target of the assignment (LHS), which can be a Name, Tuple, List, etc.
        value : ast.AST
            The value being assigned (RHS)
        stmt : ast.AST
            The original assignment statement (for source location information)

        Returns:
        -------
        list[ast.stmt]
            A list of AST statements that implement the assignment in three-address form

        Examples:
        --------
        Input:  a = b + c
        Output: $tmp_1 = b + c
                a = $tmp_1

        Input:  a, b = x, y
        Output: a = x
                b = y

        Input:  a, *b, c = some_list
        Output: $tmp_1 = list(some_list)
                a = $tmp_1[0]
                b = $tmp_1[1:-1]
                c = $tmp_1[-1]
        """

        def has_star(ls):
            return any(elt for elt in ls.elts if isinstance(elt, ast.Starred))

        tblk, texp = self.visit(tgt)
        ass_blk = []
        if isinstance(texp, ast.Name):
            ins = ast.Assign(targets=[texp], value=value)
            ast.copy_location(ins, stmt)
            ass_blk.append(ins)
        # unpacking cannot be desugarred in semantic level (because of the existence of iterator)
        # only the situation that both sides has equal length can be splitted
        elif (
            destructable(texp)
            and destructable(value)
            and len(texp.elts) == len(value.elts)
            and not has_star(value)
        ):
            # Evaluate all RHS elements into fresh temporaries before writing any
            # LHS target so swaps like ``a, b = b, a`` do not clobber ``a``.
            staged = []
            for v in value.elts:
                tmp_l, tmp_s = self.tmp_gen()
                ins_rhs = ast.Assign(targets=[tmp_s], value=v)
                ast.copy_location(ins_rhs, stmt)
                ass_blk.append(ins_rhs)
                staged.append(tmp_l)
            unpack_blk = []
            for t, tmp_l in zip(texp.elts, staged):
                if isinstance(t, ast.Name):
                    ins = ast.Assign(targets=[t], value=tmp_l)
                    ast.copy_location(ins, stmt)
                    ass_blk.append(ins)
                elif isinstance(t, ast.Starred):
                    v_list = ast.List(elts=[update_ctx(tmp_l, Load())], ctx=Load())
                    ins = ast.Assign(targets=[t.value], value=v_list)
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
                else:
                    ins = ast.Assign(targets=[t], value=tmp_l)
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
            if unpack_blk:
                ass_blk.extend(self.visit_stmt_list(unpack_blk))
        elif destructable(texp):
            if not isinstance(value, ast.Name):
                v_blk, v_elt = self.split_expr(value)
                ass_blk.extend(v_blk)
                value = v_elt
            tmp_l, tmp_s = self.tmp_gen()
            ins1 = ast.Assign(
                targets=[tmp_s],
                value=ast.Call(func=ast.Name(id="list", ctx=Load()), args=[value], keywords=[]),
            )
            ast.copy_location(ins1, stmt)
            ass_blk.append(ins1)
            unpack_blk = []
            if has_star(texp):
                l_idx, r_idx = 0, 1
                t_star = None
                for t in texp.elts:
                    if isinstance(t, ast.Starred):
                        break
                    ins = ast.Assign(
                        targets=[t],
                        value=ast.Subscript(
                            value=tmp_l, slice=self.const_colle.load(l_idx), ctx=ast.Load()
                        ),
                    )
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
                    l_idx += 1
                for t in texp.elts[::-1]:
                    if isinstance(t, ast.Starred):
                        t_star = t
                        break
                    ins = ast.Assign(
                        targets=[t],
                        value=ast.Subscript(
                            value=tmp_l,
                            slice=ast.UnaryOp(op=ast.USub(), operand=self.const_colle.load(r_idx)),
                            ctx=ast.Load(),
                        ),
                    )
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
                    r_idx += 1
                if t_star is not None:
                    lower_idx = self.const_colle.load(l_idx)
                    if r_idx == 1:
                        upper_idx = None
                    else:
                        upper_idx = ast.UnaryOp(
                            op=ast.USub(), operand=self.const_colle.load(r_idx - 1)
                        )
                    slc = ast.Slice(lower=lower_idx, upper=upper_idx)
                    ins = ast.Assign(
                        targets=[t_star.value],
                        value=ast.Subscript(value=tmp_l, slice=slc, ctx=Load()),
                    )
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
            else:
                for idx, t in enumerate(texp.elts):
                    ins = ast.Assign(
                        targets=[t],
                        value=ast.Subscript(
                            value=tmp_l, slice=self.const_colle.load(idx), ctx=ast.Load()
                        ),
                    )
                    ast.copy_location(ins, stmt)
                    unpack_blk.append(ins)
            ass_blk.extend(self.visit_stmt_list(unpack_blk))
        else:
            tmp_l, tmp_s = self.tmp_gen()
            ins1 = ast.Assign(targets=[tmp_s], value=value)
            ast.copy_location(ins1, stmt)
            ins2 = ast.Assign(targets=[texp], value=tmp_l)
            ast.copy_location(ins2, stmt)
            return [ins1] + tblk + [ins2]
        tblk = ass_blk + tblk
        return tblk

    def split_expr(self, exp):
        blk, e = self.visit(exp)
        if not isinstance(e, (ast.Name, ast.Starred)):
            tmp_l, tmp_s = self.tmp_gen()
            if hasattr(exp, "ctx") and isinstance(exp.ctx, Store):
                # tmp = do(...); e = tmp; visit(exp)=e
                ins = ast.Assign(targets=[e], value=tmp_l)
                ast.copy_location(ins, exp)
                if isinstance(e, (ast.Tuple, ast.List)):
                    blk = self.visit_Assign(ins) + blk
                else:
                    blk.append(ins)  # load object and then assign
                e = tmp_s
            else:
                # e=visit(exp); tmp=e; do(..., tmp, ...)
                ins = ast.Assign(targets=[tmp_s], value=e)
                ast.copy_location(ins, exp)
                blk.append(ins)
                e = tmp_l
        return blk, e

    def visit_BinOp(self, node):
        lblk, lval = self.split_expr(node.left)
        rblk, rval = self.split_expr(node.right)
        ins = ast.BinOp(left=lval, op=node.op, right=rval)
        ast.copy_location(ins, node)
        return lblk + rblk, ins

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            value = self.const_colle.load(-node.operand.value)
            ast.copy_location(value, node)
            return [], value
        else:
            blk, val = self.split_expr(node.operand)
            ins = ast.UnaryOp(operand=val, op=node.op)
            ast.copy_location(ins, node)
            return blk, ins

    def visit_IfExp(self, node):
        t_blk, t_val = self.split_expr(node.test)
        b_blk, b_val = self.split_expr(node.body)
        o_blk, o_val = self.split_expr(node.orelse)
        tmp_l, tmp_s = self.tmp_gen()
        b_ass = ast.Assign(targets=[tmp_s], value=b_val)
        ast.copy_location(b_ass, node.body)
        b_blk.append(b_ass)
        o_ass = ast.Assign(targets=[tmp_s], value=o_val)
        ast.copy_location(o_ass, node.orelse)
        o_blk.append(o_ass)
        ins = ast.If(test=t_val, body=b_blk, orelse=o_blk)
        ast.copy_location(ins, node)
        t_blk.append(ins)
        return t_blk, tmp_l

    def visit_Lambda(self, node):
        (f_load,) = self.tmp_func_gen(ctxs=[Load()])
        f_name = f_load.id
        blk = []
        new_func = ast.FunctionDef(
            name=f_name,
            args=node.args,
            body=[ast.Return(value=node.body)],
            returns=None,
            type_comment=None,
            decorator_list=[],
        )
        ast.copy_location(new_func, node)
        new_func._kcfa_is_lambda = True
        blk.extend(self.visit_FunctionDef(new_func))
        return blk, f_load

    def visit_NamedExpr(self, node):
        AGGRESSIVE = True
        if AGGRESSIVE:
            v_blk, v_elt = self.split_expr(node.value)
            t_blk, t_elt = self.visit(node.target)
            ins = ast.Assign(targets=[t_elt], value=v_elt)
            ast.copy_location(ins, node)
            return v_blk + t_blk + [ins], v_elt
        else:
            v_blk, v_elt = self.split_expr(node.value)
            t_blk, t_elt = self.visit(node.target)
            ins = ast.NamedExpr(target=t_elt, value=v_elt)
            ast.copy_location(ins, node)
            return v_blk + t_blk, ins

    def visit_Tuple(self, node):
        blk, elts = [], []
        for old_elt in node.elts:
            tmp_blk, tmp_elt = self.split_expr(old_elt)
            blk.extend(tmp_blk)
            elts.append(tmp_elt)
        exp = ast.Tuple(elts=elts, ctx=node.ctx)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_List(self, node):
        blk, elts = [], []
        for old_elt in node.elts:
            tmp_blk, tmp_elt = self.split_expr(old_elt)
            blk.extend(tmp_blk)
            elts.append(tmp_elt)
        exp = ast.List(elts=elts, ctx=node.ctx)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Set(self, node):
        blk, elts = [], []
        for old_elt in node.elts:
            tmp_blk, tmp_elt = self.split_expr(old_elt)
            blk.extend(tmp_blk)
            elts.append(tmp_elt)
        exp = ast.Set(elts=elts)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Dict(self, node):
        blk, keys, values = [], [], []
        for k, v in zip(node.keys, node.values):
            if k is not None:
                k_blk, k_elt = self.split_expr(k)
                blk.extend(k_blk)
                keys.append(k_elt)
            else:
                keys.append(None)
            v_blk, v_elt = self.split_expr(v)
            blk.extend(v_blk)
            values.append(v_elt)
        exp = ast.Dict(keys=keys, values=values)
        ast.copy_location(exp, node)
        return blk, exp

    def trans_comp(self, comp, body):
        for idx in range(len(comp.ifs) - 1, -1, -1):
            cond = comp.ifs[idx]
            ins = ast.If(test=cond, body=body, orelse=[])
            body = [ins]
        if comp.is_async == 0:
            ins = ast.For(target=comp.target, iter=comp.iter, body=body, orelse=[])
        else:
            ins = ast.AsyncFor(target=comp.target, iter=comp.iter, body=body, orelse=[])
        return ins

    @staticmethod
    def _collect_comp_target_names(target: ast.AST) -> List[str]:
        names: List[str] = []
        stack = [target]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.Name):
                if cur.id not in names:
                    names.append(cur.id)
            elif isinstance(cur, (ast.Tuple, ast.List)):
                stack.extend(reversed(cur.elts))
            elif isinstance(cur, ast.Starred):
                stack.append(cur.value)
        return names

    @classmethod
    def _rename_comp_ast(cls, node: ast.AST, mapping: Dict[str, str]) -> ast.AST:
        """Alpha-rename comprehension-local names while respecting nested scopes."""
        if not mapping:
            return node

        class _Renamer(ast.NodeTransformer):
            def __init__(self, active: Dict[str, str]):
                self.active = active

            def visit_Name(self, n: ast.Name):
                new_id = self.active.get(n.id)
                if new_id is not None:
                    return ast.copy_location(ast.Name(id=new_id, ctx=n.ctx), n)
                return n

            def visit_NamedExpr(self, n: ast.NamedExpr):
                # PEP 572 walrus target binds in the enclosing scope; only value is renamed.
                n.value = self.visit(n.value)
                return n

            def visit_Lambda(self, n: ast.Lambda):
                # Default expressions evaluate in the enclosing comprehension scope.
                n.args.defaults = [self.visit(d) for d in n.args.defaults]
                n.args.kw_defaults = [
                    self.visit(d) if d is not None else None for d in n.args.kw_defaults
                ]
                bound = set()
                for arg in list(n.args.posonlyargs) + list(n.args.args) + list(n.args.kwonlyargs):
                    bound.add(arg.arg)
                if n.args.vararg is not None:
                    bound.add(n.args.vararg.arg)
                if n.args.kwarg is not None:
                    bound.add(n.args.kwarg.arg)
                inner_map = {k: v for k, v in self.active.items() if k not in bound}
                if inner_map:
                    n.body = _Renamer(inner_map).visit(n.body)
                return n

            def _visit_nested_comp(self, n):
                if n.generators:
                    # Outermost iter of nested comprehension evaluates in enclosing scope.
                    n.generators[0].iter = self.visit(n.generators[0].iter)
                bound: Set[str] = set()
                for gen in n.generators:
                    bound.update(cls._collect_comp_target_names(gen.target))
                inner_map = {k: v for k, v in self.active.items() if k not in bound}
                if not inner_map:
                    return n
                sub = _Renamer(inner_map)
                for idx, gen in enumerate(n.generators):
                    if idx > 0:
                        gen.iter = sub.visit(gen.iter)
                    gen.ifs = [sub.visit(cond) for cond in gen.ifs]
                if isinstance(n, ast.DictComp):
                    n.key = sub.visit(n.key)
                    n.value = sub.visit(n.value)
                else:
                    n.elt = sub.visit(n.elt)
                return n

            visit_ListComp = _visit_nested_comp
            visit_SetComp = _visit_nested_comp
            visit_DictComp = _visit_nested_comp
            visit_GeneratorExp = _visit_nested_comp

        return _Renamer(mapping).visit(node)

    def _alpha_rename_comprehension(self, node):
        """Isolate Python 3 comprehension loop targets so inlining never shadows outer vars."""
        target_names: List[str] = []
        for comp in node.generators:
            for name in self._collect_comp_target_names(comp.target):
                if name not in target_names:
                    target_names.append(name)
        if not target_names:
            return node
        comp_id = self._comp_var_counter
        self._comp_var_counter += 1
        mapping = {name: f"__pyflow_comp_{comp_id}_{name}" for name in target_names}
        cloned = copy.deepcopy(node)
        for idx, comp in enumerate(cloned.generators):
            if idx > 0:
                comp.iter = self._rename_comp_ast(comp.iter, mapping)
            comp.target = self._rename_comp_ast(comp.target, mapping)
            comp.ifs = [self._rename_comp_ast(cond, mapping) for cond in comp.ifs]
        if isinstance(cloned, ast.DictComp):
            cloned.key = self._rename_comp_ast(cloned.key, mapping)
            cloned.value = self._rename_comp_ast(cloned.value, mapping)
        else:
            cloned.elt = self._rename_comp_ast(cloned.elt, mapping)
        return cloned

    def visit_ListComp(self, node):
        node = self._alpha_rename_comprehension(node)
        list_l, list_s = self.tmp_gen()
        list_init = ast.Assign(targets=[list_s], value=ast.List(elts=[], ctx=Load()))
        ast.copy_location(list_init, node)
        body = [
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=list_l, attr="append", ctx=Load()),
                    args=[node.elt],
                    keywords=[],
                )
            )
        ]
        for idx in range(len(node.generators) - 1, -1, -1):
            comp = node.generators[idx]
            ins = self.trans_comp(comp, body)
            body = [ins]
        blk = self.visit_stmt_list(body)
        for ins in blk:
            ast.copy_location(ins, node)
        blk.insert(0, list_init)
        return blk, list_l

    def visit_SetComp(self, node):
        node = self._alpha_rename_comprehension(node)
        set_l, set_s = self.tmp_gen()
        set_init = ast.Assign(targets=[set_s], value=ast.Set(elts=[], ctx=Load()))
        ast.copy_location(set_init, node)
        body = [
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=set_l, attr="add", ctx=Load()),
                    args=[node.elt],
                    keywords=[],
                )
            )
        ]
        for idx in range(len(node.generators) - 1, -1, -1):
            comp = node.generators[idx]
            ins = self.trans_comp(comp, body)
            body = [ins]
        blk = self.visit_stmt_list(body)
        for ins in blk:
            ast.copy_location(ins, node)
        blk.insert(0, set_init)
        return blk, set_l

    @staticmethod
    def _contains_await(expr: Optional[ast.AST]) -> bool:
        if expr is None:
            return False
        for node in ast.walk(expr):
            if isinstance(node, ast.Await):
                return True
        return False

    @staticmethod
    def _collect_genexp_walrus_names(node: ast.GeneratorExp) -> List[str]:
        """Collect PEP 572 ``NamedExpr`` targets bound inside a generator expression."""
        roots: List[ast.AST] = [node.elt]
        for comp in node.generators:
            roots.extend(getattr(comp, "ifs", ()))
        names: List[str] = []
        stack: List[ast.AST] = list(reversed(roots))
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(cur, ast.NamedExpr) and isinstance(cur.target, ast.Name):
                if cur.target.id not in names:
                    names.append(cur.target.id)
            for child in reversed(list(ast.iter_child_nodes(cur))):
                if cur is not node and isinstance(cur, ast.GeneratorExp):
                    continue
                stack.append(child)
        return names

    def visit_GeneratorExp(self, node):
        (fn_name,) = self.tmp_func_gen(ctxs=[Load()])
        is_async = (
            any(getattr(comp, "is_async", 0) for comp in node.generators)
            or self._contains_await(node.elt)
            or any(
                self._contains_await(cond)
                for comp in node.generators
                for cond in getattr(comp, "ifs", ())
            )
        )
        walrus_names = self._collect_genexp_walrus_names(node)

        body = [ast.Expr(value=ast.Yield(value=node.elt))]
        for idx in range(len(node.generators) - 1, -1, -1):
            comp = node.generators[idx]
            ins = self.trans_comp(comp, body)
            body = [ins]
        self._func_depth += 1
        try:
            blk = self.visit_stmt_list(body)
        finally:
            self._func_depth -= 1
        if walrus_names:
            scope_decl = (
                ast.Nonlocal(names=walrus_names)
                if self._func_depth > 0
                else ast.Global(names=walrus_names)
            )
            ast.copy_location(scope_decl, node)
            blk.insert(0, scope_decl)
        for ins in blk:
            ast.copy_location(ins, node)
        fn_cls = ast.AsyncFunctionDef if is_async else ast.FunctionDef
        fn = fn_cls(
            name=fn_name.id,
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=blk,
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
        ast.copy_location(fn, node)
        call_elt = ast.Call(func=fn_name, args=[], keywords=[])
        ast.copy_location(call_elt, node)
        return [fn], call_elt

    def visit_DictComp(self, node):
        node = self._alpha_rename_comprehension(node)
        dict_l, dict_s = self.tmp_gen()
        dict_init = ast.Assign(targets=[dict_s], value=ast.Dict(keys=[], values=[]))
        ast.copy_location(dict_init, node)
        body = [
            ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=dict_l, attr="setdefault", ctx=Load()),
                    args=[node.key, node.value],
                    keywords=[],
                )
            )
        ]
        for idx in range(len(node.generators) - 1, -1, -1):
            comp = node.generators[idx]
            ins = self.trans_comp(comp, body)
            body = [ins]
        blk = self.visit_stmt_list(body)
        for ins in blk:
            ast.copy_location(ins, node)
        blk.insert(0, dict_init)
        return blk, dict_l

    def visit_Await(self, node):
        blk, elt = self.visit(node.value)
        tmp_l, tmp_s = self.tmp_gen()
        ins = ast.Assign(targets=[tmp_s], value=elt)
        ast.copy_location(ins, node)
        blk.append(ins)
        exp = ast.Await(value=tmp_l)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Yield(self, node):
        blk, elt = [], None
        if node.value is not None:
            blk, elt = self.visit(node.value)
            tmp_l, tmp_s = self.tmp_gen()
            ins = ast.Assign(targets=[tmp_s], value=elt)
            ast.copy_location(ins, node)
            blk.append(ins)
            exp = ast.Yield(value=tmp_l)
            ast.copy_location(exp, node)
        else:
            blk, exp = [], node
        return blk, exp

    def visit_YieldFrom(self, node):
        # ``yield from iterable`` forwards every item yielded by the
        # iterable.  The old lowering emitted a plain ``yield iterable``, so
        # the outer generator yielded the inner generator object instead of
        # its elements.  Desugar to a loop; also forward ``$sent`` into the
        # delegated sub-generator so ``.send(...)`` flows through.
        blk, elt = self.split_expr(node.value)
        sent_l, sent_s = self.tmp_gen()
        read_sent = ast.Assign(
            targets=[sent_s],
            value=ast.Attribute(
                value=ast.Name(id="$generator", ctx=Load()), attr="$sent", ctx=Load()
            ),
        )
        write_sent = ast.Assign(
            targets=[ast.Attribute(value=copy.deepcopy(elt), attr="$sent", ctx=Store())],
            value=sent_l,
        )
        record_delegate = ast.Assign(
            targets=[
                ast.Attribute(
                    value=ast.Name(id="$generator", ctx=Load()),
                    attr="$yield_from_delegate",
                    ctx=Store(),
                )
            ],
            value=copy.deepcopy(elt),
        )
        for sent_stmt in (read_sent, write_sent, record_delegate):
            ast.copy_location(sent_stmt, node)
        blk.extend([read_sent, write_sent, record_delegate])
        item_l, item_s = self.tmp_gen()
        for_stmt = ast.For(
            target=item_s,
            iter=elt,
            body=[ast.Expr(value=ast.Yield(value=item_l))],
            orelse=[],
            type_comment=None,
        )
        ast.copy_location(for_stmt, node)
        for for_stmt_elt in (for_stmt, for_stmt.target, for_stmt.body[0]):
            ast.copy_location(for_stmt_elt, node)
        blk.extend(self.visit(for_stmt))
        return_name = (
            f"$yield_from_return@{getattr(node, 'lineno', 0)}_" f"{getattr(node, 'col_offset', 0)}"
        )
        none_result = ast.Assign(
            targets=[ast.Name(id=return_name, ctx=Store())],
            value=ast.Constant(value=None),
        )
        ast.copy_location(none_result, node)
        blk.append(none_result)
        returned_value = ast.Assign(
            targets=[ast.Name(id=return_name, ctx=Store())],
            value=ast.Attribute(value=elt, attr="$yield_from_return", ctx=Load()),
        )
        ast.copy_location(returned_value, node)
        blk.append(returned_value)
        result = ast.Name(id=return_name, ctx=Load())
        ast.copy_location(result, node)
        return blk, result

    def visit_BoolOp(self, node):
        blk, elts = None, []
        test_list = [self.visit(val) for val in node.values]
        tmp_l, tmp_s = self.tmp_gen()
        for tmp_blk, tmp_elt in test_list[::-1]:
            ass_ins = ast.Assign(targets=[tmp_s], value=tmp_elt)
            ast.copy_location(ass_ins, node)
            tmp_blk.append(ass_ins)
            if blk is not None:
                if isinstance(node.op, ast.And):
                    tmp_test = tmp_l
                elif isinstance(node.op, ast.Or):
                    tmp_test = ast.UnaryOp(op=ast.Not(), operand=tmp_l)
                else:
                    raise NotImplementedError("The op is not a bool op!")
                tmp_blk.append(ast.If(test=tmp_test, body=blk, orelse=[]))
            blk = tmp_blk
            elts.insert(0, tmp_elt)
        return blk, tmp_l

    def visit_Compare(self, node):
        blk, elts = None, []
        values = [node.left] + node.comparators
        test_list = [self.split_expr(val) for val in values]
        tmp_l, tmp_s = self.tmp_gen()
        for i in range(len(test_list) - 1, -1, -1):
            tmp_blk, tmp_elt = test_list[i]
            if i > 0:
                _, lhs_elt = test_list[i - 1]
                tmp_test = ast.Compare(left=lhs_elt, ops=[node.ops[i - 1]], comparators=[tmp_elt])
                ass_ins = ast.Assign(targets=[tmp_s], value=tmp_test)
                ast.copy_location(ass_ins, node)
                tmp_blk.append(ass_ins)
                if blk is not None:
                    tmp_blk.append(ast.If(test=tmp_l, body=blk, orelse=[]))
            else:
                tmp_blk.extend(blk)
            blk = tmp_blk
            elts.insert(0, tmp_elt)
        return blk, tmp_l

    def visit_Call(self, node):
        # Save the original location before recursively lowering children.
        # Some generated temporary names are shared and later receive fallback
        # locations from ``fix_missing_locations``; explicitly stamping the
        # call instruction prevents all capability reports collapsing to line 1.
        lineno = getattr(node, "lineno", None)
        col_offset = getattr(node, "col_offset", None)
        end_lineno = getattr(node, "end_lineno", None)
        end_col_offset = getattr(node, "end_col_offset", None)
        blk, args, keywords = [], [], []
        func_blk, func_elt = self.split_expr(node.func)
        blk.extend(func_blk)
        for arg in node.args:
            arg_blk, arg_elt = self.split_expr(arg)
            blk.extend(arg_blk)
            args.append(arg_elt)
        for kw in node.keywords:
            v_blk, v_elt = self.split_expr(kw.value)
            new_kw = ast.keyword(arg=kw.arg, value=v_elt)
            blk.extend(v_blk)
            keywords.append(new_kw)
        tmp_l, tmp_s = self.tmp_gen()
        call_node = ast.Call(func=func_elt, args=args, keywords=keywords)
        ins = ast.Assign(targets=[tmp_s], value=call_node)
        if lineno is not None:
            ins.lineno = lineno
            call_node.lineno = lineno
            tmp_s.lineno = lineno
        if col_offset is not None:
            ins.col_offset = col_offset
            call_node.col_offset = col_offset
            tmp_s.col_offset = col_offset
        if end_lineno is not None:
            ins.end_lineno = end_lineno
            call_node.end_lineno = end_lineno
            tmp_s.end_lineno = end_lineno
        if end_col_offset is not None:
            ins.end_col_offset = end_col_offset
            call_node.end_col_offset = end_col_offset
            tmp_s.end_col_offset = end_col_offset
        blk.append(ins)
        return blk, tmp_l

    def _lower_format_spec(self, format_spec):
        if format_spec is None:
            return [], None
        if isinstance(format_spec, ast.JoinedStr):
            return self.visit_JoinedStr(format_spec)
        blk, v = self.split_expr(format_spec)
        fvalue = ast.FormattedValue(value=v, conversion=-1)
        ast.copy_location(fvalue, format_spec)
        jstr = ast.JoinedStr(values=[fvalue])
        ast.copy_location(jstr, format_spec)
        return blk, jstr

    def visit_FormattedValue(self, node):
        blk, v = self.split_expr(node.value)
        spec_blk, spec_elt = self._lower_format_spec(node.format_spec)
        blk.extend(spec_blk)
        fv = ast.FormattedValue(value=v, conversion=node.conversion, format_spec=spec_elt)
        ast.copy_location(fv, node)
        return blk, fv

    def visit_JoinedStr(self, node):
        blk, values = [], []
        for v in node.values:
            if isinstance(v, ast.Constant):
                tmp_blk, tmp_v = self.visit(v)
                fvalue = ast.FormattedValue(value=tmp_v, conversion=-1)
                ast.copy_location(fvalue, v)
                values.append(fvalue)
                blk.extend(tmp_blk)
            elif isinstance(v, ast.FormattedValue):
                tmp_blk, tmp_v = self.split_expr(v.value)
                blk.extend(tmp_blk)
                spec_blk, spec_elt = self._lower_format_spec(v.format_spec)
                blk.extend(spec_blk)
                fvalue = ast.FormattedValue(
                    value=tmp_v, conversion=v.conversion, format_spec=spec_elt
                )
                ast.copy_location(fvalue, v)
                values.append(fvalue)
        jstr = ast.JoinedStr(values=values)
        ast.copy_location(jstr, node)
        return blk, jstr

    def visit_Name(self, node):
        return [], node

    def visit_Constant(self, node):
        return [], self.const_colle.load(node.value)

        """
        const_l, const_s = self.tmp_const_gen()
        ins = ast.Assign(targets=[const_s], value=node)
        ast.copy_location(ins, node)
        return [ins], const_l
        """

    def visit_Starred(self, node):
        blk, elt = self.split_expr(node.value)
        exp = ast.Starred(value=elt, ctx=node.ctx)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Attribute(self, node):
        blk, elt = self.split_expr(node.value)
        exp = ast.Attribute(value=elt, attr=node.attr, ctx=node.ctx)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Subscript(self, node):
        if isinstance(node.slice, ast.Slice):
            s_blk, s_elt = self.visit(node.slice)
        else:
            s_blk, s_elt = self.split_expr(node.slice)
        v_blk, v_elt = self.split_expr(node.value)
        exp = ast.Subscript(value=v_elt, slice=s_elt, ctx=node.ctx)
        ast.copy_location(exp, node)
        return v_blk + s_blk, exp

    def visit_Slice(self, node):
        blk = []
        lower, upper, step = None, None, None
        if node.lower is not None:
            l_blk, lower = self.split_expr(node.lower)
            blk.extend(l_blk)
        if node.upper is not None:
            u_blk, upper = self.split_expr(node.upper)
            blk.extend(u_blk)
        if node.step is not None:
            s_blk, step = self.split_expr(node.step)
            blk.extend(s_blk)
        exp = ast.Slice(lower=lower, upper=upper, step=step)
        ast.copy_location(exp, node)
        return blk, exp

    def visit_Return(self, node):
        blk, v = [], None
        if node.value is not None:
            blk, v = self.split_expr(node.value)
        stmt = ast.Return(value=v)
        ast.copy_location(stmt, node)
        blk.append(stmt)
        return blk

    def visit_Delete(self, node):
        blk = []
        for tgt in node.targets:
            if isinstance(tgt, ast.Attribute):
                tmp_blk, base = self.split_expr(tgt.value)
                tmp_elt = ast.Attribute(value=base, attr=tgt.attr, ctx=ast.Del())
                ast.copy_location(tmp_elt, tgt)
            elif isinstance(tgt, ast.Subscript):
                tmp_blk, base = self.split_expr(tgt.value)
                slice_blk, slice_value = self.split_expr(tgt.slice)
                tmp_blk.extend(slice_blk)
                tmp_elt = ast.Subscript(value=base, slice=slice_value, ctx=ast.Del())
                ast.copy_location(tmp_elt, tgt)
            else:
                tmp_blk, tmp_elt = [], tgt
            stmt = ast.Delete(targets=[tmp_elt])
            ast.copy_location(stmt, tgt)
            blk.extend(tmp_blk)
            blk.append(stmt)
        return blk

    _INPLACE_OPS = {
        ast.Add: "__iadd__",
        ast.Sub: "__isub__",
        ast.Mult: "__imul__",
        ast.Div: "__itruediv__",
        ast.FloorDiv: "__ifloordiv__",
        ast.Mod: "__imod__",
        ast.Pow: "__ipow__",
        ast.LShift: "__ilshift__",
        ast.RShift: "__irshift__",
        ast.BitOr: "__ior__",
        ast.BitXor: "__ixor__",
        ast.BitAnd: "__iand__",
        ast.MatMult: "__imatmul__",
    }

    def visit_AugAssign(self, node):
        inplace_name = self._INPLACE_OPS.get(type(node.op))
        if inplace_name is None or not isinstance(
            node.target, (ast.Name, ast.Attribute, ast.Subscript)
        ):
            expand_stmt = ast.Assign(
                targets=[node.target],
                value=ast.BinOp(left=update_ctx(node.target, Load()), op=node.op, right=node.value),
            )
            ast.copy_location(expand_stmt, node)
            return self.visit(expand_stmt)

        prefix_blk = []
        if isinstance(node.target, ast.Name):
            read_target = ast.Name(id=node.target.id, ctx=Load())
            write_target_factory = lambda val: ast.Assign(
                targets=[ast.Name(id=node.target.id, ctx=Store())],
                value=val,
            )
        elif isinstance(node.target, ast.Attribute):
            b_blk, b_val = self.split_expr(node.target.value)
            prefix_blk.extend(b_blk)
            read_target = ast.Attribute(value=b_val, attr=node.target.attr, ctx=Load())
            write_target_factory = lambda val: ast.Assign(
                targets=[
                    ast.Attribute(
                        value=(
                            ast.Name(id=b_val.id, ctx=Load())
                            if isinstance(b_val, ast.Name)
                            else b_val
                        ),
                        attr=node.target.attr,
                        ctx=Store(),
                    )
                ],
                value=val,
            )
        else:
            b_blk, b_val = self.split_expr(node.target.value)
            s_blk, s_val = (
                self.visit(node.target.slice)
                if isinstance(node.target.slice, ast.Slice)
                else self.split_expr(node.target.slice)
            )
            prefix_blk.extend(b_blk)
            prefix_blk.extend(s_blk)
            read_target = ast.Subscript(value=b_val, slice=s_val, ctx=Load())
            write_target_factory = lambda val: ast.Assign(
                targets=[
                    ast.Subscript(
                        value=(
                            ast.Name(id=b_val.id, ctx=Load())
                            if isinstance(b_val, ast.Name)
                            else b_val
                        ),
                        slice=(
                            ast.Name(id=s_val.id, ctx=Load())
                            if isinstance(s_val, ast.Name)
                            else copy.deepcopy(s_val)
                        ),
                        ctx=Store(),
                    )
                ],
                value=val,
            )
        ast.copy_location(read_target, node.target)

        rhs_blk, rhs_val = self.split_expr(node.value)
        orig_l, orig_s = self.tmp_gen()
        orig_assign = ast.Assign(targets=[orig_s], value=read_target)
        ast.copy_location(orig_assign, node)
        load_bin = ast.Name(id=orig_l.id, ctx=Load())
        load_inplace = ast.Name(id=orig_l.id, ctx=Load())
        ast.copy_location(load_bin, node.target)
        ast.copy_location(load_inplace, node.target)

        tmp_l, tmp_s = self.tmp_gen()
        bin_assign = ast.Assign(
            targets=[tmp_s],
            value=ast.BinOp(left=load_bin, op=node.op, right=rhs_val),
        )
        ast.copy_location(bin_assign, node)
        write_assign = write_target_factory(tmp_l)
        ast.copy_location(write_assign, node)

        token = f"{getattr(node, 'lineno', 0)}_{getattr(node, 'col_offset', 0)}"
        callee_name = f"$optional_callee@inplace_{inplace_name}@{token}"
        load_callee = ast.Assign(
            targets=[ast.Name(id=callee_name, ctx=Store())],
            value=ast.Attribute(
                value=load_inplace,
                attr=inplace_name,
                ctx=Load(),
            ),
        )
        call_tmp_l, call_tmp_s = self.tmp_gen()
        call_inplace = ast.Assign(
            targets=[call_tmp_s],
            value=ast.Call(
                func=ast.Name(id=callee_name, ctx=Load()),
                args=[rhs_val],
                keywords=[],
            ),
        )
        write_inplace = write_target_factory(call_tmp_l)
        choice_if = ast.If(
            test=ast.Name(id=f"$nondet_inplace_{token}", ctx=Load()),
            body=[write_assign],
            orelse=[write_inplace],
        )
        ast.copy_location(load_callee, node)
        ast.copy_location(call_inplace, node)
        ast.copy_location(write_inplace, node)
        ast.copy_location(choice_if, node)
        if not isinstance(node.target, ast.Name):
            res_stmts = [
                *prefix_blk,
                *rhs_blk,
                orig_assign,
                bin_assign,
                load_callee,
                call_inplace,
                choice_if,
            ]
            return (
                self.visit_stmt_list([bin_assign, load_callee, call_inplace, choice_if])
                if False
                else (
                    [*prefix_blk, *rhs_blk, orig_assign, bin_assign, load_callee, call_inplace]
                    + self.visit_stmt_list([choice_if])
                )
            )
        return [*rhs_blk, orig_assign, bin_assign, load_callee, call_inplace, choice_if]

    def visit_Assign(self, node):
        tgts = node.targets
        if len(tgts) > 1:
            blk, exp = self.split_expr(node.value)
        else:
            blk, exp = self.visit(node.value)
        for tgt in tgts:
            tblk = self.resolve_single_Assign(tgt, exp, node)
            blk.extend(tblk)
        return blk

    def visit_AnnAssign(self, node):
        if node.value is None:
            if node.simple == 1:
                blk = [node]
            else:
                blk, tmp_t = self.split_expr(node.target)
                ins = ast.AnnAssign(target=tmp_t, annotation=node.annotation, simple=1)
                ast.copy_location(ins, node)
                blk.insert(0, ins)
        else:
            blk, v_elt = self.visit(node.value)
            if node.simple == 1:
                ins1 = ast.AnnAssign(target=node.target, annotation=node.annotation, simple=1)
                ast.copy_location(ins1, node)
                ins2 = ast.Assign(targets=[node.target], value=v_elt)
                ast.copy_location(ins2, node)
                blk.extend([ins1, ins2])
            else:
                tmp_blk, tmp_t = self.split_expr(node.target)
                blk.extend(tmp_blk)
                if isinstance(tmp_t, ast.Name):
                    ins1 = ast.AnnAssign(target=tmp_t, annotation=node.annotation, simple=1)
                    ast.copy_location(ins1, node)
                    blk.append(ins1)
                ins2 = ast.Assign(targets=[tmp_t], value=v_elt)
                ast.copy_location(ins2, node)
                blk.append(ins2)
        return blk

    def visit_TypeAlias(self, node):
        """Lower PEP 695 aliases to a runtime alias object with its value."""
        blk = []
        type_param_names = {}
        type_param_values = []
        type_param_metadata = []
        for parameter in getattr(node, "type_params", ()):
            parameter_l, parameter_s = self.tmp_gen()
            allocate_parameter = ast.Assign(
                targets=[parameter_s],
                value=ast.Call(func=ast.Name(id="object", ctx=Load()), args=[], keywords=[]),
            )
            ast.copy_location(allocate_parameter, parameter)
            blk.extend(self.visit(allocate_parameter))
            type_param_names[parameter.name] = parameter_l.id
            type_param_values.append(parameter_l)
            bound = getattr(parameter, "bound", None)
            if bound is not None:
                attribute = "__constraints__" if isinstance(bound, ast.Tuple) else "__bound__"
                type_param_metadata.append((parameter_l, attribute, bound))
            default_value = getattr(parameter, "default_value", None)
            if default_value is not None:
                type_param_metadata.append((parameter_l, "__default__", default_value))

        class ReplaceTypeParameters(ast.NodeTransformer):
            def visit_Name(self, name_node):
                replacement = type_param_names.get(name_node.id)
                if replacement is None or not isinstance(name_node.ctx, Load):
                    return name_node
                result = ast.Name(id=replacement, ctx=Load())
                return ast.copy_location(result, name_node)

        for parameter_value, attribute, expression in type_param_metadata:
            expression = ReplaceTypeParameters().visit(copy.deepcopy(expression))
            metadata_blk, metadata_value = self.split_expr(expression)
            blk.extend(metadata_blk)
            store_metadata = ast.Assign(
                targets=[
                    ast.Attribute(
                        value=copy.deepcopy(parameter_value),
                        attr=attribute,
                        ctx=Store(),
                    )
                ],
                value=metadata_value,
            )
            ast.copy_location(store_metadata, node)
            blk.extend(self.visit(store_metadata))

        generic_metadata = []
        if isinstance(node.value, ast.Subscript):
            slice_value = node.value.slice
            args = list(slice_value.elts) if isinstance(slice_value, ast.Tuple) else [slice_value]
            generic_metadata = [
                ("__origin__", copy.deepcopy(node.value.value)),
                ("__args__", ast.Tuple(elts=copy.deepcopy(args), ctx=Load())),
            ]
            value_expression = ast.Call(
                func=ast.Name(id="object", ctx=Load()), args=[], keywords=[]
            )
        elif isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.BitOr):
            generic_metadata = [
                (
                    "__args__",
                    ast.Tuple(
                        elts=[copy.deepcopy(node.value.left), copy.deepcopy(node.value.right)],
                        ctx=Load(),
                    ),
                )
            ]
            value_expression = ast.Call(
                func=ast.Name(id="object", ctx=Load()), args=[], keywords=[]
            )
        else:
            value_expression = copy.deepcopy(node.value)
        value_expression = ReplaceTypeParameters().visit(value_expression)
        value_blk, aliased_value = self.split_expr(value_expression)
        blk.extend(value_blk)
        for attribute, expression in generic_metadata:
            expression = ReplaceTypeParameters().visit(expression)
            metadata_blk, metadata_value = self.split_expr(expression)
            blk.extend(metadata_blk)
            store_metadata = ast.Assign(
                targets=[
                    ast.Attribute(
                        value=copy.deepcopy(aliased_value),
                        attr=attribute,
                        ctx=Store(),
                    )
                ],
                value=metadata_value,
            )
            ast.copy_location(store_metadata, node)
            blk.extend(self.visit(store_metadata))
        alias_l, alias_s = self.tmp_gen()
        allocate_alias = ast.Assign(
            targets=[alias_s],
            value=ast.Call(func=ast.Name(id="object", ctx=Load()), args=[], keywords=[]),
        )
        ast.copy_location(allocate_alias, node)
        blk.extend(self.visit(allocate_alias))

        bind_alias = ast.Assign(targets=[node.name], value=alias_l)
        ast.copy_location(bind_alias, node)
        blk.extend(self.visit(bind_alias))

        if type_param_values:
            store_params = ast.Assign(
                targets=[
                    ast.Attribute(
                        value=ast.Name(id=node.name.id, ctx=Load()),
                        attr="__type_params__",
                        ctx=Store(),
                    )
                ],
                value=ast.Tuple(elts=type_param_values, ctx=Load()),
            )
            ast.copy_location(store_params, node)
            blk.extend(self.visit(store_params))

        store_value = ast.Assign(
            targets=[
                ast.Attribute(
                    value=ast.Name(id=node.name.id, ctx=Load()),
                    attr="__value__",
                    ctx=Store(),
                )
            ],
            value=aliased_value,
        )
        ast.copy_location(store_value, node)
        blk.extend(self.visit(store_value))
        return blk

    """
    For(expr target, expr iter, stmt* body, stmt* orelse, string? type_comment)

    ==> temp1 = iter(iter)
        temp2 = next(temp1, None)
        temp3 = temp2 is not None
        while temp3:
          target = temp2
          ...
          temp2 = next(temp1, None)
          temp3 = temp2 is not None
    """

    def visit_For(self, node):
        body = []
        iter_blk, iter_val = self.split_expr(node.iter)
        body.extend(iter_blk)
        iter_l, iter_s = self.tmp_gen()
        iter_stmt = ast.Assign(
            targets=[iter_s],
            value=ast.Call(func=ast.Name(id="iter", ctx=Load()), args=[iter_val], keywords=[]),
        )
        ast.copy_location(iter_stmt, node.iter)
        body.append(iter_stmt)
        tmp_l, tmp_s = self.tmp_gen()
        next_stmt = ast.Assign(
            targets=[tmp_s],
            value=ast.Call(
                func=ast.Name(id="next", ctx=Load()),
                args=[iter_l, self.const_colle.load(None)],
                keywords=[],
            ),
        )
        ast.copy_location(next_stmt, node.iter)
        body.append(next_stmt)
        tmp_test_l, tmp_test_s = self.tmp_gen()
        test_stmt = ast.Assign(
            targets=[tmp_test_s],
            value=ast.Compare(
                left=tmp_l, ops=[ast.IsNot()], comparators=[self.const_colle.load(None)]
            ),
        )
        ast.copy_location(test_stmt, node.target)
        body.append(test_stmt)
        ass_blk = self.resolve_single_Assign(node.target, tmp_l, node.iter)
        b_blk = self.visit_stmt_list(node.body)
        ass_blk.extend(b_blk)
        ass_blk.append(copy.deepcopy(next_stmt))
        ass_blk.append(copy.deepcopy(test_stmt))
        o_blk = self.visit_stmt_list(node.orelse)
        while_stmt = ast.While(test=tmp_test_l, body=ass_blk, orelse=o_blk)
        ast.copy_location(while_stmt, node)
        body.append(while_stmt)
        return body

    def visit_AsyncFor(self, node):
        body = []
        iter_blk, iter_val = self.split_expr(node.iter)
        body.extend(iter_blk)
        iter_l, iter_s = self.tmp_gen()
        aiter_l, aiter_s = self.tmp_gen()
        aiter_method = ast.Assign(
            targets=[aiter_s],
            value=ast.Attribute(value=iter_val, attr="__aiter__", ctx=Load()),
        )
        ast.copy_location(aiter_method, node.iter)
        body.append(aiter_method)
        iter_stmt = ast.Assign(
            targets=[iter_s],
            value=ast.Call(func=aiter_l, args=[], keywords=[]),
        )
        ast.copy_location(iter_stmt, node.iter)
        body.append(iter_stmt)
        tmp_l, tmp_s = self.tmp_gen()
        anext_l, anext_s = self.tmp_gen()
        anext_method = ast.Assign(
            targets=[anext_s],
            value=ast.Attribute(value=iter_l, attr="__anext__", ctx=Load()),
        )
        ast.copy_location(anext_method, node.iter)
        body.append(anext_method)
        awaitable_l, awaitable_s = self.tmp_gen()
        anext_call = ast.Assign(
            targets=[awaitable_s],
            value=ast.Call(func=anext_l, args=[], keywords=[]),
        )
        ast.copy_location(anext_call, node.iter)
        body.append(anext_call)
        next_stmt = ast.Assign(
            targets=[tmp_s],
            value=ast.Await(value=awaitable_l),
        )
        ast.copy_location(next_stmt, node.iter)

        body.append(next_stmt)
        tmp_test_l, tmp_test_s = self.tmp_gen()
        test_stmt = ast.Assign(
            targets=[tmp_test_s],
            value=ast.Compare(
                left=tmp_l, ops=[ast.IsNot()], comparators=[self.const_colle.load(None)]
            ),
        )
        ast.copy_location(test_stmt, node.target)
        body.append(test_stmt)
        ass_blk = self.resolve_single_Assign(node.target, tmp_l, node.iter)
        b_blk = self.visit_stmt_list(node.body)
        ass_blk.extend(b_blk)
        ass_blk.append(copy.deepcopy(anext_method))
        ass_blk.append(copy.deepcopy(anext_call))
        ass_blk.append(copy.deepcopy(next_stmt))
        ass_blk.append(copy.deepcopy(test_stmt))
        o_blk = self.visit_stmt_list(node.orelse)
        while_stmt = ast.While(test=tmp_test_l, body=ass_blk, orelse=o_blk)
        ast.copy_location(while_stmt, node)
        body.append(while_stmt)
        return body

    def visit_While(self, node):
        t_blk, test_elt = self.split_expr(node.test)
        b_blk = self.visit_stmt_list(node.body)
        o_blk = self.visit_stmt_list(node.orelse)
        if not t_blk:
            ins = ast.While(test=test_elt, body=b_blk, orelse=o_blk)
            ast.copy_location(ins, node)
            return [ins]
        exit_body = list(o_blk)
        brk = ast.Break()
        ast.copy_location(brk, node)
        exit_body.append(brk)
        guard = ast.If(
            test=test_elt,
            body=[ast.copy_location(ast.Pass(), node)],
            orelse=exit_body,
        )
        ast.copy_location(guard, node)
        loop_body = list(t_blk)
        loop_body.append(guard)
        loop_body.extend(b_blk)
        ins = ast.While(
            test=self.const_colle.load(True),
            body=loop_body,
            orelse=[],
        )
        ast.copy_location(ins, node)
        return [ins]

    def visit_If(self, node):
        # Flatten chained ``if / elif / ... / else`` iteratively so long
        # dispatch ladders (hundreds of ``elif`` branches) do not overflow
        # Python's recursion limit.
        frames = []
        current = node
        tail_orelse: list[ast.stmt] = []
        while True:
            type_checking_value = self._type_checking_constant(current.test)
            if type_checking_value is not None:
                branch = current.body if type_checking_value else current.orelse
                if len(branch) == 1 and isinstance(branch[0], ast.If):
                    current = branch[0]
                    continue
                tail_orelse = self.visit_stmt_list(branch)
                break
            t_blk, t_val = self.split_expr(current.test)
            b_blk = self.visit_stmt_list(current.body)
            frames.append((current, t_blk, t_val, b_blk))
            if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
                current = current.orelse[0]
                continue
            tail_orelse = self.visit_stmt_list(current.orelse)
            break

        o_blk = tail_orelse
        for if_node, t_blk, t_val, b_blk in reversed(frames):
            ins = ast.If(test=t_val, body=b_blk, orelse=o_blk)
            ast.copy_location(ins, if_node)
            t_blk.append(ins)
            o_blk = t_blk
        return o_blk

    def _type_checking_constant(self, node):
        """Evaluate the statically false ``typing.TYPE_CHECKING`` sentinel."""
        if isinstance(node, ast.Name) and node.id in self.type_checking_names:
            return False
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "TYPE_CHECKING"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.typing_module_names
        ):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = self._type_checking_constant(node.operand)
            return None if value is None else not value
        return None

    def _lower_with(self, node, with_cls):
        items = []
        for item in node.items:
            ctx_blk, ctx_e = self.split_expr(item.context_expr)
            tmp_l, tmp_s = self.tmp_gen()
            if item.optional_vars is not None:
                with_blk = self.resolve_single_Assign(item.optional_vars, tmp_l, item)
                items.append((ctx_blk, ctx_e, tmp_s, with_blk))
            else:
                items.append((ctx_blk, ctx_e, tmp_s, None))
        blk = self.visit_stmt_list(node.body)

        for idx in range(len(items) - 1, -1, -1):
            ctx_blk, ctx_e, tmp_s, with_blk = items[idx]
            if with_blk is not None:
                with_blk.extend(blk)
            else:
                with_blk = blk
            with_stmt = with_cls(
                items=[ast.withitem(context_expr=ctx_e, optional_vars=tmp_s)], body=with_blk
            )
            ast.copy_location(with_stmt, node)
            blk = ctx_blk
            blk.append(with_stmt)
        return blk

    def visit_With(self, node):
        return self._lower_with(node, ast.With)

    def visit_AsyncWith(self, node):
        return self._lower_with(node, ast.AsyncWith)

    def visit_Raise(self, node):
        blk = []
        e_elt, c_elt = None, None
        if node.exc is not None:
            e_blk, e_elt = self.split_expr(node.exc)
            blk.extend(e_blk)
        if node.cause is not None:
            c_blk, c_elt = self.split_expr(node.cause)
            blk.extend(c_blk)
        ins = ast.Raise(exc=e_elt, cause=c_elt)
        ast.copy_location(ins, node)
        blk.append(ins)
        return blk

    def visit_Try(self, node):
        return self._lower_try(node)

    def visit_TryStar(self, node):
        # ``except*`` only changes how an exception group is matched.  For a
        # may-analysis it is sound (and far better than dropping the whole
        # statement) to lower it exactly like ``try``.
        return self._lower_try(node, is_star=True)

    def _lower_try(self, node, *, is_star: bool = False):
        handlers = []
        body_stmts = self.visit_stmt_list(node.body)
        stmts = []
        for old_handler in node.handlers:
            if old_handler.type is not None:
                t_blk, t_elt = self.visit(old_handler.type)
                if not isinstance(t_elt, ast.Name):
                    tmp_l, tmp_s = self.tmp_gen()
                    ins = ast.Assign(targets=[tmp_s], value=t_elt)
                    ast.copy_location(ins, old_handler.type)
                    t_blk.append(ins)
                    t_elt = tmp_l
                stmts.extend(t_blk)
            else:
                t_elt = None
            handler = ast.ExceptHandler(
                type=t_elt, name=old_handler.name, body=self.visit_stmt_list(old_handler.body)
            )
            ast.copy_location(handler, old_handler)
            if is_star:
                handler._pyflow_trystar = True
            handlers.append(handler)
        ins = ast.Try(
            body=body_stmts,
            handlers=handlers,
            orelse=self.visit_stmt_list(node.orelse),
            finalbody=self.visit_stmt_list(node.finalbody),
        )
        ast.copy_location(ins, node)
        stmt = ast.Try(body=stmts + [ins], handlers=[], orelse=[], finalbody=[])
        ast.copy_location(stmt, node)
        return stmt

    def visit_Assert(self, node):
        blk = []
        t_blk, t_elt = self.split_expr(node.test)
        m_blk, m_elt = [], None
        if node.msg is not None:
            m_blk, m_elt = self.split_expr(node.msg)
        m_args = [m_elt] if m_elt is not None else []
        blk.extend(t_blk)
        blk.extend(m_blk)
        tmp_l, tmp_s = self.tmp_gen()
        ins1 = ast.Assign(targets=[tmp_s], value=ast.UnaryOp(op=ast.Not(), operand=t_elt))
        ast.copy_location(ins1, node.test)
        blk.append(ins1)
        err_l, err_s = self.tmp_gen()
        exc_l, exc_s = self.tmp_gen()
        ins2 = ast.If(
            test=tmp_l,
            body=[
                ast.Assign(targets=[err_s], value=ast.Name(id="AssertionError", ctx=Load())),
                ast.Assign(targets=[exc_s], value=ast.Call(func=err_l, args=m_args, keywords=[])),
                ast.Raise(exc=exc_l),
            ],
            orelse=[],
        )
        ast.copy_location(ins2, node)
        blk.append(ins2)
        return blk

    def _is_overload_decorator(self, dec, mod_names=(), overload_names=()):
        """Return True if *dec* looks like ``@typing.overload``."""
        if isinstance(dec, ast.Name):
            return dec.id == "overload" or dec.id in overload_names
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            if isinstance(dec.value, ast.Name):
                return dec.value.id in ("typing", "typing_extensions") or dec.value.id in mod_names
        return False

    def _shadowed_overload_indices(self, stmts):
        """Return indices of ``@overload`` defs overridden by a concrete def."""
        mod_names = set(self.typing_module_names)
        overload_names = set(self.typing_overload_names)
        overload_indices = {}
        last_concrete = {}
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name in ("typing", "typing_extensions") and "." not in alias.name:
                        mod_names.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level == 0 and stmt.module in ("typing", "typing_extensions"):
                    for alias in stmt.names:
                        if alias.name == "overload":
                            overload_names.add(alias.asname or alias.name)
                        elif alias.name == "*":
                            overload_names.add("overload")
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_overload = any(
                    self._is_overload_decorator(dec, mod_names, overload_names)
                    for dec in stmt.decorator_list
                )
                if is_overload:
                    overload_indices.setdefault(stmt.name, []).append(idx)
                else:
                    last_concrete[stmt.name] = idx

        skipped = set()
        for name, indices in overload_indices.items():
            concrete_idx = last_concrete.get(name, -1)
            for idx in indices:
                if idx < concrete_idx:
                    skipped.add(idx)
        return skipped

    def visit_stmt_list(self, stmts):
        blk = []
        if stmts is None:
            return blk
        skipped_overloads = self._shadowed_overload_indices(stmts)
        for idx, stmt in enumerate(stmts):
            if idx in skipped_overloads:
                continue
            if isinstance(stmt, ast.expr):
                cur_blk, _ = self.split_expr(stmt)
                blk.extend(cur_blk)
            else:
                cur_blk = self.visit(stmt)
                if isinstance(cur_blk, list):
                    blk.extend(cur_blk)
                else:
                    blk.append(cur_blk)
        return blk

    def _combine_nondet_branches(
        self, branches: List[List[ast.stmt]], location: ast.AST, prefix: str
    ) -> List[ast.stmt]:
        if not branches:
            return []
        if len(branches) == 1:
            return branches[0]
        acc: List[ast.stmt] = branches[-1] or [ast.copy_location(ast.Pass(), location)]
        for idx in range(len(branches) - 2, -1, -1):
            branch_body = branches[idx] or [ast.copy_location(ast.Pass(), location)]
            _, cond_s = self.tmp_gen()
            if_stmt = ast.If(
                test=ast.Name(id=f"$nondet_{prefix}_{cond_s.id}", ctx=Load()),
                body=branch_body,
                orelse=acc,
            )
            ast.copy_location(if_stmt, location)
            acc = [if_stmt]
        return acc

    def _lower_match_pattern_stmts(
        self, pattern, subject: ast.expr, location: ast.AST
    ) -> List[ast.stmt]:
        if isinstance(pattern, ast.MatchAs):
            stmts: List[ast.stmt] = []
            if pattern.pattern is not None:
                stmts.extend(self._lower_match_pattern_stmts(pattern.pattern, subject, location))
            if pattern.name:
                bind = ast.Assign(
                    targets=[ast.Name(id=pattern.name, ctx=Store())],
                    value=copy.deepcopy(subject),
                )
                ast.copy_location(bind, location)
                stmts.extend(self.visit(bind))
            return stmts
        if isinstance(pattern, ast.MatchStar):
            if not pattern.name:
                return []
            bind = ast.Assign(
                targets=[ast.Name(id=pattern.name, ctx=Store())],
                value=ast.Call(
                    func=ast.Name(id="list", ctx=Load()),
                    args=[copy.deepcopy(subject)],
                    keywords=[],
                ),
            )
            ast.copy_location(bind, location)
            return self.visit(bind)
        if isinstance(pattern, ast.MatchSequence):
            stmts = []
            star_index = next(
                (
                    index
                    for index, child in enumerate(pattern.patterns)
                    if isinstance(child, ast.MatchStar)
                ),
                None,
            )
            for index, child in enumerate(pattern.patterns):
                if isinstance(child, ast.MatchStar):
                    if not child.name:
                        continue
                    after_count = len(pattern.patterns) - 1 - index
                    if index == 0 and after_count == 0:
                        star_src = copy.deepcopy(subject)
                    else:
                        lower = self.const_colle.load(index) if index > 0 else None
                        upper = (
                            ast.UnaryOp(op=ast.USub(), operand=self.const_colle.load(after_count))
                            if after_count > 0
                            else None
                        )
                        star_src = ast.Subscript(
                            value=copy.deepcopy(subject),
                            slice=ast.Slice(lower=lower, upper=upper),
                            ctx=Load(),
                        )
                    bind = ast.Assign(
                        targets=[ast.Name(id=child.name, ctx=Store())],
                        value=ast.Call(
                            func=ast.Name(id="list", ctx=Load()),
                            args=[star_src],
                            keywords=[],
                        ),
                    )
                    ast.copy_location(bind, location)
                    stmts.extend(self.visit(bind))
                    continue
                if star_index is not None and index > star_index:
                    subscript = ast.Constant(value=index - len(pattern.patterns))
                else:
                    subscript = ast.Constant(value=index)
                item = ast.Subscript(
                    value=copy.deepcopy(subject),
                    slice=subscript,
                    ctx=Load(),
                )
                stmts.extend(self._lower_match_pattern_stmts(child, item, location))
            return stmts
        if isinstance(pattern, ast.MatchMapping):
            stmts = []
            for key, child in zip(pattern.keys, pattern.patterns):
                item = ast.Subscript(
                    value=copy.deepcopy(subject),
                    slice=copy.deepcopy(key),
                    ctx=Load(),
                )
                stmts.extend(self._lower_match_pattern_stmts(child, item, location))
            if pattern.rest:
                bind = ast.Assign(
                    targets=[ast.Name(id=pattern.rest, ctx=Store())],
                    value=ast.Call(
                        func=ast.Name(id="dict", ctx=Load()),
                        args=[copy.deepcopy(subject)],
                        keywords=[],
                    ),
                )
                ast.copy_location(bind, location)
                stmts.extend(self.visit(bind))
            return stmts
        if isinstance(pattern, ast.MatchClass):
            stmts = []
            for name, child in zip(pattern.kwd_attrs, pattern.kwd_patterns):
                item = ast.Attribute(value=copy.deepcopy(subject), attr=name, ctx=Load())
                stmts.extend(self._lower_match_pattern_stmts(child, item, location))
            match_args = self._resolve_match_args(pattern.cls)
            for index, child in enumerate(pattern.patterns):
                if match_args is not None and index < len(match_args):
                    attribute = match_args[index]
                    item = (
                        copy.deepcopy(subject)
                        if attribute is None
                        else ast.Attribute(
                            value=copy.deepcopy(subject),
                            attr=attribute,
                            ctx=Load(),
                        )
                    )
                    stmts.extend(self._lower_match_pattern_stmts(child, item, location))
                    continue
                raw_item = ast.Call(
                    func=ast.Name(id="_match_class_attr", ctx=Load()),
                    args=[
                        copy.deepcopy(subject),
                        copy.deepcopy(pattern.cls),
                        ast.Constant(value=index),
                    ],
                    keywords=[],
                )
                ast.copy_location(raw_item, location)
                tmp_l, tmp_s = self.tmp_gen()
                bind_item = ast.Assign(targets=[tmp_s], value=raw_item)
                ast.copy_location(bind_item, location)
                stmts.extend(self.visit(bind_item))
                stmts.extend(self._lower_match_pattern_stmts(child, tmp_l, location))
            return stmts
        if isinstance(pattern, ast.MatchOr):
            alt_branches = [
                self._lower_match_pattern_stmts(alt, subject, location) for alt in pattern.patterns
            ]
            return self._combine_nondet_branches(alt_branches, location, "match_or")
        return []

    def visit_Match(self, node):
        """Lower ``match`` using structured branches for sound may-analysis and SSA merges."""
        blk = []
        subj_blk, subj_val = self.split_expr(node.subject)
        blk.extend(subj_blk)
        subj_l, subj_s = self.tmp_gen()
        subj_stmt = ast.Assign(targets=[subj_s], value=subj_val)
        ast.copy_location(subj_stmt, node.subject)
        blk.append(subj_stmt)

        case_branches: List[List[ast.stmt]] = []
        has_irrefutable_tail = False
        for case in node.cases:
            case_stmts: List[ast.stmt] = self._lower_match_pattern_stmts(
                case.pattern, ast.Name(id=subj_l.id, ctx=Load()), case.pattern
            )
            if case.guard is not None:
                guard_blk, _ = self.split_expr(case.guard)
                case_stmts.extend(guard_blk)
            case_stmts.extend(self.visit_stmt_list(case.body))
            case_branches.append(case_stmts)
            if (
                case.guard is None
                and isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
            ):
                has_irrefutable_tail = True
                break

        if not has_irrefutable_tail:
            # A match statement without an unconditional wildcard can fall through
            # with pre-match variable bindings intact.
            case_branches.append([])

        if len(case_branches) == 1:
            blk.extend(case_branches[0])
        elif len(case_branches) >= 2:
            # Build cascading if/else chain so each case gets its own path and joins via Phi.
            acc = case_branches[-1]
            for idx in range(len(case_branches) - 2, -1, -1):
                _, cond_s = self.tmp_gen()
                branch_body = case_branches[idx] or [ast.copy_location(ast.Pass(), node)]
                if_stmt = ast.If(
                    test=ast.Name(id=f"$nondet_match_case_{cond_s.id}", ctx=Load()),
                    body=branch_body,
                    orelse=acc,
                )
                ast.copy_location(if_stmt, node.cases[idx].pattern)
                acc = [if_stmt]
            blk.extend(acc)
        return blk

    def _resolve_match_args(self, class_expr, seen=None):
        """Resolve explicit literal __match_args__ for a local class pattern (including bases)."""
        if isinstance(class_expr, ast.Name) and class_expr.id in {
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
        }:
            # These builtin classes define a one-position self-match.
            return (None,)
        if not isinstance(class_expr, ast.Name):
            return None
        if seen is None:
            seen = set()
        if class_expr.id in seen:
            return None
        seen = seen | {class_expr.id}
        for statement in getattr(self, "orig_stmts", ()):
            for candidate in ast.walk(statement):
                if not isinstance(candidate, ast.ClassDef) or candidate.name != class_expr.id:
                    continue
                for class_stmt in candidate.body:
                    targets = []
                    if isinstance(class_stmt, ast.Assign):
                        targets = class_stmt.targets
                    elif isinstance(class_stmt, ast.AnnAssign):
                        targets = [class_stmt.target]
                    if any(
                        isinstance(target, ast.Name) and target.id == "__match_args__"
                        for target in targets
                    ):
                        value = getattr(class_stmt, "value", None)
                        if isinstance(value, (ast.Tuple, ast.List)) and all(
                            isinstance(item, ast.Constant) and isinstance(item.value, str)
                            for item in value.elts
                        ):
                            return tuple(item.value for item in value.elts)
                        return None
                decorators = [
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                    for decorator in candidate.decorator_list
                ]
                dataclass_decorator = any(
                    (isinstance(decorator, ast.Name) and decorator.id == "dataclass")
                    or (isinstance(decorator, ast.Attribute) and decorator.attr == "dataclass")
                    for decorator in decorators
                )
                namedtuple_base = any(
                    (isinstance(base, ast.Name) and base.id == "NamedTuple")
                    or (isinstance(base, ast.Attribute) and base.attr == "NamedTuple")
                    for base in candidate.bases
                )
                if dataclass_decorator or namedtuple_base:
                    for decorator in candidate.decorator_list:
                        if not isinstance(decorator, ast.Call):
                            continue
                        if any(
                            keyword.arg == "match_args"
                            and isinstance(keyword.value, ast.Constant)
                            and keyword.value.value is False
                            for keyword in decorator.keywords
                        ):
                            return ()
                        if any(
                            keyword.arg == "kw_only"
                            and isinstance(keyword.value, ast.Constant)
                            and keyword.value.value is True
                            for keyword in decorator.keywords
                        ):
                            return ()
                    fields = []
                    keyword_only = False
                    for class_stmt in candidate.body:
                        if not isinstance(class_stmt, ast.AnnAssign) or not isinstance(
                            class_stmt.target, ast.Name
                        ):
                            continue
                        annotation = ast.unparse(class_stmt.annotation)
                        if annotation.endswith("KW_ONLY"):
                            keyword_only = True
                            continue
                        if "ClassVar" in annotation:
                            continue
                        if isinstance(class_stmt.value, ast.Call):
                            field_keywords = class_stmt.value.keywords
                            if any(
                                keyword.arg == "kw_only"
                                and isinstance(keyword.value, ast.Constant)
                                and keyword.value.value is True
                                for keyword in field_keywords
                            ):
                                continue
                            if any(
                                keyword.arg == "init"
                                and isinstance(keyword.value, ast.Constant)
                                and keyword.value.value is False
                                for keyword in field_keywords
                            ):
                                continue
                        if keyword_only:
                            continue
                        fields.append(class_stmt.target.id)
                    inherited_fields = []
                    for base in candidate.bases:
                        inherited = self._resolve_match_args(base, seen)
                        if inherited:
                            for attr_name in inherited:
                                if attr_name is not None and attr_name not in inherited_fields:
                                    inherited_fields.append(attr_name)
                    for field_name in fields:
                        if field_name not in inherited_fields:
                            inherited_fields.append(field_name)
                    if inherited_fields:
                        return tuple(inherited_fields)
                for base in candidate.bases:
                    inherited = self._resolve_match_args(base, seen)
                    if inherited is not None:
                        return inherited
                if dataclass_decorator or namedtuple_base:
                    return ()
        return None

    @staticmethod
    def _pattern_capture_names(pattern):
        names = []
        for child in ast.walk(pattern):
            if isinstance(child, (ast.MatchAs, ast.MatchStar)) and child.name:
                names.append(child.name)
            elif isinstance(child, ast.MatchMapping) and child.rest:
                names.append(child.rest)
        return tuple(dict.fromkeys(names))

    #: ``typing`` helpers whose only runtime role is ``__mro_entries__``.
    _TYPING_ONLY_BASES = frozenset({"Generic", "Protocol", "NamedTuple", "TypedDict"})

    def _normalize_class_base(self, base):
        """Return the runtime base for a class definition.

        ``class C(list[int])`` subclasses ``list``; the type arguments are
        erased at runtime.  Leaving the subscript in place made the base
        expression an unresolved ``__getitem__`` call, which erased the whole
        class (empty points-to) and turned every use of it into an unknown.
        ``Generic[T]``/``Protocol``/``NamedTuple`` are likewise erased here:
        they contribute no runtime base beyond ``object``/``tuple``.
        """
        if isinstance(base, ast.Subscript):
            base = base.value
        final = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", None)
        root = base
        while isinstance(root, ast.Attribute):
            root = root.value
        root_name = getattr(root, "id", None)
        is_namedtuple_typing = (
            isinstance(base, ast.Name) and base.id in self.typing_namedtuple_names
        ) or (final == "NamedTuple" and root_name in self.typing_module_names)
        if is_namedtuple_typing:
            return ast.copy_location(ast.Name(id="tuple", ctx=Load()), base)
        is_typeddict_typing = (
            isinstance(base, ast.Name) and base.id in self.typing_typeddict_names
        ) or (final == "TypedDict" and root_name in self.typing_module_names)
        if is_typeddict_typing:
            return ast.copy_location(ast.Name(id="dict", ctx=Load()), base)
        if isinstance(base, ast.Name) and base.id in self.typing_base_names:
            return None
        if final in self._TYPING_ONLY_BASES and root_name in self.typing_module_names:
            return None
        if final in {"Generic", "Protocol"} and isinstance(base, ast.Name):
            return None
        return base

    def _is_namedtuple_base(self, base) -> bool:
        if isinstance(base, ast.Subscript):
            base = base.value
        return (
            isinstance(base, ast.Name)
            and (base.id == "NamedTuple" or base.id in self.typing_namedtuple_names)
        ) or (isinstance(base, ast.Attribute) and base.attr == "NamedTuple")

    def _is_typeddict_base(self, base) -> bool:
        if isinstance(base, ast.Subscript):
            base = base.value
        return (
            isinstance(base, ast.Name)
            and (base.id == "TypedDict" or base.id in self.typing_typeddict_names)
        ) or (isinstance(base, ast.Attribute) and base.attr == "TypedDict")

    def _is_protocol_base(self, base) -> bool:
        if isinstance(base, ast.Subscript):
            base = base.value
        return (
            isinstance(base, ast.Name)
            and (base.id == "Protocol" or base.id in self.typing_protocol_names)
        ) or (isinstance(base, ast.Attribute) and base.attr == "Protocol")

    def visit_ClassDef(self, node):
        blk, bases, keywords = [], [], []
        is_namedtuple = any(self._is_namedtuple_base(base) for base in node.bases)
        is_typeddict = any(self._is_typeddict_base(base) for base in node.bases)
        is_protocol = any(self._is_protocol_base(base) for base in node.bases)
        for base in node.bases:
            base = self._normalize_class_base(base)
            if base is None:
                continue
            if isinstance(base, ast.Name):
                bases.append(base)
            else:
                base_blk, base_elt = self.split_expr(base)
                blk.extend(base_blk)
                bases.append(base_elt)
        for keyword in node.keywords:
            if is_typeddict and keyword.arg == "total":
                continue
            keyword_blk, keyword_value = self.split_expr(keyword.value)
            blk.extend(keyword_blk)
            keywords.append(ast.keyword(arg=keyword.arg, value=keyword_value))
        class_body = self.visit_stmt_list(node.body)
        type_params = getattr(node, "type_params", ())
        if type_params:
            setup = []
            param_variables = {}
            param_values = []
            for parameter in type_params:
                parameter_l, parameter_s = self.tmp_gen()
                allocate_parameter = ast.Assign(
                    targets=[parameter_s],
                    value=ast.Call(func=ast.Name(id="object", ctx=Load()), args=[], keywords=[]),
                )
                ast.copy_location(allocate_parameter, parameter)
                setup.extend(self.visit(allocate_parameter))
                param_variables[parameter.name] = parameter_l.id
                param_values.append(parameter_l)

            class ReplaceTypeParameters(ast.NodeTransformer):
                def visit_Name(self, name_node):
                    replacement = param_variables.get(name_node.id)
                    if replacement is None or not isinstance(name_node.ctx, Load):
                        return name_node
                    return ast.copy_location(ast.Name(id=replacement, ctx=Load()), name_node)

            for parameter, parameter_value in zip(type_params, param_values):
                bound = getattr(parameter, "bound", None)
                if bound is not None:
                    attribute = "__constraints__" if isinstance(bound, ast.Tuple) else "__bound__"
                    expressions = [(attribute, bound)]
                else:
                    expressions = []
                default_value = getattr(parameter, "default_value", None)
                if default_value is not None:
                    expressions.append(("__default__", default_value))
                for attribute, expression in expressions:
                    expression = ReplaceTypeParameters().visit(copy.deepcopy(expression))
                    value_blk, value = self.split_expr(expression)
                    setup.extend(value_blk)
                    store_parameter_metadata = ast.Assign(
                        targets=[
                            ast.Attribute(
                                value=copy.deepcopy(parameter_value),
                                attr=attribute,
                                ctx=Store(),
                            )
                        ],
                        value=value,
                    )
                    ast.copy_location(store_parameter_metadata, node)
                    setup.extend(self.visit(store_parameter_metadata))

            store_type_params = ast.Assign(
                targets=[ast.Name(id="__type_params__", ctx=Store())],
                value=ast.Tuple(elts=param_values, ctx=Load()),
            )
            ast.copy_location(store_type_params, node)
            setup.extend(self.visit(store_type_params))
            class_body = setup + class_body

        ins = ast.ClassDef(
            name=node.name,
            bases=bases,
            keywords=keywords,
            body=class_body,
            decorator_list=node.decorator_list,
        )
        if hasattr(node, "type_params"):
            ins.type_params = node.type_params
        if getattr(node, "_kcfa_is_lambda", False):
            ins._kcfa_is_lambda = True
        ast.copy_location(ins, node)
        if is_namedtuple:
            # ``NamedTuple`` is erased as a runtime base.  Preserve its
            # semantic role for field installation during class construction.
            ins._pyflow_namedtuple = True
        if is_protocol:
            # ``Protocol`` is erased as a runtime base.  Preserve its
            # structural subtyping role for ``isinstance`` guards.
            ins._pyflow_protocol = True
        blk.append(ins)
        return blk

    def visit_FunctionDef(self, node):
        if getattr(node, "lineno", None) is None:
            ast.fix_missing_locations(node)
        blk, args = self.visit_arguments(node.args)
        self._func_depth += 1
        try:
            fn_body = self.visit_stmt_list(node.body)
        finally:
            self._func_depth -= 1
        ins = ast.FunctionDef(
            name=node.name,
            args=args,
            body=fn_body,
            decorator_list=node.decorator_list,
            returns=node.returns,
            type_comment=node.type_comment,
        )
        if hasattr(node, "type_params"):
            ins.type_params = node.type_params
        if getattr(node, "_kcfa_is_lambda", False):
            ins._kcfa_is_lambda = True
        ast.copy_location(ins, node)
        blk.append(ins)
        return blk

    def visit_AsyncFunctionDef(self, node):
        blk, args = self.visit_arguments(node.args)
        self._func_depth += 1
        try:
            fn_body = self.visit_stmt_list(node.body)
        finally:
            self._func_depth -= 1
        ins = ast.AsyncFunctionDef(
            name=node.name,
            args=args,
            body=fn_body,
            decorator_list=node.decorator_list,
            returns=node.returns,
            type_comment=node.type_comment,
        )
        if hasattr(node, "type_params"):
            ins.type_params = node.type_params
        if getattr(node, "_kcfa_is_lambda", False):
            ins._kcfa_is_lambda = True
        ast.copy_location(ins, node)
        blk.append(ins)
        return blk

    def visit_arguments(self, node):
        blk = []
        defaults = []
        for val in node.defaults:
            if val is None or isinstance(val, ast.Name):
                defaults.append(val)
            else:
                val_blk, val_elt = self.split_expr(val)
                blk.extend(val_blk)
                defaults.append(val_elt)
        kw_defaults = []
        for val in node.kw_defaults:
            if val is None or isinstance(val, ast.Name):
                kw_defaults.append(val)
            else:
                val_blk, val_elt = self.split_expr(val)
                blk.extend(val_blk)
                kw_defaults.append(val_elt)
        arguments = ast.arguments(
            posonlyargs=node.posonlyargs,
            args=node.args,
            vararg=node.vararg,
            kwonlyargs=node.kwonlyargs,
            kw_defaults=kw_defaults,
            kwarg=node.kwarg,
            defaults=defaults,
        )
        ast.copy_location(arguments, node)
        return blk, arguments

    def visit_Import(self, node):
        blk = []
        for alias in node.names:
            if alias.asname is None and "." in alias.name:
                parts = alias.name.split(".")
                root_import = ast.copy_location(ast.Import(names=[ast.alias(name=parts[0])]), node)
                blk.append(root_import)
                self.import_stmts.add(root_import)
                parent = ast.Name(id=parts[0], ctx=ast.Load())
                for index, part in enumerate(parts[1:], 1):
                    loaded, stored = self.tmp_gen()
                    imported = ast.copy_location(
                        ast.Import(
                            names=[ast.alias(name=".".join(parts[: index + 1]), asname=stored.id)]
                        ),
                        node,
                    )
                    blk.append(imported)
                    self.import_stmts.add(imported)
                    blk.append(
                        ast.copy_location(
                            ast.Assign(
                                targets=[ast.Attribute(value=parent, attr=part, ctx=ast.Store())],
                                value=loaded,
                            ),
                            node,
                        )
                    )
                    parent = loaded
                continue
            if alias.name in ("typing", "typing_extensions") and "." not in alias.name:
                self.typing_module_names.add(alias.asname or alias.name)
            ins = ast.Import(names=[alias])
            ast.copy_location(ins, alias)
            blk.append(ins)
            self.import_stmts.add(ins)
        return blk

    def visit_ImportFrom(self, node):
        blk = []
        for alias in node.names:
            if node.level == 0 and node.module in ("typing", "typing_extensions"):
                if alias.name == "overload":
                    self.typing_overload_names.add(alias.asname or alias.name)
                elif alias.name == "*":
                    self.typing_overload_names.add("overload")
            ins = ast.ImportFrom(module=node.module, names=[alias], level=node.level)
            ast.copy_location(ins, alias)
            blk.append(ins)
            self.import_stmts.add(ins)
        return blk

    def visit_Expr(self, node):
        blk, elt = self.split_expr(node.value)
        if self.not_temp(elt):
            _, tmp_s = self.tmp_gen()
            ins = ast.Assign(targets=[tmp_s], value=elt)
            ast.copy_location(ins, node)
            blk.append(ins)
        return blk

    def visit_Global(self, node):
        blk = []
        for name in node.names:
            ins = ast.Global(names=[name])
            ast.copy_location(ins, node)
            blk.append(ins)
        return blk

    def visit_Nonlocal(self, node):
        blk = []
        for name in node.names:
            ins = ast.Nonlocal(names=[name])
            ast.copy_location(ins, node)
            blk.append(ins)
        return blk

    def visit_Pass(self, node):
        return node

    def visit_Break(self, node):
        return node

    def visit_Continue(self, node):
        return node

    @staticmethod
    def _fix_locations_and_mark(root):
        ast_type = ast.AST
        name_type = ast.Name
        skip_types = _SKIP_LOCATION_AST_TYPES
        stack = [(root, 1, 0, 1, 0)]
        while stack:
            cur, lineno, col_offset, end_lineno, end_col_offset = stack.pop()
            if isinstance(cur, skip_types):
                continue
            attrs = cur._attributes
            if attrs:
                val = getattr(cur, "lineno", None)
                if val is None:
                    cur.lineno = lineno
                else:
                    lineno = val
                val = getattr(cur, "end_lineno", None)
                if val is None:
                    cur.end_lineno = end_lineno
                else:
                    end_lineno = val
                val = getattr(cur, "col_offset", None)
                if val is None:
                    cur.col_offset = col_offset
                else:
                    col_offset = val
                val = getattr(cur, "end_col_offset", None)
                if val is None:
                    cur.end_col_offset = end_col_offset
                else:
                    end_col_offset = val
            cur._kcfa_locs_fixed = True
            if type(cur) is name_type:
                continue
            for field in cur._fields:
                value = getattr(cur, field, None)
                if isinstance(value, ast_type):
                    if not isinstance(value, skip_types):
                        stack.append((value, lineno, col_offset, end_lineno, end_col_offset))
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, ast_type) and not isinstance(item, skip_types):
                            stack.append((item, lineno, col_offset, end_lineno, end_col_offset))

    def visit_Expression(self, node):
        self.reset()
        expr = ast.Expression(body=self.visit_Expr(node.body))
        ast.copy_location(expr, node)
        self._fix_locations_and_mark(expr)
        return expr

    def visit_Module(self, node):
        self.reset()
        self.orig_stmts = node.body
        for statement in node.body:
            if isinstance(statement, ast.ImportFrom) and statement.module in {
                "typing",
                "typing_extensions",
            }:
                for alias in statement.names:
                    if alias.name == "TYPE_CHECKING":
                        self.type_checking_names.add(alias.asname or alias.name)
                    if alias.name in self._TYPING_ONLY_BASES:
                        self.typing_base_names.add(alias.asname or alias.name)
                    if alias.name == "NamedTuple":
                        self.typing_namedtuple_names.add(alias.asname or alias.name)
                    if alias.name == "TypedDict":
                        self.typing_typeddict_names.add(alias.asname or alias.name)
                    if alias.name == "Protocol":
                        self.typing_protocol_names.add(alias.asname or alias.name)
            elif isinstance(statement, ast.Import):
                for alias in statement.names:
                    if alias.name in {"typing", "typing_extensions"}:
                        self.typing_module_names.add(alias.asname or alias.name)
        stmts = self.visit_stmt_list(node.body)
        const_stmts = [
            ast.Assign(targets=[ast.Name(id=n, ctx=ast.Store())], value=ast.Constant(value=v))
            for n, v in self.const_colle.dump()
        ]
        stmts = const_stmts + stmts
        mod = ast.Module(body=stmts, type_ignores=node.type_ignores)
        ast.copy_location(mod, node)
        self._fix_locations_and_mark(mod)
        return mod

    def visit_Interactive(self, node):
        self.reset()
        inter = ast.Interactive(body=self.visit_stmt_list(node.body))
        ast.copy_location(inter, node)
        self._fix_locations_and_mark(inter)
        return inter
