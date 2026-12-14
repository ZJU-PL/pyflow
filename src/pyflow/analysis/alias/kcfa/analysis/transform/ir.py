from ast import *
import ast
from typing import List, Dict, Optional, Any, Union

from ..analysis import AnalysisConfig
from .transform import Transform
from pyflow.analysis.alias.kcfa.world import World
from pyflow.analysis.alias.kcfa.ir import *
from pyflow.analysis.alias.kcfa.ir.frame_slots import CAUGHT_EXCEPT_SENTINEL

__all__ = ["STAGE_NAME", "IR", "IRTransformer", "lower_ast_statements"]
STAGE_NAME = "ir"


def lower_ast_statements(
    scope_ir: IRScope,
    stmts: List[stmt],
    *,
    token: Optional[str] = None,
) -> List[IRStatement]:
    """Lower Python AST statements through ThreeAddress + IRTransformer in one canonical step."""
    from .three_address import ThreeAddressTransformer

    three_address = ThreeAddressTransformer()
    if token is not None:
        three_address.reset(
            v_tmpl=f"$dynamic_tmp_{token}_%d",
            fn_tmpl=f"$dynamic_func_{token}_%d",
            c_tmpl=f"$dynamic_const_{token}_%d",
        )
    lowered = three_address.visit_stmt_list(stmts)
    const_stmts = [
        ast.Assign(
            targets=[ast.Name(id=name, ctx=ast.Store())],
            value=ast.Constant(value=value),
        )
        for name, value in three_address.const_colle.dump()
    ]
    transformer = IRTransformer(scope_ir)
    transformer.process_stmts([*const_stmts, *lowered])
    return transformer.get_stmts()


class IR(Transform):
    transformer: "IRTransformer"

    def __init__(self, config: AnalysisConfig):
        super().__init__(config)

    def transform(self, module: IRModule):
        three_address_form = World().scope_manager.get_ir(module, "three address form")
        self.transformer = IRTransformer(module)
        self.transformer.process_stmts(three_address_form.body)
        ir = self.transformer.stmts
        World().scope_manager.set_ir(module, STAGE_NAME, ir)
        World().scope_manager.set_ir(module, "imports", self.transformer.get_imports())
        # self.results = imports


class LabelGenerator:
    next_idx: int

    def __init__(self):
        self.next_idx = 0

    def gen(self) -> Label:
        label = Label(self.next_idx)
        self.next_idx += 1
        return label


class IRTransformer(NodeVisitor):
    imports: List[IRImport]
    stmts: List[IRStatement]
    funcs: List[IRFunc]
    classes: List[IRClass]
    breaks_stack: List[List[Goto]]
    continues_stack: List[List[Goto]]
    next_idx: int
    scope: IRScope
    label_gen: LabelGenerator

    def __init__(self, scope: IRScope):
        self.scope = scope
        self.reset()

    def reset(self):
        self.breaks_stack = []
        self.continues_stack = []
        self.imports = []
        self.classes = []
        self.stmts = []
        self.funcs = []
        self.label_gen = LabelGenerator()
        self.tmp_idx = 0

    def _new_temporary(self, prefix: str) -> str:
        """Return a fresh ``$``-prefixed temporary for lowering helpers."""
        self.tmp_idx += 1
        return f"${prefix}_{self.tmp_idx}"

    def _emit_assign(self, target, value, location) -> None:
        """Emit ``target = value`` through the normal assignment dispatch."""
        assign = ast.Assign(targets=[target], value=value)
        ast.copy_location(assign, location)
        self.visit_Assign(assign)

    def visit_stmts(self, stmts: List[stmt]):
        for stmt in stmts:
            self.visit(stmt)

    def get_imports(self) -> List[IRImport]:
        return self.imports

    def get_stmts(self) -> List[IRStatement]:
        return self.stmts

    def postprocess(self):
        self.dedumplicate_nop()

    def dedumplicate_nop(self):
        stmts = self.stmts
        if len(stmts) <= 1:
            return
        kept = [
            stmt
            for idx, stmt in enumerate(stmts[:-1])
            if not (type(stmt) is IRPass and type(stmts[idx + 1]) is not Label)
        ]
        kept.append(stmts[-1])
        self.stmts = kept

    def process_stmts(self, stmts: List[stmt]):
        self.orig_stmts = stmts

        self.reset()
        self.visit_stmts(stmts)
        self.postprocess()

    def visit_FunctionDef(self, func_def: Union[FunctionDef, AsyncFunctionDef]):
        qualname = f"{self.scope.get_qualname()}.{func_def.name}"
        # Property accessors share the Python name (``v``), but their bodies
        # are distinct scopes.  Without a suffix the second definition
        # overwrote the first one in ``scope_ir``/``names2scope`` and the
        # getter ended up executing the setter body.
        for decorator in func_def.decorator_list:
            if isinstance(decorator, ast.Attribute) and decorator.attr in {
                "setter",
                "getter",
                "deleter",
            }:
                qualname = f"{qualname}.{decorator.attr}"
                break
        is_lambda = getattr(func_def, "_kcfa_is_lambda", False) or not func_def.name.isidentifier()
        func = IRFunc(
            qualname,
            func_def,
            is_method=isinstance(self.scope, IRClass) and not is_lambda,
        )
        trans = IRTransformer(func)
        trans.process_stmts(func_def.body)
        World().scope_manager.add_func(self.scope, func)
        World().scope_manager.set_ir(func, "ir", trans.get_stmts())
        # Import statements inside a function still resolve relative to the
        # module namespace and must be part of the module's import graph.
        self.imports.extend(trans.get_imports())
        self.stmts.append(func)

    def visit_ClassDef(self, cls_def: ClassDef):
        qualname = f"{self.scope.get_qualname()}.{cls_def.name}"
        cls = IRClass(qualname, cls_def)
        trans = IRTransformer(cls)
        trans.process_stmts(cls_def.body)
        World().scope_manager.add_class(self.scope, cls)
        World().scope_manager.set_ir(cls, "ir", trans.get_stmts())
        self.imports.extend(trans.get_imports())
        self.stmts.append(cls)

    def visit_AsyncFunctionDef(self, node: AsyncFunctionDef):
        self.visit_FunctionDef(node)

    def visit_Break(self, node: Break):
        assert len(self.breaks_stack) > 0
        stmt = Goto()
        self.breaks_stack[-1].append(stmt)
        self.stmts.append(stmt)

    def visit_Continue(self, node: Continue):
        assert len(self.continues_stack) > 0
        stmt = Goto()
        self.continues_stack[-1].append(stmt)
        self.stmts.append(stmt)

    def visit_Return(self, node: Return):
        stmt = IRReturn(node)
        self.stmts.append(stmt)

    def visit_Import(self, node: Import):
        stmt = IRImport(node)
        self.imports.append(stmt)
        self.stmts.append(stmt)

    def visit_ImportFrom(self, node: ImportFrom):
        stmt = IRImport(node)
        self.imports.append(stmt)
        self.stmts.append(stmt)

    def visit_Global(self, node: Global):
        for name in node.names:
            self.scope.add_global_var(name)

    def visit_Nonlocal(self, node: Nonlocal):
        for name in node.names:
            self.scope.add_nonlocal_var(name)

    def visit_While(self, node: While):
        self.breaks_stack.append([])
        self.continues_stack.append([])

        label_begin = self.label_gen.gen()
        self.stmts.append(label_begin)
        self.stmts.append(IRPass())
        cond_jmp = JumpIfFalse(test=node.test, stmt_ast=node)
        self.stmts.append(cond_jmp)
        self.visit_stmts(node.body)
        loop_breaks = self.breaks_stack.pop()
        loop_continues = self.continues_stack.pop()
        absolute_jmp = Goto()
        absolute_jmp.set_label(label_begin)
        self.stmts.append(absolute_jmp)

        if node.orelse is not None and len(node.orelse) > 0:
            label_orelse = self.label_gen.gen()
            self.stmts.append(label_orelse)
            self.stmts.append(IRPass())
            cond_jmp.set_label(label_orelse)
            self.visit_stmts(node.orelse)
            label_end = self.label_gen.gen()
            self.stmts.append(label_end)
            self.stmts.append(IRPass())
        else:
            label_end = self.label_gen.gen()
            self.stmts.append(label_end)
            self.stmts.append(IRPass())
            cond_jmp.set_label(label_end)

        for stmt in loop_breaks:
            stmt.set_label(label_end)
        for stmt in loop_continues:
            stmt.set_label(label_begin)

    def visit_If(self, node: If):
        end_jmps: list = []
        current: If | None = node
        tail_else: list = []
        while current is not None:
            cond_jmp = JumpIfFalse(test=current.test, stmt_ast=current)
            self.stmts.append(cond_jmp)
            self.visit_stmts(current.body)
            if current.orelse and isinstance(current.orelse[-1], If):
                true_end_jmp = Goto()
                self.stmts.append(true_end_jmp)
                end_jmps.append(true_end_jmp)
                label_else = self.label_gen.gen()
                self.stmts.append(label_else)
                self.stmts.append(IRPass())
                cond_jmp.set_label(label_else)
                if len(current.orelse) > 1:
                    self.visit_stmts(current.orelse[:-1])
                current = current.orelse[-1]
            elif current.orelse:
                true_end_jmp = Goto()
                self.stmts.append(true_end_jmp)
                end_jmps.append(true_end_jmp)
                label_else = self.label_gen.gen()
                self.stmts.append(label_else)
                self.stmts.append(IRPass())
                cond_jmp.set_label(label_else)
                tail_else = current.orelse
                current = None
            else:
                end_jmps.append(cond_jmp)
                current = None
        if tail_else:
            self.visit_stmts(tail_else)
        label_end = self.label_gen.gen()
        self.stmts.append(label_end)
        self.stmts.append(IRPass())
        for jmp in end_jmps:
            jmp.set_label(label_end)

    def visit_Raise(self, node: Raise):
        stmt = IRRaise(node)
        self.stmts.append(stmt)

    """
    try:
  exec()
except E1 as e:
  e1()
excpet E2 as e:
  e2()
else:
  els()
finally: 
  fin()


label_try:
  exec()
  goto else
label_catch:
   catch E1 from label_try to label_catch with label_E1
   catch E2 from label_try to label_catch with label_E2

label_E1:
  e = @exception

  e1()

  del e
  goto fin
label_E2:
  e = @exception

  e2()

  del e
  goto fin
label_else:
  els()
  goto fin

catch Exception from to label_try with label_catch with label_fin
label_fin:
   fin()

    """

    # TODO refine the handling of the exception expression, eg., try a.b.E: ...
    @classmethod
    def _extract_exception_types(cls, expr: Optional[ast.expr]) -> List[str]:
        if expr is None:
            return []
        if isinstance(expr, Name):
            return [expr.id]
        if isinstance(expr, Tuple):
            names: List[str] = []
            for elt in expr.elts:
                names.extend(cls._extract_exception_types(elt))
            return names
        if isinstance(expr, Starred):
            return cls._extract_exception_types(expr.value)
        if isinstance(expr, Attribute):
            return [expr.attr]
        return [ast.unparse(expr)]

    def visit_Try(self, node: Try):
        label_try = self.label_gen.gen()
        self.stmts.append(label_try)
        self.stmts.append(IRPass())
        self.visit_stmts(node.body)
        try_end = self.label_gen.gen()
        self.stmts.append(try_end)
        self.stmts.append(IRPass())
        try_goto = Goto()
        self.stmts.append(try_goto)
        goto_fin_list = [try_goto]
        label_catch = self.label_gen.gen()
        self.stmts.append(label_catch)
        self.stmts.append(IRPass())

        catch_idx = len(self.stmts)
        for expt in node.handlers:
            label_e = self.label_gen.gen()
            self.stmts.append(label_e)
            self.stmts.append(IRPass())
            if expt.name is not None:
                e_ass_stmt = Assign(
                    targets=[Name(id=expt.name, ctx=Store())],
                    value=Name(id="@caught_except", ctx=Load()),
                )
                copy_location(e_ass_stmt, expt)
                if getattr(expt, "_pyflow_trystar", False):
                    e_ass_stmt._pyflow_trystar = True
                e_ass = IRAssign(e_ass_stmt)
                self.stmts.append(e_ass)
            self.visit_stmts(expt.body)
            if expt.name is not None:
                e_del_stmt = Delete(targets=[Name(id=expt.name, ctx=Del())])
                copy_location(e_del_stmt, expt)
                e_del = IRDel(e_del_stmt)
                self.stmts.append(e_del)
            goto_fin = Goto()
            self.stmts.append(goto_fin)
            goto_fin_list.append(goto_fin)
            expt_types = self._extract_exception_types(expt.type)
            catch_stmt = IRCatchException(expt_types, label_try, try_end, label_e, expt)
            self.stmts.insert(catch_idx, catch_stmt)
            catch_idx += 1

        if len(node.orelse) > 0:
            label_else = self.label_gen.gen()
            self.stmts.append(label_else)
            self.stmts.append(IRPass())
            try_goto.set_label(label_else)
            goto_fin_list.remove(try_goto)
            self.visit_stmts(node.orelse)
            goto_fin = Goto()
            self.stmts.append(goto_fin)
            goto_fin_list.append(goto_fin)

        if len(node.finalbody) > 0:
            label_fin = self.label_gen.gen()
            catch_fin = IRCatchException(None, label_try, label_catch, label_fin)
            self.stmts.append(catch_fin)
            self.stmts.append(label_fin)
            for goto in goto_fin_list:
                goto.set_label(label_fin)
            self.visit_stmts(node.finalbody)
        else:
            label_fin = self.label_gen.gen()
            self.stmts.append(label_fin)
            self.stmts.append(IRPass())
            for goto in goto_fin_list:
                goto.set_label(label_fin)

    def visit_With(self, node: With):
        self._visit_with_items(node.items, node.body, node, "__enter__", "__exit__", is_async=False)

    def visit_AsyncWith(self, node: AsyncWith):
        self._visit_with_items(
            node.items, node.body, node, "__aenter__", "__aexit__", is_async=True
        )

    def _visit_with_items(
        self, items, body, node, enter_name: str, exit_name: str, is_async: bool = False
    ) -> None:
        """Lower ``with`` into explicit context-manager calls.

        Three-address lowering leaves ``with`` statements in place but hoists
        the context expression into a temporary name.  Without this handler the
        body is wrapped in ``IRAstStmt`` and silently ignored by the pointer
        analysis, so capabilities exercised inside a ``with`` block disappear.
        """
        if not items:
            self.visit_stmts(body)
            return
        item, rest = items[0], items[1:]
        context_expr = item.context_expr
        if not isinstance(context_expr, ast.Name):
            # Not lowered to three-address form: still analyse the body so its
            # capabilities are not lost wholesale.
            self._visit_with_items(rest, body, node, enter_name, exit_name, is_async=is_async)
            return

        manager = ast.Name(id=context_expr.id, ctx=ast.Load())
        method_var = self._new_temporary("with_method")
        self._emit_assign(
            ast.Name(id=method_var, ctx=ast.Store()),
            ast.Attribute(value=manager, attr=enter_name, ctx=ast.Load()),
            node,
        )
        enter_call_var = self._new_temporary("with_enter_call" if is_async else "with_enter")
        self._emit_assign(
            ast.Name(id=enter_call_var, ctx=ast.Store()),
            ast.Call(func=ast.Name(id=method_var, ctx=ast.Load()), args=[], keywords=[]),
            node,
        )
        if is_async:
            result_var = self._new_temporary("with_enter")
            self._emit_assign(
                ast.Name(id=result_var, ctx=ast.Store()),
                ast.Await(value=ast.Name(id=enter_call_var, ctx=ast.Load())),
                node,
            )
        else:
            result_var = enter_call_var
        if isinstance(item.optional_vars, ast.Name):
            self._emit_assign(
                item.optional_vars,
                ast.Name(id=result_var, ctx=ast.Load()),
                node,
            )

        with_exc_var = self._new_temporary("with_exc")
        self._emit_assign(
            ast.Name(id=with_exc_var, ctx=ast.Store()),
            ast.Constant(None),
            node,
        )
        label_try = self.label_gen.gen()
        self.stmts.append(label_try)
        self.stmts.append(IRPass())
        self._visit_with_items(rest, body, node, enter_name, exit_name, is_async=is_async)
        try_goto = Goto()
        self.stmts.append(try_goto)
        label_catch = self.label_gen.gen()
        cleanup_marker = ast.Pass()
        cleanup_marker._pyflow_with_cleanup = True
        catch_fin = IRCatchException(None, label_try, label_catch, label_catch, cleanup_marker)
        self.stmts.append(catch_fin)
        self.stmts.append(label_catch)
        self.stmts.append(IRPass())
        self._emit_assign(
            ast.Name(id=with_exc_var, ctx=ast.Store()),
            ast.Name(id=CAUGHT_EXCEPT_SENTINEL, ctx=Load()),
            node,
        )
        label_fin = self.label_gen.gen()
        self.stmts.append(label_fin)
        self.stmts.append(IRPass())
        try_goto.set_label(label_fin)

        exit_method_var = self._new_temporary("with_exit_method")
        self._emit_assign(
            ast.Name(id=exit_method_var, ctx=ast.Store()),
            ast.Attribute(
                value=ast.Name(id=context_expr.id, ctx=ast.Load()),
                attr=exit_name,
                ctx=ast.Load(),
            ),
            node,
        )
        none_var = self._new_temporary("with_none")
        self._emit_assign(
            ast.Name(id=none_var, ctx=ast.Store()),
            ast.Constant(None),
            node,
        )
        exit_call_var = self._new_temporary("with_exit_call" if is_async else "with_exit")
        self._emit_assign(
            ast.Name(id=exit_call_var, ctx=ast.Store()),
            ast.Call(
                func=ast.Name(id=exit_method_var, ctx=ast.Load()),
                args=[
                    ast.Name(id=none_var, ctx=ast.Load()),
                    ast.Name(id=with_exc_var, ctx=ast.Load()),
                    ast.Name(id=none_var, ctx=ast.Load()),
                ],
                keywords=[],
            ),
            node,
        )
        if is_async:
            self._emit_assign(
                ast.Name(id=self._new_temporary("with_exit"), ctx=ast.Store()),
                ast.Await(value=ast.Name(id=exit_call_var, ctx=ast.Load())),
                node,
            )

    def visit_Assign(self, stmt: Assign):
        if isinstance(stmt.value, (Yield, YieldFrom)):
            self.stmts.append(IRYield(stmt))
        elif isinstance(stmt.value, Await):
            self.stmts.append(IRAwait(stmt))
        elif isinstance(stmt.value, Call):
            self.stmts.append(IRCall(stmt))
        elif isinstance(stmt.targets[0], Subscript):
            self.stmts.append(IRStoreSubscr(stmt))
        elif isinstance(stmt.value, Subscript):
            self.stmts.append(IRLoadSubscr(stmt))
        elif isinstance(stmt.targets[0], Attribute):
            self.stmts.append(IRStoreAttr(stmt))
        elif isinstance(stmt.value, Attribute):
            self.stmts.append(IRLoadAttr(stmt))
        elif isinstance(stmt.value, Name):
            self.stmts.append(IRCopy(stmt))
        else:
            self.stmts.append(IRAssign(stmt))

    def visit_Expr(self, node: Expr):
        if isinstance(node.value, Await):
            self.stmts.append(IRAwait(node))
        elif isinstance(node.value, Call):
            self.stmts.append(IRCall(node))
        else:
            self.generic_visit(node)

    def visit_AnnAssign(self, node: AnnAssign):
        self.stmts.append(IRAnno(node))

    def visit_Delete(self, node: Delete):
        self.stmts.append(IRDel(node))

    def generic_visit(self, node):
        if isinstance(node, stmt):
            self.stmts.append(IRAstStmt(node))
        else:
            super().generic_visit(node)
