"""Unit tests for the AST-free Canonical BasicBlock SSA IR (`ir.canonical`)."""

from __future__ import annotations

import ast
from dataclasses import asdict, replace
import pickle

import pytest

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    AssignConst,
    BasicBlock,
    BinaryOp,
    BinaryOpKind,
    Branch,
    Call,
    ClassMetadata,
    CompareOp,
    CompareOpKind,
    ConstOperand,
    ContainerKind,
    Copy,
    ExceptionEdge,
    Exit,
    FormatString,
    FormattedPart,
    FuncMetadata,
    GuardFact,
    IRScopeGraph,
    Jump,
    LoadAttr,
    MakeClass,
    MakeFunc,
    ParamSpec,
    Phi,
    Raise,
    Reg,
    Return,
    ScopeLexicalInfo,
    StorageKind,
    StoreAttr,
    assert_valid_scope_graph,
    verify_scope_graph,
)
from pyflow.ir.canonical.source_span import SourceSpan


@pytest.mark.parametrize(
    "literal",
    [
        AllocDict(Reg("d"), ((ConstOperand("k"), Reg("v")), (None, Reg("extras")))),
        AllocSequence(Reg("s"), ContainerKind.LIST, ((ConstOperand(1), False), (Reg("v"), True))),
    ],
)
def test_literal_hash_does_not_rescan_operands_or_change_serialization(literal, monkeypatch):
    original_hash = ConstOperand.__hash__
    visits = 0

    def counted_hash(operand):
        nonlocal visits
        visits += 1
        return original_hash(operand)

    monkeypatch.setattr(ConstOperand, "__hash__", counted_hash)
    serialized = pickle.dumps(literal)
    before = asdict(literal)
    lookup = {literal: "value"}
    first_visits = visits
    for _ in range(32):
        assert lookup[literal] == "value"
    assert visits == first_visits
    assert asdict(literal) == before
    assert pickle.dumps(literal) == serialized
    assert lookup[pickle.loads(serialized)] == "value"
    assert replace(literal, target=Reg("other")) not in lookup


def test_const_operand_preserves_bool_int_identity():
    c0 = ConstOperand(0)
    cf = ConstOperand(False)
    c1 = ConstOperand(1)
    ct = ConstOperand(True)

    assert c0 != cf
    assert c1 != ct
    assert len({c0, cf, c1, ct}) == 4
    assert str(cf) == "const(False)"


def test_valid_canonical_scope_graph_passes_verifier():
    span = SourceSpan(filename="mod.py", lineno=10, col_offset=4)
    x0 = Reg("x", version=0, storage=StorageKind.LOCAL_SSA)
    x1 = Reg("x", version=1, storage=StorageKind.LOCAL_SSA)
    x2 = Reg("x", version=2, storage=StorageKind.LOCAL_SSA)
    cond = Reg("$cond", version=0, storage=StorageKind.TEMPORARY)
    c_false = ConstOperand(False)
    exc_reg = Reg("$caught", version=0, storage=StorageKind.TEMPORARY)
    fmt_reg = Reg("$s", version=0, storage=StorageKind.TEMPORARY)

    b0 = BasicBlock(
        block_id=0,
        instrs=(
            AssignConst(target=x0, value=c_false, span=span),
            CompareOp(
                target=cond, op=CompareOpKind.IS_NOT, left=x0, right=ConstOperand(None), span=span
            ),
        ),
        terminator=Branch(
            cond=cond,
            true_target=1,
            false_target=2,
            true_guards=(GuardFact(var=x0, exclude_none=True),),
            span=span,
        ),
    )
    b1 = BasicBlock(
        block_id=1,
        instrs=(
            AllocSequence(target=x1, kind=ContainerKind.LIST, elements=((x0, False),), span=span),
            Call(
                target=fmt_reg,
                callee=Reg("str", storage=StorageKind.GLOBAL_SLOT),
                pos_args=((x1, False),),
                span=span,
            ),
        ),
        terminator=Jump(target=3, span=span),
    )
    b2 = BasicBlock(
        block_id=2,
        instrs=(
            FormatString(target=fmt_reg, parts=(FormattedPart(value=x0),), span=span),
            AssignConst(target=Reg("x_alt", version=0), value=ConstOperand("fallback"), span=span),
        ),
        terminator=Jump(target=3, span=span),
    )
    b3 = BasicBlock(
        block_id=3,
        instrs=(Phi(target=x2, incoming=((1, x1), (2, Reg("x_alt", version=0))), span=span),),
        terminator=Return(value=x2, span=span),
    )
    b4_handler = BasicBlock(
        block_id=4,
        instrs=(
            LoadAttr(
                target=exc_reg,
                base=Reg("$exc", storage=StorageKind.TEMPORARY),
                attr="args",
                span=span,
            ),
        ),
        terminator=Exit(span=span),
    )

    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(
            qualname="mod.fn",
            name="fn",
            kind="function",
            span=span,
            arg_names=frozenset({"arg"}),
            locals=frozenset({"x", "arg"}),
        ),
        blocks=(b0, b1, b2, b3, b4_handler),
        entry_block=0,
        exception_edges=(ExceptionEdge(protected_blocks=frozenset({1, 2}), handler_block=4),),
        func_meta=FuncMetadata(params=(ParamSpec("arg"),)),
    )

    assert_valid_scope_graph(graph)
    preds = graph.predecessors()
    assert preds[4] == {1, 2}
    assert preds[3] == {1, 2}
    assert isinstance(MakeFunc(Reg("f"), "mod.fn"), type(MakeFunc(Reg("f"), "mod.fn")))
    assert isinstance(MakeClass(Reg("C"), "mod.C"), type(MakeClass(Reg("C"), "mod.C")))


def test_verifier_rejects_embedded_ast_duplicate_ssa_def_and_bad_phi():
    bad_ast_graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="m", name="m", kind="module"),
        blocks=(
            BasicBlock(
                block_id=0,
                instrs=(
                    AssignConst(target=Reg("x", version=0), value=ConstOperand(ast.parse("1"))),
                ),
            ),
        ),
    )
    violations = verify_scope_graph(bad_ast_graph)
    assert any("ast.AST" in v for v in violations)

    dup_ssa_graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="m", name="m", kind="module"),
        blocks=(
            BasicBlock(
                block_id=0,
                instrs=(
                    AssignConst(target=Reg("x", version=0), value=ConstOperand(1)),
                    AssignConst(target=Reg("x", version=0), value=ConstOperand(2)),
                    Phi(target=Reg("y", version=0), incoming=((99, Reg("x", version=0)),)),
                ),
                terminator=Jump(target=404),
            ),
        ),
    )
    dup_violations = verify_scope_graph(dup_ssa_graph)
    assert any("duplicate SSA definition" in v for v in dup_violations)
    assert any("non-predecessor B99" in v for v in dup_violations)
    assert any("jumps to missing B404" in v for v in dup_violations)


def test_canonical_ir_integrates_with_alloc_site_and_call_site():
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import AllocConstraint
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import CallSite
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import AllocKind, AllocSite
    from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable

    span = SourceSpan(filename="app.py", lineno=14, col_offset=8)
    call_instr = Call(
        target=Reg("res", version=0),
        callee=Reg("fn", storage=StorageKind.GLOBAL_SLOT),
        span=span,
    )
    graph = IRScopeGraph(
        lexical=ScopeLexicalInfo(qualname="app.main", name="main", kind="function", span=span),
        blocks=(BasicBlock(block_id=0, instrs=(call_instr,), terminator=Exit(span=span)),),
    )

    alloc_site = AllocSite.from_ir_node(graph, AllocKind.FUNCTION)
    call_site = CallSite(call_instr, scope_name=graph.get_qualname())
    assert alloc_site.line == 14
    assert alloc_site.name == "main"
    assert call_site._location() == (14, 8)
    assert AllocConstraint(Variable("fn"), alloc_site).alloc_site == alloc_site
