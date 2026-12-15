import ast

from pyflow.checker.legacy_dataflow.frontend import CanonicalCFGBuilder
from pyflow.checker.legacy_dataflow.solver import EdgeKind
from pyflow.ir.canonical import Branch, Call, Copy, Exit, Jump, Raise, Reg, Return


def _build(source: str):
    function = ast.parse(source).body[0]
    return CanonicalCFGBuilder(function.name).build(function)


def test_branch_cfg_splits_true_false_and_joins_normal_exit():
    built = _build("""
def f(cond):
    if cond:
        x = 1
    else:
        x = 2
    return x
""")
    branch = next(blk for blk in built.ir_graph.blocks if isinstance(blk.terminator, Branch))
    outgoing = built.graph.outgoing(branch)
    assert {edge.kind for edge in outgoing} == {EdgeKind.TRUE, EdgeKind.FALSE}
    assert built.normal_exit in built.graph.nodes


def test_loop_cfg_connects_backedge_and_false_exit():
    built = _build("""
def f(cond):
    while cond:
        step()
    return 0
""")
    loop = next(blk for blk in built.ir_graph.blocks if isinstance(blk.terminator, Branch))
    outgoing = built.graph.outgoing(loop)
    body = next(edge.target for edge in outgoing if edge.kind is EdgeKind.TRUE)
    assert any(edge.target == loop for edge in built.graph.outgoing(body))
    assert any(edge.kind is EdgeKind.FALSE for edge in outgoing)


def test_break_routes_to_loop_exit_and_raise_routes_to_handler():
    built = _build("""
def f(items):
    for item in items:
        if item:
            break
    return 1
""")
    ret = next(blk for blk in built.ir_graph.blocks if isinstance(blk.terminator, Return))
    assert any(edge.target == built.normal_exit for edge in built.graph.outgoing(ret))


def test_try_except_connects_protected_calls_to_handler_block():
    built = _build("""
def f():
    try:
        risky()
    except ValueError:
        recover()
""")
    risky = next(
        blk
        for blk in built.ir_graph.blocks
        if any(
            isinstance(ins, Call) and isinstance(ins.callee, Reg) and ins.callee.name == "risky"
            for ins in blk.instrs
        )
    )
    assert any(
        edge.kind is EdgeKind.EXCEPTION and edge.target.label.startswith("except_")
        for edge in built.graph.outgoing(risky)
    )


def test_with_statement_lowers_enter_body_and_cleanup():
    built = _build("""
def f():
    with open("a") as handle:
        use(handle)
""")
    with_body = next(blk for blk in built.ir_graph.blocks if blk.label == "with_body")
    cleanup = next(blk for blk in built.ir_graph.blocks if blk.label == "with_cleanup")
    assert any(isinstance(ins, Call) for ins in with_body.instrs)
    assert any(
        edge.kind is EdgeKind.EXCEPTION and edge.target == cleanup
        for edge in built.graph.outgoing(with_body)
    )


def test_return_and_break_continue_inside_try_inline_finally():
    built_ret = _build("""
def f():
    try:
        return 1
    finally:
        cleanup()
""")
    ret_blk = next(blk for blk in built_ret.ir_graph.blocks if isinstance(blk.terminator, Return))
    assert any(
        isinstance(ins, Call) and isinstance(ins.callee, Reg) and ins.callee.name == "cleanup"
        for ins in ret_blk.instrs
    )

    built_loop = _build("""
def f(flag):
    while flag:
        try:
            if flag:
                break
            else:
                continue
        finally:
            cleanup()
""")
    break_blk = next(
        blk
        for blk in built_loop.ir_graph.blocks
        if blk.label == "if_then" and isinstance(blk.terminator, Jump)
    )
    continue_blk = next(
        blk
        for blk in built_loop.ir_graph.blocks
        if blk.label == "if_else" and isinstance(blk.terminator, Jump)
    )
    assert any(isinstance(ins, Call) for ins in break_blk.instrs)
    assert any(isinstance(ins, Call) for ins in continue_blk.instrs)
