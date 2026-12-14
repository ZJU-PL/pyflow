from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import AllocConstraint
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AbstractObject,
    AllocKind,
    AllocSite,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable
from pyflow.analysis.alias.kcfa.ir.source_span import SourceSpan


def test_alloc_site_requires_ir_statement(ir_stmt_factory):
    stmt = ir_stmt_factory("x = object()")
    site = AllocSite(stmt, AllocKind.OBJECT)

    assert site.stmt is stmt
    assert site.kind is AllocKind.OBJECT
    assert str(site).endswith(f"@{AllocKind.OBJECT}")


def test_alloc_site_from_ir_node(ir_stmt_factory):
    stmt = ir_stmt_factory("items = []")

    assert AllocSite.from_ir_node(stmt, AllocKind.LIST) == AllocSite(stmt, AllocKind.LIST)


def test_alloc_site_name_is_derived_from_named_ir_nodes(module_ir):
    site = AllocSite(module_ir, AllocKind.MODULE)

    assert site.name == "test_module"


def test_abstract_object_identity_uses_context_and_alloc_site(simple_context, alloc_site_factory):
    site = alloc_site_factory(AllocKind.OBJECT)
    obj = AbstractObject(simple_context, site)

    assert obj.context == simple_context
    assert obj.alloc_site == site
    assert obj.kind is AllocKind.OBJECT
    assert obj.get_type() == site


def test_callable_kinds(simple_context, ir_stmt_factory):
    function = AbstractObject(
        simple_context, AllocSite(ir_stmt_factory("def f():\n    pass"), AllocKind.BUILTIN)
    )
    plain = AbstractObject(
        simple_context, AllocSite(ir_stmt_factory("x = object()"), AllocKind.OBJECT)
    )

    assert function.is_callable
    assert not plain.is_callable


def test_alloc_site_synthetic_and_constant_decoupled_from_ast(ir_stmt_factory):
    ir_node = ir_stmt_factory("x = 'hello'")
    c_zero = AllocSite.constant(0, token="same", site=ir_node)
    c_false = AllocSite.constant(False, token="same", site=ir_node)
    c_true = AllocSite.constant(True, token="same", site=ir_node)

    assert c_zero.has_constant_value and c_zero.constant_value == 0
    assert c_false.has_constant_value and c_false.constant_value is False
    assert c_zero != c_false
    assert c_false != c_true
    assert c_zero.line == ir_node.get_ast().lineno

    b_site = AllocSite.builtin(
        "iter", token="lit", span=SourceSpan(filename="mod.py", lineno=12, col_offset=4)
    )
    assert b_site.builtin_name == "iter"
    assert b_site.line == 12
    assert b_site.col == 4

    t_site = AllocSite.synthetic(
        AllocKind.TUPLE,
        "orig-bases",
        name="bases",
        literal_length=3,
        positions_complete=True,
    )
    assert t_site.name == "bases"
    assert t_site.literal_length == 3
    assert t_site.positions_complete is True
    assert AllocConstraint(Variable("v"), c_zero).alloc_site == c_zero
    assert AllocConstraint(Variable("b"), b_site).alloc_site == b_site
    assert AllocConstraint(Variable("t"), t_site).alloc_site == t_site
