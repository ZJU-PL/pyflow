"""Current IRTranslator coverage for container field population."""

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.config import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CopyConstraint,
    StoreConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import FieldKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator import IRTranslator
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import AllocKind
from pyflow.analysis.alias.kcfa.ir.canonical import (
    AllocDict,
    AllocSequence,
    BasicBlock,
    ConstOperand,
    ContainerKind,
    Copy,
    Exit,
    IRScopeGraph,
    Reg,
    ScopeLexicalInfo,
)
from pyflow.analysis.alias.kcfa.ir.source_span import SourceSpan


def _named_scope():
    span = SourceSpan(
        filename="test.py",
        lineno=1,
        col_offset=0,
        end_lineno=1,
        end_col_offset=0,
        qualname="test_module",
    )
    return IRScopeGraph(
        lexical=ScopeLexicalInfo(
            qualname="test_module",
            name="test_module",
            kind="module",
            span=span,
        ),
        blocks=(BasicBlock(block_id=0, label="entry", terminator=Exit(span=span)),),
    )


def _translate_instruction(instr):
    translator = IRTranslator(Config(index_sensitive=True))
    scope = _named_scope()
    translator._current_scope = scope
    translator._current_graph = scope
    return translator._process_instr(instr)


def _alloc_kinds(constraints):
    return [c.alloc_site.kind for c in constraints if isinstance(c, AllocConstraint)]


def _store_sources(constraints):
    return [c.source.name for c in constraints if isinstance(c, StoreConstraint)]


def _store_fields(constraints):
    return [c.field for c in constraints if isinstance(c, StoreConstraint)]


def test_list_elements_populate_generic_and_index_fields():
    instr = AllocSequence(
        target=Reg("tmp"),
        kind=ContainerKind.LIST,
        elements=((Reg("x"), False), (Reg("y"), False), (Reg("z"), False)),
    )
    constraints = _translate_instruction(instr)

    assert _alloc_kinds(constraints) == [AllocKind.LIST]
    assert _store_sources(constraints).count("x") == 2
    assert _store_sources(constraints).count("y") == 2
    assert _store_sources(constraints).count("z") == 2
    assert any(field.kind == FieldKind.ELEMENT for field in _store_fields(constraints))
    assert any(
        field.kind == FieldKind.KEY and field.name == "0" for field in _store_fields(constraints)
    )


def test_name_assignment_generates_copy_constraint():
    instr = Copy(target=Reg("dst"), src=Reg("src"))
    constraints = _translate_instruction(instr)

    assert constraints == [
        CopyConstraint(
            source=constraints[0].source,
            target=constraints[0].target,
            site=instr,
        )
    ]
    assert constraints[0].source.name == "src"
    assert constraints[0].target.name == "dst"


def test_dict_values_populate_key_and_generic_fields():
    instr = AllocDict(
        target=Reg("tmp"),
        entries=(
            (ConstOperand("a"), Reg("x")),
            (ConstOperand("b"), Reg("y")),
        ),
    )
    constraints = _translate_instruction(instr)

    kinds = _alloc_kinds(constraints)
    assert kinds[0] == AllocKind.DICT
    assert kinds.count(AllocKind.DICT) == 1
    # Dict keys are additionally materialised as constant objects so that
    # ``keys()``/``items()`` can enumerate them.
    assert set(kinds) <= {AllocKind.DICT, AllocKind.CONSTANT}
    assert _store_sources(constraints).count("x") == 2
    assert _store_sources(constraints).count("y") == 2
    assert any(
        field.kind == FieldKind.KEY and field.name == "a" for field in _store_fields(constraints)
    )
    assert any(field.kind == FieldKind.ELEMENT for field in _store_fields(constraints))


def test_tuple_elements_populate_generic_and_index_fields():
    instr = AllocSequence(
        target=Reg("tmp"),
        kind=ContainerKind.TUPLE,
        elements=((Reg("a"), False), (Reg("b"), False), (Reg("c"), False)),
    )
    constraints = _translate_instruction(instr)

    assert _alloc_kinds(constraints) == [AllocKind.TUPLE]
    assert _store_sources(constraints).count("a") == 2
    assert _store_sources(constraints).count("b") == 2
    assert _store_sources(constraints).count("c") == 2
    assert any(
        field.kind == FieldKind.KEY and field.name == "2" for field in _store_fields(constraints)
    )


def test_set_elements_populate_generic_element_fields():
    instr = AllocSequence(
        target=Reg("tmp"),
        kind=ContainerKind.SET,
        elements=((Reg("x"), False), (Reg("y"), False)),
    )
    constraints = _translate_instruction(instr)

    assert _alloc_kinds(constraints) == [AllocKind.SET]
    assert _store_sources(constraints) == ["x", "y"]
    assert all(field.kind == FieldKind.ELEMENT for field in _store_fields(constraints))
