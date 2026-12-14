"""Tests for IR translator (IR to constraints).

IR translation is verified through solver integration tests.
These tests verify translator initialization only.
"""

import ast

import pytest
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CallConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.translator import IRTranslator
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa import Config
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import (
    Variable,
    VariableFactory,
    VariableKind,
)
from pyflow.analysis.alias.kcfa.ir.canonical import (
    BasicBlock,
    Exit,
    IRScopeGraph,
    Reg,
    ScopeLexicalInfo,
    StorageKind,
    UnaryOp,
    UnaryOpKind,
)


class TestIRTranslatorInitialization:
    """Tests for IRTranslator initialization."""

    def test_basic_initialization(self):
        """Test creating IR translator."""
        config = Config()
        translator = IRTranslator(config)

        assert translator.config == config
        assert translator._var_factory is not None
        assert isinstance(translator._var_factory, VariableFactory)

    def test_not_calls_truth_protocol_without_propagating_its_return(self):
        translator = IRTranslator(Config())
        graph = IRScopeGraph(
            lexical=ScopeLexicalInfo(qualname="test", name="test", kind="module"),
            blocks=(BasicBlock(block_id=0, terminator=Exit()),),
        )
        translator._current_scope = graph
        translator._current_graph = graph
        operand = Variable("operand", VariableKind.LOCAL)
        target = Variable("result", VariableKind.LOCAL)
        instr = UnaryOp(
            target=Reg("result", storage=StorageKind.GLOBAL_SLOT),
            op=UnaryOpKind.NOT,
            operand=Reg("operand", storage=StorageKind.GLOBAL_SLOT),
        )

        constraints = translator._translate_unary_op(operand, target, UnaryOpKind.NOT, instr)

        calls = [item for item in constraints if isinstance(item, CallConstraint)]
        assert len(calls) == 1
        assert calls[0].callee.name == "bool"
        assert all(item.target is None for item in calls)
        allocations = [item for item in constraints if isinstance(item, AllocConstraint)]
        assert len(allocations) == 2
        assert all(item.target == target for item in allocations)


# NOTE: IR translation is comprehensively tested via:
# - test_solver_core.py (constraint-level verification)
# - test_integration.py (end-to-end scenarios)
# - test_kcfa_basic_integration.py (manual verification)
#
# Testing individual IR statement translation would duplicate
# higher-level tests without adding value.
