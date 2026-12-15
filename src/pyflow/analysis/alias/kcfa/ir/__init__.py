"""Scope descriptors and re-exported canonical IR primitives for k-CFA."""

from typing import Union

from pyflow.ir.canonical import IRInstr, IRScopeGraph

from .module import IRModule

IRScope = Union[IRModule, IRScopeGraph]

__all__ = ["IRInstr", "IRModule", "IRScope", "IRScopeGraph"]
