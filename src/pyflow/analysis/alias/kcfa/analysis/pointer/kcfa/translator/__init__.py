"""IR-to-constraint translation package for k-CFA pointer analysis."""

from .control_and_ops import BINOP_TABLE, REFLECTED_BINOP_TABLE, UNARYOP_TABLE
from .core import IRTranslator

__all__ = ["IRTranslator", "BINOP_TABLE", "REFLECTED_BINOP_TABLE", "UNARYOP_TABLE"]
