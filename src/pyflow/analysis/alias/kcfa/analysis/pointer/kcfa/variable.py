"""Program variables for pointer analysis.

This module defines the representation of program variables in the k-CFA pointer analysis.
Variables are context-sensitive and scoped.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Optional

from pyflow.analysis.alias.kcfa.ir.ir_statements import IRScope

if TYPE_CHECKING:
    from .context import AbstractContext
    from .object import AbstractObject
    from .heap_model import Field

__all__ = ["VariableKind", "Variable", "FieldAccess"]


class VariableKind(Enum):
    """Kinds of variables in Python programs."""

    LOCAL = "local"
    PARAMETER = "parameter"
    GLOBAL = "global"
    NONLOCAL = "nonlocal"
    CELL = "cell"
    TEMPORARY = "temporary"


@dataclass(frozen=True, eq=False)
class Variable:
    """Program variable with scope and context.

    A variable represents a program location that holds references to objects.
    Variables are context-qualified to enable context-sensitive analysis.

    Attributes:
        name: Variable name (unqualified)
        scope: Enclosing scope
        context: Analysis context
        kind: Variable kind (local, parameter, etc.)
    """

    name: str
    kind: VariableKind = VariableKind.LOCAL
    ssa_version: Optional[int] = None
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        assert isinstance(
            self.name, str
        ), f"Variable name must be a string, but got {type(self.name)}"
        assert isinstance(
            self.kind, VariableKind
        ), f"Variable kind must be a VariableKind, but got {type(self.kind)}"
        assert self.ssa_version is None or isinstance(
            self.ssa_version, int
        ), f"ssa_version must be an int or None, but got {type(self.ssa_version)}"
        object.__setattr__(self, "_cached_hash", hash((self.name, self.kind, self.ssa_version)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not Variable:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return (
            self.name == other.name
            and self.kind == other.kind
            and self.ssa_version == other.ssa_version
        )

    def __str__(self) -> str:
        """String representation: [kind]name or [kind]name#ssa"""
        assert self.name is not None, "Variable name is required"
        if self.ssa_version is None:
            return f"[{self.kind.value}]{self.name}"
        return f"[{self.kind.value}]{self.name}#{self.ssa_version}"

    @property
    def is_temporary(self) -> bool:
        """Check if this is a temporary variable."""
        return self.kind == VariableKind.TEMPORARY

    @property
    def is_global(self) -> bool:
        """Check if this is a global variable."""
        return self.kind == VariableKind.GLOBAL

    @property
    def is_local(self) -> bool:
        """Check if this is a local variable."""
        return self.kind == VariableKind.LOCAL

    @property
    def is_cell(self) -> bool:
        return self.kind == VariableKind.CELL

    @property
    def is_nonlocal(self) -> bool:
        return self.kind == VariableKind.NONLOCAL


@dataclass(frozen=True, eq=False)
class FieldAccess:
    """Field access for variables.

    Attributes:
        variable: Variable fbeing accessed
        field: Field being accessed
    """

    obj: "AbstractObject"
    field: "Field"
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_cached_hash", hash((self.obj, self.field)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not FieldAccess:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.field == other.field and self.obj == other.obj

    def __str__(self) -> str:
        return f"{self.obj}{self.field}"


class VariableFactory:
    """Helper for creating variables from IR information.

    This factory maintains consistent variable creation across the analysis.
    It is stateless and simply provides a convenient interface for Variable creation.
    """

    def __init__(self):
        """Initialize variable factory.

        The factory is stateless - no initialization needed.
        """
        pass

    def make_variable(
        self,
        name: str,
        kind: VariableKind = VariableKind.LOCAL,
        ssa_version: Optional[int] = None,
    ) -> Variable:
        """Create variable with given attributes."""
        return Variable(name=name, kind=kind, ssa_version=ssa_version)

    def make_field_access(self, obj: "AbstractObject", field: "Field") -> FieldAccess:
        """Create field access for variable.

        Args:
            obj: Object being accessed
            field: Field being accessed

        Returns:
            Created field access
        """
        return FieldAccess(obj=obj, field=field)
