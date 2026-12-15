"""Heap model and field abstraction for pointer analysis.

This module defines the abstraction of heap storage including field keys
for attribute access, container elements, and dictionary values.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Dict, Tuple, Set, TYPE_CHECKING

from .variable import VariableKind

if TYPE_CHECKING:
    from .object import AbstractObject, FunctionObject
    from .variable import Variable, FieldAccess
    from .context import AbstractContext, Ctx, Scope, AllocSite

__all__ = [
    "FieldKind",
    "Field",
    "attr",
    "elem",
    "elem_only",
    "key",
    "value",
    "unknown",
    "HeapModel",
]


class FieldKind(Enum):
    """Kinds of heap fields."""

    ATTRIBUTE = "attr"
    ELEMENT = "elem"
    #: Values that were added without a statically known key/position
    #: (append, extend, update, starred unpacking, ...).  Literal containers
    #: keep this cell empty so constant-index reads can stay precise.
    ELEMENT_ONLY = "elem_only"
    VALUE = "value"
    UNKNOWN = "unknown"
    POSITION = "position"
    KEY = "key"
    DICT_KEYS = "dict_keys"


@dataclass(frozen=True, eq=False)
class Field:
    """Heap field key for object field access.

    Fields abstract over different kinds of object field access:
    - ATTRIBUTE: Named attribute access (obj.name)
    - ELEMENT: Container element access (list/set/tuple elements)
    - VALUE: Dictionary value access (dict values, key-insensitive)
    - UNKNOWN: Dynamic/unknown attribute access

    Attributes:
        kind: Type of field access
        name: Field name for ATTRIBUTE kind, None otherwise
    """

    kind: FieldKind
    name: Optional[str] = None
    index: Optional[int] = None
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        """Validate field constraints."""
        kind = self.kind
        name = self.name
        index = self.index
        if kind == FieldKind.ATTRIBUTE and name is None:
            raise ValueError("ATTRIBUTE field must have name")
        if kind == FieldKind.KEY and name is None:
            raise ValueError("KEY field must have name")
        if kind == FieldKind.POSITION and index is None:
            raise ValueError("POSITION field must have index")
        if kind in (
            FieldKind.ELEMENT,
            FieldKind.ELEMENT_ONLY,
            FieldKind.VALUE,
            FieldKind.UNKNOWN,
        ):
            if name is not None or index is not None:
                raise ValueError(f"{kind.value} field should not have name or index")
        object.__setattr__(self, "_cached_hash", hash((kind, name, index)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not Field:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.kind == other.kind and self.name == other.name and self.index == other.index

    def __str__(self) -> str:
        """String representation for debugging."""
        if self.kind == FieldKind.ATTRIBUTE:
            return f".{self.name}"
        if self.kind == FieldKind.POSITION:
            return f"[{self.index}]"
        if self.kind == FieldKind.KEY:
            return f"['{self.name}']"
        return f".{self.kind.value}"


#: Name used for the attribute cell that holds writes whose attribute name
#: could not be determined statically (``setattr(obj, key, value)``).
DYNAMIC_ATTR_NAME = "<unknown>"

_ELEM_FIELD = Field(FieldKind.ELEMENT, None, None)
_ELEM_ONLY_FIELD = Field(FieldKind.ELEMENT_ONLY, None, None)
_VALUE_FIELD = Field(FieldKind.VALUE, None, None)
_UNKNOWN_FIELD = Field(FieldKind.UNKNOWN, None, None)
# Enumeration metadata must never collide with a legal dictionary key.
_DICT_KEYS_FIELD = Field(FieldKind.DICT_KEYS)
_DYNAMIC_ATTR_FIELD = Field(FieldKind.ATTRIBUTE, DYNAMIC_ATTR_NAME, None)

_ATTR_FIELD_CACHE: Dict[str, Field] = {DYNAMIC_ATTR_NAME: _DYNAMIC_ATTR_FIELD}
_KEY_FIELD_CACHE: Dict[str, Field] = {}
_MAX_FIELD_CACHE_SIZE = 65536

# Keep common tuple destructuring and short argument lists precise. Long
# sequences already have a live element summary; avoid a second cell per item.
SEQUENCE_POSITION_LIMIT = 32


def key(key_name: str) -> Field:
    """Create key field for specific key/index access. Used for dictionary and list/tuple elements.

    Used for dict["key"] where key is statically known constant.

    Args:
        key_name: Dictionary key as string

    Returns:
        Field for specific key access
    """
    if isinstance(key_name, complex) and not key_name.imag:
        key_name = key_name.real
    if isinstance(key_name, bool):
        # Python treats ``False``/``True`` as integer keys 0/1.
        key_name = str(int(key_name))
    elif isinstance(key_name, float) and key_name.is_integer():
        # Python mappings use the same entry for equal numeric keys.
        key_name = str(int(key_name))
    elif not isinstance(key_name, str):
        key_name = str(key_name)
    cached = _KEY_FIELD_CACHE.get(key_name)
    if cached is not None:
        return cached
    fld = Field(FieldKind.KEY, key_name, None)
    if len(_KEY_FIELD_CACHE) < _MAX_FIELD_CACHE_SIZE:
        _KEY_FIELD_CACHE[key_name] = fld
    return fld


def attr(name: str) -> Field:
    """Create attribute field key.

    Args:
        name: Attribute name

    Returns:
        Field for obj.name access

    Example:
        >>> attr("foo")
        Field(kind=FieldKind.ATTRIBUTE, name="foo")
    """
    cached = _ATTR_FIELD_CACHE.get(name)
    if cached is not None:
        return cached
    fld = Field(FieldKind.ATTRIBUTE, name, None)
    if len(_ATTR_FIELD_CACHE) < _MAX_FIELD_CACHE_SIZE:
        _ATTR_FIELD_CACHE[name] = fld
    return fld


def elem() -> Field:
    """Create element field key for containers.

    Used for dict/list/tuple/set elements where we abstract over all indices.

    Returns:
        Field for generic container element access

    Example:
        >>> elem()
        Field(kind=FieldKind.ELEMENT, name=None, index=None)
    """
    return _ELEM_FIELD


def elem_only() -> Field:
    """Return the cell for elements whose position is not statically known."""
    return _ELEM_ONLY_FIELD


def value() -> Field:
    """Create value field key for dictionaries.

    Used for dict values where we abstract over all keys.

    Returns:
        Field for generic dictionary value access

    Example:
        >>> value()
        Field(kind=FieldKind.VALUE, name=None, index=None)
    """
    return _VALUE_FIELD


def is_dunder_name(name: Optional[str]) -> bool:
    """Return True for protocol dunder names such as ``__setattr__``."""
    return bool(name) and len(name) > 4 and name.startswith("__") and name.endswith("__")


def dict_keys() -> Field:
    """Return the synthetic field enumerating a mapping's key objects."""
    return _DICT_KEYS_FIELD


def dynamic_attr() -> Field:
    """Return the shared field for dynamically-named attribute writes/reads."""
    return _DYNAMIC_ATTR_FIELD


def unknown() -> Field:
    """Create unknown field key for dynamic access.

    Used when attribute name cannot be determined statically.

    Returns:
        Field for unknown attribute access

    Example:
        >>> unknown()
        Field(kind=FieldKind.UNKNOWN, name=None)
    """
    return _UNKNOWN_FIELD


class HeapModel:
    """Heap model for pointer analysis.

    Maintains the heap and field accesses.
    """

    heap: "Dict[Tuple[Scope, AbstractContext], Dict[Tuple[str, VariableKind], Ctx[Variable]]]"
    prev_scope: "Dict[Scope, Scope]"
    objects: "Dict[Tuple[Scope, AbstractContext, AllocSite], AbstractObject]"
    cell_vars: "Dict[FunctionObject, Dict[str, Set[Ctx[Variable]]]]"
    global_vars: "Dict[FunctionObject, Dict[str, Set[Ctx[Variable]]]]"
    nonlocal_vars: "Dict[FunctionObject, Dict[str, Set[Ctx[Variable]]]]"

    def __init__(
        self,
        *,
        objects: Optional[Dict[Any, "AbstractObject"]] = None,
        cell_vars: Optional[Dict[Any, Any]] = None,
        global_vars: Optional[Dict[Any, Any]] = None,
        nonlocal_vars: Optional[Dict[Any, Any]] = None,
    ):
        self.heap = {}
        self.field_accesses = {}
        self.objects = objects if objects is not None else {}
        self.cell_vars = cell_vars if cell_vars is not None else {}
        self.global_vars = global_vars if global_vars is not None else {}
        self.nonlocal_vars = nonlocal_vars if nonlocal_vars is not None else {}

    @staticmethod
    def _reg_key(var_name: str, ssa_version: Optional[int] = None):
        return var_name if ssa_version is None else (var_name, ssa_version)

    def get_variable_direct(
        self,
        scope: "Scope",
        context: "AbstractContext",
        var_name: str,
        var_kind: VariableKind,
        ssa_version: Optional[int] = None,
    ) -> Optional["Ctx[Variable]"]:
        ctx_key = (scope.module,) if var_kind == VariableKind.GLOBAL else (context, scope)
        registers = self.heap.get(ctx_key)
        if registers is None:
            return None
        return registers.get(self._reg_key(var_name, ssa_version))

    def get_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable"
    ) -> Optional["Ctx[Variable]"]:
        ctx_key = (scope.module,) if var.kind == VariableKind.GLOBAL else (context, scope)

        registers = self.heap.get(ctx_key)
        if registers is None:
            return None
        return registers.get(self._reg_key(var.name, getattr(var, "ssa_version", None)))

    def set_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable", ctx_var: "Ctx[Variable]"
    ):
        ctx_key = self._get_var_key(scope, context, var)

        registers = self.heap.get(ctx_key, None)
        if registers is None:
            registers = {}
            self.heap[ctx_key] = registers
        registers[self._reg_key(var.name, getattr(var, "ssa_version", None))] = (
            ctx_var  # TODO whether use context or scope.context?
        )

    def _get_var_key(self, scope: "Scope", context: "AbstractContext", var: "Variable"):
        if var.kind == VariableKind.TEMPORARY:
            return (context, scope)

        if var.kind == VariableKind.GLOBAL:
            return (scope.module,)
        return (context, scope)

    def get_all_variables(self, scope: "Scope", context: "AbstractContext") -> Set["Ctx[Variable]"]:
        variables = set(self.heap.get((context, scope), {}).values())
        if scope is scope.module:
            variables.update(self.heap.get((scope.module,), {}).values())
        return variables

    def set_obj(
        self, scope: "Scope", context: "AbstractContext", c: "AllocSite", o: "AbstractObject"
    ):
        # print(f"New object: {o}")
        key = (scope, context, c.stmt, c.kind)
        self.objects[key] = o

    def get_obj(
        self, scope: "Scope", context: "AbstractContext", c: "AllocSite"
    ) -> Optional["AbstractObject"]:
        return self.objects.get((scope, context, c.stmt, c.kind), None)

    def get_cell_vars(self, obj: "FunctionObject") -> "Dict[str, Ctx[Variable]]":
        return self.cell_vars.get(obj, {})

    def get_global_vars(self, obj: "FunctionObject") -> "Dict[str, Ctx[Variable]]":
        return self.global_vars.get(obj, {})

    def get_nonlocal_vars(self, obj: "FunctionObject") -> "Dict[str, Ctx[Variable]]":
        return self.nonlocal_vars.get(obj, {})
