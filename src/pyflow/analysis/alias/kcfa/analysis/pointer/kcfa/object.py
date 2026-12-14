"""Abstract objects and allocation sites for pointer analysis.

This module defines the representation of heap objects in the k-CFA pointer analysis.
Objects are context-sensitive and identified by their allocation site and context.
"""

from dataclasses import dataclass, field, fields
from enum import Enum
import ast
from typing import Any, Optional, Tuple, Union, Dict, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.canonical import IRInstr, IRScopeGraph
from pyflow.analysis.alias.kcfa.ir.source_span import SourceSpan

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.ir.ir_statements import *
    from .context import AbstractContext, Scope, Ctx
    from .variable import Variable
    from .type_ref import TypeRef

__all__ = [
    "AllocKind",
    "AllocSite",
    "AbstractObject",
    "FunctionObject",
    "ConstantObject",
    "ClassObject",
    "ModuleObject",
    "InstanceObject",
    "MethodObject",
    "BuiltinObject",
    "ListObject",
    "TupleObject",
    "DictObject",
    "SetObject",
    "BuiltinClassObject",
    "BuiltinInstanceObject",
    "BuiltinMethodObject",
    "BuiltinFunctionObject",
    "TypeNewObject",
    "DictViewObject",
    "SuperObject",
    "GeneratorObject",
    "CoroutineObject",
    "NativeObject",
    "NativeModuleObject",
    "MAX_NATIVE_ACCESS_PATH_DEPTH",
    "canonicalize_native_access_path",
    "SlotDescriptorObject",
    "ObjectFactory",
    "truncate_context",
    "summarize_object",
    "is_summary_object",
]


class AllocKind(Enum):
    """Types of allocations in Python programs."""

    OBJECT = "obj"
    LIST = "list"
    TUPLE = "tuple"
    DICT = "dict"
    SET = "set"
    BOOLEAN = "bool"
    INTEGER = "int"
    FLOAT = "float"
    STRING = "str"
    SLICE = "slice"
    FUNCTION = "func"
    METHOD = "method"
    CLASS = "class"
    INSTANCE = "instance"
    MODULE = "module"
    BOUND_METHOD = "method"
    BUILTIN = "builtin"
    CELL = "cell"
    CONSTANT = "constant"
    GENERATOR = "generator"
    COROUTINE = "coroutine"
    NATIVE = "native"
    UNKNOWN = "unknown"


_IR_STATEMENT_TYPE = None
_COMPARE_FIELDS_CACHE: Dict[type, Tuple[str, ...]] = {}
_NON_CTX_INIT_FIELDS_CACHE: Dict[type, Tuple[str, ...]] = {}
_TRUNCATED_CTX_CACHE: Dict[type, Any] = {}
_SUMMARY_CTX_CACHE: Dict[Any, Any] = {}
_CONTEXT_CLASSES = None
_NO_SITE_VALUE = object()


def _get_ir_statement_type():
    global _IR_STATEMENT_TYPE
    if _IR_STATEMENT_TYPE is None:
        from pyflow.analysis.alias.kcfa.ir.ir_statements import IRStatement

        _IR_STATEMENT_TYPE = IRStatement
    return _IR_STATEMENT_TYPE


def _get_compare_fields(cls: type) -> Tuple[str, ...]:
    cached = _COMPARE_FIELDS_CACHE.get(cls)
    if cached is not None:
        return cached
    names = tuple(item.name for item in fields(cls) if item.compare)
    _COMPARE_FIELDS_CACHE[cls] = names
    return names


def _get_context_classes():
    global _CONTEXT_CLASSES
    if _CONTEXT_CLASSES is None:
        from .context import (
            CallStringContext,
            HybridContext,
            ObjectContext,
            ParamContext,
            ReceiverContext,
            SummaryContext,
            TypeContext,
        )

        _CONTEXT_CLASSES = (
            SummaryContext,
            CallStringContext,
            ObjectContext,
            TypeContext,
            ReceiverContext,
            ParamContext,
            HybridContext,
        )
    return _CONTEXT_CLASSES


@dataclass(frozen=True, eq=False)
class AllocSite:
    """Allocation site with optional constant/builtin payload and source span."""

    stmt: Any
    kind: AllocKind
    value: Any = field(default=_NO_SITE_VALUE, repr=False)
    span: Optional[SourceSpan] = field(default=None, repr=False, compare=False)
    site_name: Optional[str] = field(default=None, repr=False, compare=False)
    literal_length: Optional[int] = field(default=None, repr=False, compare=False)
    positions_complete: Optional[bool] = field(default=None, repr=False, compare=False)
    literal_keys: Optional[Tuple[str, ...]] = field(default=None, repr=False, compare=False)
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        assert isinstance(
            self.kind, AllocKind
        ), f"kind must be an AllocKind, but got {type(self.kind)}"
        # User-defined scope objects typically bind to an IRStatement, while
        # synthetic/constant/builtin allocations may use lightweight tokens and
        # an explicit SourceSpan without synthesizing AST wrapper nodes.
        if self.span is None and self.stmt is not None and not isinstance(self.stmt, str):
            object.__setattr__(self, "span", SourceSpan.from_node(self.stmt))
        if self.value is _NO_SITE_VALUE:
            site_hash = hash((self.stmt, self.kind))
        else:
            site_hash = hash((self.stmt, self.kind, type(self.value), self.value))
        object.__setattr__(self, "_cached_hash", site_hash)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not AllocSite:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        if self.kind != other.kind or self.stmt != other.stmt:
            return False
        if self.value is _NO_SITE_VALUE or other.value is _NO_SITE_VALUE:
            return self.value is other.value
        return type(self.value) is type(other.value) and self.value == other.value

    def __str__(self) -> str:
        """String representation for debugging and display."""
        return f"{self.stmt}@{self.kind}"

    @property
    def resolved_span(self) -> SourceSpan:
        if self.span is not None:
            return self.span
        return SourceSpan.from_node(self.stmt)

    @property
    def line(self) -> int:
        return self.resolved_span.lineno

    @property
    def col(self) -> int:
        return self.resolved_span.col_offset

    @property
    def name(self) -> Optional[str]:
        if self.site_name is not None:
            return self.site_name
        return getattr(self.stmt, "name", None)

    @property
    def has_constant_value(self) -> bool:
        if self.kind is not AllocKind.CONSTANT:
            return False
        if self.value is not _NO_SITE_VALUE:
            return True
        get_rval = getattr(self.stmt, "get_rval", None)
        return callable(get_rval) and isinstance(get_rval(), ast.Constant)

    @property
    def constant_value(self) -> Any:
        if self.value is not _NO_SITE_VALUE:
            return self.value
        get_rval = getattr(self.stmt, "get_rval", None)
        rval = get_rval() if callable(get_rval) else None
        if isinstance(rval, ast.Constant):
            return rval.value
        raise TypeError(f"AllocSite has no constant value: {self!r}")

    @property
    def builtin_name(self) -> Optional[str]:
        if self.value is not _NO_SITE_VALUE and isinstance(self.value, str):
            return self.value
        if isinstance(self.stmt, str):
            return self.stmt
        get_rval = getattr(self.stmt, "get_rval", None)
        rval = get_rval() if callable(get_rval) else None
        return getattr(rval, "id", None)

    @classmethod
    def constant(
        cls,
        value: Any,
        *,
        token: Any = None,
        site: Any = None,
        span: Optional[SourceSpan] = None,
    ) -> "AllocSite":
        """Create a constant allocation site without constructing a fake AST statement."""
        resolved_span = (
            span if span is not None else (SourceSpan.from_node(site) if site is not None else None)
        )
        label = f"<const:{value!r}:{token}>" if token is not None else f"<const:{value!r}>"
        return cls(stmt=label, kind=AllocKind.CONSTANT, value=value, span=resolved_span)

    @classmethod
    def builtin(
        cls,
        name: str,
        *,
        token: Any = None,
        site: Any = None,
        span: Optional[SourceSpan] = None,
    ) -> "AllocSite":
        """Create a builtin allocation site without constructing a fake AST statement."""
        resolved_span = (
            span if span is not None else (SourceSpan.from_node(site) if site is not None else None)
        )
        label = f"<builtin:{name}:{token}>" if token is not None else f"<builtin:{name}>"
        return cls(
            stmt=label,
            kind=AllocKind.BUILTIN,
            value=name,
            span=resolved_span,
            site_name=name,
        )

    @classmethod
    def synthetic(
        cls,
        kind: AllocKind,
        token: Any,
        *,
        name: Optional[str] = None,
        site: Any = None,
        span: Optional[SourceSpan] = None,
        value: Any = _NO_SITE_VALUE,
        literal_length: Optional[int] = None,
        positions_complete: Optional[bool] = None,
        literal_keys: Optional[Tuple[str, ...]] = None,
    ) -> "AllocSite":
        """Create a non-AST allocation site backed by a stable token and optional SourceSpan."""
        resolved_span = (
            span if span is not None else (SourceSpan.from_node(site) if site is not None else None)
        )
        return cls(
            stmt=f"<synthetic:{kind.value}:{token}>",
            kind=kind,
            value=value,
            span=resolved_span,
            site_name=name,
            literal_length=literal_length,
            positions_complete=positions_complete,
            literal_keys=literal_keys,
        )

    @staticmethod
    def from_ir_node(
        stmt: Any,
        kind: AllocKind,
        *,
        literal_length: Optional[int] = None,
        positions_complete: Optional[bool] = None,
        literal_keys: Optional[Tuple[str, ...]] = None,
    ) -> "AllocSite":
        """Create an allocation site from an IR node, ``IRInstr``, ``IRScopeGraph``, or ``SourceSpan``."""
        assert isinstance(kind, AllocKind), f"kind must be an AllocKind, but got {type(kind)}"
        ir_statement_type = _get_ir_statement_type()
        if not isinstance(stmt, (ir_statement_type, IRInstr, IRScopeGraph, SourceSpan, str)):
            raise AssertionError(
                "stmt must be an IRStatement, IRInstr, IRScopeGraph, SourceSpan, or str, "
                f"but got {type(stmt)}"
            )
        return AllocSite(
            stmt,
            kind,
            span=SourceSpan.from_node(stmt),
            literal_length=literal_length,
            positions_complete=positions_complete,
            literal_keys=literal_keys,
        )


@dataclass(frozen=True, eq=False)
class AbstractObject:
    """Abstract heap object with context sensitivity.

    An abstract object represents a set of concrete runtime objects that share
    the same allocation site and context. The context enables context-sensitive
    analysis by distinguishing objects allocated at the same site in different
    calling contexts.

    Attributes:
        scope: container scope
        context: Analysis context (dynamic identity)
        alloc_site: Allocation site (static identity)
    """

    context: "AbstractContext"
    alloc_site: AllocSite
    _cached_hash: int = field(init=False, repr=False, compare=False)
    _cached_identity: Tuple[Any, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Include subclass identity (receiver, defining scope, class, etc.).
        # Rehashing that immutable tree at every PFG/dependency lookup is
        # particularly costly for nested bound methods and suspended objects.
        cls = type(self)
        compare_fields = _COMPARE_FIELDS_CACHE.get(cls)
        if compare_fields is None:
            compare_fields = _get_compare_fields(cls)
        identity = tuple(getattr(self, name) for name in compare_fields)
        object.__setattr__(self, "_cached_identity", identity)
        object.__setattr__(self, "_cached_hash", hash(identity))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not type(self):
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self._cached_identity == other._cached_identity

    def __str__(self) -> str:
        """String representation showing site and context."""
        return f"{self.alloc_site}@{self.context}"

    @property
    def kind(self) -> AllocKind:
        """Get allocation kind from site."""
        return self.alloc_site.kind

    @property
    def is_callable(self) -> bool:
        """Check if object is callable (function, class, bound method)."""
        return self.kind in (
            AllocKind.FUNCTION,
            AllocKind.CLASS,
            AllocKind.BOUND_METHOD,
            AllocKind.BUILTIN,
            AllocKind.NATIVE,
        )

    def get_type(self) -> "AbstractObject":
        """Get the type of the object."""
        return self.alloc_site


@dataclass(frozen=True, eq=False)
class FunctionObject(AbstractObject):
    """Function object with context sensitivity."""

    __hash__ = AbstractObject.__hash__

    container_scope: "Scope"
    ir: "IRFunc"

    def __str__(self) -> str:
        qualname = self.ir.get_qualname() if hasattr(self.ir, "get_qualname") else ""
        if qualname:
            return f"{self.alloc_site} [{qualname}]@{self.context}"
        return super().__str__()


@dataclass(frozen=True, eq=False)
class MethodObject(FunctionObject):
    """Function object bound to a defining class and optional receiver."""

    __hash__ = AbstractObject.__hash__

    class_obj: "ClassObject"
    instance_obj: Optional["InstanceObject"]
    defining_class: Optional["ClassObject"] = None

    def __str__(self) -> str:
        qualname = self.ir.get_qualname() if hasattr(self.ir, "get_qualname") else ""
        cls_ir = getattr(self.class_obj, "ir", None)
        cls_qualname = cls_ir.get_qualname() if hasattr(cls_ir, "get_qualname") else ""
        if cls_qualname and qualname and not qualname.startswith(f"{cls_qualname}."):
            label = f"{qualname} on {cls_qualname}"
        else:
            label = qualname or cls_qualname
        if label:
            return f"{self.alloc_site} [{label}]@{self.context}"
        return super().__str__()

    def deliver_into(self, inst: "InstanceObject") -> "MethodObject":
        return MethodObject(
            self.context,
            self.alloc_site,
            self.container_scope,
            self.ir,
            self.class_obj,
            inst,
            self.defining_class or self.class_obj,
        )

    def inherit_into(self, cls_obj: "ClassObject") -> "MethodObject":
        return MethodObject(
            self.context,
            self.alloc_site,
            self.container_scope,
            self.ir,
            cls_obj,
            None,
            self.defining_class or self.class_obj,
        )


# TODO Add some types of objects


@dataclass(frozen=True, eq=False)
class ClassObject(AbstractObject):
    """Abstract user-defined class and its lowered class body."""

    __hash__ = AbstractObject.__hash__

    container_scope: "Scope"
    ir: "IRClass"
    base_variables: Tuple["Variable", ...] = ()
    metaclass_variables: Tuple["Variable", ...] = ()
    class_keyword_variables: Tuple[Tuple[Optional[str], "Variable"], ...] = ()
    effective_base_variables: Tuple["Variable", ...] = ()


@dataclass(frozen=True, eq=False)
class ModuleObject(AbstractObject):
    """Abstract imported or entry module."""

    __hash__ = AbstractObject.__hash__

    ir: "IRModule"


#: Maximum access-path depth retained for an unresolved native object.
#: External method chains such as ``x = x.update(y)`` inside a loop otherwise
#: create a fresh ``NativeObject`` on every join (``a.update.<return>.update...``)
#: and the solver never reaches a fixed point.  Collapsing beyond this depth is
#: conservative: all deeper native values are represented by one object.
MAX_NATIVE_ACCESS_PATH_DEPTH = 10

#: How many attribute segments to retain after the last method-call boundary.
#: Attribute-only chains branch combinatorially; method chains (which carry the
#: capability paths users query) are preserved.
MAX_NATIVE_TRAILING_ATTRIBUTES = 4

#: How many method-call boundaries to retain.  Recursive native call chains
#: grow one ``<return>`` per loop iteration; capability paths are short.
MAX_NATIVE_CALL_SEGMENTS = 2

_DEEP_NATIVE_SEGMENT = "<deep>"


def canonicalize_native_access_path(path: str) -> str:
    """Bound unresolved-native access paths so the solver can converge.

    Keeping a long prefix of a varying attribute path yields one object per
    distinct prefix, which is exponential in the number of branches
    (``x.a0.a1`` vs ``x.a1.a0`` ...).  Preserve the method-call chain (every
    segment through the last ``<return>``) plus a couple of trailing
    attributes, and summarize attribute-only tails.  This keeps capability
    paths such as ``httpx.AsyncClient.<return>.get`` intact while bounding the
    number of abstract native objects.
    """
    segments = path.split(".")
    if _DEEP_NATIVE_SEGMENT in segments:
        # Everything after the summary marker is already subsumed; this also
        # makes repeated canonicalization idempotent.
        return ".".join(segments[: segments.index(_DEEP_NATIVE_SEGMENT) + 1])
    collapsed_segments: list[str] = []
    for seg in segments:
        if seg == "*" and collapsed_segments and collapsed_segments[-1] == "*":
            continue
        collapsed_segments.append(seg)
    segments = collapsed_segments
    return_indices = [index for index, segment in enumerate(segments) if segment == "<return>"]
    if len(return_indices) > MAX_NATIVE_CALL_SEGMENTS:
        # Recursive native chains grow one call boundary per iteration.
        # Keep a bounded call prefix plus one trailing attribute.
        keep = return_indices[MAX_NATIVE_CALL_SEGMENTS - 1] + 1 + 1
    elif return_indices:
        keep = return_indices[-1] + 1 + 1
    else:
        keep = MAX_NATIVE_TRAILING_ATTRIBUTES
    if keep >= len(segments) and len(segments) <= MAX_NATIVE_ACCESS_PATH_DEPTH:
        return ".".join(segments)
    keep = min(max(keep, 1), MAX_NATIVE_ACCESS_PATH_DEPTH)
    if keep >= len(segments):
        return ".".join(segments)
    return ".".join(segments[:keep] + [_DEEP_NATIVE_SEGMENT])


@dataclass(frozen=True, eq=False)
class NativeObject(AbstractObject):
    """Canonical object supplied by an external or native Python module."""

    __hash__ = AbstractObject.__hash__

    access_path: str

    def child(self, field: str) -> "NativeObject":
        path = f"{self.access_path}.{field}" if field else self.access_path
        path = canonicalize_native_access_path(path)
        return NativeObject(
            context=self.context,
            alloc_site=AllocSite(f"<native:{path}>", AllocKind.NATIVE),
            access_path=path,
        )

    def __str__(self) -> str:
        return f"<native {self.access_path}>"


@dataclass(frozen=True, eq=False)
class NativeModuleObject(NativeObject):
    """Canonical root object for an import whose source is not lowered."""

    __hash__ = AbstractObject.__hash__

    def __str__(self) -> str:
        return f"<native module {self.access_path}>"


@dataclass(frozen=True, eq=False)
class InstanceObject(AbstractObject):
    """Abstract instance associated with its allocated class object."""

    __hash__ = AbstractObject.__hash__

    class_obj: "ClassObject"

    def __str__(self) -> str:
        cls_ir = getattr(self.class_obj, "ir", None)
        cls_name = getattr(cls_ir, "get_qualname", lambda: None)() or getattr(cls_ir, "name", None)
        if cls_name:
            return f"{self.alloc_site} <{cls_name}>@{self.context}"
        return super().__str__()


@dataclass(frozen=True, eq=False)
class ConstantObject(AbstractObject):
    """Abstract immutable scalar with a statically known value."""

    __hash__ = AbstractObject.__hash__

    value: Union[str, int, float, bool]


@dataclass(frozen=True, eq=False)
class SlotDescriptorObject(AbstractObject):
    """Synthetic member descriptor introduced by a fixed ``__slots__``."""

    __hash__ = AbstractObject.__hash__

    owner: ClassObject
    slot_name: str


@dataclass(frozen=True, eq=False)
class BuiltinObject(AbstractObject):
    """Builtin object (e.g., built-in functions)."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True, eq=False)
class ListObject(AbstractObject):
    """List object with mutable elements tracked via elem() field."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True, eq=False)
class TupleObject(AbstractObject):
    """Tuple object with immutable elements tracked via position(i) fields."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True, eq=False)
class DictObject(AbstractObject):
    """Dictionary object with values tracked via key(k) and value() fields."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True, eq=False)
class SetObject(AbstractObject):
    """Set object with elements tracked via elem() field."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True, eq=False)
class BuiltinClassObject(AbstractObject):
    """Builtin class object (e.g., list, dict, str types).

    Represents the builtin type objects themselves, not instances.
    Used for calls like `list()`, `dict()`, etc.
    """

    __hash__ = AbstractObject.__hash__

    builtin_name: str  # Name of the builtin (e.g., "list", "dict", "str")

    def __str__(self) -> str:
        return f"<builtin_class '{self.builtin_name}' at {self.alloc_site}>"


@dataclass(frozen=True, eq=False)
class BuiltinInstanceObject(AbstractObject):
    """Builtin instance object (e.g., list instance, dict instance).

    Represents instances of builtin types with specific field semantics.
    """

    __hash__ = AbstractObject.__hash__

    builtin_type: str  # Type name (e.g., "list", "dict", "str")

    def __str__(self) -> str:
        return f"<builtin_instance of '{self.builtin_type}' at {self.alloc_site}>"


@dataclass(frozen=True, eq=False)
class BuiltinMethodObject(AbstractObject):
    """Builtin method bound to an instance.

    Represents methods like list.append, dict.get, etc.
    """

    __hash__ = AbstractObject.__hash__

    method_name: str  # Method name (e.g., "append", "get")
    receiver: "AbstractObject"  # The object this method is bound to
    receiver_var: Optional["Variable"] = (
        None  # The variable holding the receiver (for constraint generation)
    )

    def __str__(self) -> str:
        return f"<builtin_method '{self.method_name}' of {self.receiver}>"


@dataclass(frozen=True, eq=False)
class BuiltinFunctionObject(AbstractObject):
    """Builtin function object (e.g., len, isinstance, iter).

    Represents standalone builtin functions, not methods.
    """

    __hash__ = AbstractObject.__hash__

    function_name: str  # Function name (e.g., "len", "iter", "sorted")

    def __str__(self) -> str:
        return f"<builtin_function '{self.function_name}'>"


@dataclass(frozen=True, eq=False)
class DictViewObject(AbstractObject):
    """A view of an instance's attribute namespace (``obj.__dict__``).

    Reads and writes through the view are redirected to the owning
    instance's attribute cells, so ``obj.__dict__["x"] = v`` and
    ``obj.x = v`` are the same operation.
    """

    __hash__ = AbstractObject.__hash__

    instance: "InstanceObject"

    def __str__(self) -> str:
        return f"<__dict__ of {self.instance}>"


@dataclass(frozen=True, eq=False)
class TypeNewObject(AbstractObject):
    """Result of ``type.__new__(...)`` before the concrete class is known.

    A metaclass ``__new__`` commonly delegates to ``type.__new__`` and
    returns its result.  The class-construction machinery substitutes the
    class object it is currently publishing for this marker, so a metaclass
    that returns an arbitrary sentinel still does not acquire the class.
    """

    __hash__ = AbstractObject.__hash__

    namespace_ctx: Optional[Any] = None

    def __str__(self) -> str:
        return "<type.__new__ result>"


@dataclass(frozen=True, eq=False)
class SuperObject(AbstractObject):
    """One resolved ``super(start_type, receiver)`` alternative.

    ``receiver_type`` identifies the MRO that must be sliced.  This is
    intentionally distinct from ``start_type``: Python searches the
    receiver's MRO immediately after the nominated start type.
    """

    __hash__ = AbstractObject.__hash__

    start_type: Optional["TypeRef"]
    receiver: Optional["AbstractObject"]
    receiver_type: Optional["TypeRef"]

    @property
    def current_class(self) -> Optional["ClassObject"]:
        """Compatibility view for callers not yet migrated to ``TypeRef``."""
        from .type_ref import TypeRefKind

        if self.start_type is not None and self.start_type.kind is TypeRefKind.USER:
            return self.start_type.target
        return None

    @property
    def instance_obj(self) -> Optional["AbstractObject"]:
        """Compatibility alias for the bound receiver."""
        return self.receiver

    def __str__(self) -> str:
        if self.start_type:
            return f"<super after {self.start_type.name}>"
        return f"<super at {self.alloc_site}>"


@dataclass(frozen=True, eq=False)
class GeneratorObject(AbstractObject):
    """Generator object returned from calling a generator function.

    Represents the generator iterator produced when calling a function
    containing yield statements. Yielded values flow to the elem() field,
    enabling iteration via iter()/next() builtin handling.

    Key behaviors:
    - Calling a generator function returns GeneratorObject (not function result)
    - IRYield stores values to this object's elem() field
    - next()/iter() loads from elem() field (existing builtin handling)
    - send() values flow to yield expression targets (future enhancement)

    Attributes:
        func_obj: The FunctionObject that defines this generator
        container_scope: Scope where the generator function is defined
    """

    __hash__ = AbstractObject.__hash__

    func_obj: "FunctionObject"
    container_scope: "Scope"

    def __str__(self) -> str:
        func_name = getattr(self.func_obj.ir, "name", "<unknown>")
        return f"<generator object {func_name} at {self.alloc_site}>"


@dataclass(frozen=True, eq=False)
class CoroutineObject(AbstractObject):
    """Coroutine object returned from calling an async function.

    Represents the coroutine produced when calling an async def function.
    The coroutine's result flows through the $await_result field, enabling
    await expressions to retrieve the final value.

    Key behaviors:
    - Calling an async function returns CoroutineObject (not function result)
    - IRReturn in async function stores to $await_result field
    - IRAwait loads from the coroutine's $await_result field

    Attributes:
        func_obj: The FunctionObject that defines this coroutine
        container_scope: Scope where the async function is defined
    """

    __hash__ = AbstractObject.__hash__

    func_obj: "FunctionObject"
    container_scope: "Scope"

    def __str__(self) -> str:
        func_name = getattr(self.func_obj.ir, "name", "<unknown>")
        return f"<coroutine object {func_name} at {self.alloc_site}>"


class ObjectFactory:
    """Factory for creating abstract objects with proper context sensitivity.

    Provides convenient methods for creating various kinds of abstract objects
    including builtin objects that require special handling.
    """

    def __init__(self):
        """Initialize object factory."""
        pass

    @staticmethod
    def create_builtin_class(builtin_name: str, context: "AbstractContext") -> BuiltinClassObject:
        """Create a builtin class object.

        Args:
            builtin_name: Name of builtin type (e.g., "list", "dict")
            context: Analysis context

        Returns:
            BuiltinClassObject for the specified builtin
        """
        alloc_site = AllocSite(stmt=f"<builtin_class:{builtin_name}>", kind=AllocKind.BUILTIN)
        return BuiltinClassObject(context=context, alloc_site=alloc_site, builtin_name=builtin_name)

    @staticmethod
    def create_builtin_instance(
        builtin_type: str, context: "AbstractContext", stmt: Union[str, "IRStatement"]
    ) -> BuiltinInstanceObject:
        """Create a builtin instance object.

        Args:
            builtin_type: Type of builtin (e.g., "list", "dict")
            context: Analysis context
            stmt: IR statement or synthetic identifier for allocation site

        Returns:
            BuiltinInstanceObject for the specified type
        """
        # Map builtin type name to AllocKind
        kind_map = {
            "list": AllocKind.LIST,
            "dict": AllocKind.DICT,
            "tuple": AllocKind.TUPLE,
            "set": AllocKind.SET,
        }
        kind = kind_map.get(builtin_type, AllocKind.OBJECT)

        alloc_site = AllocSite(stmt=stmt, kind=kind)
        return BuiltinInstanceObject(
            context=context, alloc_site=alloc_site, builtin_type=builtin_type
        )

    @staticmethod
    def create_builtin_method(
        method_name: str, receiver: "AbstractObject", context: "AbstractContext"
    ) -> BuiltinMethodObject:
        """Create a builtin method object bound to a receiver.

        Args:
            method_name: Name of method (e.g., "append", "get")
            receiver: Object this method is bound to
            context: Analysis context

        Returns:
            BuiltinMethodObject bound to the receiver
        """
        alloc_site = AllocSite(stmt=f"<builtin_method:{method_name}>", kind=AllocKind.BUILTIN)
        return BuiltinMethodObject(
            context=context, alloc_site=alloc_site, method_name=method_name, receiver=receiver
        )

    @staticmethod
    def create_builtin_function(
        function_name: str, context: "AbstractContext"
    ) -> BuiltinFunctionObject:
        """Create a builtin function object.

        Args:
            function_name: Name of function (e.g., "len", "iter", "sorted")
            context: Analysis context

        Returns:
            BuiltinFunctionObject for the specified function
        """
        alloc_site = AllocSite(stmt=f"<builtin_function:{function_name}>", kind=AllocKind.BUILTIN)
        return BuiltinFunctionObject(
            context=context, alloc_site=alloc_site, function_name=function_name
        )

    @staticmethod
    def create_list(context: "AbstractContext", stmt: Union[str, "IRStatement"]) -> "ListObject":
        """Create a list object.

        Args:
            context: Analysis context
            stmt: IR statement for allocation site

        Returns:
            ListObject
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.LIST)
        return ListObject(context=context, alloc_site=alloc_site)

    @staticmethod
    def create_dict(context: "AbstractContext", stmt: Union[str, "IRStatement"]) -> "DictObject":
        """Create a dict object.

        Args:
            context: Analysis context
            stmt: IR statement for allocation site

        Returns:
            DictObject
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.DICT)
        return DictObject(context=context, alloc_site=alloc_site)

    @staticmethod
    def create_tuple(context: "AbstractContext", stmt: Union[str, "IRStatement"]) -> "TupleObject":
        """Create a tuple object.

        Args:
            context: Analysis context
            stmt: IR statement for allocation site

        Returns:
            TupleObject
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.TUPLE)
        return TupleObject(context=context, alloc_site=alloc_site)

    @staticmethod
    def create_set(context: "AbstractContext", stmt: Union[str, "IRStatement"]) -> "SetObject":
        """Create a set object.

        Args:
            context: Analysis context
            stmt: IR statement for allocation site

        Returns:
            SetObject
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.SET)
        return SetObject(context=context, alloc_site=alloc_site)

    @staticmethod
    def create_super(
        context: "AbstractContext",
        stmt: Union[str, "IRStatement"],
        start_type: Optional["TypeRef"] = None,
        receiver: Optional["AbstractObject"] = None,
        receiver_type: Optional["TypeRef"] = None,
    ) -> "SuperObject":
        """Create a super proxy object.

        Args:
            context: Analysis context
            stmt: IR statement or identifier for allocation site
            start_type: Type after which receiver-MRO lookup begins
            receiver: Object used for descriptor/method binding
            receiver_type: Type whose MRO is searched

        Returns:
            SuperObject for parent class access
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.OBJECT)
        return SuperObject(
            context=context,
            alloc_site=alloc_site,
            start_type=start_type,
            receiver=receiver,
            receiver_type=receiver_type,
        )

    @staticmethod
    def create_generator(
        context: "AbstractContext",
        stmt: Union[str, "IRStatement"],
        func_obj: "FunctionObject",
        container_scope: "Scope",
    ) -> "GeneratorObject":
        """Create a generator object.

        Args:
            context: Analysis context
            stmt: IR statement or call site for allocation site
            func_obj: The generator function object
            container_scope: Scope where the generator function is defined

        Returns:
            GeneratorObject representing the generator iterator
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.GENERATOR)
        return GeneratorObject(
            context=context,
            alloc_site=alloc_site,
            func_obj=func_obj,
            container_scope=container_scope,
        )

    @staticmethod
    def create_coroutine(
        context: "AbstractContext",
        stmt: Union[str, "IRStatement"],
        func_obj: "FunctionObject",
        container_scope: "Scope",
    ) -> "CoroutineObject":
        """Create a coroutine object.

        Args:
            context: Analysis context
            stmt: IR statement or call site for allocation site
            func_obj: The async function object
            container_scope: Scope where the async function is defined

        Returns:
            CoroutineObject representing the coroutine
        """
        alloc_site = AllocSite(stmt=stmt, kind=AllocKind.COROUTINE)
        return CoroutineObject(
            context=context,
            alloc_site=alloc_site,
            func_obj=func_obj,
            container_scope=container_scope,
        )


# =============================================================================
# Summary helpers (context truncation + summary objects)
# =============================================================================


def _get_non_ctx_init_fields(cls: type) -> Tuple[str, ...]:
    cached = _NON_CTX_INIT_FIELDS_CACHE.get(cls)
    if cached is not None:
        return cached
    names = tuple(item.name for item in fields(cls) if item.init and item.name != "context")
    _NON_CTX_INIT_FIELDS_CACHE[cls] = names
    return names


def truncate_context(ctx: "AbstractContext") -> "AbstractContext":
    """Truncate an analysis context to depth 0 for summary objects."""
    try:
        (
            SummaryContext,
            CallStringContext,
            ObjectContext,
            TypeContext,
            ReceiverContext,
            ParamContext,
            HybridContext,
        ) = _get_context_classes()
    except Exception:
        return ctx

    if isinstance(ctx, SummaryContext):
        inner_truncated = truncate_context(ctx.inner)
        # Preserve the summary wrapper while truncating the inner context
        if inner_truncated == ctx.inner:
            return ctx
        return SummaryContext(inner_truncated)

    ctx_type = type(ctx)
    if ctx_type is CallStringContext:
        if ctx.k == 0 and not ctx.call_sites:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(CallStringContext)
        if cached is None:
            cached = CallStringContext(call_sites=(), k=0)
            _TRUNCATED_CTX_CACHE[CallStringContext] = cached
        return cached
    if ctx_type is ObjectContext:
        if ctx.depth == 0 and not ctx.alloc_sites:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(ObjectContext)
        if cached is None:
            cached = ObjectContext(alloc_sites=(), depth=0)
            _TRUNCATED_CTX_CACHE[ObjectContext] = cached
        return cached
    if ctx_type is TypeContext:
        if ctx.depth == 0 and not ctx.types:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(TypeContext)
        if cached is None:
            cached = TypeContext(types=(), depth=0)
            _TRUNCATED_CTX_CACHE[TypeContext] = cached
        return cached
    if ctx_type is ReceiverContext:
        if ctx.depth == 0 and not ctx.receivers:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(ReceiverContext)
        if cached is None:
            cached = ReceiverContext(receivers=(), depth=0)
            _TRUNCATED_CTX_CACHE[ReceiverContext] = cached
        return cached
    if ctx_type is ParamContext:
        if ctx.depth == 0 and not ctx.params:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(ParamContext)
        if cached is None:
            cached = ParamContext(params=(), depth=0)
            _TRUNCATED_CTX_CACHE[ParamContext] = cached
        return cached
    if ctx_type is HybridContext:
        if ctx.call_k == 0 and ctx.obj_depth == 0 and not ctx.call_sites and not ctx.alloc_sites:
            return ctx
        cached = _TRUNCATED_CTX_CACHE.get(HybridContext)
        if cached is None:
            cached = HybridContext(call_sites=(), alloc_sites=(), call_k=0, obj_depth=0)
            _TRUNCATED_CTX_CACHE[HybridContext] = cached
        return cached

    # Fallback: return the same context when we do not know how to truncate
    return ctx


def _with_summary_context(
    obj: "AbstractObject", summary_ctx: "AbstractContext"
) -> "AbstractObject":
    cls = type(obj)
    non_ctx = _get_non_ctx_init_fields(cls)
    return cls(summary_ctx, *(getattr(obj, name) for name in non_ctx))


def summarize_object(obj: "AbstractObject") -> "AbstractObject":
    """Create a summary object by truncating context and tagging with SummaryContext."""
    SummaryContext = _get_context_classes()[0]

    base_ctx = obj.context

    # If already a summary, keep the wrapper but re-truncate the inner context
    if isinstance(base_ctx, SummaryContext):
        cached = _SUMMARY_CTX_CACHE.get(base_ctx)
        if cached is None:
            inner_truncated = truncate_context(base_ctx.inner)
            if inner_truncated == base_ctx.inner:
                cached = base_ctx
            else:
                cached = SummaryContext(inner_truncated)
            if len(_SUMMARY_CTX_CACHE) < 4096:
                _SUMMARY_CTX_CACHE[base_ctx] = cached
        if cached is base_ctx:
            return obj
        return _with_summary_context(obj, cached)

    summary_ctx = _SUMMARY_CTX_CACHE.get(base_ctx)
    if summary_ctx is None:
        summary_ctx = SummaryContext(truncate_context(base_ctx))
        if len(_SUMMARY_CTX_CACHE) < 4096:
            _SUMMARY_CTX_CACHE[base_ctx] = summary_ctx
    return _with_summary_context(obj, summary_ctx)


def is_summary_object(obj: "AbstractObject") -> bool:
    """Check if object context is explicitly marked as a summary."""
    try:
        SummaryContext = _get_context_classes()[0]
    except Exception:
        return False
    return isinstance(obj.context, SummaryContext)
