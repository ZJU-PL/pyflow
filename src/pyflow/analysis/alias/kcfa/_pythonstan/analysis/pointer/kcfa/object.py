"""Abstract objects and allocation sites for pointer analysis.

This module defines the representation of heap objects in the k-CFA pointer analysis.
Objects are context-sensitive and identified by their allocation site and context.
"""

from dataclasses import dataclass, field, fields, replace
from enum import Enum
import ast
from typing import Optional, Tuple, Union, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa._pythonstan.ir.ir_statements import *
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


@dataclass(frozen=True)
class AllocSite:
    """Allocation site with source location information.

    An allocation site represents a program location where an object is created.
    This forms the static part of an abstract object's identity.

    Attributes:
        file: Source file name
        line: Line number
        col: Column offset
        kind: Type of allocation
        name: Optional name for named allocations (functions, classes)
    """

    stmt: "IRStatement"
    kind: AllocKind
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        from pyflow.analysis.alias.kcfa._pythonstan.ir.ir_statements import IRStatement

        assert isinstance(
            self.kind, AllocKind
        ), f"kind must be an AllocKind, but got {type(self.kind)}"
        # For user-defined objects, stmt should be IRStatement
        # For builtin objects and instances, stmt can be a string identifier
        # INSTANCE allocations use call site strings for context sensitivity
        if self.kind in (AllocKind.CLASS, AllocKind.FUNCTION, AllocKind.METHOD):
            assert isinstance(
                self.stmt, IRStatement
            ), f"stmt must be an IRStatement, but got {type(self.stmt)}"
        object.__setattr__(self, "_cached_hash", hash((self.stmt, self.kind)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if type(other) is not AllocSite:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.stmt == other.stmt and self.kind == other.kind

    def __str__(self) -> str:
        from pyflow.analysis.alias.kcfa._pythonstan.ir.ir_statements import IRStatement

        """String representation for debugging and display."""
        if (
            self.kind == AllocKind.FUNCTION
            or self.kind == AllocKind.METHOD
            or self.kind == AllocKind.CLASS
        ):
            assert isinstance(
                self.stmt, IRStatement
            ), f"stmt must be an IRStatement, but got {type(self.stmt)}"
        return f"{self.stmt}@{self.kind}"

    @property
    def line(self) -> str:
        return self.stmt.get_ast().getattr("line", 0)

    @property
    def col(self) -> str:
        return self.stmt.get_ast().getattr("col_offset", 0)

    @property
    def name(self) -> Optional[str]:
        return getattr(self.stmt, "name", None)

    @staticmethod
    def from_ir_node(stmt: "IRStatement", kind: AllocKind) -> "AllocSite":
        """Create allocation site from IR node.
        Extract source location from IR node.
        IR nodes typically have file, line, col attributes.

        Args:
            stmt: IR node
            kind: Allocation kind

        Returns:
            AllocSite extracted from node
        """

        from pyflow.analysis.alias.kcfa._pythonstan.ir.ir_statements import IRStatement

        assert isinstance(
            stmt, (IRStatement,)
        ), f"stmt must be an IRStatement, but got {type(stmt)}"
        assert isinstance(kind, AllocKind), f"kind must be an AllocKind, but got {type(kind)}"
        if kind == AllocKind.FUNCTION or kind == AllocKind.METHOD or kind == AllocKind.CLASS:
            assert isinstance(
                stmt, IRStatement
            ), f"stmt must be an IRStatement, but got {type(stmt)}"

        return AllocSite(stmt, kind)


@dataclass(frozen=True)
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

    def __post_init__(self) -> None:
        # Include subclass identity (receiver, defining scope, class, etc.).
        # Rehashing that immutable tree at every PFG/dependency lookup is
        # particularly costly for nested bound methods and suspended objects.
        identity = tuple(getattr(self, item.name) for item in fields(self) if item.compare)
        object.__setattr__(self, "_cached_hash", hash(identity))

    def __hash__(self) -> int:
        return self._cached_hash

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


@dataclass(frozen=True)
class FunctionObject(AbstractObject):
    """Function object with context sensitivity."""

    __hash__ = AbstractObject.__hash__

    container_scope: "Scope"
    ir: "IRFunc"


@dataclass(frozen=True)
class MethodObject(FunctionObject):
    """Function object bound to a defining class and optional receiver."""

    __hash__ = AbstractObject.__hash__

    class_obj: "ClassObject"
    instance_obj: Optional["InstanceObject"]

    def deliver_into(self, inst: "InstanceObject") -> "MethodObject":
        return MethodObject(
            self.context, self.alloc_site, self.container_scope, self.ir, self.class_obj, inst
        )

    def inherit_into(self, cls_obj: "ClassObject") -> "MethodObject":
        return MethodObject(
            self.context, self.alloc_site, self.container_scope, self.ir, cls_obj, None
        )


# TODO Add some types of objects


@dataclass(frozen=True)
class ClassObject(AbstractObject):
    """Abstract user-defined class and its lowered class body."""

    __hash__ = AbstractObject.__hash__

    container_scope: "Scope"
    ir: "IRClass"
    base_variables: Tuple["Variable", ...] = ()
    metaclass_variables: Tuple["Variable", ...] = ()
    class_keyword_variables: Tuple[Tuple[Optional[str], "Variable"], ...] = ()
    effective_base_variables: Tuple["Variable", ...] = ()


@dataclass(frozen=True)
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
    return_indices = [index for index, segment in enumerate(segments) if segment == "<return>"]
    if len(return_indices) > MAX_NATIVE_CALL_SEGMENTS:
        # Recursive native chains grow one call boundary per iteration.
        # Keep a bounded call prefix plus a couple of trailing attributes.
        keep = return_indices[MAX_NATIVE_CALL_SEGMENTS - 1] + 1 + 2
    elif return_indices:
        keep = return_indices[-1] + 1 + 2
    else:
        keep = MAX_NATIVE_TRAILING_ATTRIBUTES
    if keep >= len(segments) and len(segments) <= MAX_NATIVE_ACCESS_PATH_DEPTH:
        return path
    keep = min(max(keep, 1), MAX_NATIVE_ACCESS_PATH_DEPTH)
    if keep >= len(segments):
        return path
    return ".".join(segments[:keep] + [_DEEP_NATIVE_SEGMENT])


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class NativeModuleObject(NativeObject):
    """Canonical root object for an import whose source is not lowered."""

    __hash__ = AbstractObject.__hash__

    def __str__(self) -> str:
        return f"<native module {self.access_path}>"


@dataclass(frozen=True)
class InstanceObject(AbstractObject):
    """Abstract instance associated with its allocated class object."""

    __hash__ = AbstractObject.__hash__

    class_obj: "ClassObject"


@dataclass(frozen=True)
class ConstantObject(AbstractObject):
    """Abstract immutable scalar with a statically known value."""

    __hash__ = AbstractObject.__hash__

    value: Union[str, int, float, bool]


@dataclass(frozen=True)
class SlotDescriptorObject(AbstractObject):
    """Synthetic member descriptor introduced by a fixed ``__slots__``."""

    __hash__ = AbstractObject.__hash__

    owner: ClassObject
    slot_name: str


@dataclass(frozen=True)
class BuiltinObject(AbstractObject):
    """Builtin object (e.g., built-in functions)."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True)
class ListObject(AbstractObject):
    """List object with mutable elements tracked via elem() field."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True)
class TupleObject(AbstractObject):
    """Tuple object with immutable elements tracked via position(i) fields."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True)
class DictObject(AbstractObject):
    """Dictionary object with values tracked via key(k) and value() fields."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True)
class SetObject(AbstractObject):
    """Set object with elements tracked via elem() field."""

    __hash__ = AbstractObject.__hash__


@dataclass(frozen=True)
class BuiltinClassObject(AbstractObject):
    """Builtin class object (e.g., list, dict, str types).

    Represents the builtin type objects themselves, not instances.
    Used for calls like `list()`, `dict()`, etc.
    """

    __hash__ = AbstractObject.__hash__

    builtin_name: str  # Name of the builtin (e.g., "list", "dict", "str")

    def __str__(self) -> str:
        return f"<builtin_class '{self.builtin_name}' at {self.alloc_site}>"


@dataclass(frozen=True)
class BuiltinInstanceObject(AbstractObject):
    """Builtin instance object (e.g., list instance, dict instance).

    Represents instances of builtin types with specific field semantics.
    """

    __hash__ = AbstractObject.__hash__

    builtin_type: str  # Type name (e.g., "list", "dict", "str")

    def __str__(self) -> str:
        return f"<builtin_instance of '{self.builtin_type}' at {self.alloc_site}>"


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class BuiltinFunctionObject(AbstractObject):
    """Builtin function object (e.g., len, isinstance, iter).

    Represents standalone builtin functions, not methods.
    """

    __hash__ = AbstractObject.__hash__

    function_name: str  # Function name (e.g., "len", "iter", "sorted")

    def __str__(self) -> str:
        return f"<builtin_function '{self.function_name}'>"


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class TypeNewObject(AbstractObject):
    """Result of ``type.__new__(...)`` before the concrete class is known.

    A metaclass ``__new__`` commonly delegates to ``type.__new__`` and
    returns its result.  The class-construction machinery substitutes the
    class object it is currently publishing for this marker, so a metaclass
    that returns an arbitrary sentinel still does not acquire the class.
    """

    __hash__ = AbstractObject.__hash__

    def __str__(self) -> str:
        return "<type.__new__ result>"


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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
        alloc_site = AllocSite(stmt=f"<builtin_class:{builtin_name}>", kind=AllocKind.CLASS)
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


def truncate_context(ctx: "AbstractContext") -> "AbstractContext":
    """Truncate an analysis context to depth 0 for summary objects."""
    try:
        from .context import SummaryContext
    except Exception:
        SummaryContext = None  # type: ignore

    if SummaryContext is not None and isinstance(ctx, SummaryContext):
        inner_truncated = truncate_context(ctx.inner)
        # Preserve the summary wrapper while truncating the inner context
        if inner_truncated == ctx.inner:
            return ctx
        return SummaryContext(inner_truncated)
    try:
        from .context import (
            CallStringContext,
            ObjectContext,
            TypeContext,
            ReceiverContext,
            ParamContext,
            HybridContext,
        )
    except Exception:
        # If context module fails to import (should not in normal runtime),
        # return original context to remain sound.
        return ctx

    if isinstance(ctx, CallStringContext):
        return replace(ctx, call_sites=(), k=0)
    if isinstance(ctx, ObjectContext):
        return replace(ctx, alloc_sites=(), depth=0)
    if isinstance(ctx, TypeContext):
        return replace(ctx, types=(), depth=0)
    if isinstance(ctx, ReceiverContext):
        return replace(ctx, receivers=(), depth=0)
    if isinstance(ctx, ParamContext):
        return replace(ctx, params=(), depth=0)
    if isinstance(ctx, HybridContext):
        return replace(ctx, call_sites=(), alloc_sites=(), call_k=0, obj_depth=0)

    # Fallback: return the same context when we do not know how to truncate
    return ctx


def summarize_object(obj: "AbstractObject") -> "AbstractObject":
    """Create a summary object by truncating context and tagging with SummaryContext."""
    from .context import SummaryContext

    base_ctx = obj.context

    # If already a summary, keep the wrapper but re-truncate the inner context
    if isinstance(base_ctx, SummaryContext):
        inner_truncated = truncate_context(base_ctx.inner)
        if inner_truncated == base_ctx.inner:
            return obj
        return replace(obj, context=SummaryContext(inner_truncated))

    truncated = truncate_context(base_ctx)
    summary_ctx = SummaryContext(truncated)
    return replace(obj, context=summary_ctx)


def is_summary_object(obj: "AbstractObject") -> bool:
    """Check if object context is explicitly marked as a summary."""
    try:
        from .context import SummaryContext
    except Exception:
        return False
    return isinstance(obj.context, SummaryContext)
