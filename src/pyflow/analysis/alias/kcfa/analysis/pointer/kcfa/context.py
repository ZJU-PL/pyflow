"""Context abstractions for context-sensitive pointer analysis.

This module defines context representations for different context sensitivity
policies including call-string, object, type, receiver, and hybrid contexts.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Tuple, Optional, Any, TypeVar, Generic, Union, Literal, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    FunctionObject,
    ClassObject,
    ModuleObject,
)
from pyflow.analysis.alias.kcfa.ir.canonical import IRInstr, IRScopeGraph
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRScope, IRModule, IRStatement
from pyflow.analysis.alias.kcfa.ir.source_span import SourceSpan
from .stable_key import stable_token

if TYPE_CHECKING:
    from .object import AbstractObject, AllocSite

__all__ = [
    "CallSite",
    "Ctx",
    "Scope",
    "AbstractContext",
    "CallStringContext",
    "ObjectContext",
    "TypeContext",
    "ReceiverContext",
    "ParamContext",
    "HybridContext",
    "SummaryContext",
]


@dataclass(frozen=True, eq=False)
class CallSite:
    """Call site identifier bound to an IR statement or ``SourceSpan``."""

    statement: Any
    scope_name: Optional[str] = None
    index: int = 0
    span: Optional[SourceSpan] = field(default=None, repr=False, compare=False)
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.statement, (IRStatement, IRInstr, IRScopeGraph, SourceSpan, str)):
            raise ValueError(
                "CallSite.statement must be IRStatement, IRInstr, IRScopeGraph, SourceSpan, or str, "
                f"got {type(self.statement)}"
            )
        if self.span is None and isinstance(
            self.statement, (IRStatement, IRInstr, IRScopeGraph, SourceSpan)
        ):
            object.__setattr__(self, "span", SourceSpan.from_node(self.statement))
        object.__setattr__(
            self, "_cached_hash", hash((self.statement, self.scope_name, self.index))
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not CallSite:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return (
            self.index == other.index
            and self.statement == other.statement
            and self.scope_name == other.scope_name
        )

    @property
    def resolved_span(self) -> SourceSpan:
        if self.span is not None:
            return self.span
        return SourceSpan.from_node(self.statement)

    @property
    def site_id(self) -> str:
        scope = self.scope_name or "<unknown>"
        line, col = self._location()
        stmt_str = str(self.statement)
        if line is None or col is None:
            return f"{scope}:{stmt_str}#{self.index}"
        return f"{scope}:{line}:{col}:{stmt_str}#{self.index}"

    def short_id(self) -> str:
        line, col = self._location()
        if line is None or col is None:
            return f"{stable_token(self.scope_name, self.statement)}:{self.index}"
        return f"{line}:{col}:{self.index}"

    def _location(self) -> Tuple[Optional[int], Optional[int]]:
        if self.span is not None:
            line, col = self.span.location_tuple()
            if line is not None:
                return line, col
        get_ast = getattr(self.statement, "get_ast", None)
        ast_node = get_ast() if callable(get_ast) else None
        if ast_node is None:
            return None, None
        line = getattr(ast_node, "lineno", None)
        col = getattr(ast_node, "col_offset", None)
        return line, col

    def __str__(self) -> str:
        return self.site_id


T = TypeVar("T", "CallSite", "AbstractObject", "AllocSite")


class AbstractContext(ABC, Generic[T]):
    """Base class for all context implementations."""

    @abstractmethod
    def to_string(self) -> str:
        """String representation for hashing/comparison."""
        pass

    @abstractmethod
    def is_empty(self) -> bool:
        """Check if context is empty."""
        pass

    @abstractmethod
    def append(self, call_site: T) -> "AbstractContext":
        """Append a call site to the context."""
        pass

    @abstractmethod
    def __hash__(self) -> int:
        """Hash for use in dictionaries/sets."""
        pass

    @abstractmethod
    def __eq__(self, other: Any) -> bool:
        """Equality comparison."""
        pass

    def __str__(self) -> str:
        return f"Ctx{self.to_string()}"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class CallStringContext(AbstractContext["CallSite"]):
    """Call-string sensitivity (k-CFA).

    Context is a sequence of call sites representing the call string.

    Attributes:
        call_sites: Call sites in calling order (most recent last)
        k: Maximum context length
    """

    call_sites: Tuple[CallSite, ...] = ()
    k: int = 2
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.call_sites, self.k)))

    def to_string(self) -> str:
        if not self.call_sites:
            return "[]"
        return "[" + " → ".join(str(cs) for cs in self.call_sites) + "]"

    def is_empty(self) -> bool:
        return len(self.call_sites) == 0

    def append(self, call_site: CallSite) -> "CallStringContext":
        """Create new context by appending call site."""
        if self.k == 0:
            return self
        new_sites = (self.call_sites + (call_site,))[-self.k :]
        return CallStringContext(new_sites, self.k)

    def __len__(self) -> int:
        return len(self.call_sites)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not CallStringContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.call_sites == other.call_sites and self.k == other.k


@dataclass(frozen=True)
class ObjectContext(AbstractContext[Union["CallSite", "AbstractObject", "AllocSite"]]):
    """Object sensitivity: allocation site chain.

    Attributes:
        alloc_sites: Objects, allocation sites, and call sites
        depth: Maximum depth for object context
    """

    alloc_sites: Tuple[Union["CallSite", "AbstractObject", "AllocSite"], ...] = ()
    depth: int = 2
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.alloc_sites, self.depth)))

    def to_string(self) -> str:
        if not self.alloc_sites:
            return "<>"
        shortened = [str(s) for s in self.alloc_sites]
        return "<" + ",".join(shortened) + ">"

    def is_empty(self) -> bool:
        return len(self.alloc_sites) == 0

    def append(self, item: Union["CallSite", "AbstractObject", "AllocSite"]) -> "ObjectContext":
        """Create new context by appending allocation site."""
        from .object import AbstractObject, AllocSite

        if not isinstance(item, (CallSite, AbstractObject, AllocSite)):
            raise TypeError(
                "ObjectContext accepts only CallSite, AbstractObject or AllocSite, "
                f"got {type(item)}"
            )
        if self.depth == 0:
            return self
        new_sites = (self.alloc_sites + (item,))[-self.depth :]
        return ObjectContext(new_sites, self.depth)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not ObjectContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.alloc_sites == other.alloc_sites and self.depth == other.depth


@dataclass(frozen=True)
class TypeContext(AbstractContext[Union["CallSite", "AbstractObject"]]):
    """Type sensitivity: receiver type chain.

    Attributes:
        types: Type objects and call sites
        depth: Maximum depth for type context
    """

    types: Tuple[Union["CallSite", "AbstractObject"], ...] = ()
    depth: int = 2
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.types, self.depth)))

    def to_string(self) -> str:
        if not self.types:
            return "<:>"
        return "<" + ":".join(str(t) for t in self.types) + ">"

    def is_empty(self) -> bool:
        return len(self.types) == 0

    def append(self, item: Union["CallSite", "AbstractObject"]) -> "TypeContext":
        """Create new context by appending type."""
        if self.depth == 0:
            return self
        new_types = (self.types + (item,))[-self.depth :]
        return TypeContext(new_types, self.depth)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not TypeContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.types == other.types and self.depth == other.depth


@dataclass(frozen=True)
class ReceiverContext(AbstractContext[Union["CallSite", "AllocSite"]]):
    """Receiver-object sensitivity: self/receiver allocation sites.

    Attributes:
        receivers: Receiver allocation sites and call sites
        depth: Maximum depth for receiver context
    """

    receivers: Tuple[Union["CallSite", "AllocSite"], ...] = ()
    depth: int = 2
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.receivers, self.depth)))

    def to_string(self) -> str:
        if not self.receivers:
            return "<rcv:>"
        shortened = [str(r).split(":")[-1] for r in self.receivers]
        return "<rcv:" + ",".join(shortened) + ">"

    def is_empty(self) -> bool:
        return len(self.receivers) == 0

    def append(self, item: Union["CallSite", "AllocSite"]) -> "ReceiverContext":
        """Create new context by appending receiver allocation site."""
        if self.depth == 0:
            return self
        new_receivers = (self.receivers + (item,))[-self.depth :]
        return ReceiverContext(new_receivers, self.depth)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not ReceiverContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.receivers == other.receivers and self.depth == other.depth


@dataclass(frozen=True)
class ParamContext(AbstractContext[Tuple[Any, ...]]):
    """Ordered argument-source sensitivity.

    Attributes:
        params: Parameters
        depth: Maximum depth for receiver context
    """

    params: Tuple[Union[CallSite, Tuple[Any, ...]], ...] = ()
    depth: int = 2
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.params, self.depth)))

    def to_string(self) -> str:
        if not self.params:
            return "<param:>"
        return "<param:" + ",".join(str(p) for p in self.params) + ">"

    def is_empty(self) -> bool:
        return len(self.params) == 0

    def append(self, params: Union[CallSite, Tuple[Any, ...]]) -> "ParamContext":
        """Create new context by appending parameters."""
        if self.depth == 0:
            return self
        new_params = (self.params + (params,))[-self.depth :]
        return ParamContext(new_params, self.depth)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not ParamContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.params == other.params and self.depth == other.depth


@dataclass(frozen=True)
class HybridContext(AbstractContext[Tuple["CallSite", Optional["AbstractObject"]]]):
    """Hybrid: Combine call-string + object sensitivity.

    Attributes:
        call_sites: Call sites
        alloc_sites: Allocation site IDs
        call_k: Maximum call-string length
        obj_depth: Maximum object context depth
    """

    call_sites: Tuple["CallSite", ...] = ()
    alloc_sites: Tuple["AbstractObject", ...] = ()
    call_k: int = 1
    obj_depth: int = 1
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_cached_hash",
            hash((self.call_sites, self.alloc_sites, self.call_k, self.obj_depth)),
        )

    def to_string(self) -> str:
        call_part = (
            "[" + ",".join(str(cs) for cs in self.call_sites) + "]" if self.call_sites else "[]"
        )
        shortened = [str(s).split(":")[-1] for s in self.alloc_sites]
        obj_part = "<" + ",".join(shortened) + ">" if self.alloc_sites else "<>"
        return call_part + obj_part

    def is_empty(self) -> bool:
        return len(self.call_sites) == 0 and len(self.alloc_sites) == 0

    def append_call(self, call_site: CallSite) -> "HybridContext":
        """Create new context by appending call site."""
        if self.call_k == 0:
            return self
        new_calls = (self.call_sites + (call_site,))[-self.call_k :]
        return HybridContext(new_calls, self.alloc_sites, self.call_k, self.obj_depth)

    def append_object(self, alloc_site: "AbstractObject") -> "HybridContext":
        """Create new context by appending allocation site."""
        if self.obj_depth == 0:
            return self
        new_allocs = (self.alloc_sites + (alloc_site,))[-self.obj_depth :]
        return HybridContext(self.call_sites, new_allocs, self.call_k, self.obj_depth)

    def append(
        self, call_site: "CallSite", alloc_site: Optional["AbstractObject"]
    ) -> "HybridContext":
        new_calls = self.call_sites
        if self.call_k > 0:
            new_calls = (self.call_sites + (call_site,))[-self.call_k :]

        new_allocs = self.alloc_sites
        if self.obj_depth > 0 and alloc_site is not None:
            new_allocs = (self.alloc_sites + (alloc_site,))[-self.obj_depth :]

        if new_calls == self.call_sites and new_allocs == self.alloc_sites:
            return self
        return HybridContext(new_calls, new_allocs, self.call_k, self.obj_depth)

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not HybridContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return (
            self.call_sites == other.call_sites
            and self.alloc_sites == other.alloc_sites
            and self.call_k == other.call_k
            and self.obj_depth == other.obj_depth
        )


@dataclass(frozen=True)
class SummaryContext(AbstractContext[Any]):
    """Explicit marker for summary objects produced by widening."""

    inner: AbstractContext[Any]
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash(("summary", self.inner)))

    def to_string(self) -> str:
        return f"S[{self.inner.to_string()}]"

    def is_empty(self) -> bool:
        return self.inner.is_empty()

    def append(self, call_site: Any) -> "SummaryContext":
        return SummaryContext(self.inner.append(call_site))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not SummaryContext:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.inner == other.inner


T = TypeVar("T")


@dataclass(frozen=True, eq=False)
class Ctx(Generic[T]):
    """Content with context.

    Attributes:
        context: AbstractContext[Any]
        content: T
    """

    context: "AbstractContext[Any]"
    scope: "Scope"
    content: T
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((self.content, self.scope, self.context)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not Ctx:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return (
            self.content == other.content
            and self.scope == other.scope
            and self.context == other.context
        )

    def __str__(self) -> str:
        return f"{self.context}@{self.scope}:{self.content}"


@dataclass(frozen=True)
class Scope:
    """Function or module scope for variables.

    Attributes:
        name: Qualified scope name (e.g., "module.Class.method")
        kind: Type of scope
        parent: Last level scope
        module: Top level scope
    """

    stmt: IRScope
    obj: Union["FunctionObject", "ClassObject", "ModuleObject"]
    context: "AbstractContext"
    _parent: Optional["Scope"]
    _module: Optional["Scope"]
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.stmt, (IRScope, IRScopeGraph)):
            raise ValueError(f"Scope must be an IRScope, {self.stmt} got")
        is_module = isinstance(self.stmt, IRModule) or (
            isinstance(self.stmt, IRScopeGraph) and self.stmt.lexical.kind == "module"
        )
        if not is_module and self._parent is None:
            raise ValueError("Parent is required for non-module scopes")
        if self._module is not None:
            mod_stmt = self._module.stmt
            mod_ok = isinstance(mod_stmt, IRModule) or (
                isinstance(mod_stmt, IRScopeGraph) and mod_stmt.lexical.kind == "module"
            )
            if not mod_ok:
                raise ValueError(f"Module shoud be IRModule, but got {type(mod_stmt)}!")
        object.__setattr__(self, "_cached_hash", hash((self.stmt, self.context, self.obj)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: "Scope") -> bool:
        if self is other:
            return True
        if type(other) is not Scope:
            return False
        if self._cached_hash != other._cached_hash:
            return False
        return self.stmt == other.stmt and self.context == other.context and self.obj == other.obj

    def __str__(self) -> str:
        return f"Scope[{self.stmt}@{self.context}]"

    @classmethod
    def new(
        cls,
        obj: "AbstractObject",
        module: "Scope",
        context: "AbstractContext",
        stmt: Union[IRScope, IRScopeGraph],
        parent: Optional["Scope"] = None,
    ) -> "Scope":
        is_module = isinstance(stmt, IRModule) or (
            isinstance(stmt, IRScopeGraph) and stmt.lexical.kind == "module"
        )
        if is_module and parent is not None:
            parent = None
        return cls(stmt, obj, context, parent, module)

    @property
    def name(self) -> str:
        return self.stmt.get_qualname()

    @property
    def module(self) -> "Scope":
        if self._module:
            return self._module
        else:
            return self

    @property
    def parent(self) -> "Scope":
        if self._parent is None:
            if self._module is None:
                return self
            else:
                return self._module
        else:
            return self._parent

    @property
    def kind(
        self,
    ) -> Literal["function", "instance_method", "class_method", "static_method", "module", "class"]:
        from pyflow.analysis.alias.kcfa.ir.ir_statements import (
            IRFunc,
            IRClass,
            IRModule,
        )

        if isinstance(self.stmt, IRFunc):
            if self.stmt.is_instance_method:
                return "instance_method"
            elif self.stmt.is_class_method:
                return "class_method"
            elif self.stmt.is_static_method:
                return "static_method"
            else:
                return "function"
        elif isinstance(self.stmt, IRClass):
            return "class"
        elif isinstance(self.stmt, IRModule):
            return "module"
        elif isinstance(self.stmt, IRScopeGraph):
            kind = self.stmt.lexical.kind
            if kind == "function":
                if self.stmt.is_instance_method:
                    return "instance_method"
                if self.stmt.is_class_method:
                    return "class_method"
                if self.stmt.is_static_method:
                    return "static_method"
                return "function"
            if kind == "class":
                return "class"
            if kind == "module":
                return "module"
