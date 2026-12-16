"""Independent heap sensitivity and object abstraction for one analysis run."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class HeapAbstraction:
    """Overrides for individual allocation families. Defaults preserve existing identities."""

    instances: str = "context-sensitive"
    containers: str = "context-sensitive"
    immutable_containers: str = "context-sensitive"
    strings: str = "allocation-site"
    integers: str = "allocation-site"
    functions: str = "context-sensitive"
    closures: str = "capture-context"
    native_objects: str = "context-sensitive"
    keep_strings: tuple[str, ...] = ()

    def __post_init__(self):
        modes = {"context-sensitive", "allocation-site", "call-context"}
        for name, allowed in {
            "instances": modes,
            "containers": modes,
            "immutable_containers": modes,
            "strings": {"allocation-site", "value", "type", "selective-constant"},
            "integers": {"allocation-site", "value", "type"},
            "functions": {"context-sensitive", "definition-site"},
            "closures": {"capture-context"},
            "native_objects": {"context-sensitive", "access-path"},
        }.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"invalid heap abstraction for {name}: {getattr(self, name)!r}")
        if isinstance(self.keep_strings, str) or not all(
            isinstance(s, str) for s in self.keep_strings
        ):
            raise ValueError("keep_strings must be a sequence of string constants")
        object.__setattr__(self, "keep_strings", tuple(self.keep_strings))


def heap_depth(call_policy: str, heap_policy: str | None, h: int | None = None):
    """Heap contexts are suffix projections, never reconstructed call histories."""
    if h is not None and (type(h) is not int or h < 0):
        raise ValueError("h must be a non-negative integer")
    call = re.fullmatch(r"(\d+)-(cfa|obj|type|rcv|param)", call_policy)
    hybrid = re.fullmatch(r"(\d+)c(\d+)o", call_policy)
    if heap_policy is not None:
        spec = re.fullmatch(r"(\d+)-(cfa|obj|type|rcv|param)", heap_policy)
        if not spec or (int(spec[1]) and (not call or spec[2] != call[2])):
            raise ValueError("heap_context_policy must project the selected call policy")
        if h is not None and int(spec[1]) != h:
            raise ValueError("conflicting heap context depths")
        h = int(spec[1])
    if h is not None:
        limit = int(call[1]) if call else max(map(int, hybrid.groups())) if hybrid else -1
        if h > limit:
            raise ValueError("heap depth cannot exceed the available calling context")
    return h


def project(context, depth):
    from .context import CallStringContext, HybridContext, SummaryContext

    if depth is None or isinstance(context, SummaryContext):
        return context

    def tail(values):
        return values[-depth:] if depth else ()

    if isinstance(context, CallStringContext):
        return CallStringContext(tail(context.call_sites), depth)
    if isinstance(context, HybridContext):
        return HybridContext(
            tail(context.call_sites),
            tail(context.alloc_sites),
            min(context.call_k, depth),
            min(context.obj_depth, depth),
        )
    for attr in ("alloc_sites", "types", "receivers", "params"):
        if hasattr(context, attr):
            return type(context)(tail(getattr(context, attr)), depth)
    raise TypeError(f"unsupported context {type(context).__name__}")


@dataclass(frozen=True)
class AllocationPolicy:
    depth: int | None
    abstraction: HeapAbstraction

    def literal(self, context, site, name):
        """Abstract source literals; keep protocol values (None, booleans) distinct."""
        from .object import AllocKind, AllocSite, BuiltinInstanceObject, ConstantObject

        value = site.constant_value
        mode = "allocation-site"
        if type(value) is int:
            mode = self.abstraction.integers
            if mode == "type" and (
                name.startswith("$dict_key_") or name.endswith(("_sub_idx", "_del_idx"))
            ):
                mode = "value"
        elif type(value) is str:
            mode = self.abstraction.strings
            if mode == "selective-constant":
                # Retain identifier-like names, literal keys/subscripts and
                # explicit exceptions. Computed keys use the wildcard model.
                keep = (
                    value.isidentifier()
                    or value in self.abstraction.keep_strings
                    or name.startswith("$dict_key_")
                    or name.endswith(("_sub_idx", "_del_idx"))
                )
                mode = "value" if keep else "type"
        if mode == "type":
            typ = type(value).__name__
            kind = AllocKind.INTEGER if typ == "int" else AllocKind.STRING
            return BuiltinInstanceObject(context, AllocSite(f"<{typ}>", kind), typ)
        if mode == "value":
            site = AllocSite.constant(value)
        return ConstantObject(context, site, value)

    def context(self, context, family):
        mode = getattr(self.abstraction, family)
        if mode == "call-context":
            return context
        return project(context, 0 if mode == "allocation-site" else self.depth)

    def identity(self, obj):
        """Project data objects; control scopes and frames keep their own identities."""
        from .object import (
            InstanceObject,
            BuiltinInstanceObject,
            ListObject,
            TupleObject,
            DictObject,
            SetObject,
            FrozenSetObject,
            NativeObject,
            AllocSite,
            AllocKind,
        )
        from .context import SummaryContext

        if isinstance(obj.context, SummaryContext):
            return obj.context, obj.alloc_site
        if isinstance(obj, (TupleObject, FrozenSetObject)):
            family = "immutable_containers"
        elif isinstance(obj, (DictObject, ListObject, SetObject)):
            family = "containers"
        elif isinstance(obj, (InstanceObject, BuiltinInstanceObject)):
            family = "instances"
        elif isinstance(obj, NativeObject) and self.abstraction.native_objects == "access-path":
            return project(obj.context, 0), AllocSite(
                f"<native:{obj.access_path}>", AllocKind.NATIVE
            )
        else:
            return obj.context, obj.alloc_site
        return self.context(obj.context, family), obj.alloc_site


# Builtin models instantiate objects directly as well as through constraints.
# Limit policy installation to the driver; nested and concurrent runs must
# never share an allocation mode.
active_policy: ContextVar[AllocationPolicy | None] = ContextVar("kcfa_heap_policy", default=None)


@contextmanager
def allocating(policy: AllocationPolicy):
    enabled = policy.depth is not None or policy.abstraction != HeapAbstraction()
    token = active_policy.set(policy if enabled else None)
    try:
        yield
    finally:
        active_policy.reset(token)
