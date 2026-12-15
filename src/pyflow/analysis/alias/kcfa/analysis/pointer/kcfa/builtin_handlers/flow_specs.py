"""Declarative dataflow and dunder-protocol specs for scalar/container builtins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ..object import AllocKind


@dataclass(frozen=True)
class DunderHookSpec:
    """Declarative dunder/protocol dispatch attached to a builtin call."""

    methods: Tuple[str, ...] = ()
    arg_index: Optional[int] = None
    arg_slice_start: Optional[int] = None
    kw_name: Optional[str] = None
    min_args: int = 1
    extra_args_from: Optional[str] = None  # None | "rest" | "arg0"
    forward_result: bool = False
    truth_protocol: bool = False


@dataclass(frozen=True)
class BuiltinFlowSpec:
    """Declarative abstract flow summary for a builtin function or method."""

    alloc_kind: Optional[AllocKind] = None
    generic_name: Optional[str] = None
    hooks: Tuple[DunderHookSpec, ...] = ()
    opaque_truth_method: Optional[str] = None
    delegate_spec: Optional[str] = None
    return_const_none: bool = False
    demote_list_receiver: bool = False


_COMPLEX_HOOKS: Tuple[DunderHookSpec, ...] = (
    DunderHookSpec(arg_index=0, methods=("__complex__",), forward_result=True),
    DunderHookSpec(arg_index=0, methods=("__float__", "__index__")),
    DunderHookSpec(arg_index=1, methods=("__complex__",), forward_result=True),
    DunderHookSpec(arg_index=1, methods=("__float__", "__index__")),
    DunderHookSpec(kw_name="real", methods=("__complex__", "__float__", "__index__")),
    DunderHookSpec(kw_name="imag", methods=("__complex__", "__float__", "__index__")),
)

_LEN_SPEC = BuiltinFlowSpec(
    alloc_kind=AllocKind.INTEGER,
    opaque_truth_method="len",
    hooks=(DunderHookSpec(arg_index=0, methods=("__len__",)),),
)

_BOOL_SPEC = BuiltinFlowSpec(
    alloc_kind=AllocKind.BOOLEAN,
    opaque_truth_method="bool",
    hooks=(DunderHookSpec(arg_index=0, truth_protocol=True),),
)

_FLOAT_SPEC = BuiltinFlowSpec(
    alloc_kind=AllocKind.FLOAT,
    hooks=(DunderHookSpec(arg_index=0, methods=("__float__", "__index__")),),
)

_INDEX_TO_STR_SPEC = BuiltinFlowSpec(
    alloc_kind=AllocKind.STRING,
    hooks=(DunderHookSpec(arg_index=0, methods=("__index__",)),),
)

_REPR_SPEC = BuiltinFlowSpec(
    alloc_kind=AllocKind.STRING,
    hooks=(DunderHookSpec(arg_index=0, methods=("__repr__",), forward_result=True),),
)

_GENERIC_SCALAR_SPEC = BuiltinFlowSpec(generic_name="scalar")

GENERIC_OBJECT_METHOD_SPEC = BuiltinFlowSpec(alloc_kind=AllocKind.OBJECT)

_NONE_METHOD_SPEC = BuiltinFlowSpec(return_const_none=True)

_INDEX_SEARCH_LEN_METHOD_SPEC = BuiltinFlowSpec(
    hooks=(DunderHookSpec(arg_slice_start=1, min_args=2, methods=("__index__",)),),
    delegate_spec="len",
)

_INDEX_PREFIX_BOOL_METHOD_SPEC = BuiltinFlowSpec(
    hooks=(DunderHookSpec(arg_slice_start=1, min_args=2, methods=("__index__",)),),
    delegate_spec="bool",
)

_DELEGATE_LEN_METHOD_SPEC = BuiltinFlowSpec(delegate_spec="len")
_DELEGATE_BOOL_METHOD_SPEC = BuiltinFlowSpec(delegate_spec="bool")
_DELEGATE_FLOAT_METHOD_SPEC = BuiltinFlowSpec(delegate_spec="float")


FUNCTION_FLOW_SPECS: Dict[str, BuiltinFlowSpec] = {
    "len": _LEN_SPEC,
    "bool": _BOOL_SPEC,
    "int": BuiltinFlowSpec(
        alloc_kind=AllocKind.INTEGER,
        hooks=(
            DunderHookSpec(arg_index=0, methods=("__int__", "__index__")),
            DunderHookSpec(arg_index=1, methods=("__index__",)),
            DunderHookSpec(kw_name="base", methods=("__index__",)),
        ),
    ),
    "float": _FLOAT_SPEC,
    "str": BuiltinFlowSpec(
        alloc_kind=AllocKind.STRING,
        hooks=(DunderHookSpec(arg_index=0, methods=("__str__", "__repr__"), forward_result=True),),
    ),
    "repr": _REPR_SPEC,
    "ascii": _REPR_SPEC,
    "hash": BuiltinFlowSpec(
        generic_name="scalar",
        hooks=(DunderHookSpec(arg_index=0, methods=("__hash__",)),),
    ),
    "chr": _INDEX_TO_STR_SPEC,
    "hex": _INDEX_TO_STR_SPEC,
    "oct": _INDEX_TO_STR_SPEC,
    "bin": _INDEX_TO_STR_SPEC,
    "round": BuiltinFlowSpec(
        generic_name="scalar",
        hooks=(
            DunderHookSpec(
                arg_index=0,
                methods=("__round__",),
                extra_args_from="rest",
                forward_result=True,
            ),
            DunderHookSpec(arg_index=1, methods=("__index__",)),
            DunderHookSpec(kw_name="ndigits", methods=("__index__",)),
        ),
    ),
    "abs": BuiltinFlowSpec(
        generic_name="scalar",
        hooks=(DunderHookSpec(arg_index=0, methods=("__abs__",), forward_result=True),),
    ),
    "pow": BuiltinFlowSpec(
        generic_name="scalar",
        hooks=(
            DunderHookSpec(
                arg_index=0,
                methods=("__pow__",),
                extra_args_from="rest",
                forward_result=True,
            ),
            DunderHookSpec(
                arg_index=1,
                min_args=2,
                methods=("__rpow__",),
                extra_args_from="arg0",
                forward_result=True,
            ),
        ),
    ),
    "complex": BuiltinFlowSpec(generic_name="scalar", hooks=_COMPLEX_HOOKS),
    "callable": BuiltinFlowSpec(alloc_kind=AllocKind.BOOLEAN),
    "input": BuiltinFlowSpec(
        alloc_kind=AllocKind.STRING,
        hooks=(DunderHookSpec(arg_index=0, methods=("__str__", "__repr__")),),
    ),
    "exit": _GENERIC_SCALAR_SPEC,
    "quit": _GENERIC_SCALAR_SPEC,
    "id": _GENERIC_SCALAR_SPEC,
    "ord": _GENERIC_SCALAR_SPEC,
}


METHOD_FLOW_SPECS: Dict[str, BuiltinFlowSpec] = {
    # Generic object-returning methods
    "read": GENERIC_OBJECT_METHOD_SPEC,
    "readline": GENERIC_OBJECT_METHOD_SPEC,
    "readlines": GENERIC_OBJECT_METHOD_SPEC,
    "write": GENERIC_OBJECT_METHOD_SPEC,
    "writelines": GENERIC_OBJECT_METHOD_SPEC,
    "close": GENERIC_OBJECT_METHOD_SPEC,
    "flush": GENERIC_OBJECT_METHOD_SPEC,
    "seek": GENERIC_OBJECT_METHOD_SPEC,
    "tell": GENERIC_OBJECT_METHOD_SPEC,
    "truncate": GENERIC_OBJECT_METHOD_SPEC,
    "isatty": GENERIC_OBJECT_METHOD_SPEC,
    "fileno": GENERIC_OBJECT_METHOD_SPEC,
    "readable": GENERIC_OBJECT_METHOD_SPEC,
    "writable": GENERIC_OBJECT_METHOD_SPEC,
    "seekable": GENERIC_OBJECT_METHOD_SPEC,
    "detach": GENERIC_OBJECT_METHOD_SPEC,
    "__exit__": GENERIC_OBJECT_METHOD_SPEC,
    "__new__": GENERIC_OBJECT_METHOD_SPEC,
    "__init__": GENERIC_OBJECT_METHOD_SPEC,
    "__init_subclass__": GENERIC_OBJECT_METHOD_SPEC,
    "tobytes": GENERIC_OBJECT_METHOD_SPEC,
    # Dunder / search methods returning integer
    "__len__": _DELEGATE_LEN_METHOD_SPEC,
    "__index__": _DELEGATE_LEN_METHOD_SPEC,
    "__hash__": _DELEGATE_LEN_METHOD_SPEC,
    "__int__": _DELEGATE_LEN_METHOD_SPEC,
    "find": _INDEX_SEARCH_LEN_METHOD_SPEC,
    "rfind": _INDEX_SEARCH_LEN_METHOD_SPEC,
    "rindex": _INDEX_SEARCH_LEN_METHOD_SPEC,
    # Dunder / predicate methods returning boolean
    "__bool__": _DELEGATE_BOOL_METHOD_SPEC,
    "startswith": _INDEX_PREFIX_BOOL_METHOD_SPEC,
    "endswith": _INDEX_PREFIX_BOOL_METHOD_SPEC,
    "isdigit": _DELEGATE_BOOL_METHOD_SPEC,
    "isalpha": _DELEGATE_BOOL_METHOD_SPEC,
    "isalnum": _DELEGATE_BOOL_METHOD_SPEC,
    "isspace": _DELEGATE_BOOL_METHOD_SPEC,
    "isidentifier": _DELEGATE_BOOL_METHOD_SPEC,
    "islower": _DELEGATE_BOOL_METHOD_SPEC,
    "isupper": _DELEGATE_BOOL_METHOD_SPEC,
    "isnumeric": _DELEGATE_BOOL_METHOD_SPEC,
    "isdecimal": _DELEGATE_BOOL_METHOD_SPEC,
    # Float conversion dunder
    "__float__": _DELEGATE_FLOAT_METHOD_SPEC,
    # None-returning in-place methods
    "reverse": BuiltinFlowSpec(return_const_none=True, demote_list_receiver=True),
    "clear": _NONE_METHOD_SPEC,
    "reconfigure": _NONE_METHOD_SPEC,
    "release": _NONE_METHOD_SPEC,
}
