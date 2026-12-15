"""Runtime builtin type names shared by the k-CFA models."""

import builtins

INT_CONVERSION_METHODS = frozenset({"from_bytes", "to_bytes", "bit_length", "bit_count"})

BUILTIN_EXCEPTION_NAMES = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)

OS_ERROR_NAMES = frozenset(
    name for name in BUILTIN_EXCEPTION_NAMES if issubclass(getattr(builtins, name), OSError)
)
