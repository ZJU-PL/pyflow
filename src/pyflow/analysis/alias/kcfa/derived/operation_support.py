"""Three-way compatibility of known runtime classes, not concrete values.

None means the model cannot decide (not an unsupported operation). User
classes can participate through reflected methods and are never rejected
by a table of builtin types.
"""

NUMBERS = {"bool", "int", "float", "complex"}
INTEGERS = {"bool", "int"}
SETS = {"set", "frozenset"}
BINARY = {"bytes", "bytearray"}
SEQUENCES = BINARY | {"tuple", "list", "str", "range"}
ITERABLE = (
    SEQUENCES | SETS | {"dict", "iterator", "generator", "dict_keys", "dict_values", "dict_items"}
)
SCALARS = NUMBERS | {"NoneType", "slice", "module"}
KNOWN = SCALARS | ITERABLE | {"function", "type", "coroutine", "object"}


def binary(op, left, right):
    pair = {left, right}
    if not pair <= KNOWN:
        return None
    if op in ("EQ", "NE", "IS", "IS_NOT"):
        return True
    if op in ("IN", "NOT_IN"):
        if right == "str":
            return left == "str"
        if right in BINARY:
            return left in BINARY | INTEGERS
        if right == "dict":
            return protocol("hash", left)
        return right in ITERABLE
    if op in ("LT", "LE", "GT", "GE"):
        if pair <= NUMBERS:
            return "complex" not in pair
        if pair <= SETS or pair <= BINARY:
            return True
        if left == right and left in {"tuple", "list"}:
            return None  # element comparison can fail
        if pair & {"dict_items", "dict_keys", "dict_values"}:
            return None
        return left == right == "str"
    if op == "MOD" and left in {"str", "bytes"}:
        return None  # value-dependent formatting
    if op == "MATMULT":
        return False
    if op in ("BITAND", "BITOR", "BITXOR", "LSHIFT", "RSHIFT"):
        if op == "BITOR" and (
            pair == {"dict"} or ("type" in pair and pair <= {"type", "NoneType"})
        ):
            return True
        if pair & {"dict_keys", "dict_items"}:
            return None
        return pair <= INTEGERS or (op.startswith("BIT") and pair <= SETS)
    if pair <= NUMBERS:
        return "complex" not in pair or op not in ("FLOORDIV", "MOD")
    if op == "ADD":
        return pair <= BINARY or (left == right and left in {"str", "list", "tuple"})
    if op == "MULT":
        repeatable = SEQUENCES - {"range"}
        return (left in INTEGERS and right in repeatable) or (
            right in INTEGERS and left in repeatable
        )
    if op == "SUB":
        return pair <= SETS if not pair & {"dict_keys", "dict_items"} else None
    return False


def unary(op, name):
    if name not in KNOWN:
        return None
    if op == "NOT":
        return True
    return name in (INTEGERS if op == "INVERT" else NUMBERS)


def protocol(operation, name):
    if name not in KNOWN:
        return None
    if operation == "hash":
        if name in {"tuple", "slice", "dict_items", "dict_keys", "dict_values"}:
            return None
        return name not in {"dict", "list", "set", "bytearray"}
    if operation == "call":
        return name in {"function", "type"}
    if operation == "iterate":
        return name in ITERABLE
    if operation == "next":
        return name in {"generator", "iterator"}
    if operation == "await":
        return True if name == "coroutine" else None if name == "generator" else False
    if operation == "context":
        return False
    if operation == "length":
        return name in ITERABLE - {"iterator", "generator"}
    if operation == "subscribe":
        return None if name == "type" else name in SEQUENCES | {"dict"}
    if operation == "store":
        return name in {"dict", "list", "bytearray"}
    return None


def index(base, key):
    if key not in KNOWN:
        return None
    if base == "dict":
        return protocol("hash", key)
    if base in SEQUENCES:
        return key in INTEGERS | {"slice"}
    return None


def compatible(actual, expected):
    """Nominal checks for supported annotation heads, including numeric widening."""
    if actual == expected or expected == "object":
        return True
    if actual not in KNOWN:
        return None
    if expected in {"Iterable", "Iterator", "Hashable", "Sized", "Callable", "Awaitable"}:
        return protocol(
            {
                "Iterable": "iterate",
                "Iterator": "next",
                "Hashable": "hash",
                "Sized": "length",
                "Callable": "call",
                "Awaitable": "await",
            }[expected],
            actual,
        )
    if expected in {"Mapping", "MutableMapping"}:
        return actual == "dict"
    if expected == "Sequence":
        return actual in SEQUENCES
    if expected not in KNOWN:
        return None
    return (
        expected == "complex"
        and actual in NUMBERS
        or expected == "float"
        and actual in (INTEGERS | {"float"})
        or expected == "int"
        and actual == "bool"
    )
