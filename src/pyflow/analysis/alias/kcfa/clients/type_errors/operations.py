"""Builtin operators, subscriptions, unpacking and implicit protocols."""

from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    Await,
    BinaryOp,
    Call,
    CompareOp,
    CompareOpKind,
    ContainerKind,
    DeleteSubscr,
    LoadAttr,
    LoadSubscr,
    Reg,
    StoreSubscr,
    UnaryOp,
)

from ...derived.operation_support import binary, unary, protocol, index
from ...derived.runtime_types import TypeSet


def _operands(values, site, info, *args):
    operands = [values(arg) for arg in args]
    if info is None or values.scope.module.stmt.get_qualname() != info.module_name:
        return operands
    for i, types in enumerate(operands):
        if types.names == {"NoneType"} and types.hints and info.guarded(site.span, i):
            # A guard contradicts a guessed None, not a solved object.
            operands[i] = TypeSet(reasons=types.reasons, hints=types.hints | {"guarded-none"})
            return operands
    # Do not cross-product independent, context-joined typeinfo unions.
    missing = [i for i, t in enumerate(operands) if not t.names]
    if len(missing) == 1 and all(len(t.names) <= 1 for t in operands):
        i = missing[0]
        names = info.names(site.span, i)
        if names:
            operands[i] = operands[i].join(TypeSet(names).suggested(f"typeinfo:operand-{i}"))
    return operands


def check_operation(checks, values, site, typeinfo=None):
    scope = values.scope

    def one(code, op, operand):
        checks.add(scope, site, code, op, (values(operand),), lambda name: protocol(op, name))

    if isinstance(site, (BinaryOp, CompareOp)):
        if isinstance(site, CompareOp) and site.op.name in {"IS", "IS_NOT", "NE", "EQ"}:
            return
        op = site.op.name
        code = (
            "unsupported-comparison"
            if isinstance(site, CompareOp)
            else "unsupported-binary-operation"
        )
        operands = _operands(values, site, typeinfo, site.left, site.right)
        # An unknown key cannot make None a container.
        missing_key = (
            site.op in (CompareOpKind.IN, CompareOpKind.NOT_IN)
            and not operands[0].names
            and operands[1].names == {"NoneType"}
        )
        checks.add(
            scope,
            site,
            code,
            site.op.value,
            operands,
            lambda l, r: binary(op, l, r),
            outcomes={False} if missing_key else None,
        )
    elif isinstance(site, UnaryOp):
        checks.add(
            scope,
            site,
            "unsupported-unary-operation",
            site.op.value,
            _operands(values, site, typeinfo, site.operand),
            lambda name: unary(site.op.name, name),
        )
    elif isinstance(site, (LoadSubscr, StoreSubscr, DeleteSubscr)):
        base = values(site.base)
        write = not isinstance(site, LoadSubscr)
        op = "store" if write else "subscribe"
        one("unsupported-subscript-write" if write else "not-subscriptable", op, site.base)
        if base.names and any(protocol(op, name) is True for name in base.names):
            checks.add(scope, site, "invalid-index-type", "[]", (base, values(site.index)), index)
    elif isinstance(site, Await):
        one("invalid-protocol-operation", "await", site.value)
    elif isinstance(site, AllocDict):
        for key, _ in site.entries:
            if key is not None:
                one("unhashable-object", "hash", key)
    elif isinstance(site, AllocSequence):
        for item, starred in site.elements:
            if starred:
                one("not-iterable", "iterate", item)
            elif site.kind == ContainerKind.SET:
                one("unhashable-object", "hash", item)
    elif isinstance(site, Call):
        if site.is_optional:
            member = values.defs.get(site.callee)
            if isinstance(member, LoadAttr) and member.attr in {"__enter__", "__aenter__"}:
                one("invalid-protocol-operation", "context", member.base)
            return
        if site.is_synthetic:
            if isinstance(site.callee, Reg) and site.callee.name == "iter" and site.pos_args:
                one("not-iterable", "iterate", site.pos_args[0][0])
            return
        one("not-callable", "call", site.callee)
        for arg, starred in site.pos_args:
            if starred:
                one("not-iterable", "iterate", arg)


_BUILTIN_ARGUMENTS = {
    "hash": ("unhashable-object", "hash"),
    "len": ("invalid-protocol-operation", "length"),
    "next": ("invalid-protocol-operation", "next"),
    **{
        name: ("not-iterable", "iterate")
        for name in (
            "iter",
            "list",
            "set",
            "tuple",
            "frozenset",
            "sorted",
            "sum",
            "all",
            "any",
            "enumerate",
        )
    },
}


def check_builtin(checks, values, site, name):
    if name not in _BUILTIN_ARGUMENTS or not site.pos_args or site.pos_args[0][1]:
        return
    if name == "iter" and len(site.pos_args) != 1:
        return
    code, op = _BUILTIN_ARGUMENTS[name]
    checks.add(
        values.scope,
        site,
        code,
        name,
        (values(site.pos_args[0][0]),),
        lambda actual: protocol(op, actual),
    )
