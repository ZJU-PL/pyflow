"""Context-qualified runtime type evidence projected from canonical operands."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from pyflow.ir.canonical import ConstOperand, Reg, StorageKind
from ..analysis.pointer.kcfa.object import (
    AllocKind,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ByteArrayObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    DictObject,
    DictViewObject,
    FrozenSetObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    ModuleObject,
    SetObject,
    TupleObject,
    is_summary_object,
)
from ..analysis.pointer.kcfa.type_universe import TypeUniverse
from ..analysis.pointer.kcfa.variable import Variable, VariableKind


@dataclass(frozen=True)
class TypeSet:
    """Unknown alternatives are retained even when some concrete types are known."""

    names: frozenset[str] = frozenset()
    reasons: frozenset[str] = frozenset()
    hints: frozenset[str] = frozenset()

    @classmethod
    def known(cls, name):
        return cls(frozenset({name}))

    def join(self, other):
        return TypeSet(
            self.names | other.names, self.reasons | other.reasons, self.hints | other.hints
        )

    def suggested(self, reason):
        return TypeSet(self.names, self.reasons, self.hints | {reason})


def runtime_name(obj):
    if isinstance(obj, ConstantObject):
        return type(obj.value).__name__
    if isinstance(obj, InstanceObject):
        return obj.class_obj.ir.qualname
    if isinstance(obj, BuiltinInstanceObject):
        return obj.builtin_type
    if isinstance(obj, (BuiltinClassObject, ClassObject)) or (
        isinstance(obj, BuiltinFunctionObject)
        and obj.function_name in TypeUniverse._BUILTIN_TYPE_NAMES
    ):
        return "type"
    if isinstance(obj, (BuiltinFunctionObject, BuiltinMethodObject, FunctionObject)):
        return "function"
    for cls, name in (
        (ByteArrayObject, "bytearray"),
        (ListObject, "list"),
        (TupleObject, "tuple"),
        (FrozenSetObject, "frozenset"),
        (SetObject, "set"),
        (DictObject, "dict"),
        (DictViewObject, "dict"),
        (GeneratorObject, "generator"),
        (CoroutineObject, "coroutine"),
        (ModuleObject, "module"),
    ):
        if isinstance(obj, cls):
            return name
    return {
        AllocKind.STRING: "str",
        AllocKind.BOOLEAN: "bool",
        AllocKind.INTEGER: "int",
        AllocKind.FLOAT: "float",
        AllocKind.SLICE: "slice",
    }.get(obj.kind)


class RuntimeTypes:
    def __init__(self, modref):
        self.query = modref
        self.result = modref.result
        self._cache = {}

    def objects(self, objects):
        names, reasons = set(), set()
        for obj in objects:
            name = runtime_name(obj)
            if name is not None:
                names.add(name)
            if name is None or is_summary_object(obj):
                reasons.add("opaque_object")
        if not names and not reasons:
            reasons.add("empty_points_to")
        return TypeSet(frozenset(names), frozenset(reasons))

    def operand(self, scope, value):
        if isinstance(value, ConstOperand):
            return TypeSet.known(type(value.value).__name__)
        if not isinstance(value, Reg):
            return TypeSet(reasons=frozenset({"missing_operand"}))
        key = scope, value
        if key not in self._cache:
            evidence = self.objects(self.query.register_objects(scope, value))
            if not self.result.complete:
                kind = {
                    StorageKind.GLOBAL_SLOT: VariableKind.GLOBAL,
                    StorageKind.TEMPORARY: VariableKind.TEMPORARY,
                    StorageKind.CELL_SLOT: VariableKind.CELL,
                }.get(value.storage, VariableKind.LOCAL)
                version = self.query.register_version(value)
                if value.storage is StorageKind.LOCAL_SSA and scope == scope.module:
                    kind = VariableKind.GLOBAL
                var = self.result.relations.resolve(
                    scope, scope.context, Variable(value.name, kind, version)
                )
                gap = self.result.completeness.for_variable(var)
                if not gap.complete:
                    evidence = evidence.join(TypeSet(reasons=frozenset(gap.reasons)))
            self._cache[key] = evidence
        return self._cache[key]


@lru_cache(maxsize=1024)
def annotation_types(text: str | None) -> TypeSet:
    """Project supported typeinfo annotations to runtime classes, never eval text."""
    from pyflow.analysis.typeinfo import BuiltinTypeLookup, resolve_annotation
    from pyflow.analysis.typeinfo.core.typesystem import Instance, NoneType, TupleType, UnionType

    def project(t):
        if isinstance(t, UnionType):
            result = TypeSet()
            for item in t.items:
                result = result.join(project(item))
            return result
        if isinstance(t, NoneType):
            return TypeSet.known("NoneType")
        if isinstance(t, TupleType):
            return TypeSet.known("tuple")
        if isinstance(t, Instance) and t.type.raw_type is not None:
            return TypeSet.known(t.type.raw_type.__name__)
        return TypeSet(reasons=frozenset({"unresolved_annotation"}))

    return project(resolve_annotation(text, BuiltinTypeLookup()) if text else None)
