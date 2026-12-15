"""AST-free, immutable BasicBlock SSA IR for k-CFA and abstract interpretation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields
from enum import Enum
from functools import cached_property
from typing import Any, Dict, FrozenSet, Iterable, Literal, Optional, Set, Tuple, Union

from .source_span import SourceSpan

__all__ = [
    "AllocDict",
    "AllocSequence",
    "AllocSlice",
    "Annotate",
    "AssignConst",
    "Await",
    "BasicBlock",
    "BinaryOp",
    "BinaryOpKind",
    "BlockId",
    "Branch",
    "Call",
    "ClassFieldSpec",
    "ClassMetadata",
    "CompareOp",
    "CompareOpKind",
    "ConstOperand",
    "ContainerKind",
    "Copy",
    "DeleteAttr",
    "DeleteSubscr",
    "DeleteVar",
    "ExceptionEdge",
    "Exit",
    "FormatString",
    "FormattedPart",
    "FuncMetadata",
    "GuardFact",
    "GuardNarrow",
    "IRInstr",
    "IRScopeGraph",
    "ImportModule",
    "Jump",
    "LoadAttr",
    "LoadSubscr",
    "MakeClass",
    "MakeFunc",
    "Operand",
    "ParamSpec",
    "Phi",
    "Raise",
    "Reg",
    "Return",
    "ScopeLexicalInfo",
    "StorageKind",
    "StoreAttr",
    "StoreSubscr",
    "Terminator",
    "TruthCheck",
    "TypeParamSpec",
    "UnaryOp",
    "UnaryOpKind",
    "WrapExceptionGroup",
    "Yield",
    "assert_valid_scope_graph",
    "verify_scope_graph",
]

BlockId = int
_EMPTY_SPAN = SourceSpan()


class StorageKind(Enum):
    """Storage classification separating SSA registers from mutable/shared slots."""

    LOCAL_SSA = "local_ssa"
    TEMPORARY = "temporary"
    PARAM = "param"
    GLOBAL_SLOT = "global_slot"
    CELL_SLOT = "cell_slot"
    CLASS_SLOT = "class_slot"


class ContainerKind(Enum):
    LIST = "list"
    TUPLE = "tuple"
    SET = "set"


class UnaryOpKind(Enum):
    POS = "__pos__"
    NEG = "__neg__"
    NOT = "not"
    INVERT = "__invert__"


class BinaryOpKind(Enum):
    ADD = "__add__"
    SUB = "__sub__"
    MULT = "__mul__"
    DIV = "__truediv__"
    FLOORDIV = "__floordiv__"
    MOD = "__mod__"
    POW = "__pow__"
    LSHIFT = "__lshift__"
    RSHIFT = "__rshift__"
    BITOR = "__or__"
    BITXOR = "__xor__"
    BITAND = "__and__"
    MATMULT = "__matmul__"


class CompareOpKind(Enum):
    EQ = "__eq__"
    NE = "__ne__"
    LT = "__lt__"
    LE = "__le__"
    GT = "__gt__"
    GE = "__ge__"
    IN = "__contains__"
    NOT_IN = "not_in"
    IS = "is"
    IS_NOT = "is_not"


@dataclass(frozen=True, eq=False)
class Reg:
    """Symbolic value register or shared environment slot."""

    name: str
    version: Optional[int] = None
    storage: StorageKind = StorageKind.LOCAL_SSA
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_cached_hash", hash((self.name, self.version, self.storage.value))
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not Reg:
            return False
        return (
            self._cached_hash == other._cached_hash
            and self.name == other.name
            and self.version == other.version
            and self.storage is other.storage
        )

    def __str__(self) -> str:
        base = f"{self.name}@{self.version}" if self.version is not None else self.name
        if self.storage in (StorageKind.GLOBAL_SLOT, StorageKind.CELL_SLOT, StorageKind.CLASS_SLOT):
            return f"{self.storage.value}:{base}"
        return base


@dataclass(frozen=True, eq=False)
class ConstOperand:
    """Typed constant operand distinguishing ``0`` vs ``False`` and ``1`` vs ``True``."""

    value: Any
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_hash", hash((type(self.value), self.value)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not ConstOperand:
            return False
        return type(self.value) is type(other.value) and self.value == other.value

    def __str__(self) -> str:
        return f"const({self.value!r})"


Operand = Union[Reg, ConstOperand]


@dataclass(frozen=True)
class GuardFact:
    """Flow-sensitive type/None/callable narrowing derived along a branch edge."""

    var: Reg
    exclude_none: bool = False
    include_types: Tuple[Reg, ...] = ()
    exclude_types: Tuple[Reg, ...] = ()
    require_callable: bool = False


@dataclass(frozen=True)
class FormattedPart:
    """One formatted interpolation component inside a ``FormatString``."""

    value: Operand
    format_spec: Optional[Operand] = None
    conversion: int = -1


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: Literal["posonly", "pos_or_kw", "vararg", "kwonly", "varkw"] = "pos_or_kw"
    has_default: bool = False
    default: Optional[Operand] = None
    annotation: Optional[Operand] = None
    annotation_text: Optional[str] = None


@dataclass(frozen=True)
class TypeParamSpec:
    name: str
    kind: Literal["typevar", "paramspec", "typevartuple"] = "typevar"
    bounds: Tuple[Operand, ...] = ()
    default: Optional[Operand] = None


@dataclass(frozen=True)
class ScopeLexicalInfo:
    """Lexical binding, capture, and declaration summary for a scope."""

    qualname: str
    name: str
    kind: Literal["module", "function", "class"]
    span: SourceSpan = _EMPTY_SPAN
    arg_names: FrozenSet[str] = frozenset()
    locals: FrozenSet[str] = frozenset()
    globals: FrozenSet[str] = frozenset()
    nonlocals: FrozenSet[str] = frozenset()
    cell_vars: FrozenSet[str] = frozenset()
    free_vars: FrozenSet[str] = frozenset()
    definitely_declared_names: FrozenSet[str] = frozenset()
    single_write_globals: FrozenSet[str] = frozenset()
    implicit_globals: FrozenSet[str] = frozenset()
    has_dynamic_exec: bool = False
    docstring: Optional[str] = None
    loaded_names: FrozenSet[str] = frozenset()
    non_descriptor_loaded_names: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class FuncMetadata:
    params: Tuple[ParamSpec, ...] = ()
    type_params: Tuple[TypeParamSpec, ...] = ()
    return_annotation: Optional[Operand] = None
    return_annotation_text: Optional[str] = None
    decorators: Tuple[Operand, ...] = ()
    decorator_labels: Tuple[str, ...] = ()
    is_async: bool = False
    is_generator: bool = False
    is_lambda: bool = False
    is_method: bool = False
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_property_getter: bool = False
    is_property_setter: bool = False
    is_property_deleter: bool = False
    is_overload: bool = False
    is_stub_body: bool = False


@dataclass(frozen=True)
class ClassFieldSpec:
    """AST-free class field/enum declaration summary computed at lowering time."""

    name: str
    has_annotation: bool = False
    is_classvar: bool = False
    is_initvar: bool = False
    has_default: bool = False
    has_factory_call: bool = False
    init: bool = True
    kw_only: bool = False
    factory_name: Optional[str] = None
    default_name: Optional[str] = None
    has_default_const: bool = False
    default_const_value: Any = None
    alias_of: Optional[str] = None
    enum_value_tuple_len: Optional[int] = None


@dataclass(frozen=True)
class ClassMetadata:
    bases: Tuple[Tuple[Operand, bool], ...] = ()
    raw_base_texts: Tuple[str, ...] = ()
    keywords: Tuple[Tuple[Optional[str], Operand], ...] = ()
    metaclass_text: Optional[str] = None
    decorators: Tuple[Operand, ...] = ()
    decorator_labels: Tuple[str, ...] = ()
    type_params: Tuple[TypeParamSpec, ...] = ()
    is_dataclass: bool = False
    is_namedtuple: bool = False
    is_typeddict: bool = False
    is_protocol: bool = False
    defines_init: bool = False
    fields: Tuple[ClassFieldSpec, ...] = ()
    match_args: Optional[Tuple[str, ...]] = None
    dataclass_decorator_mask: Tuple[bool, ...] = ()


class IRInstr:
    """Base marker for AST-free canonical IR instructions."""

    span: SourceSpan

    def __str__(self) -> str:
        loc = f"@{self.span.lineno}:{self.span.col_offset}" if self.span.lineno > 0 else ""
        if isinstance(self, Call) and self.span.label:
            if self.target is not None:
                return f"{self.target} = {self.span.label}"
            return self.span.label
        op_name = type(self).__name__
        tgt = getattr(self, "target", None)
        if tgt is not None:
            return f"{op_name}({tgt}){loc}"
        return f"{op_name}{loc}"


@dataclass(frozen=True)
class Phi(IRInstr):
    target: Reg
    incoming: Tuple[Tuple[BlockId, Operand], ...] = ()
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class AssignConst(IRInstr):
    target: Reg
    value: ConstOperand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Copy(IRInstr):
    target: Reg
    src: Reg
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class WrapExceptionGroup(IRInstr):
    target: Reg
    exc: Reg
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class GuardNarrow(IRInstr):
    target: Reg
    src: Reg
    guard: GuardFact
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class AllocSequence(IRInstr):
    target: Reg
    kind: ContainerKind
    elements: Tuple[Tuple[Operand, bool], ...] = ()
    span: SourceSpan = _EMPTY_SPAN

    # Each element can produce several constraints keyed by this instruction.
    # Cache only on demand, outside the dataclass fields and serialized state.
    @cached_property
    def _literal_hash(self) -> int:
        return hash((self.target, self.kind, self.elements, self.span))

    def __hash__(self) -> int:
        return self._literal_hash

    def __getstate__(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class AllocDict(IRInstr):
    target: Reg
    entries: Tuple[Tuple[Optional[Operand], Operand], ...] = ()
    span: SourceSpan = _EMPTY_SPAN

    # Like AllocSequence, avoid rehashing every entry for every store.
    @cached_property
    def _literal_hash(self) -> int:
        return hash((self.target, self.entries, self.span))

    def __hash__(self) -> int:
        return self._literal_hash

    def __getstate__(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class AllocSlice(IRInstr):
    target: Reg
    lower: Optional[Operand] = None
    upper: Optional[Operand] = None
    step: Optional[Operand] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class FormatString(IRInstr):
    target: Reg
    parts: Tuple[FormattedPart, ...] = ()
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class MakeFunc(IRInstr):
    target: Reg
    scope_qualname: str
    defaults: Tuple[Operand, ...] = ()
    kw_defaults: Tuple[Tuple[str, Operand], ...] = ()
    decorators: Tuple[Operand, ...] = ()
    type_param_values: Tuple[Operand, ...] = ()
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class MakeClass(IRInstr):
    target: Reg
    scope_qualname: str
    bases: Tuple[Tuple[Operand, bool], ...] = ()
    keywords: Tuple[Tuple[Optional[str], Operand], ...] = ()
    decorators: Tuple[Operand, ...] = ()
    type_param_values: Tuple[Operand, ...] = ()
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class LoadAttr(IRInstr):
    target: Reg
    base: Operand
    attr: str
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class StoreAttr(IRInstr):
    base: Operand
    attr: str
    value: Operand
    annotation_text: Optional[str] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class DeleteAttr(IRInstr):
    base: Operand
    attr: str
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class LoadSubscr(IRInstr):
    target: Reg
    base: Operand
    index: Operand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class StoreSubscr(IRInstr):
    base: Operand
    index: Operand
    value: Operand
    annotation_text: Optional[str] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class DeleteSubscr(IRInstr):
    base: Operand
    index: Operand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class UnaryOp(IRInstr):
    target: Reg
    op: UnaryOpKind
    operand: Operand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class BinaryOp(IRInstr):
    target: Reg
    op: BinaryOpKind
    left: Operand
    right: Operand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class CompareOp(IRInstr):
    target: Reg
    op: CompareOpKind
    left: Operand
    right: Operand
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class TruthCheck(IRInstr):
    value: Operand
    target: Optional[Reg] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Call(IRInstr):
    callee: Operand
    pos_args: Tuple[Tuple[Operand, bool], ...] = ()
    kw_args: Tuple[Tuple[Optional[str], Operand], ...] = ()
    target: Optional[Reg] = None
    is_optional: bool = False
    is_synthetic: bool = False
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Await(IRInstr):
    value: Operand
    target: Optional[Reg] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Yield(IRInstr):
    value: Optional[Operand] = None
    target: Optional[Reg] = None
    is_yield_from: bool = False
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class ImportModule(IRInstr):
    module: Optional[str]
    names: Tuple[Tuple[str, Optional[str]], ...]
    target: Optional[Reg] = None
    level: int = 0
    is_star: bool = False
    span: SourceSpan = _EMPTY_SPAN

    @property
    def name(self) -> str:
        return self.names[0][0] if self.names else ""

    @property
    def asname(self) -> Optional[str]:
        return self.names[0][1] if self.names else None


@dataclass(frozen=True)
class Annotate(IRInstr):
    target: Reg
    annotation: Optional[Operand] = None
    annotation_text: Optional[str] = None
    has_value: bool = False
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class DeleteVar(IRInstr):
    name: str
    storage: StorageKind = StorageKind.LOCAL_SSA
    span: SourceSpan = _EMPTY_SPAN


class Terminator(IRInstr):
    """Base marker for basic-block control-flow terminators."""

    span: SourceSpan


@dataclass(frozen=True)
class Jump(Terminator):
    target: BlockId
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Branch(Terminator):
    cond: Operand
    true_target: BlockId
    false_target: BlockId
    true_guards: Tuple[GuardFact, ...] = ()
    false_guards: Tuple[GuardFact, ...] = ()
    is_nondet: bool = False
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Return(Terminator):
    value: Optional[Operand] = None
    in_finally: bool = False
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Raise(Terminator):
    exc: Optional[Operand] = None
    cause: Optional[Operand] = None
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class Exit(Terminator):
    span: SourceSpan = _EMPTY_SPAN


@dataclass(frozen=True)
class ExceptionEdge:
    """Explicit CFG exception-handling region mapping blocks to a handler entry block."""

    protected_blocks: FrozenSet[BlockId]
    handler_block: BlockId
    exc_types: Tuple[Operand, ...] = ()
    is_with_cleanup: bool = False
    is_trystar: bool = False
    is_finally: bool = False


@dataclass(frozen=True, eq=False)
class BasicBlock:
    """A single basic block of canonical instructions ending in a terminator."""

    block_id: BlockId
    instrs: Tuple[IRInstr, ...] = ()
    terminator: Terminator = field(default_factory=Exit)
    label: str = ""
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_cached_hash",
            hash((self.block_id, self.instrs, self.terminator, self.label)),
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, BasicBlock) or self._cached_hash != other._cached_hash:
            return False
        return (
            self.block_id == other.block_id
            and self.instrs == other.instrs
            and self.terminator == other.terminator
            and self.label == other.label
        )

    def phis(self) -> Tuple[Phi, ...]:
        return tuple(ins for ins in self.instrs if isinstance(ins, Phi))

    def non_phis(self) -> Tuple[IRInstr, ...]:
        return tuple(ins for ins in self.instrs if not isinstance(ins, Phi))


@dataclass(frozen=True)
class _CanonicalArg:
    arg: str


@dataclass(frozen=True)
class _CanonicalArgsView:
    posonlyargs: Tuple[_CanonicalArg, ...] = ()
    args: Tuple[_CanonicalArg, ...] = ()
    vararg: Optional[_CanonicalArg] = None
    kwonlyargs: Tuple[_CanonicalArg, ...] = ()
    kw_defaults: Tuple[Optional[Operand], ...] = ()
    kwarg: Optional[_CanonicalArg] = None
    defaults: Tuple[Operand, ...] = ()


@dataclass(frozen=True, eq=False)
class IRScopeGraph:
    """Complete AST-free BasicBlock SSA representation for one Python scope."""

    lexical: ScopeLexicalInfo
    blocks: Tuple[BasicBlock, ...]
    entry_block: BlockId = 0
    exception_edges: Tuple[ExceptionEdge, ...] = ()
    func_meta: Optional[FuncMetadata] = None
    class_meta: Optional[ClassMetadata] = None
    subscopes: Tuple["IRScopeGraph", ...] = ()
    exit_live_regs: Tuple[Reg, ...] = ()
    deferred: bool = False

    def __str__(self) -> str:
        kind = self.lexical.kind
        if kind == "module":
            return self.name
        if kind == "class":
            decs = ", ".join(self.class_meta.decorator_labels) if self.class_meta else ""
            if decs:
                return f"class [{decs}] {self.name}"
            return f"class {self.name}"
        meta = self.func_meta
        if meta is not None and meta.is_lambda:
            params = []
            for param in meta.params:
                if param.kind == "vararg":
                    params.append(f"*{param.name}")
                elif param.kind == "varkw":
                    params.append(f"**{param.name}")
                else:
                    params.append(param.name)
            return f"lambda {', '.join(params)}"
        params: List[str] = []
        decrs_list: List[str] = []
        is_async = False
        if meta is not None:
            is_async = meta.is_async
            decrs_list = list(meta.decorator_labels)
            if meta.is_overload and not any(
                d == "overload" or d.endswith(".overload") for d in decrs_list
            ):
                decrs_list.append("overload")
            for param in meta.params:
                if param.kind == "vararg":
                    params.append(f"*{param.name}")
                elif param.kind == "varkw":
                    params.append(f"**{param.name}")
                else:
                    params.append(param.name)
        args = ", ".join(params)
        decrs = ", ".join(decrs_list)
        if decrs:
            fn_repr = f"fn [{decrs}] {self.name}({args})"
        else:
            fn_repr = f"fn {self.name}({args})"
        if is_async:
            fn_repr = f"async {fn_repr}"
        return fn_repr

    @property
    def qualname(self) -> str:
        return self.lexical.qualname

    @property
    def name(self) -> str:
        return self.lexical.name

    @property
    def span(self) -> SourceSpan:
        return self.lexical.span

    @property
    def filename(self) -> str:
        return self.lexical.span.filename

    @property
    def is_async(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_async)

    @property
    def is_generator(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_generator)

    @property
    def is_static_method(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_staticmethod)

    @property
    def is_class_method(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_classmethod)

    @property
    def is_getter(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_property_getter)

    @property
    def is_setter(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_property_setter)

    @property
    def is_deleter(self) -> bool:
        return bool(self.func_meta and self.func_meta.is_property_deleter)

    @property
    def is_instance_method(self) -> bool:
        return bool(
            self.func_meta
            and self.func_meta.is_method
            and not self.func_meta.is_staticmethod
            and not self.func_meta.is_classmethod
        )

    @property
    def args(self) -> _CanonicalArgsView:
        meta = self.func_meta
        if meta is None:
            return _CanonicalArgsView()
        posonly = tuple(_CanonicalArg(p.name) for p in meta.params if p.kind == "posonly")
        pos_or_kw = tuple(_CanonicalArg(p.name) for p in meta.params if p.kind == "pos_or_kw")
        kwonly = tuple(_CanonicalArg(p.name) for p in meta.params if p.kind == "kwonly")
        vararg = next((_CanonicalArg(p.name) for p in meta.params if p.kind == "vararg"), None)
        varkw = next((_CanonicalArg(p.name) for p in meta.params if p.kind == "varkw"), None)
        defaults = tuple(
            p.default
            for p in meta.params
            if p.kind in ("posonly", "pos_or_kw") and p.has_default and p.default is not None
        )
        kw_defaults = tuple(
            p.default if p.has_default else None for p in meta.params if p.kind == "kwonly"
        )
        return _CanonicalArgsView(
            posonlyargs=posonly,
            args=pos_or_kw,
            vararg=vararg,
            kwonlyargs=kwonly,
            kw_defaults=kw_defaults,
            kwarg=varkw,
            defaults=defaults,
        )

    def get_name(self) -> str:
        return self.lexical.name

    def get_qualname(self) -> str:
        return self.lexical.qualname

    def get_filename(self) -> str:
        return self.lexical.span.filename

    def get_arg_names(self) -> Set[str]:
        return set(self.lexical.arg_names)

    def get_locals(self) -> Set[str]:
        return set(self.lexical.locals)

    def get_global_vars(self) -> Set[str]:
        return set(self.lexical.globals)

    def get_nonlocal_vars(self) -> Set[str]:
        return set(self.lexical.nonlocals)

    def get_cell_vars(self) -> Set[str]:
        return set(self.lexical.cell_vars)

    def get_free_vars(self) -> Set[str]:
        return set(self.lexical.free_vars)

    def get_definitely_declared_names(self) -> Set[str]:
        return set(self.lexical.definitely_declared_names)

    def iter_all_scopes(self) -> Iterable["IRScopeGraph"]:
        yield self
        for sub in self.subscopes:
            yield from sub.iter_all_scopes()

    def exit_blocks(self) -> Tuple[BlockId, ...]:
        return tuple(
            blk.block_id for blk in self.blocks if isinstance(blk.terminator, (Return, Raise, Exit))
        )

    def block_map(self) -> Dict[BlockId, BasicBlock]:
        return {blk.block_id: blk for blk in self.blocks}

    def normal_successors(self, block_id: BlockId) -> Tuple[BlockId, ...]:
        blk = self.block_map().get(block_id)
        if blk is None:
            return ()
        term = blk.terminator
        if isinstance(term, Jump):
            return (term.target,)
        if isinstance(term, Branch):
            return (term.true_target, term.false_target)
        return ()

    def exception_successors(self, block_id: BlockId) -> Tuple[BlockId, ...]:
        return tuple(
            edge.handler_block for edge in self.exception_edges if block_id in edge.protected_blocks
        )

    def predecessors(self) -> Dict[BlockId, Set[BlockId]]:
        preds: Dict[BlockId, Set[BlockId]] = {blk.block_id: set() for blk in self.blocks}
        for blk in self.blocks:
            for succ in self.normal_successors(blk.block_id):
                preds.setdefault(succ, set()).add(blk.block_id)
            for succ in self.exception_successors(blk.block_id):
                preds.setdefault(succ, set()).add(blk.block_id)
        return preds

    def iter_instrs(self) -> Iterable[Tuple[BlockId, IRInstr]]:
        for blk in self.blocks:
            for ins in blk.instrs:
                yield blk.block_id, ins

    def verify(self, *, recursive: bool = True) -> Tuple[str, ...]:
        return verify_scope_graph(self, recursive=recursive)


def _contains_ast_instance(value: Any) -> bool:
    import ast

    stack = [value]
    seen_ids: Set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (str, int, float, bool, bytes, Enum)):
            continue
        if isinstance(cur, ast.AST):
            return True
        obj_id = id(cur)
        if obj_id in seen_ids:
            continue
        seen_ids.add(obj_id)
        if isinstance(cur, (tuple, list, set, frozenset)):
            stack.extend(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif hasattr(cur, "__dataclass_fields__"):
            for f in fields(cur):
                stack.append(getattr(cur, f.name))
    return False


def verify_scope_graph(graph: IRScopeGraph, *, recursive: bool = True) -> Tuple[str, ...]:
    """Validate structural, AST-freedom, CFG closure, and SSA invariants."""
    violations: list[str] = []
    label = graph.qualname

    if graph.deferred:
        if graph.lexical.kind != "function":
            violations.append(f"{label}: only function scopes may be deferred")
        if graph.blocks:
            violations.append(f"{label}: deferred stub must have empty blocks")
        if graph.exception_edges:
            violations.append(f"{label}: deferred stub must have empty exception_edges")
        if graph.subscopes:
            violations.append(f"{label}: deferred stub must have empty subscopes")
        if _contains_ast_instance(graph.lexical):
            violations.append(f"{label}: deferred lexical embeds ast.AST node")
        if _contains_ast_instance(graph.func_meta):
            violations.append(f"{label}: deferred func_meta embeds ast.AST node")
        return tuple(violations)

    if not graph.blocks:
        violations.append(f"{label}: empty blocks tuple")
        return tuple(violations)

    bmap: Dict[BlockId, BasicBlock] = {}
    for blk in graph.blocks:
        if blk.block_id in bmap:
            violations.append(f"{label}: duplicate block_id {blk.block_id}")
        bmap[blk.block_id] = blk

    if graph.entry_block not in bmap:
        violations.append(f"{label}: missing entry block {graph.entry_block}")

    preds = graph.predecessors()
    seen_local_defs: Set[Tuple[str, int]] = set()

    for blk in graph.blocks:
        if _contains_ast_instance(blk):
            violations.append(f"{label}: block B{blk.block_id} embeds ast.AST node")
        saw_non_phi = False
        for ins in blk.instrs:
            if isinstance(ins, Phi):
                if saw_non_phi:
                    violations.append(f"{label}: B{blk.block_id} has Phi after non-Phi instruction")
                blk_preds = preds.get(blk.block_id, set())
                for pred_id, _op in ins.incoming:
                    if pred_id not in blk_preds:
                        violations.append(
                            f"{label}: B{blk.block_id} Phi references non-predecessor B{pred_id}"
                        )
            else:
                saw_non_phi = True

            target = None if isinstance(ins, Annotate) else getattr(ins, "target", None)
            if (
                isinstance(target, Reg)
                and target.storage is StorageKind.LOCAL_SSA
                and target.version is not None
            ):
                key = (target.name, target.version)
                if key in seen_local_defs:
                    violations.append(
                        f"{label}: duplicate SSA definition for {target.name}@{target.version}"
                    )
                seen_local_defs.add(key)

        term = blk.terminator
        if isinstance(term, Jump):
            if term.target not in bmap:
                violations.append(f"{label}: B{blk.block_id} jumps to missing B{term.target}")
        elif isinstance(term, Branch):
            if term.true_target not in bmap or term.false_target not in bmap:
                violations.append(f"{label}: B{blk.block_id} branches to missing block")

    for edge in graph.exception_edges:
        if edge.handler_block not in bmap:
            violations.append(
                f"{label}: ExceptionEdge targets missing handler B{edge.handler_block}"
            )
        for pblk in edge.protected_blocks:
            if pblk not in bmap:
                violations.append(f"{label}: ExceptionEdge protects missing block B{pblk}")

    if recursive:
        for sub in graph.subscopes:
            violations.extend(verify_scope_graph(sub, recursive=True))

    return tuple(violations)


def assert_valid_scope_graph(graph: IRScopeGraph, *, recursive: bool = True) -> None:
    violations = verify_scope_graph(graph, recursive=recursive)
    if violations:
        raise AssertionError("Canonical IRScopeGraph violations:\n  " + "\n  ".join(violations))
