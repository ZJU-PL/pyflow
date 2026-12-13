"""Bundled stub for ``typing``."""

from collections.abc import (
    AsyncGenerator as _AsyncGeneratorABC,
    AsyncIterable as _AsyncIterableABC,
    AsyncIterator as _AsyncIteratorABC,
    Awaitable as _AwaitableABC,
    Callable as _CallableABC,
    Collection as _CollectionABC,
    Container as _ContainerABC,
    Coroutine as _CoroutineABC,
    Hashable as _HashableABC,
    Iterable as _IterableABC,
    Iterator as _IteratorABC,
    Mapping as _MappingABC,
    MutableMapping as _MutableMappingABC,
    MutableSequence as _MutableSequenceABC,
    MutableSet as _MutableSetABC,
    Reversible as _ReversibleABC,
    Sequence as _SequenceABC,
    Set as _AbstractSetABC,
    Sized as _SizedABC,
)

TYPE_CHECKING = False


class _UnionAlias:
    def __init__(self, args):
        self.__args__ = args if isinstance(args, tuple) else (args,)

    def __getitem__(self, parameters):
        return self

    def __call__(self, *args, **kwargs):
        return self

    def __or__(self, other):
        return _UnionAlias((self, other))

    def __ror__(self, other):
        return _UnionAlias((other, self))


class _SpecialForm:
    def __init__(self, name):
        self._name = name

    def __getitem__(self, parameters):
        if self._name in ("Union", "Optional"):
            return _UnionAlias(parameters)
        return self

    def __call__(self, *args, **kwargs):
        return self

    def __or__(self, other):
        return self

    def __ror__(self, other):
        return self


Any = _SpecialForm("Any")
Union = _SpecialForm("Union")
Optional = _SpecialForm("Optional")
Literal = _SpecialForm("Literal")
Final = _SpecialForm("Final")
ClassVar = _SpecialForm("ClassVar")
Annotated = _SpecialForm("Annotated")
Self = _SpecialForm("Self")
Never = _SpecialForm("Never")
NoReturn = _SpecialForm("NoReturn")
Concatenate = _SpecialForm("Concatenate")
TypeGuard = _SpecialForm("TypeGuard")
TypeIs = _SpecialForm("TypeIs")
Unpack = _SpecialForm("Unpack")
Required = _SpecialForm("Required")
NotRequired = _SpecialForm("NotRequired")
ReadOnly = _SpecialForm("ReadOnly")
AnyStr = _SpecialForm("AnyStr")


class _ParamSpecPart:
    def __init__(self, owner):
        self.__origin__ = owner


class TypeVar:
    def __init__(
        self, name, *constraints, bound=None, covariant=False, contravariant=False, default=None
    ):
        self.__name__ = name
        self.__constraints__ = constraints
        self.__bound__ = bound
        self.__covariant__ = covariant
        self.__contravariant__ = contravariant
        self.__default__ = default

    def __or__(self, other):
        return Union


class ParamSpec:
    def __init__(self, name, *, bound=None, covariant=False, contravariant=False, default=None):
        self.__name__ = name
        self.__bound__ = bound
        self.args = _ParamSpecPart(self)
        self.kwargs = _ParamSpecPart(self)


class TypeVarTuple:
    def __init__(self, name, *, default=None):
        self.__name__ = name
        self.__default__ = default

    def __iter__(self):
        yield self


class Generic:
    @classmethod
    def __class_getitem__(cls, params):
        return cls


class Protocol(Generic):
    pass


def runtime_checkable(cls):
    return cls


def NewType(name, tp):
    def new_type(x):
        return x

    new_type.__name__ = name
    new_type.__supertype__ = tp
    return new_type


def cast(typ, val):
    return val


def overload(func):
    return func


def no_type_check(decorator):
    return decorator


def final(f):
    return f


def override(method):
    return method


def dataclass_transform(*args, **kwargs):
    def decorator(cls_or_fn):
        return cls_or_fn

    return decorator


def assert_type(val, typ):
    return val


def assert_never(arg):
    raise AssertionError("Unreachable")


class _NamedTupleMeta(type):
    def __new__(mcs, typename, bases, ns):
        return super().__new__(mcs, typename, bases, ns)


class NamedTuple(tuple):
    def __new__(cls, *args, **kwargs):
        return tuple.__new__(cls, args)


class TypedDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


def is_typeddict(tp):
    return isinstance(tp, type) and issubclass(tp, TypedDict)


def get_type_hints(obj, globalns=None, localns=None, include_extras=False):
    return getattr(obj, "__annotations__", {})


def get_origin(tp):
    return getattr(tp, "__origin__", None)


def get_args(tp):
    return getattr(tp, "__args__", ())


Text = str
List = list
Dict = dict
Tuple = tuple
Set = set
FrozenSet = frozenset
DefaultDict = dict
OrderedDict = dict
Deque = list
Counter = dict
Type = type

Callable = _CallableABC
Sequence = _SequenceABC
MutableSequence = _MutableSequenceABC
Mapping = _MappingABC
MutableMapping = _MutableMappingABC
AbstractSet = _AbstractSetABC
MutableSet = _MutableSetABC
Iterable = _IterableABC
Iterator = _IteratorABC
AsyncIterable = _AsyncIterableABC
AsyncIterator = _AsyncIteratorABC
AsyncGenerator = _AsyncGeneratorABC
Awaitable = _AwaitableABC
Coroutine = _CoroutineABC
Collection = _CollectionABC
Container = _ContainerABC
Hashable = _HashableABC
Sized = _SizedABC
Reversible = _ReversibleABC


class Generator(_IteratorABC):
    def send(self, value):
        return next(self)

    def throw(self, typ, val=None, tb=None):
        return next(self)

    def close(self):
        return None


class ContextManager:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class AsyncContextManager:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class IO:
    def read(self, n=-1):
        return ""

    def write(self, s):
        return 0

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


TextIO = IO
BinaryIO = IO


class Pattern:
    pattern = ""

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class Match:
    def group(self, *args):
        return ""

    def groups(self, default=None):
        return tuple(["", default])

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class SupportsInt(Protocol):
    def __int__(self):
        return 0


class SupportsFloat(Protocol):
    def __float__(self):
        return 0.0


class SupportsComplex(Protocol):
    def __complex__(self):
        return 0j


class SupportsBytes(Protocol):
    def __bytes__(self):
        return b""


class SupportsIndex(Protocol):
    def __index__(self):
        return 0


class SupportsAbs(Protocol):
    def __abs__(self):
        return self


class SupportsRound(Protocol):
    def __round__(self, ndigits=0):
        return self
