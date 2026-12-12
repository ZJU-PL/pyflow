class _ABCType:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

    @classmethod
    def __subclasshook__(cls, C):
        return NotImplemented


class Awaitable(_ABCType):
    pass


class Coroutine(Awaitable):
    pass


class AsyncIterable(_ABCType):
    pass


class AsyncIterator(AsyncIterable):
    pass


class AsyncGenerator(AsyncIterator):
    pass


class Hashable(_ABCType):
    pass


class Iterable(_ABCType):
    pass


class Iterator(Iterable):
    pass


class Reversible(Iterable):
    pass


class Generator(Iterator):
    pass


class Sized(_ABCType):
    pass


class Container(_ABCType):
    pass


class Collection(Sized, Iterable, Container):
    pass


class Callable(_ABCType):
    pass


class Set(Collection):
    pass


class MutableSet(Set):
    pass


class Mapping(Collection):
    pass


class MutableMapping(Mapping):
    pass


class MappingView(Sized):
    pass


class KeysView(MappingView, Set):
    pass


class ItemsView(MappingView, Set):
    pass


class ValuesView(MappingView, Collection):
    pass


class Sequence(Reversible, Collection):
    pass


class MutableSequence(Sequence):
    pass


class ByteString(Sequence):
    pass


class Buffer(_ABCType):
    pass
