class Counter(dict):
    def __init__(self, iterable=None):
        dict.__init__(self)
        if iterable is not None:
            for elem in iterable:
                self[elem] = self.get(elem, 0) + 1

    def most_common(self, n=None):
        items = list(self.items())
        return items[:n] if n is not None else items

    def elements(self):
        for elem, count in self.items():
            for _ in range(count):
                yield elem

    def update(self, iterable=None, **kwds):
        if iterable is not None:
            for elem in iterable:
                self[elem] = self.get(elem, 0) + 1
        for elem, count in kwds.items():
            self[elem] = self.get(elem, 0) + count

    def subtract(self, iterable=None, **kwds):
        if iterable is not None:
            for elem in iterable:
                self[elem] = self.get(elem, 0) - 1
        for elem, count in kwds.items():
            self[elem] = self.get(elem, 0) - count

    def __add__(self, other):
        result = Counter()
        for k, v in self.items():
            result[k] = v
        for k, v in other.items():
            result[k] = result.get(k, 0) + v
        return result

    def __sub__(self, other):
        result = Counter()
        for k, v in self.items():
            result[k] = v
        return result

    def __or__(self, other):
        result = Counter()
        for k, v in self.items():
            result[k] = v
        for k, v in other.items():
            result[k] = v
        return result

    def __and__(self, other):
        result = Counter()
        for k, v in self.items():
            if k in other:
                result[k] = v
        return result


class defaultdict(dict):
    def __init__(self, default_factory=None, *args, **kwargs):
        self.update(*args, **kwargs)
        self.default_factory = default_factory

    def __missing__(self, key):
        if self.default_factory is None:
            raise KeyError(key)
        self[key] = self.default_factory()
        return self[key]

    def __getitem__(self, key):
        if key in self:
            return self.get(key)
        return self.__missing__(key)


class OrderedDict(dict):
    def __init__(self, *args, **kwargs):
        self.update(*args, **kwargs)

    def move_to_end(self, key, last=True):
        pass

    def popitem(self, last=True):
        for k, v in self.items():
            return (k, v)


class deque:
    def __init__(self, iterable=None, maxlen=None):
        self._items = list(iterable) if iterable is not None else []
        self.maxlen = maxlen

    def append(self, x):
        self._items.append(x)

    def appendleft(self, x):
        self._items.insert(0, x)

    def clear(self):
        self._items.clear()

    def copy(self):
        return deque(self._items, self.maxlen)

    def count(self, x):
        return self._items.count(x)

    def extend(self, iterable):
        self._items.extend(iterable)

    def extendleft(self, iterable):
        for item in iterable:
            self.appendleft(item)

    def index(self, x, start=0, stop=None):
        return self._items.index(x, start, stop)

    def insert(self, i, x):
        self._items.insert(i, x)

    def pop(self):
        return self._items.pop()

    def popleft(self):
        return self._items.pop(0)

    def remove(self, value):
        self._items.remove(value)

    def reverse(self):
        self._items.reverse()

    def rotate(self, n=1):
        for _ in range(n):
            self._items.insert(0, self._items.pop())

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]

    def __setitem__(self, index, value):
        self._items[index] = value

    def __delitem__(self, index):
        del self._items[index]

    def __iter__(self):
        return iter(self._items)


class ChainMap(dict):
    def __init__(self, *maps):
        dict.__init__(self)
        self.maps = list(maps) if maps else [{}]

    def __getitem__(self, key):
        for mapping in self.maps:
            if key in mapping:
                return mapping[key]
        raise KeyError(key)

    def get(self, key, default=None):
        for mapping in self.maps:
            if key in mapping:
                return mapping[key]
        return default

    def __setitem__(self, key, value):
        self.maps[0][key] = value

    def __delitem__(self, key):
        del self.maps[0][key]

    def __iter__(self):
        seen = []
        for mapping in self.maps:
            for key in mapping:
                seen.append(key)
        return iter(seen)

    def keys(self):
        return list(self)

    def values(self):
        return [self[key] for key in self]

    def items(self):
        return [(key, self[key]) for key in self]

    def __contains__(self, key):
        for mapping in self.maps:
            if key in mapping:
                return True
        return False

    def __len__(self):
        return len(self.keys())

    def new_child(self, m=None, **kwargs):
        if m is None:
            m = {}
        m.update(kwargs)
        return ChainMap(m, *self.maps)

    @property
    def parents(self):
        return ChainMap(*self.maps[1:])


class UserDict:
    def __init__(self, dict=None, /, **kwargs):
        self.data = {}
        if dict is not None:
            self.data.update(dict)
        if kwargs:
            self.data.update(kwargs)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, item):
        self.data[key] = item

    def __delitem__(self, key):
        del self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __contains__(self, key):
        return key in self.data

    def get(self, key, default=None):
        return self.data.get(key, default)

    def keys(self):
        return self.data.keys()

    def values(self):
        return self.data.values()

    def items(self):
        return self.data.items()

    def pop(self, key, *args):
        return self.data.pop(key, *args)

    def popitem(self):
        return self.data.popitem()

    def setdefault(self, key, default=None):
        return self.data.setdefault(key, default)

    def update(self, *args, **kwargs):
        self.data.update(*args, **kwargs)

    def clear(self):
        self.data.clear()

    def copy(self):
        return UserDict(self.data.copy())

    def __or__(self, other):
        merged = self.data.copy()
        merged.update(other)
        return UserDict(merged)

    def __ror__(self, other):
        merged = dict(other)
        merged.update(self.data)
        return UserDict(merged)

    def __ior__(self, other):
        self.data.update(other)
        return self


class UserList:
    def __init__(self, initlist=None):
        self.data = []
        if initlist is not None:
            self.data.extend(initlist)

    def __getitem__(self, i):
        return self.data[i]

    def __setitem__(self, i, item):
        self.data[i] = item

    def __delitem__(self, i):
        del self.data[i]

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data)

    def __contains__(self, item):
        return item in self.data

    def append(self, item):
        self.data.append(item)

    def extend(self, other):
        self.data.extend(other)

    def insert(self, i, item):
        self.data.insert(i, item)

    def pop(self, i=-1):
        return self.data.pop(i)

    def remove(self, item):
        self.data.remove(item)

    def clear(self):
        self.data.clear()

    def copy(self):
        return UserList(self.data.copy())


class UserString:
    def __init__(self, seq):
        self.data = str(seq)

    def __str__(self):
        return self.data

    def __repr__(self):
        return repr(self.data)

    def __getitem__(self, index):
        return self.data[index]


def namedtuple(typename, field_names, *, rename=False, defaults=None, module=None):
    """Minimal model: a class whose instances carry the declared fields."""
    # ``_namedtuple_fields`` splits string specs like ``"a, b"`` or ``"a b"``
    # cleanly without character-iterating string literals.
    fields = _namedtuple_fields(field_names)

    class _NamedTuple:
        _fields = fields
        _field_defaults = dict(zip(fields[-len(defaults) :], defaults)) if defaults else {}
        __match_args__ = fields

        def __new__(cls, *args, **kwargs):
            obj = object.__new__(cls)
            # The pointer solver models this helper field-by-field; a loop of
            # dynamic ``setattr`` calls collapsed every field into the generic
            # dynamic-attribute cell.
            _namedtuple_init(obj, field_names, args, kwargs, defaults)
            return obj

        def __iter__(self):
            return iter([getattr(self, name) for name in fields])

        def _asdict(self):
            return {name: getattr(self, name) for name in fields}

        @classmethod
        def _make(cls, iterable):
            return cls(*iterable)

        def _replace(self, **kwargs):
            data = self._asdict()
            data.update(kwargs)
            return type(self)(**data)

        __replace__ = _replace

        def __getitem__(self, index):
            if isinstance(index, slice):
                return tuple([getattr(self, name) for name in fields[index]])
            return getattr(self, fields[index])

    _NamedTuple.__name__ = typename
    return _NamedTuple
