class partial:
    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.keywords = kwargs
        self.kwargs = kwargs

    def __call__(self, *a, **kw):
        return self.func(*self.args, *a, **self.keywords, **kw)


class _CacheInfo:
    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.maxsize = 128
        self.currsize = 0


def _wrap_lru_cache(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    wrapper.__wrapped__ = func
    wrapper.cache_info = lambda: _CacheInfo()
    wrapper.cache_clear = lambda: None
    return wrapper


def lru_cache(maxsize=128, typed=False):
    return _wrap_lru_cache


def cache(user_function):
    return _wrap_lru_cache(user_function)


def wraps(wrapped, assigned=None, updated=None):
    def decorator(wrapper):
        wrapper.__wrapped__ = wrapped
        wrapper.__name__ = wrapped.__name__
        return wrapper

    return decorator


def reduce(function, iterable, initializer=None):
    it = iter(iterable)
    if initializer is None:
        value = next(it)
    else:
        value = initializer
    for element in it:
        value = function(value, element)
    return value


def update_wrapper(wrapper, wrapped, assigned=None, updated=None):
    wrapper.__wrapped__ = wrapped
    wrapper.__name__ = wrapped.__name__
    return wrapper


def cached_property(func):
    class _CachedProperty:
        def __init__(self, f):
            self.func = f
            self.__wrapped__ = f

        def __get__(self, obj, objtype=None):
            return self.func(obj)

    return _CachedProperty(func)


def singledispatch(func):
    registered = []

    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        for implementation in registered:
            result = implementation(*args, **kwargs)
        return result

    def register(cls, func=None):
        if func is not None:
            registered.append(func)
            return func
        if not isinstance(cls, type) and callable(cls):
            registered.append(cls)
            return cls

        def decorator(implementation):
            registered.append(implementation)
            return implementation

        return decorator

    wrapper.__wrapped__ = func
    wrapper.register = register
    return wrapper


def cmp_to_key(mycmp):
    class K:
        def __init__(self, obj):
            self.obj = obj

        def __lt__(self, other):
            return mycmp(self.obj, other.obj) < 0

    return K


def total_ordering(cls):
    if not hasattr(cls, "__gt__"):

        def __gt__(self, other):
            return not (self < other) and not (self == other)

        cls.__gt__ = __gt__
    if not hasattr(cls, "__le__"):

        def __le__(self, other):
            return (self < other) or (self == other)

        cls.__le__ = __le__
    if not hasattr(cls, "__ge__"):

        def __ge__(self, other):
            return not (self < other) or (self == other)

        cls.__ge__ = __ge__
    return cls


class singledispatchmethod:
    """Descriptor wrapper matching ``functools.singledispatchmethod``."""

    def __init__(self, func):
        self.func = func
        self.registered = []

    def register(self, cls, func=None):
        if func is not None:
            self.registered.append(func)
            return func
        if not isinstance(cls, type) and (
            callable(cls) or isinstance(cls, (classmethod, staticmethod)) or hasattr(cls, "__get__")
        ):
            self.registered.append(cls)
            return cls

        def decorator(implementation):
            self.registered.append(implementation)
            return implementation

        return decorator

    def __get__(self, obj, owner=None):
        if obj is None and owner is None:
            return self

        def wrapper(*args, **kwargs):
            result = self.func.__get__(obj, owner)(*args, **kwargs)
            for implementation in self.registered:
                result = implementation.__get__(obj, owner)(*args, **kwargs)
            return result

        wrapper.register = self.register
        return wrapper


class partialmethod:
    """Descriptor wrapper matching ``functools.partialmethod``."""

    def __init__(self, func, *args, **keywords):
        self.func = func
        self.args = args
        self.keywords = keywords

    def __get__(self, obj, cls=None):
        if obj is None:

            def _method(*args, **keywords):
                if args:
                    return self.func(args[0], *self.args, *args[1:], **self.keywords, **keywords)
                return self.func(obj, *self.args, **self.keywords, **keywords)

            return _method

        def _bound(*args, **keywords):
            return self.func(obj, *self.args, *args, **self.keywords, **keywords)

        return _bound
