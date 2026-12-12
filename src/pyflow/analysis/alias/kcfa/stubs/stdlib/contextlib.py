class _ContextManager:
    def __init__(self, value, gen=None):
        self._value = value
        self._gen = gen

    def __enter__(self):
        return self._value

    def __exit__(self, exc_type, exc, tb):
        if self._gen is not None and exc is not None:
            self._gen.throw(exc)
        return False


def contextmanager(func):
    def wrapper(*args, **kwargs):
        gen = func(*args, **kwargs)
        return _ContextManager(next(gen), gen)

    wrapper.__wrapped__ = func
    return wrapper


class suppress:
    def __init__(self, *exceptions):
        self._exceptions = exceptions

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, self._exceptions)


class redirect_stdout:
    def __init__(self, target):
        self._target = target

    def __enter__(self):
        return self._target

    def __exit__(self, exc_type, exc, tb):
        return False


class redirect_stderr:
    def __init__(self, target):
        self._target = target

    def __enter__(self):
        return self._target

    def __exit__(self, exc_type, exc, tb):
        return False


class closing:
    def __init__(self, thing):
        self._thing = thing

    def __enter__(self):
        return self._thing

    def __exit__(self, exc_type, exc, tb):
        self._thing.close()
        return False


class ExitStack:
    def __init__(self):
        self._stack = []
        self._callbacks = []
        self._exits = []

    def callback(self, callback, /, *args, **kwargs):
        self._callbacks.append((callback, args, kwargs))
        return callback

    def push(self, exit):
        self._exits.append(exit)
        return exit

    def pop_all(self):
        return ExitStack()

    def enter_context(self, cm):
        result = cm.__enter__()
        self._stack.append(cm)
        return result

    def close(self):
        self.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        for cb, args, kwargs in self._callbacks:
            cb(*args, **kwargs)
        for item in self._exits:
            getattr(item, "__exit__", item)(exc_type, exc, tb)
        for cm in self._stack:
            cm.__exit__(exc_type, exc, tb)
        return False


class AsyncExitStack:
    def __init__(self):
        self._stack = []
        self._callbacks = []
        self._async_callbacks = []
        self._exits = []
        self._async_exits = []
        self._sync_cms = []

    def callback(self, callback, /, *args, **kwargs):
        self._callbacks.append((callback, args, kwargs))
        return callback

    def push_async_callback(self, callback, /, *args, **kwargs):
        self._async_callbacks.append((callback, args, kwargs))
        return callback

    def push(self, exit):
        self._exits.append(exit)
        return exit

    def push_async_exit(self, exit):
        self._async_exits.append(exit)
        return exit

    def enter_context(self, cm):
        result = cm.__enter__()
        self._sync_cms.append(cm)
        return result

    async def enter_async_context(self, cm):
        result = await cm.__aenter__()
        self._stack.append(cm)
        return result

    async def aclose(self):
        await self.__aexit__(None, None, None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type=None, exc=None, tb=None):
        for cb, args, kwargs in self._callbacks:
            cb(*args, **kwargs)
        for cb, args, kwargs in self._async_callbacks:
            await cb(*args, **kwargs)
        for item in self._exits:
            getattr(item, "__exit__", item)(exc_type, exc, tb)
        for item in self._async_exits:
            await getattr(item, "__aexit__", item)(exc_type, exc, tb)
        for cm in self._sync_cms:
            cm.__exit__(exc_type, exc, tb)
        for cm in self._stack:
            await cm.__aexit__(exc_type, exc, tb)
        return False


class AbstractContextManager:
    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc_val=None, exc_tb=None):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class AbstractAsyncContextManager:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type=None, exc_val=None, exc_tb=None):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class nullcontext(AbstractContextManager, AbstractAsyncContextManager):
    def __init__(self, enter_result=None):
        self.enter_result = enter_result

    def __enter__(self):
        return self.enter_result

    def __exit__(self, *excinfo):
        return None

    async def __aenter__(self):
        return self.enter_result

    async def __aexit__(self, *excinfo):
        return None


class chdir(AbstractContextManager):
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return None

    def __exit__(self, *excinfo):
        return None


class asynccontextmanager:
    def __init__(self, func):
        self.func = func
        self.__wrapped__ = func

    def __call__(self, *args, **kwargs):
        return _AsyncContextManager(self.func(*args, **kwargs))


class _AsyncContextManager:
    def __init__(self, gen):
        self._gen = gen

    async def __aenter__(self):
        return await self._gen.__anext__()

    async def __aexit__(self, exc_type=None, exc=None, tb=None):
        return False
