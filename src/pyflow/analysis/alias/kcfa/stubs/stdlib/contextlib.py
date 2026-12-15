class ContextDecorator:
    def _recreate_cm(self):
        return self

    def __call__(self, func):
        def wrapped(*args, **kwargs):
            with self._recreate_cm():
                return func(*args, **kwargs)

        wrapped.__wrapped__ = func
        return wrapped


class AsyncContextDecorator:
    def _recreate_cm(self):
        return self

    def __call__(self, func):
        async def wrapped(*args, **kwargs):
            async with self._recreate_cm():
                return await func(*args, **kwargs)

        wrapped.__wrapped__ = func
        return wrapped


class _ContextManager(ContextDecorator):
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


class aclosing:
    def __init__(self, thing):
        self.thing = thing

    async def __aenter__(self):
        return self.thing

    async def __aexit__(self, *exc):
        await self.thing.aclose()


class _BaseExitStack:
    def __init__(self):
        self._exits = []

    def _push_sync(self, callback):
        self._exits.append(callback)

    def callback(self, callback, /, *args, **kwargs):
        def invoke(exc_type, exc, tb):
            callback(*args, **kwargs)

        self._push_sync(invoke)
        return callback

    def push(self, exit):
        self._push_sync(getattr(exit, "__exit__", exit))
        return exit

    def pop_all(self):
        new = type(self)()
        new._exits, self._exits = self._exits, []
        return new

    def enter_context(self, cm):
        result = cm.__enter__()
        self._push_sync(cm.__exit__)
        return result


class ExitStack(_BaseExitStack):
    def close(self):
        self.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        for callback in reversed(self._exits):
            callback(exc_type, exc, tb)
        return False


class AsyncExitStack(_BaseExitStack):
    def _push_sync(self, callback):
        async def invoke(exc_type, exc, tb):
            callback(exc_type, exc, tb)

        self._exits.append(invoke)

    def push_async_callback(self, callback, /, *args, **kwargs):
        async def invoke(exc_type, exc, tb):
            await callback(*args, **kwargs)

        self._exits.append(invoke)
        return callback

    def push_async_exit(self, exit):
        self._exits.append(getattr(exit, "__aexit__", exit))
        return exit

    async def enter_async_context(self, cm):
        result = await cm.__aenter__()
        self._exits.append(cm.__aexit__)
        return result

    async def aclose(self):
        await self.__aexit__(None, None, None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type=None, exc=None, tb=None):
        for callback in reversed(self._exits):
            await callback(exc_type, exc, tb)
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


class _AsyncContextManager(AsyncContextDecorator):
    def __init__(self, gen):
        self._gen = gen

    async def __aenter__(self):
        return await self._gen.__anext__()

    async def __aexit__(self, exc_type=None, exc=None, tb=None):
        if exc is not None:
            await self._gen.athrow(exc)
        return False
