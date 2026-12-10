"""Bundled stub for ``asyncio.events``."""

from asyncio.futures import Future


class Handle:
    def __init__(self, callback, args):
        self._callback = callback
        self._args = args

    def cancel(self):
        return None

    def cancelled(self):
        return False


class TimerHandle(Handle):
    pass


class AbstractEventLoop:
    def run_until_complete(self, future):
        return getattr(future, "_result", None)

    def run_forever(self):
        return None

    def stop(self):
        return None

    def close(self):
        return None

    def is_running(self):
        return False

    def is_closed(self):
        return False

    def create_future(self):
        return Future(loop=self)

    def create_task(self, coro, *, name=None, context=None):
        return coro

    def call_soon(self, callback, *args, context=None):
        callback(*args)
        return Handle(callback, args)

    def call_soon_threadsafe(self, callback, *args, context=None):
        callback(*args)
        return Handle(callback, args)

    def call_later(self, delay, callback, *args, context=None):
        callback(*args)
        return TimerHandle(callback, args)

    def call_at(self, when, callback, *args, context=None):
        callback(*args)
        return TimerHandle(callback, args)

    async def run_in_executor(self, executor, func, *args):
        if executor is not None and hasattr(executor, "submit"):
            return executor.submit(func, *args).result()
        return func(*args)

    def time(self):
        return 0.0

    def set_exception_handler(self, handler):
        return None


class BaseEventLoop(AbstractEventLoop):
    pass


_DEFAULT_LOOP = BaseEventLoop()


def get_event_loop():
    return _DEFAULT_LOOP


def get_running_loop():
    return _DEFAULT_LOOP


def new_event_loop():
    return BaseEventLoop()


def set_event_loop(loop):
    return None
