"""Bundled stub for ``asyncio.futures``."""


class CancelledError(BaseException):
    pass


class InvalidStateError(Exception):
    pass


class TimeoutError(OSError):
    pass


def _noop_callback(_fut):
    return None


class Future:
    def __init__(self, *, loop=None):
        self._loop = loop
        self._result = None
        self._exception = None
        self._done = False
        self._cancelled = False
        self._callbacks = [_noop_callback]

    def set_result(self, result):
        self._result = result
        self._done = True
        for cb in self._callbacks:
            cb(self)

    def result(self):
        return self._result

    def set_exception(self, exception):
        self._exception = exception
        self._done = True
        for cb in self._callbacks:
            cb(self)

    def exception(self):
        return self._exception

    def done(self):
        return self._done

    def cancelled(self):
        return self._cancelled

    def cancel(self, msg=None):
        self._cancelled = True
        self._done = True
        return True

    def add_done_callback(self, fn, *, context=None):
        self._callbacks.append(fn)
        if self._done:
            fn(self)

    def remove_done_callback(self, fn):
        return 0

    def get_loop(self):
        return self._loop

    def __await__(self):
        yield self._result
        return self._result

    @classmethod
    def __class_getitem__(cls, item):
        return cls


def wrap_future(future, *, loop=None):
    return future
