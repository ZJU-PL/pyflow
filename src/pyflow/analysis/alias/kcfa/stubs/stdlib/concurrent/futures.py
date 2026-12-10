"""Bundled stub for ``concurrent.futures``."""

ALL_COMPLETED = "ALL_COMPLETED"
FIRST_COMPLETED = "FIRST_COMPLETED"
FIRST_EXCEPTION = "FIRST_EXCEPTION"


class CancelledError(Exception):
    pass


class TimeoutError(Exception):
    pass


def _noop_callback(_fut):
    return None


class Future:
    def __init__(self):
        self._result = None
        self._exception = None
        self._done = False
        self._callbacks = [_noop_callback]

    def set_result(self, result):
        self._result = result
        self._done = True
        for cb in self._callbacks:
            cb(self)

    def result(self, timeout=None):
        return self._result

    def set_exception(self, exception):
        self._exception = exception
        self._done = True
        for cb in self._callbacks:
            cb(self)

    def exception(self, timeout=None):
        return self._exception

    def done(self):
        return self._done

    def cancelled(self):
        return False

    def cancel(self):
        return False

    def running(self):
        return False

    def add_done_callback(self, fn):
        self._callbacks.append(fn)
        if self._done:
            fn(self)

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class Executor:
    def submit(self, fn, /, *args, **kwargs):
        fut = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        results = []
        for items in zip(*iterables):
            results.append(fn(*items))
        return iter(results)

    def shutdown(self, wait=True, *, cancel_futures=False):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)
        return False


class ThreadPoolExecutor(Executor):
    def __init__(self, max_workers=None, thread_name_prefix="", initializer=None, initargs=()):
        if initializer is not None:
            initializer(*initargs)


class ProcessPoolExecutor(Executor):
    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        if initializer is not None:
            initializer(*initargs)


def as_completed(fs, timeout=None):
    return iter(list(fs))


def wait(fs, timeout=None, return_when=ALL_COMPLETED):
    return (set(fs), set())
