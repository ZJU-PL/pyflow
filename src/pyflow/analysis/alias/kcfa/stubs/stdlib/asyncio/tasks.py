"""Bundled stub for ``asyncio.tasks``."""

from asyncio.futures import Future

ALL_COMPLETED = "ALL_COMPLETED"
FIRST_COMPLETED = "FIRST_COMPLETED"
FIRST_EXCEPTION = "FIRST_EXCEPTION"


class Task(Future):
    def __init__(self, coro, *, loop=None, name=None, context=None):
        super().__init__(loop=loop)
        self._coro = coro
        self._name = name

    def get_coro(self):
        return self._coro

    def result(self):
        # The analyzer models run() as a read of the coroutine's result
        # and exception channels, without executing an event loop.
        from asyncio import run

        return run(self._coro)

    def exception(self):
        try:
            self.result()
        except BaseException as error:
            return error
        return None

    def get_name(self):
        return self._name or "Task"

    def set_name(self, value):
        self._name = value

    def __await__(self):
        res = yield from self._coro.__await__()
        return res


def create_task(coro, *, name=None, context=None):
    return Task(coro, name=name, context=context)


def ensure_future(coro_or_future, *, loop=None):
    if isinstance(coro_or_future, Future):
        return coro_or_future
    return Task(coro_or_future, loop=loop)


async def sleep(delay, result=None):
    return result


async def gather(*coros_or_futures, return_exceptions=False):
    results = []
    for item in coros_or_futures:
        results.append(await item)
    return results


async def wait_for(fut, timeout):
    return await fut


async def shield(arg):
    return await arg


async def wait(fs, *, timeout=None, return_when=ALL_COMPLETED):
    done = set()
    pending = set()
    for item in fs:
        done.add(item)
        if timeout is not None or return_when != ALL_COMPLETED:
            pending.add(item)
    return (done, pending)


def as_completed(fs, *, timeout=None):
    results = []
    for item in fs:

        async def _step(target=item):
            return await target

        results.append(_step())
    return iter(results)


def current_task(loop=None):
    return None


def all_tasks(loop=None):
    return set()
