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

    def get_name(self):
        return self._name or "Task"

    def set_name(self, value):
        self._name = value

    def __await__(self):
        res = yield from self._coro.__await__()
        return res


def create_task(coro, *, name=None, context=None):
    return coro


def ensure_future(coro_or_future, *, loop=None):
    return coro_or_future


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
    for item in fs:
        done.add(item)
    return (done, set())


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
