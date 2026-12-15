"""Bundled stub for ``asyncio``."""

from inspect import iscoroutine, iscoroutinefunction

from asyncio.events import (
    AbstractEventLoop,
    BaseEventLoop,
    Handle,
    TimerHandle,
    get_event_loop,
    get_running_loop,
    new_event_loop,
    set_event_loop,
)
from asyncio.futures import CancelledError, Future, InvalidStateError, TimeoutError, wrap_future
from asyncio.locks import Barrier, BoundedSemaphore, Condition, Event, Lock, Semaphore
from asyncio.queues import LifoQueue, PriorityQueue, Queue, QueueEmpty, QueueFull
from asyncio import subprocess as subprocess
from asyncio.subprocess import (
    Process as _SubprocessProcess,
    StreamReader,
    StreamWriter,
)
from asyncio.tasks import (
    ALL_COMPLETED,
    FIRST_COMPLETED,
    FIRST_EXCEPTION,
    Task,
    all_tasks,
    as_completed,
    create_task,
    current_task,
    ensure_future,
    gather,
    shield,
    sleep,
    wait,
    wait_for,
)


def run(main, *, debug=None, loop_factory=None):
    return getattr(main, "_result", None)


async def to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


async def create_subprocess_exec(program, *args, **kwargs):
    return _SubprocessProcess()


async def create_subprocess_shell(cmd, **kwargs):
    return _SubprocessProcess()


async def open_connection(host=None, port=None, **kwargs):
    return (StreamReader(), StreamWriter())


async def start_server(client_connected_cb, host=None, port=None, **kwargs):
    client_connected_cb(StreamReader(), StreamWriter())
    return object()


async def open_unix_connection(path=None, **kwargs):
    return (StreamReader(), StreamWriter())


async def start_unix_server(client_connected_cb, path=None, **kwargs):
    client_connected_cb(StreamReader(), StreamWriter())
    return object()


class TaskGroup:
    def create_task(self, coro, *, name=None, context=None):
        return create_task(coro, name=name, context=context)

    async def __aenter__(self):
        return self

    async def __aexit__(self, et, exc, tb):
        return False


class Runner:
    def __init__(self, *, debug=None, loop_factory=None):
        self._loop = new_event_loop()

    def get_loop(self):
        return self._loop

    def run(self, coro, *, context=None):
        return run(coro)

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
