"""Bundled stub for ``multiprocessing``."""


class Lock:
    def acquire(self, block=True, timeout=None):
        return True

    def release(self):
        return None

    def __enter__(self):
        return True

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None


class RLock(Lock):
    pass


class Event:
    def is_set(self):
        return False

    def set(self):
        return None

    def clear(self):
        return None

    def wait(self, timeout=None):
        return True


class Queue:
    def __init__(self, maxsize=0):
        self._items = []

    def put(self, obj, block=True, timeout=None):
        self._items.append(obj)

    def put_nowait(self, obj):
        self._items.append(obj)

    def get(self, block=True, timeout=None):
        return self._items.pop(0)

    def get_nowait(self):
        return self._items.pop(0)

    def empty(self):
        return not self._items

    def close(self):
        return None


class SimpleQueue(Queue):
    pass


class Process:
    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs if kwargs is not None else {}
        self.name = name or "Process"
        self.pid = 1
        self.exitcode = 0
        self.daemon = daemon

    def run(self):
        if self._target is not None:
            return self._target(*self._args, **self._kwargs)
        return None

    def start(self):
        self.run()

    def join(self, timeout=None):
        return None

    def terminate(self):
        return None

    def kill(self):
        return None

    def is_alive(self):
        return False

    def close(self):
        return None


class _ApplyResult:
    def __init__(self, value):
        self._value = value

    def get(self, timeout=None):
        return self._value

    def wait(self, timeout=None):
        return None

    def ready(self):
        return True

    def successful(self):
        return True


class Pool:
    def __init__(self, processes=None, initializer=None, initargs=(), maxtasksperchild=None):
        if initializer is not None:
            initializer(*initargs)

    def apply(self, func, args=(), kwds=None):
        return func(*args, **(kwds or {}))

    def apply_async(self, func, args=(), kwds=None, callback=None, error_callback=None):
        res = func(*args, **(kwds or {}))
        if callback is not None:
            callback(res)
        return _ApplyResult(res)

    def map(self, func, iterable, chunksize=None):
        return [func(item) for item in iterable]

    def map_async(self, func, iterable, chunksize=None, callback=None, error_callback=None):
        res = self.map(func, iterable)
        if callback is not None:
            callback(res)
        return _ApplyResult(res)

    def starmap(self, func, iterable, chunksize=None):
        return [func(*item) for item in iterable]

    def close(self):
        return None

    def terminate(self):
        return None

    def join(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class Value:
    def __init__(self, typecode_or_type, *args, lock=True):
        self.value = args[0] if args else 0


class Array:
    def __init__(self, typecode_or_type, size_or_initializer, *, lock=True):
        self._items = list(size_or_initializer) if hasattr(size_or_initializer, "__iter__") else [0]

    def __getitem__(self, index):
        return self._items[index]

    def __setitem__(self, index, value):
        self._items[index] = value


class _SyncManager:
    def list(self, sequence=()):
        return list(sequence)

    def dict(self, mapping=()):
        return dict(mapping)

    def Lock(self):
        return Lock()

    def Queue(self, maxsize=0):
        return Queue(maxsize)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def Manager():
    return _SyncManager()


def cpu_count():
    return 1


def get_context(method=None):
    import multiprocessing as mp

    return mp
