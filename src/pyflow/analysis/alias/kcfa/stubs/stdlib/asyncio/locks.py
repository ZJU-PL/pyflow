"""Bundled stub for ``asyncio.locks``."""


class Lock:
    def __init__(self, *args, **kwargs):
        self._locked = False

    def locked(self):
        return self._locked

    async def acquire(self):
        self._locked = True
        return True

    def release(self):
        self._locked = False

    async def __aenter__(self):
        self._locked = True
        return None

    async def __aexit__(self, exc_type, exc, tb):
        self._locked = False
        return None


class Event:
    def __init__(self, *args, **kwargs):
        self._value = False

    def is_set(self):
        return self._value

    def set(self):
        self._value = True

    def clear(self):
        self._value = False

    async def wait(self):
        return True


class Condition:
    def __init__(self, lock=None, *args, **kwargs):
        self._lock = lock or Lock()

    async def acquire(self):
        return await self._lock.acquire()

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def notify(self, n=1):
        return None

    def notify_all(self):
        return None

    async def wait(self):
        return True

    async def wait_for(self, predicate):
        return predicate()

    async def __aenter__(self):
        await self._lock.acquire()
        return None

    async def __aexit__(self, exc_type, exc, tb):
        self._lock.release()
        return None


class Semaphore:
    def __init__(self, value=1, *args, **kwargs):
        self._value = value

    def locked(self):
        return self._value == 0

    async def acquire(self):
        return True

    def release(self):
        return None

    async def __aenter__(self):
        return None

    async def __aexit__(self, exc_type, exc, tb):
        return None


class BoundedSemaphore(Semaphore):
    pass


class Barrier:
    def __init__(self, parties, action=None, timeout=None):
        self.parties = parties
        self.action = action
        self.timeout = timeout

    async def wait(self):
        return 0

    async def reset(self):
        return None

    async def abort(self):
        return None
