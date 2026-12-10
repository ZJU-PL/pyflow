"""Bundled stub for ``threading``."""


class Lock:
    def acquire(self, blocking=True, timeout=-1):
        return True

    def release(self):
        return None

    def locked(self):
        return False

    def __enter__(self):
        return True

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None


class RLock(Lock):
    pass


class Semaphore:
    def __init__(self, value=1):
        self._value = value

    def acquire(self, blocking=True, timeout=None):
        return True

    def release(self, n=1):
        return None

    def __enter__(self):
        return True

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None


class BoundedSemaphore(Semaphore):
    pass


class Event:
    def __init__(self):
        self._flag = False

    def is_set(self):
        return self._flag

    def set(self):
        self._flag = True

    def clear(self):
        self._flag = False

    def wait(self, timeout=None):
        return True


class Condition:
    def __init__(self, lock=None):
        self._lock = lock or RLock()

    def acquire(self, *args):
        return self._lock.acquire(*args)

    def release(self):
        self._lock.release()

    def wait(self, timeout=None):
        return True

    def wait_for(self, predicate, timeout=None):
        return predicate()

    def notify(self, n=1):
        return None

    def notify_all(self):
        return None

    def __enter__(self):
        return True

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None


class Barrier:
    def __init__(self, parties, action=None, timeout=None):
        self.parties = parties
        self._action = action

    def wait(self, timeout=None):
        if self._action is not None:
            self._action()
        return 0

    def reset(self):
        return None

    def abort(self):
        return None


class Thread:
    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs if kwargs is not None else {}
        self.name = name or "Thread"
        self.daemon = daemon if daemon is not None else False
        self.ident = 1
        self.native_id = 1

    def run(self):
        if self._target is not None:
            return self._target(*self._args, **self._kwargs)
        return None

    def start(self):
        self.run()

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return False


class Timer(Thread):
    def __init__(self, interval, function, args=None, kwargs=None):
        super().__init__(target=function, args=args or (), kwargs=kwargs)
        self.interval = interval

    def cancel(self):
        return None


class local:
    pass


_MAIN_THREAD = Thread(name="MainThread")


def current_thread():
    return _MAIN_THREAD


def main_thread():
    return _MAIN_THREAD


def active_count():
    return 1


def enumerate():
    return [_MAIN_THREAD]


def get_ident():
    return 1


def get_native_id():
    return 1
