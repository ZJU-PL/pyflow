"""Bundled stub for ``queue``."""


class Empty(Exception):
    pass


class Full(Exception):
    pass


class Queue:
    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self._items = []

    def qsize(self):
        return len(self._items)

    def empty(self):
        return len(self._items) == 0

    def full(self):
        return False

    def put(self, item, block=True, timeout=None):
        self._items.append(item)

    def put_nowait(self, item):
        self._items.append(item)

    def get(self, block=True, timeout=None):
        return self._items[0] if self._items else None

    def get_nowait(self):
        return self.get(block=False)

    def task_done(self):
        pass

    def join(self):
        pass

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class LifoQueue(Queue):
    def get(self, block=True, timeout=None):
        return self._items[-1] if self._items else None


class PriorityQueue(Queue):
    pass


class SimpleQueue:
    def __init__(self):
        self._items = []

    def qsize(self):
        return len(self._items)

    def empty(self):
        return len(self._items) == 0

    def put(self, item, block=True, timeout=None):
        self._items.append(item)

    def put_nowait(self, item):
        self._items.append(item)

    def get(self, block=True, timeout=None):
        return self._items[0] if self._items else None

    def get_nowait(self):
        return self.get(block=False)

    @classmethod
    def __class_getitem__(cls, item):
        return cls
