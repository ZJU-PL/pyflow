"""Bundled stub for ``asyncio.queues``."""


class QueueEmpty(Exception):
    pass


class QueueFull(Exception):
    pass


class Queue:
    def __init__(self, maxsize=0):
        self._items = []
        self._maxsize = maxsize

    def qsize(self):
        return len(self._items)

    def empty(self):
        return not self._items

    def full(self):
        return False

    async def put(self, item):
        self._items.append(item)

    def put_nowait(self, item):
        self._items.append(item)

    async def get(self):
        return self._items.pop(0)

    def get_nowait(self):
        return self._items.pop(0)

    def task_done(self):
        return None

    async def join(self):
        return None

    @classmethod
    def __class_getitem__(cls, item):
        return cls


class PriorityQueue(Queue):
    pass


class LifoQueue(Queue):
    pass
