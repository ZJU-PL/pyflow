"""Bundled stub for ``importlib.resources``."""


class _FileHandle:
    def __init__(self, traversable, mode="r"):
        self._traversable = traversable
        self._mode = mode

    def read(self, size=-1):
        if "b" in self._mode:
            return self._traversable.read_bytes()
        return self._traversable.read_text()

    def readline(self, size=-1):
        return self.read(size)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        return False


class _Traversable:
    def __init__(self, package):
        self._package = package

    def joinpath(self, *descendants):
        return _Traversable(self._package)

    def __truediv__(self, child):
        return self.joinpath(child)

    def read_text(self, encoding="utf-8", errors=None):
        return ""

    def read_bytes(self):
        return b""

    def is_dir(self):
        return False

    def is_file(self):
        return True

    def iterdir(self):
        return iter([])

    def open(self, mode="r", *args, **kwargs):
        return _FileHandle(self, mode)


def files(package):
    return _Traversable(package)


def as_file(traversable):
    return traversable


def read_text(package, resource, encoding="utf-8", errors="strict"):
    return ""


def read_bytes(package, resource):
    return b""


def open_text(package, resource, encoding="utf-8", errors="strict"):
    return _FileHandle(_Traversable(package), "r")


def open_binary(package, resource):
    return _FileHandle(_Traversable(package), "rb")
