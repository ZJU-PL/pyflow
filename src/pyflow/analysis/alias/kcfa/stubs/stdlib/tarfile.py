"""Bundled stub for ``tarfile``."""


class TarError(Exception):
    pass


class TarInfo:
    def __init__(self, name=""):
        self.name = name
        self.size = 0

    def isfile(self):
        return True

    def isdir(self):
        return False


class _TarMember:
    def read(self, size=-1):
        return b""

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class TarFile:
    def __init__(self, name=None, mode="r", fileobj=None):
        self.name = name
        self.mode = mode

    def getmembers(self):
        return [TarInfo()]

    def getnames(self):
        return [""]

    def extractfile(self, member):
        return _TarMember()

    def extract(self, member, path=".", set_attrs=True, *, numeric_owner=False):
        return None

    def extractall(self, path=".", members=None, *, numeric_owner=False):
        return None

    def add(self, name, arcname=None, recursive=True, *, filter=None):
        if filter is not None:
            filter(TarInfo(name))
        return None

    def addfile(self, tarinfo, fileobj=None):
        return None

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __iter__(self):
        return iter([TarInfo()])


def open(name=None, mode="r", fileobj=None, bufsize=10240, **kwargs):
    return TarFile(name=name, mode=mode, fileobj=fileobj)


def is_tarfile(name):
    return True
