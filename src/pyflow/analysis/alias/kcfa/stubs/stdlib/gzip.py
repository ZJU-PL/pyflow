"""Bundled stub for ``gzip``."""


class GzipFile:
    def __init__(self, filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
        self.name = filename
        self.mode = mode or "rb"

    def read(self, size=-1):
        return b""

    def readline(self, size=-1):
        return b""

    def write(self, data):
        return 0

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __iter__(self):
        return iter([b""])


def open(filename, mode="rb", compresslevel=9, encoding=None, errors=None, newline=None):
    return GzipFile(filename=filename, mode=mode, compresslevel=compresslevel)


def compress(data, compresslevel=9, *, mtime=None):
    return b""


def decompress(data):
    return b""
