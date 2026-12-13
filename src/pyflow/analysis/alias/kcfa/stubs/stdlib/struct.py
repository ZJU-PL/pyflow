"""Bundled stub for ``struct``."""


class error(Exception):
    pass


class Struct:
    def __init__(self, format):
        self.format = format
        self.size = 0

    def pack(self, *v):
        return b""

    def unpack(self, buffer):
        return tuple([0, 0.0, b"", False])

    def pack_into(self, buffer, offset, *v):
        return None

    def unpack_from(self, buffer, offset=0):
        return tuple([0, 0.0, b"", False])


def pack(format, *v):
    return b""


def unpack(format, buffer):
    return tuple([0, 0.0, b"", False])


def pack_into(format, buffer, offset, *v):
    return None


def unpack_from(format, buffer, offset=0):
    return tuple([0, 0.0, b"", False])


def calcsize(format):
    return 0
