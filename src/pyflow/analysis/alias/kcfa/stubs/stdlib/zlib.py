"""Bundled stub for ``zlib``."""


class error(Exception):
    pass


def compress(data, /, level=-1, wbits=15):
    return b""


def decompress(data, /, wbits=15, bufsize=16384):
    return b""


def crc32(data, value=0):
    return 0


def adler32(data, value=1):
    return 1


class _CompDecomp:
    def compress(self, data):
        return b""

    def decompress(self, data, max_length=0):
        return b""

    def flush(self):
        return b""


def compressobj(*args, **kwargs):
    return _CompDecomp()


def decompressobj(*args, **kwargs):
    return _CompDecomp()
