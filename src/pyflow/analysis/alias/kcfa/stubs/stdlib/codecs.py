"""Bundled stub for ``codecs``."""

BOM_UTF8 = b"\xef\xbb\xbf"


class CodecInfo:
    def __init__(
        self,
        encode,
        decode,
        streamreader=None,
        streamwriter=None,
        incrementalencoder=None,
        incrementaldecoder=None,
        name="utf-8",
        *,
        _is_text_encoding=None,
        _expat_decoding_table=None,
    ):
        self.encode = encode
        self.decode = decode
        self.streamreader = streamreader
        self.streamwriter = streamwriter
        self.incrementalencoder = incrementalencoder
        self.incrementaldecoder = incrementaldecoder
        self.name = name
        self._is_text_encoding = _is_text_encoding


def encode(obj, encoding="utf-8", errors="strict"):
    return b""


def decode(obj, encoding="utf-8", errors="strict"):
    return ""


def lookup(encoding):
    return CodecInfo(encode, decode, encoding)


def open(filename, mode="r", encoding=None, errors="strict", buffering=-1):
    return __builtins__["open"](filename, mode) if False else _open_helper(filename, mode)


def _open_helper(filename, mode="r"):
    return _Stream(filename)


class _Stream:
    def __init__(self, filename):
        self.name = filename

    def read(self, size=-1):
        return ""

    def write(self, data):
        return 0

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
