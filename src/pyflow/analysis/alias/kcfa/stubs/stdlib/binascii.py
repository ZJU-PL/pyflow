"""Bundled stub for ``binascii``."""


class Error(ValueError):
    pass


class Incomplete(Exception):
    pass


def hexlify(data, sep=None, bytes_per_sep=1):
    return b""


b2a_hex = hexlify


def unhexlify(hexstr):
    return b""


a2b_hex = unhexlify


def b2a_base64(data, *, newline=True):
    return b""


def a2b_base64(data, *, strict_mode=False):
    return b""


def crc32(data, value=0):
    return 0
