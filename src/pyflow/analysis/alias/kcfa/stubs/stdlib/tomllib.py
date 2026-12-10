"""Bundled stub for ``tomllib``."""


class TOMLDecodeError(ValueError):
    pass


def load(fp, *, parse_float=float):
    if hasattr(fp, "read"):
        fp.read()
    return {}


def loads(s, *, parse_float=float):
    return {}
