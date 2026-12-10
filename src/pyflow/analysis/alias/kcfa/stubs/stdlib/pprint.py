"""Bundled stub for ``pprint``."""


class PrettyPrinter:
    def __init__(
        self,
        indent=1,
        width=80,
        depth=None,
        stream=None,
        *,
        compact=False,
        sort_dicts=True,
        underscore_numbers=False,
    ):
        self.stream = stream

    def pprint(self, object):
        if self.stream is not None:
            self.stream.write(self.pformat(object))

    def pformat(self, object):
        return repr(object)


def pformat(
    object,
    indent=1,
    width=80,
    depth=None,
    *,
    compact=False,
    sort_dicts=True,
    underscore_numbers=False,
):
    return repr(object)


def pprint(
    object,
    stream=None,
    indent=1,
    width=80,
    depth=None,
    *,
    compact=False,
    sort_dicts=True,
    underscore_numbers=False,
):
    if stream is not None:
        stream.write(repr(object))


def pp(object, *args, sort_dicts=False, **kwargs):
    return None


def saferepr(object):
    return repr(object)
