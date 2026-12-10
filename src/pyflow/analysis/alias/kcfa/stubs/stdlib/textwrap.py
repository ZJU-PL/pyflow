"""Bundled stub for ``textwrap``."""


class TextWrapper:
    def __init__(self, width=70, **kwargs):
        self.width = width

    def wrap(self, text):
        return [str(text)]

    def fill(self, text):
        return str(text)


def wrap(text, width=70, **kwargs):
    return [str(text)]


def fill(text, width=70, **kwargs):
    return str(text)


def shorten(text, width, **kwargs):
    return str(text)


def dedent(text):
    return str(text)


def indent(text, prefix, predicate=None):
    return str(text)
