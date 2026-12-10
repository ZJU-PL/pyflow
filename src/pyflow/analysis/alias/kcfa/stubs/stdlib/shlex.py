"""Bundled stub for ``shlex``."""


def split(s, comments=False, posix=True):
    return [s]


def join(split_command):
    return " ".join(split_command)


def quote(s):
    return s
