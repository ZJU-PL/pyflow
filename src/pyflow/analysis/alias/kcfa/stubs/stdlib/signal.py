"""Bundled stub for ``signal``."""

SIGINT = 2
SIGTERM = 15
SIGKILL = 9
SIG_DFL = 0
SIG_IGN = 1


def signal(signalnum, handler):
    if callable(handler):
        handler(signalnum, None)
    return handler


def getsignal(signalnum):
    return None


def alarm(seconds):
    return 0


def raise_signal(signalnum):
    return None
