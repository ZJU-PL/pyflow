"""Bundled stub for ``signal``."""

SIGINT = 2
SIGTERM = 15
SIGKILL = 9
SIG_DFL = 0
SIG_IGN = 1
_handlers = {}


def signal(signalnum, handler):
    previous = getsignal(signalnum)
    _handlers[signalnum] = handler
    if callable(handler):
        handler(signalnum, None)
    return previous


def getsignal(signalnum):
    return _handlers.get(signalnum, SIG_DFL)


def alarm(seconds):
    return 0


def raise_signal(signalnum):
    return None
