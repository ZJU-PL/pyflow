"""Bundled stub for ``email.utils``."""

from datetime import datetime


def formataddr(pair, charset="utf-8"):
    return f"{pair[0]} <{pair[1]}>" if pair and pair[0] else ""


def parseaddr(addr):
    return ("", str(addr or ""))


def getaddresses(fieldvalues):
    return [parseaddr(v) for v in fieldvalues]


def formatdate(timeval=None, localtime=False, usegmt=False):
    return ""


def parsedate_to_datetime(data):
    return datetime(2000, 1, 1)


def make_msgid(idstring=None, domain=None):
    return "<msg@localhost>"
