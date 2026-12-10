"""Bundled stub for ``zoneinfo``."""


class ZoneInfoNotFoundError(KeyError):
    pass


class ZoneInfo:
    def __init__(self, key):
        self.key = key

    def tzname(self, dt):
        return str(self.key)

    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None


def available_timezones():
    return {"UTC"}


def reset_tzpath(to=None):
    pass


def tzpath():
    return ()
