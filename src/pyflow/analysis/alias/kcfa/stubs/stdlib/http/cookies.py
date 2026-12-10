"""Bundled stub for ``http.cookies``."""


class CookieError(Exception):
    pass


class Morsel(dict):
    def __init__(self):
        super().__init__()
        self.key = None
        self.value = None


class BaseCookie(dict):
    def __init__(self, input=None):
        super().__init__()
        self._input = input

    def load(self, rawdata):
        self._input = rawdata

    def output(self, attrs=None, header="Set-Cookie:", sep="\r\n"):
        return ""


class SimpleCookie(BaseCookie):
    pass
