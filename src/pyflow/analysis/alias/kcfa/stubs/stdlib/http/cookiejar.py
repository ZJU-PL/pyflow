"""Bundled stub for ``http.cookiejar``."""


class Cookie:
    def __init__(self, version=0, name="", value="", *args, **kwargs):
        self.version = version
        self.name = name
        self.value = value


class CookieJar:
    def __init__(self, policy=None):
        self._cookies = []

    def set_cookie(self, cookie):
        self._cookies.append(cookie)

    def clear(self, domain=None, path=None, name=None):
        self._cookies.clear()

    def __iter__(self):
        return iter(self._cookies)


class FileCookieJar(CookieJar):
    def __init__(self, filename=None, delayload=False, policy=None):
        super().__init__(policy)
        self.filename = filename

    def save(self, filename=None, ignore_discard=False, ignore_expires=False):
        pass

    def load(self, filename=None, ignore_discard=False, ignore_expires=False):
        pass


class MozillaCookieJar(FileCookieJar):
    pass


class LWPCookieJar(FileCookieJar):
    pass
