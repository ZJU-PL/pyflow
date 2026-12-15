"""Bundled stub for ``urllib.request``."""


class Request:
    def __init__(
        self,
        url,
        data=None,
        headers=None,
        origin_req_host=None,
        unverifiable=False,
        method=None,
    ):
        self.full_url = url
        self.data = data
        self.headers = dict(headers) if headers is not None else {}
        self.origin_req_host = origin_req_host
        self.unverifiable = unverifiable
        self.method = method or ("POST" if data is not None else "GET")

    def add_header(self, key, val):
        self.headers[key] = val

    def get_header(self, header_name, default=None):
        return self.headers.get(header_name, default)

    def get_full_url(self):
        return self.full_url

    def get_method(self):
        return self.method


class _Response:
    def __init__(self, url="", data=b"", headers=None, status=200):
        self.url = url
        self._data = data if data is not None else b""
        self.headers = dict(headers) if headers is not None else {}
        self.status = status
        self.code = status

    def read(self, amt=None):
        return self._data

    def readline(self, limit=-1):
        return self._data

    def readlines(self, hint=-1):
        return [self._data]

    def geturl(self):
        return self.url

    def info(self):
        return self.headers

    def getcode(self):
        return self.status

    def close(self):
        pass

    def __iter__(self):
        return iter([self._data])

    def __next__(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        self.close()
        return False


class BaseHandler:
    def add_parent(self, parent):
        self.parent = parent


class HTTPHandler(BaseHandler):
    pass


class HTTPSHandler(BaseHandler):
    pass


class ProxyHandler(BaseHandler):
    def __init__(self, proxies=None):
        self.proxies = proxies if proxies is not None else {}


def _no_response(request):
    return None


class OpenerDirector:
    def __init__(self):
        self.handlers = []

    def add_handler(self, handler):
        self.handlers.append(handler)
        handler.add_parent(self)

    def open(self, fullurl, data=None, timeout=None):
        request = fullurl if isinstance(fullurl, Request) else Request(fullurl, data)
        response = _default_response(request, data)
        # The URL scheme and first handler returning a response may be
        # unknown. Preserve each supported hook's possible return value.
        for handler in self.handlers:
            for name in ("default_open", "http_open", "https_open", "unknown_open"):
                candidate = getattr(handler, name, _no_response)(request)
                if candidate is not None:
                    response = candidate
        return response


def build_opener(*handlers):
    opener = OpenerDirector()
    for handler in handlers:
        if isinstance(handler, type):
            handler = handler()
        opener.add_handler(handler)
    return opener


_default_opener = OpenerDirector()


def install_opener(opener):
    global _default_opener
    _default_opener = opener


def urlopen(
    url, data=None, timeout=None, *, cafile=None, capath=None, cadefault=False, context=None
):
    return _default_opener.open(url, data, timeout)


def _default_response(url, data):
    target_url = getattr(url, "full_url", url)
    payload = data if data is not None else getattr(url, "data", b"")
    headers = getattr(url, "headers", None)
    return _Response(url=target_url, data=payload, headers=headers)


def urlretrieve(url, filename=None, reporthook=None, data=None):
    if reporthook is not None:
        reporthook(0, 1024, 1024)
    return (filename or "", {})


def pathname2url(pathname):
    return str(pathname)


def url2pathname(url):
    return str(url)
