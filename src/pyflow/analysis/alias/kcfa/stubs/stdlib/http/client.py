"""Bundled stub for ``http.client``."""


class HTTPMessage:
    def __init__(self):
        self._headers = {}

    def get(self, name, failobj=None):
        return self._headers.get(name.lower(), failobj)

    def __getitem__(self, name):
        return self._headers.get(name.lower())

    def __setitem__(self, name, val):
        self._headers[name.lower()] = val

    def __delitem__(self, name):
        del self._headers[name.lower()]

    def __contains__(self, name):
        return name.lower() in self._headers

    def keys(self):
        return self._headers.keys()

    def values(self):
        return self._headers.values()

    def items(self):
        return self._headers.items()

    def get_all(self, name, failobj=None):
        value = self._headers.get(name.lower())
        return [value] if value is not None else failobj

    def get_content_type(self):
        return self.get("content-type", "text/plain")

    def get_content_maintype(self):
        return self.get_content_type().split("/")[0]

    def get_content_subtype(self):
        ctype = self.get_content_type()
        parts = ctype.split("/")
        return parts[1] if len(parts) > 1 else ""


class HTTPResponse:
    def __init__(self, connection):
        self._connection = connection
        self.status = 200
        self.reason = "OK"
        self.headers = HTTPMessage()
        # Model a representative incoming header even when no local code
        # has written to the response's message object.
        self.headers["Content-Type"] = "text/plain"
        self.version = 11
        self.closed = False

    def read(self, amt=None):
        return getattr(self._connection, "_body", b"") or b""

    def readinto(self, b):
        return 0

    def readline(self, limit=-1):
        return b""

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def getheaders(self):
        return list(self.headers.items())

    def info(self):
        return self.headers

    def geturl(self):
        return getattr(self._connection, "_url", "")

    def getcode(self):
        return self.status

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        self.close()
        return False


class HTTPConnection:
    def __init__(self, host, port=None, timeout=None, source_address=None, blocksize=8192):
        self.host = host
        self.port = port or 80
        self.timeout = timeout
        self.source_address = source_address
        self.blocksize = blocksize
        self._response = None
        self._body = b""
        self._url = ""
        self._headers = {}

    def request(self, method, url, body=None, headers=None, encode_chunked=False):
        self._method = method
        self._url = url
        self._body = body
        self._headers = headers or {}

    def getresponse(self):
        return HTTPResponse(self)

    def set_debuglevel(self, level):
        pass

    def connect(self):
        pass

    def close(self):
        pass

    def putrequest(self, method, url, skip_host=False, skip_accept_encoding=False):
        self._method = method
        self._url = url

    def putheader(self, header, *values):
        pass

    def endheaders(self, message_body=None, encode_chunked=False):
        if message_body is not None:
            self._body = message_body

    def send(self, data):
        self._body = data


class HTTPSConnection(HTTPConnection):
    def __init__(
        self,
        host,
        port=None,
        key_file=None,
        cert_file=None,
        timeout=None,
        source_address=None,
        context=None,
        check_hostname=None,
        blocksize=8192,
    ):
        super().__init__(host, port or 443, timeout, source_address, blocksize)
        self.key_file = key_file
        self.cert_file = cert_file
        self.context = context
        self.check_hostname = check_hostname


class HTTPException(Exception):
    pass


class NotConnected(HTTPException):
    pass


class InvalidURL(HTTPException):
    pass


class UnknownProtocol(HTTPException):
    pass


class UnknownTransferEncoding(HTTPException):
    pass


class UnimplementedFileMode(HTTPException):
    pass


class IncompleteRead(HTTPException):
    def __init__(self, partial, expected=None):
        self.partial = partial
        self.expected = expected


class ImproperConnectionState(HTTPException):
    pass


class CannotSendRequest(ImproperConnectionState):
    pass


class CannotSendHeader(ImproperConnectionState):
    pass


class ResponseNotReady(ImproperConnectionState):
    pass


class BadStatusLine(HTTPException):
    def __init__(self, line):
        self.line = line


class LineTooLong(HTTPException):
    pass


class RemoteDisconnected(ConnectionResetError, BadStatusLine):
    def __init__(self):
        BadStatusLine.__init__(self, "")


HTTP_PORT = 80
HTTPS_PORT = 443
