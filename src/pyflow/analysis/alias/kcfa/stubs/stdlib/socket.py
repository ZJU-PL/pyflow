"""Bundled stub for ``socket``."""

AF_INET = 2
AF_INET6 = 10
AF_UNIX = 1
SOCK_STREAM = 1
SOCK_DGRAM = 2
SOL_SOCKET = 1
SO_REUSEADDR = 2
IPPROTO_TCP = 6
TCP_NODELAY = 1


class error(OSError):
    pass


class timeout(TimeoutError):
    pass


class gaierror(OSError):
    pass


class _SocketFile:
    def read(self, n=-1):
        return b""

    def readline(self):
        return b""

    def write(self, data):
        return 0

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class socket:
    def __init__(self, family=AF_INET, type=SOCK_STREAM, proto=0, fileno=None):
        self.family = family
        self.type = type
        self.proto = proto

    def bind(self, address):
        return None

    def listen(self, backlog=128):
        return None

    def accept(self):
        return (socket(self.family, self.type, self.proto), ("127.0.0.1", 0))

    def connect(self, address):
        return None

    def connect_ex(self, address):
        return 0

    def send(self, data, flags=0):
        return 0

    def sendall(self, data, flags=0):
        return None

    def recv(self, bufsize, flags=0):
        return b""

    def recvfrom(self, bufsize, flags=0):
        return (b"", ("127.0.0.1", 0))

    def sendto(self, data, address):
        return 0

    def setsockopt(self, level, optname, value):
        return None

    def getsockopt(self, level, optname):
        return 0

    def settimeout(self, value):
        return None

    def gettimeout(self):
        return None

    def setblocking(self, flag):
        return None

    def getsockname(self):
        return ("127.0.0.1", 0)

    def getpeername(self):
        return ("127.0.0.1", 0)

    def fileno(self):
        return 0

    def makefile(self, mode="r", *args, **kwargs):
        return _SocketFile()

    def shutdown(self, how):
        return None

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


SocketType = socket


def create_connection(address, timeout=None, source_address=None):
    return socket()


def create_server(address, *, family=AF_INET, backlog=None, reuse_port=False, dualstack_ipv6=False):
    return socket(family=family)


def gethostname():
    return "localhost"


def gethostbyname(hostname):
    return "127.0.0.1"


def gethostbyaddr(ip_address):
    return ("localhost", [], [ip_address])


def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return [(AF_INET, SOCK_STREAM, IPPROTO_TCP, "", ("127.0.0.1", 0))]
