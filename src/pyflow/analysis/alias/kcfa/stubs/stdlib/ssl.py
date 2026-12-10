"""Bundled stub for ``ssl``."""

from socket import socket as _socket

PROTOCOL_TLS_CLIENT = 16
PROTOCOL_TLS_SERVER = 17
CERT_NONE = 0
CERT_OPTIONAL = 1
CERT_REQUIRED = 2


class SSLError(OSError):
    pass


class SSLSocket(_socket):
    def do_handshake(self):
        return None

    def getpeercert(self, binary_form=False):
        return {}


class SSLContext:
    def __init__(self, protocol=PROTOCOL_TLS_CLIENT):
        self.protocol = protocol
        self.verify_mode = CERT_REQUIRED
        self.check_hostname = True

    def load_verify_locations(self, cafile=None, capath=None, cadata=None):
        return None

    def load_cert_chain(self, certfile, keyfile=None, password=None):
        return None

    def wrap_socket(
        self, sock, server_side=False, do_handshake_on_connect=True, server_hostname=None
    ):
        return SSLSocket()


def create_default_context(purpose=None, *, cafile=None, capath=None, cadata=None):
    return SSLContext()
