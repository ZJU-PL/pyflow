"""Bundled stub for ``ssl``."""

from socket import socket as _socket

PROTOCOL_TLS = 2
PROTOCOL_TLSv1 = 3
PROTOCOL_TLSv1_1 = 4
PROTOCOL_TLSv1_2 = 5
PROTOCOL_SSLv23 = PROTOCOL_TLS
PROTOCOL_TLS_CLIENT = 16
PROTOCOL_TLS_SERVER = 17
CERT_NONE = 0
CERT_OPTIONAL = 1
CERT_REQUIRED = 2
OP_NO_SSLv2 = 0x1000000
OP_NO_SSLv3 = 0x2000000
OP_NO_TLSv1 = 0x4000000
OP_NO_TLSv1_1 = 0x10000000


class SSLError(OSError):
    pass


class SSLSocket(_socket):
    def do_handshake(self):
        return None

    def getpeercert(self, binary_form=False):
        return {}


class SSLContext:
    def __init__(self, protocol=PROTOCOL_TLS_CLIENT, *args, **kwargs):
        self.protocol = protocol
        self.verify_mode = kwargs.get("verify_mode", CERT_REQUIRED)
        self.verify_flags = kwargs.get("verify_flags", 0)
        self.options = kwargs.get("options", 0)
        self.check_hostname = kwargs.get("check_hostname", True)

    def load_verify_locations(self, cafile=None, capath=None, cadata=None):
        return None

    def load_cert_chain(self, certfile, keyfile=None, password=None):
        return None

    def load_default_certs(self, purpose=None):
        return None

    def set_ciphers(self, cipherlist):
        return None

    def set_alpn_protocols(self, alpn_protocols):
        return None

    def wrap_socket(
        self, sock, server_side=False, do_handshake_on_connect=True, server_hostname=None
    ):
        return SSLSocket()

    def get_ca_certs(self, binary_form=False):
        return []


def create_default_context(purpose=None, *, cafile=None, capath=None, cadata=None, **kwargs):
    return SSLContext()
