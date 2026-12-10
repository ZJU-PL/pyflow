"""Bundled stub for ``email.header``."""


class Header:
    def __init__(
        self,
        s=None,
        charset=None,
        maxlinelen=None,
        header_name=None,
        continuation_ws=" ",
        errors="strict",
    ):
        self._s = s

    def append(self, s, charset=None, errors="strict"):
        self._s = s

    def encode(self, splitchars=";,\t ", maxlinelen=None, linesep="\n"):
        return str(self._s or "")


def decode_header(header):
    return [(str(header), None)]


def make_header(decoded_seq, maxlinelen=None, header_name=None, continuation_ws=" "):
    return Header("")
