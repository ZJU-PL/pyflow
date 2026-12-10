"""Bundled stub for ``email.parser``."""

from email.message import Message


def message_from_string(s, _class=Message, policy=None):
    msg = _class(policy)
    msg.set_payload(s)
    return msg


def message_from_bytes(s, _class=Message, policy=None):
    msg = _class(policy)
    msg.set_payload(s.decode() if isinstance(s, bytes) else s)
    return msg


def message_from_file(fp, _class=Message, policy=None):
    return message_from_string(fp.read(), _class, policy)


def message_from_binary_file(fp, _class=Message, policy=None):
    return message_from_bytes(fp.read(), _class, policy)


class Parser:
    def __init__(self, _class=Message, policy=None):
        self._class = _class
        self.policy = policy

    def parse(self, fp, headersonly=False):
        return message_from_file(fp, self._class, self.policy)

    def parsestr(self, text, headersonly=False):
        return message_from_string(text, self._class, self.policy)


class BytesParser:
    def __init__(self, _class=Message, policy=None):
        self._class = _class
        self.policy = policy

    def parse(self, fp, headersonly=False):
        return message_from_binary_file(fp, self._class, self.policy)

    def parsebytes(self, text, headersonly=False):
        return message_from_bytes(text, self._class, self.policy)


class FeedParser:
    def __init__(self, _factory=Message, policy=None):
        self._factory = _factory
        self.policy = policy
        self._input = ""

    def feed(self, data):
        self._input += data

    def close(self):
        return message_from_string(self._input, self._factory, self.policy)


class BytesFeedParser(FeedParser):
    def __init__(self, _factory=Message, policy=None):
        super().__init__(_factory, policy)
        self._input = b""

    def feed(self, data):
        self._input += data

    def close(self):
        return message_from_bytes(self._input, self._factory, self.policy)
