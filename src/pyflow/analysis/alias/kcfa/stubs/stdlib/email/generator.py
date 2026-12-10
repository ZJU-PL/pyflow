"""Bundled stub for ``email.generator``."""


class Generator:
    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, policy=None):
        self._fp = outfp
        self.policy = policy

    def flatten(self, msg, unixfrom=False, linesep=None):
        self._fp.write(msg.as_string(unixfrom))


class BytesGenerator:
    def __init__(self, outfp, mangle_from_=None, maxheaderlen=None, policy=None):
        self._fp = outfp
        self.policy = policy

    def flatten(self, msg, unixfrom=False, linesep=None):
        self._fp.write(msg.as_bytes(unixfrom))
