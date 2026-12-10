"""Bundled stub for ``email.mime.multipart``."""

from email.mime.base import MIMEBase


class MIMEMultipart(MIMEBase):
    def __init__(self, _subtype="mixed", boundary=None, _subparts=None, policy=None, **_params):
        super().__init__("multipart", _subtype, policy)
        self._payload = list(_subparts) if _subparts else []
        self._boundary = boundary

    def attach(self, payload):
        if self._payload is None:
            self._payload = []
        self._payload.append(payload)
