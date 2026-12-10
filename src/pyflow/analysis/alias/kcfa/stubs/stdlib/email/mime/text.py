"""Bundled stub for ``email.mime.text``."""

from email.mime.base import MIMEBase


class MIMEText(MIMEBase):
    def __init__(self, _text, _subtype="plain", _charset=None, policy=None):
        super().__init__("text", _subtype, policy)
        self._payload = _text
        self._charset = _charset
