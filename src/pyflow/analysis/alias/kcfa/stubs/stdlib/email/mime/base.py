"""Bundled stub for ``email.mime.base``."""

from email.message import Message


class MIMEBase(Message):
    def __init__(self, _maintype, _subtype, policy=None, **_params):
        super().__init__(policy)
        self._headers["content-type"] = f"{_maintype}/{_subtype}"
