"""Bundled stub for ``email.mime.audio``."""

from email.mime.base import MIMEBase


class MIMEAudio(MIMEBase):
    def __init__(self, _audiodata, _subtype=None, _encoder=None, policy=None, **_params):
        super().__init__("audio", _subtype or "octet-stream", policy)
        self._payload = _audiodata
