"""Bundled stub for ``email.policy``."""


class Policy:
    def clone(self, **kwargs):
        return self


default = Policy()
SMTP = Policy()
SMTPUTF8 = Policy()
HTTP = Policy()
strict = Policy()
