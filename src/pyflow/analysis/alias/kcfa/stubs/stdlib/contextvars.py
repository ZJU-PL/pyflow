"""Bundled stub for ``contextvars``."""


class _Missing:
    pass


_MISSING = _Missing()


class Token:
    MISSING = _MISSING

    def __init__(self, var, old_value):
        self.var = var
        self.old_value = old_value


class ContextVar:
    def __init__(self, name, *, default=_MISSING):
        self.name = name
        self._value = default

    def get(self, default=_MISSING):
        if not isinstance(self._value, _Missing):
            return self._value
        if not isinstance(default, _Missing):
            return default
        raise LookupError(self.name)

    def set(self, value):
        old = self._value
        self._value = value
        return Token(self, old)

    def reset(self, token):
        self._value = token.old_value


class Context(dict):
    def run(self, callable, *args, **kwargs):
        return callable(*args, **kwargs)

    def copy(self):
        return Context(self)


def copy_context():
    return Context()
