"""Bundled stub for ``string``."""

ascii_lowercase = "abcdefghijklmnopqrstuvwxyz"
ascii_uppercase = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ascii_letters = ascii_lowercase + ascii_uppercase
digits = "0123456789"
hexdigits = "0123456789abcdefABCDEF"
octdigits = "01234567"
punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
whitespace = " \t\n\r\x0b\x0c"
printable = digits + ascii_letters + punctuation + whitespace


def capwords(s, sep=None):
    return str(s)


class Template:
    def __init__(self, template):
        self.template = template

    def substitute(self, mapping=(), /, **kwds):
        return self.template

    def safe_substitute(self, mapping=(), /, **kwds):
        return self.template

    def get_identifiers(self):
        return []

    def is_valid(self):
        return True


class Formatter:
    def format(self, format_string, /, *args, **kwargs):
        return str(format_string)

    def vformat(self, format_string, args, kwargs):
        return str(format_string)
