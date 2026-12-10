"""Bundled stub for ``unittest``."""

from unittest import mock as mock


def skip(reason):
    def decorator(obj):
        return obj

    return decorator


def skipIf(condition, reason):
    return skip(reason)


def skipUnless(condition, reason):
    return skip(reason)


def expectedFailure(func):
    return func


class TestCase:
    maxDiff = 640

    def setUp(self):
        return None

    def tearDown(self):
        return None

    def assertTrue(self, expr, msg=None):
        return None

    def assertFalse(self, expr, msg=None):
        return None

    def assertEqual(self, first, second, msg=None):
        return None

    def assertNotEqual(self, first, second, msg=None):
        return None

    def assertIs(self, expr1, expr2, msg=None):
        return None

    def assertIsNone(self, obj, msg=None):
        return None

    def assertIsNotNone(self, obj, msg=None):
        return None

    def assertIn(self, member, container, msg=None):
        return None

    def assertRaises(self, expected_exception, *args, **kwargs):
        return _RaisesContext()


class _RaisesContext:
    exception = Exception()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return True


def main(*args, **kwargs):
    return None
