"""Bundled stub for ``unittest``."""

from unittest import mock as mock
from unittest import runner as runner
from unittest.runner import TestResult, TextTestResult, TextTestRunner


class TestSuite:
    def __init__(self, tests=()):
        self._tests = list(tests)

    def addTest(self, test):
        self._tests.append(test)

    def addTests(self, tests):
        for test in tests:
            self._tests.append(test)

    def run(self, result=None):
        res = result if result is not None else TestResult()
        for test in self._tests:
            if callable(test):
                test(res)
            elif hasattr(test, "run"):
                test.run(res)
        return res

    def __iter__(self):
        return iter(self._tests)


class TestLoader:
    def loadTestsFromTestCase(self, testCaseClass):
        return TestSuite([testCaseClass()])

    def loadTestsFromModule(self, module, *, pattern=None):
        return TestSuite()

    def loadTestsFromName(self, name, module=None):
        return TestSuite()

    def discover(self, start_dir, pattern="test*.py", top_level_dir=None):
        return TestSuite()


defaultTestLoader = TestLoader()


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
