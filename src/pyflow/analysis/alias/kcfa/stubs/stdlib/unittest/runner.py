"""Bundled stub for ``unittest.runner``."""


class TestResult:
    def __init__(self, stream=None, descriptions=None, verbosity=None):
        self.failures = []
        self.errors = []
        self.skipped = []
        self.testsRun = 0

    def wasSuccessful(self):
        return not self.failures and not self.errors


class TextTestResult(TestResult):
    pass


class TextTestRunner:
    resultclass = TextTestResult

    def __init__(
        self,
        stream=None,
        descriptions=True,
        verbosity=1,
        failfast=False,
        buffer=False,
        resultclass=None,
        warnings=None,
        *,
        tb_locals=False,
    ):
        self.stream = stream
        self.verbosity = verbosity
        if resultclass is not None:
            self.resultclass = resultclass

    def _makeResult(self):
        return self.resultclass(self.stream, True, self.verbosity)

    def run(self, test):
        result = self._makeResult()
        if hasattr(test, "run"):
            test.run(result)
        return result
