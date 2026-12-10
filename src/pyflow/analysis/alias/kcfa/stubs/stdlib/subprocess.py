"""Bundled stub for ``subprocess``."""

PIPE = -1
STDOUT = -2
DEVNULL = -3


class SubprocessError(Exception):
    pass


class CalledProcessError(SubprocessError):
    def __init__(self, returncode, cmd, output=None, stderr=None):
        super().__init__()
        self.returncode = returncode
        self.cmd = cmd
        self.output = output
        self.stdout = output
        self.stderr = stderr


class TimeoutExpired(SubprocessError):
    def __init__(self, cmd, timeout, output=None, stderr=None):
        super().__init__()
        self.cmd = cmd
        self.timeout = timeout
        self.output = output
        self.stdout = output
        self.stderr = stderr


class CompletedProcess:
    def __init__(self, args, returncode=0, stdout="", stderr=""):
        self.args = args
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def check_returncode(self):
        return None


class _PipeStream:
    def read(self, n=-1):
        return ""

    def readline(self, n=-1):
        return ""

    def readlines(self, hint=-1):
        return [""]

    def write(self, data):
        return 0

    def close(self):
        return None

    def __iter__(self):
        return iter([""])


class Popen:
    def __init__(self, args, **kwargs):
        self.args = args
        self.stdin = _PipeStream()
        self.stdout = _PipeStream()
        self.stderr = _PipeStream()
        self.pid = 1
        self.returncode = 0

    def communicate(self, input=None, timeout=None):
        return ("", "")

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        return None

    def kill(self):
        return None

    def send_signal(self, sig):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def run(args, **kwargs):
    return CompletedProcess(args, returncode=0, stdout="", stderr="")


def call(args, **kwargs):
    return 0


def check_call(args, **kwargs):
    return 0


def check_output(args, **kwargs):
    return b""


def getoutput(cmd):
    return ""


def getstatusoutput(cmd):
    return (0, "")
