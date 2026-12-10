"""Bundled stub for ``asyncio.subprocess``."""

PIPE = -1
STDOUT = -2
DEVNULL = -3


class StreamReader:
    async def read(self, n=-1):
        return b""

    async def readline(self):
        return b""

    async def readexactly(self, n):
        return b""

    def feed_eof(self):
        return None

    def at_eof(self):
        return True


class StreamWriter:
    def write(self, data):
        return None

    def writelines(self, data):
        return None

    async def drain(self):
        return None

    def close(self):
        return None

    async def wait_closed(self):
        return None


class Process:
    def __init__(self):
        self.stdin = StreamWriter()
        self.stdout = StreamReader()
        self.stderr = StreamReader()
        self.pid = 1
        self.returncode = 0

    async def wait(self):
        return self.returncode

    async def communicate(self, input=None):
        return (b"", b"")

    def terminate(self):
        return None

    def kill(self):
        return None

    def send_signal(self, signal):
        return None


async def create_subprocess_exec(program, *args, **kwargs):
    return Process()


async def create_subprocess_shell(cmd, **kwargs):
    return Process()
