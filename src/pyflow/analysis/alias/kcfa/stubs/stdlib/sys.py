"""Bundled stub for ``sys``."""

_pyflow_sys_argv = [""]
argv = _pyflow_sys_argv
_pyflow_sys_path = [""]
path = _pyflow_sys_path
_pyflow_sys_modules = {}
modules = _pyflow_sys_modules
meta_path = []
path_hooks = []
path_importer_cache = {}
builtin_module_names = ("builtins", "sys")

version = "3.13.0"
winver = "3.13"
hexversion = 0x030D00F0
version_info = (3, 13, 0, "final", 0)
platform = "linux"
executable = "/usr/bin/python3"
prefix = "/usr"
base_prefix = "/usr"
exec_prefix = "/usr"
base_exec_prefix = "/usr"
maxsize = 9223372036854775807
maxunicode = 1114111
byteorder = "little"
flags = ()
warnoptions = []


class _Implementation:
    name = "cpython"
    cache_tag = "cpython-313"
    version = (3, 13, 0, "final", 0)


implementation = _Implementation()


class _TextStream:
    encoding = "utf-8"
    errors = "strict"

    def __init__(self, fd):
        self._fd = fd

    def fileno(self):
        return self._fd

    def read(self, size=-1):
        return ""

    def readline(self, size=-1):
        return ""

    def readlines(self, hint=-1):
        return [""]

    def write(self, data):
        return 0

    def writelines(self, lines):
        return None

    def flush(self):
        return None

    def isatty(self):
        return False

    def reconfigure(
        self,
        encoding=None,
        errors=None,
        newline=None,
        line_buffering=None,
        write_through=None,
    ):
        return None

    def close(self):
        return None


stdin = _TextStream(0)
stdout = _TextStream(1)
stderr = _TextStream(2)
__stdin__ = stdin
__stdout__ = stdout
__stderr__ = stderr


class _Code:
    co_name = "<module>"
    co_filename = "<unknown>"
    co_firstlineno = 1


class _Frame:
    def __init__(self, back=None):
        self.f_back = back
        self.f_locals = {}
        self.f_globals = {}
        self.f_builtins = {}
        self.f_code = _Code()
        self.f_lineno = 1


def _getframe(depth=0):
    return _Frame(_Frame())


def _current_frames():
    return {0: _Frame()}


def exc_info():
    return (None, None, None)


def exception():
    return None


def exit(status=0):
    raise SystemExit(status)


def getsizeof(obj, default=0):
    return 0


def getrecursionlimit():
    return 1000


def setrecursionlimit(limit):
    return None


def getdefaultencoding():
    return "utf-8"


def getfilesystemencoding():
    return "utf-8"


def intern(string):
    return string


def getrefcount(obj):
    return 1


def settrace(tracefunc):
    return None


def gettrace():
    return None


def setprofile(profilefunc):
    return None


def getprofile():
    return None


def setdlopenflags(flags):
    return None


def getdlopenflags():
    return 0


def audit(event, *args):
    return None


def addaudithook(hook):
    return None


def excepthook(type_, value, traceback):
    return None
