import posixpath as path


def cpu_count():
    # A count may be unavailable on the target platform.
    return 1 if name else None


def getpid():
    return 1


def kill(pid, signal, /):
    # The signal stub models handler invocation at registration time.
    return None


class _StatResult:
    def __init__(self):
        self.st_mode = 0
        self.st_ino = 0
        self.st_dev = 0
        self.st_nlink = 0
        self.st_uid = 0
        self.st_gid = 0
        self.st_size = 0
        self.st_atime = 0.0
        self.st_mtime = 0.0
        self.st_ctime = 0.0


def stat(path, *, dir_fd=None, follow_symlinks=True):
    return _StatResult()


def lstat(path, *, dir_fd=None):
    return _StatResult()


def listdir(path="."):
    # One concrete entry keeps ``for name in os.listdir(...)`` bound to a str
    # instead of leaving the loop variable unanalysed.
    return ["file"]


def getcwd():
    return "/"


def chdir(path):
    pass


def mkdir(path, mode=0o777):
    pass


def makedirs(name, mode=0o777, exist_ok=False):
    pass


def remove(path):
    pass


def unlink(path):
    pass


def rmdir(path):
    pass


def removedirs(name):
    pass


def rename(src, dst):
    pass


def renames(old, new):
    pass


def replace(src, dst):
    pass


def walk(top, topdown=True, onerror=None, followlinks=False):
    return [(top, ["dir"], ["file"])]


def getenv(key, default=None):
    return default


def putenv(key, value):
    pass


def unsetenv(key):
    pass


# The private binding name is an analysis-only sentinel used by the capability
# layer to recognise the environment mapping without adding a stub constructor
# call (which would itself show up as unresolved in the pointer solver).
_pyflow_os_environ = {}
environ = _pyflow_os_environ
name = "posix"
sep = "/"
altsep = None
extsep = "."
pathsep = ":"
linesep = "\n"
devnull = "/dev/null"


class _ScandirIterator:
    def __init__(self, path):
        self.path = path
        self._entries = [DirEntry("file", path)]

    def __iter__(self):
        return iter(self._entries)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DirEntry:
    def __init__(self, name, path):
        self.name = name
        self.path = path

    def is_dir(self, *, follow_symlinks=True):
        return True

    def is_file(self, *, follow_symlinks=True):
        return True

    def is_symlink(self):
        return False

    def is_junction(self):
        return False

    def inode(self):
        return 0

    def stat(self, *, follow_symlinks=True):
        return _StatResult()

    def __fspath__(self):
        return self.path


def scandir(path="."):
    return _ScandirIterator(path)


def fdopen(fd, mode="r", *args, **kwargs):
    class _File:
        def __init__(self):
            self.fd = fd
            self.mode = mode

        def read(self, size=-1):
            return ""

        def write(self, data):
            return len(data)

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    return _File()


def chroot(path):
    pass


def getxattr(path, attribute, *args, **kwargs):
    return b""


def setxattr(path, attribute, value, flags=0):
    pass


def lockf(fd, cmd, len=0, start=0, whence=0):
    pass


def open(file, flags, mode=0o777, *, dir_fd=None):
    return 0


def close(fd):
    pass


def read(fd, n):
    return b""


def write(fd, data):
    return len(data)


def dup(fd):
    return fd


def dup2(fd, fd2):
    return fd2


def pipe():
    return (0, 1)


def system(command):
    return 0


class _Popen:
    def __init__(self, command, mode="r", buffering=-1):
        self.command = command
        self.mode = mode

    def read(self, size=-1):
        return ""

    def write(self, data):
        return len(data)

    def close(self):
        pass

    def poll(self):
        return 0

    def wait(self):
        return 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def popen(command, mode="r", buffering=-1):
    return _Popen(command, mode, buffering)


def execv(path, args):
    pass


def execve(path, args, env):
    pass


def execl(path, *args):
    pass


def execle(path, *args):
    pass


def execlp(path, *args):
    pass


def execlpe(path, *args):
    pass


def execvp(path, args):
    pass


def execvpe(path, args, env):
    pass


def spawnv(mode, path, args):
    return 0


def spawnve(mode, path, args, env):
    return 0


def spawnl(mode, path, *args):
    return 0


def spawnle(mode, path, *args):
    return 0


def spawnlp(mode, path, *args):
    return 0


def spawnlpe(mode, path, *args):
    return 0


def spawnvp(mode, path, args):
    return 0


def spawnvpe(mode, path, args, env):
    return 0


def posix_spawn(path, args, env):
    return 0


def posix_spawnp(path, args, env):
    return 0


def urandom(n):
    return b"\x00" * n


def access(path, mode):
    return True


def chmod(path, mode):
    pass


def chown(path, uid, gid):
    pass


def link(src, dst):
    pass


def symlink(src, dst):
    pass


def readlink(path):
    return str(path)


def utime(path, times=None, *, ns=None, dir_fd=None, follow_symlinks=True):
    pass


def fspath(path):
    if hasattr(path, "__fspath__"):
        return path.__fspath__()
    return path


F_OK = 0
R_OK = 4
W_OK = 2
X_OK = 1
