class PurePath:
    def __init__(self, *pathsegments):
        if pathsegments:
            self._path = "/".join(str(p) for p in pathsegments)
        else:
            self._path = ""
        self._parts = self._path.split("/") if self._path else []

    @property
    def parts(self):
        return tuple(self._parts)

    @property
    def drive(self):
        return ""

    @property
    def root(self):
        return "/" if self._path.startswith("/") else ""

    @property
    def anchor(self):
        return self.root

    @property
    def parents(self):
        return [PurePath("/".join(self._parts[:-i])) for i in range(1, len(self._parts))]

    @property
    def parent(self):
        return PurePath("/".join(self._parts[:-1])) if len(self._parts) > 1 else PurePath()

    @property
    def name(self):
        return self._parts[-1] if self._parts else ""

    @property
    def suffix(self):
        name = self.name
        if "." in name:
            return "." + name.split(".")[-1]
        return ""

    @property
    def suffixes(self):
        name = self.name
        parts = name.split(".")[1:]
        return ["." + p for p in parts]

    @property
    def stem(self):
        name = self.name
        if "." in name:
            return name.rsplit(".", 1)[0]
        return name

    def as_posix(self):
        return self._path

    def __str__(self):
        return self._path

    def __truediv__(self, other):
        return PurePath(self._path, str(other))

    def __rtruediv__(self, other):
        return PurePath(str(other), self._path)

    def joinpath(self, *other):
        return PurePath(self._path, *other)

    def match(self, pattern):
        return pattern in self._path

    def relative_to(self, other, *extra, walk_up=False):
        other_str = str(other)
        if self._path.startswith(other_str):
            return PurePath(self._path[len(other_str) :].lstrip("/"))
        raise ValueError(f"{self._path} is not relative to {other_str}")

    def with_name(self, name):
        return PurePath("/".join(self._parts[:-1] + [name]))

    def with_suffix(self, suffix):
        return PurePath("/".join(self._parts[:-1] + [self.stem + suffix]))


class PurePosixPath(PurePath):
    pass


class PureWindowsPath(PurePath):
    pass


class Path(PurePath):
    # ``PurePath`` deliberately returns ``PurePath`` for its fluent helpers.
    # ``Path`` must preserve its own identity here, otherwise the ubiquitous
    # ``Path(__file__).parent / "data.json"`` chain loses ``open``/``read_text``
    # and every capability behind it.
    def __truediv__(self, other):
        return Path(self._path, str(other))

    def __rtruediv__(self, other):
        return Path(str(other), self._path)

    def joinpath(self, *other):
        return Path(self._path, *other)

    @property
    def parent(self):
        return Path("/".join(self._parts[:-1])) if len(self._parts) > 1 else Path()

    def with_name(self, name):
        return Path("/".join(self._parts[:-1] + [name]))

    def with_suffix(self, suffix):
        return Path("/".join(self._parts[:-1] + [self.stem + suffix]))

    def relative_to(self, other, *extra, walk_up=False):
        other_str = str(other)
        if self._path.startswith(other_str):
            return Path(self._path[len(other_str) :].lstrip("/"))
        raise ValueError(f"{self._path} is not relative to {other_str}")

    def exists(self, *, follow_symlinks=True):
        return True

    def is_dir(self):
        return True

    def is_file(self):
        return True

    def is_symlink(self):
        return False

    def is_absolute(self):
        return self._path.startswith("/")

    def stat(self, *, follow_symlinks=True):
        class StatResult:
            def __init__(self):
                self.st_size = 0
                self.st_mtime = 0
                self.st_mode = 0

        return StatResult()

    def glob(self, pattern, *, case_sensitive=None):
        return [self]

    def rglob(self, pattern, *, case_sensitive=None):
        return [self]

    def iterdir(self):
        return [self]

    def open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        class File:
            def __init__(self, path, file_mode="r"):
                self.path = path
                self.mode = file_mode

            def read(self, size=-1):
                return b"" if "b" in self.mode else ""

            def readline(self, size=-1):
                return b"" if "b" in self.mode else ""

            def readlines(self, hint=-1):
                return [self.readline()]

            def write(self, s):
                return len(s)

            def writelines(self, lines):
                for line in lines:
                    self.write(line)

            def seek(self, offset, whence=0):
                return 0

            def tell(self):
                return 0

            def flush(self):
                pass

            def close(self):
                pass

            def __iter__(self):
                return iter([self.readline()])

            def __next__(self):
                return self.readline()

            def __enter__(self):
                return self

            def __exit__(self, exc_type=None, exc=None, tb=None):
                return False

        return File(self, mode)

    def symlink_to(self, target, target_is_directory=False):
        pass

    def hardlink_to(self, target):
        pass

    def owner(self):
        return "user"

    def group(self):
        return "group"

    def samefile(self, other_path):
        return str(self) == str(other_path)

    def readlink(self):
        return Path(str(self))

    def read_text(self, encoding=None, errors=None, newline=None):
        return ""

    def read_bytes(self):
        return b""

    def write_text(self, data, encoding=None, errors=None, newline=None):
        return len(data)

    def write_bytes(self, data):
        return len(data)

    def mkdir(self, mode=0o777, parents=False, exist_ok=False):
        pass

    def touch(self, mode=0o666, exist_ok=True):
        pass

    def chmod(self, mode, *, follow_symlinks=True):
        pass

    def unlink(self, missing_ok=False):
        pass

    def rmdir(self):
        pass

    def rename(self, target):
        return Path(target)

    def replace(self, target):
        return Path(target)

    def resolve(self, strict=False):
        return self

    def absolute(self):
        return self

    def expanduser(self):
        return self

    @classmethod
    def home(cls):
        return Path("/home/user")

    @classmethod
    def cwd(cls):
        return Path("/")


class PosixPath(Path):
    pass


class WindowsPath(Path):
    pass
