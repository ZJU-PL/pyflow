"""Bundled stub for ``zipfile``."""

ZIP_STORED = 0
ZIP_DEFLATED = 8


class BadZipFile(Exception):
    pass


class ZipInfo:
    def __init__(self, filename="NoName", date_time=(1980, 1, 1, 0, 0, 0)):
        self.filename = filename
        self.date_time = date_time
        self.file_size = 0
        self.compress_size = 0


class _ZipMember:
    def read(self, n=-1):
        return b""

    def readline(self):
        return b""

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class ZipFile:
    def __init__(self, file, mode="r", compression=ZIP_STORED, allowZip64=True, compresslevel=None):
        self.filename = file
        self.mode = mode

    def namelist(self):
        return [""]

    def infolist(self):
        return [ZipInfo()]

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        return _ZipMember()

    def read(self, name, pwd=None):
        return b""

    def write(self, filename, arcname=None, compress_type=None, compresslevel=None):
        return None

    def writestr(self, zinfo_or_arcname, data, compress_type=None, compresslevel=None):
        return None

    def extract(self, member, path=None, pwd=None):
        return ""

    def extractall(self, path=None, members=None, pwd=None):
        return None

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def is_zipfile(filename):
    return True
