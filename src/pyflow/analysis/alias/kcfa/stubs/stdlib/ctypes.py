"""Bundled stub for ``ctypes``."""


class _CData:
    value = 0

    def __init__(self, value=0):
        self.value = value


class c_int(_CData):
    pass


class c_uint(_CData):
    pass


class c_long(_CData):
    pass


class c_double(_CData):
    pass


class c_char_p(_CData):
    value = b""


class c_void_p(_CData):
    value = 0


class c_bool(_CData):
    value = False


class Structure(_CData):
    pass


class Union(_CData):
    pass


class _FuncPtr:
    argtypes = ()
    restype = None

    def __call__(self, *args, **kwargs):
        return 0


class CDLL:
    def __init__(self, name, *args, **kwargs):
        self._name = name

    def __getattr__(self, name):
        return _FuncPtr()


class _LibraryLoader:
    def LoadLibrary(self, name):
        return CDLL(name)

    def __getattr__(self, name):
        return CDLL(name)


cdll = _LibraryLoader()
pythonapi = CDLL("python")


def byref(obj, offset=0):
    return obj


def pointer(obj):
    return obj


def sizeof(obj_or_type):
    return 0


def cast(obj, typ):
    return obj
