"""Bundled stub for ``ctypes``."""


class _CDataMeta(type):
    def __mul__(cls, count):
        class _ArrayType(Array):
            _type_ = cls
            _length_ = count

        return _ArrayType


class _CData(metaclass=_CDataMeta):
    value = 0

    def __init__(self, value=0):
        self.value = value


class Array(_CData):
    def __init__(self, *args):
        self._items = list(args)

    def __getitem__(self, index):
        return self._items[index] if self._items else self._type_()

    def __setitem__(self, index, value):
        self._items.append(value)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)


class _Pointer(_CData):
    def __init__(self, contents=None):
        self.contents = contents

    def __getitem__(self, index):
        return self.contents


class c_int8(_CData):
    pass


class c_int16(_CData):
    pass


class c_int32(_CData):
    pass


class c_int64(_CData):
    pass


class c_uint8(_CData):
    pass


class c_uint16(_CData):
    pass


class c_uint32(_CData):
    pass


class c_uint64(_CData):
    pass


class c_ubyte(_CData):
    pass


class c_byte(_CData):
    pass


class c_short(_CData):
    pass


class c_ushort(_CData):
    pass


class c_int(_CData):
    pass


class c_uint(_CData):
    pass


class c_long(_CData):
    pass


class c_ulong(_CData):
    pass


class c_longlong(_CData):
    pass


class c_ulonglong(_CData):
    pass


class c_size_t(_CData):
    pass


class c_ssize_t(_CData):
    pass


class c_float(_CData):
    pass


class c_double(_CData):
    pass


class c_char(_CData):
    value = b""


class c_char_p(_CData):
    value = b""


class c_void_p(_CData):
    value = 0


class c_bool(_CData):
    value = False


class Structure(_CData):
    _fields_ = ()

    def __init__(self, *args, **kwargs):
        for name, val in kwargs.items():
            setattr(self, name, val)


class Union(_CData):
    _fields_ = ()

    def __init__(self, *args, **kwargs):
        for name, val in kwargs.items():
            setattr(self, name, val)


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


def POINTER(cls):
    class _PointerType(_Pointer):
        _type_ = cls

    return _PointerType


def sizeof(obj_or_type):
    return 0


def cast(obj, typ):
    return obj
