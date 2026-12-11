"""Bundled stub for ``importlib.machinery``."""


class ModuleSpec:
    def __init__(self, name, loader, origin=None, loader_state=None, is_package=False):
        self.name = name
        self.loader = loader
        self.origin = origin
        self.loader_state = loader_state
        self.submodule_search_locations = [] if is_package else None
        self.cached = None
        self.parent = name.rpartition(".")[0] if "." in name else ""
        self.has_location = origin is not None


class _Module:
    def __init__(self, name, doc=None):
        self.__name__ = name
        self.__doc__ = doc
        self.__spec__ = None
        self.__loader__ = None
        self.__package__ = name.rpartition(".")[0] if "." in name else ""
        self.__path__ = None
        self.__file__ = None


class _Loader:
    def __init__(self, name):
        self.name = name

    def load_module(self, fullname=None):
        return _Module(self.name if fullname is None else fullname)

    def exec_module(self, module):
        pass

    def create_module(self, spec):
        return _Module(spec.name)


class SourceFileLoader(_Loader):
    def __init__(self, fullname, path):
        super().__init__(fullname)
        self.path = path


class FileFinder:
    def __init__(self, path, *loader_details):
        self.path = path

    def find_spec(self, fullname, target=None):
        return ModuleSpec(fullname, _Loader(fullname), origin=self.path)


class PathFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        return ModuleSpec(fullname, _Loader(fullname))


SOURCE_SUFFIXES = [".py"]
BYTECODE_SUFFIXES = [".pyc"]
EXTENSION_SUFFIXES = [".so"]
