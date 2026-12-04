class ModuleInfo:
    def __init__(self, module_finder, name, ispkg=False):
        self.module_finder = module_finder
        self.name = name
        self.ispkg = ispkg


def iter_modules(path=None, prefix=""):
    return []


def walk_packages(path=None, prefix="", onerror=None):
    return iter_modules(path=path, prefix=prefix)


def get_data(package, resource):
    return b""
