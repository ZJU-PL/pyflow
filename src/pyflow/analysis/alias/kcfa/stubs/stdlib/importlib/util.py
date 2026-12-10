"""Bundled stub for ``importlib.util``."""

from importlib.machinery import ModuleSpec, _Loader, _Module


def find_spec(name, package=None):
    return ModuleSpec(name, _Loader(name))


def module_from_spec(spec):
    mod = _Module(spec.name)
    mod.__spec__ = spec
    mod.__loader__ = spec.loader
    mod.__file__ = spec.origin
    return mod


def spec_from_loader(name, loader, *, origin=None, is_package=None):
    return ModuleSpec(name, loader, origin=origin, is_package=is_package or False)


def spec_from_file_location(name, location=None, *, loader=None, submodule_search_locations=None):
    spec = ModuleSpec(name, loader or _Loader(name), origin=location)
    spec.submodule_search_locations = submodule_search_locations
    return spec


def resolve_name(name, package):
    return name


class LazyLoader:
    @classmethod
    def factory(cls, loader):
        return loader

    def __init__(self, loader):
        self.loader = loader

    def exec_module(self, module):
        pass
