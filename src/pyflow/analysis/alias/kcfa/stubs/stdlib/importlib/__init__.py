"""Bundled stub for ``importlib``."""

from importlib import machinery as machinery
from importlib import metadata as metadata
from importlib import resources as resources
from importlib import util as util
from importlib.machinery import ModuleSpec, _Loader, _Module
from importlib.resources import _FileHandle, _Traversable


def import_module(name, package=None):
    mod = _Module(name)
    mod.__package__ = package
    return mod


def find_loader(name, path=None):
    return _Loader(name)


def find_spec(name, package=None, target=None):
    return ModuleSpec(name, _Loader(name))


def reload(module):
    return module


def invalidate_caches():
    pass


util_find_spec = util.find_spec
util_module_from_spec = util.module_from_spec
util_spec_from_loader = util.spec_from_loader
util_spec_from_file_location = util.spec_from_file_location
resources_files = resources.files
resources_as_file = resources.as_file
