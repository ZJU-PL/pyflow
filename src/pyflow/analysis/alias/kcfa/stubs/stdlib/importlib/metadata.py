"""Bundled stub for ``importlib.metadata``."""


class PackageNotFoundError(ModuleNotFoundError):
    pass


class EntryPoint:
    def __init__(self, name="", value="", group=""):
        self.name = name
        self.value = value
        self.group = group

    def load(self):
        return object()


class EntryPoints(tuple):
    def select(self, **params):
        return self

    def get(self, name, default=None):
        return default


class PackageMetadata(dict):
    def get_all(self, name, failobj=None):
        return [self[name]] if name in self else failobj


class Distribution:
    def __init__(self, name="pkg", version="0.0.0"):
        self.name = name
        self.version = version
        self.metadata = PackageMetadata({"Name": name, "Version": version})
        self.entry_points = EntryPoints()

    def read_text(self, filename):
        return ""


def distribution(distribution_name):
    return Distribution(distribution_name)


def distributions(**kwargs):
    return [Distribution()]


def metadata(distribution_name):
    return Distribution(distribution_name).metadata


def version(distribution_name):
    return "0.0.0"


def entry_points(**params):
    return EntryPoints()


def packages_distributions():
    return {}


def requires(distribution_name):
    return []


def files(distribution_name):
    return []
