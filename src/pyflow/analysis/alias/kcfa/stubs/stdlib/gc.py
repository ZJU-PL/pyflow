"""Bundled stub for ``gc``."""


def collect(generation=2):
    return 0


def enable():
    return None


def disable():
    return None


def isenabled():
    return True


def get_objects(generation=None):
    return []


def get_referrers(*objs):
    return []


def get_referents(*objs):
    return []
