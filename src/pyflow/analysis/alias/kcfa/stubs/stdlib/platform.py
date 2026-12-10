"""Bundled stub for ``platform``."""


def system():
    return "Linux"


def release():
    return ""


def version():
    return ""


def machine():
    return "x86_64"


def processor():
    return "x86_64"


def node():
    return "localhost"


def platform(aliased=0, terse=0):
    return "Linux-x86_64"


def architecture(executable="", bits="", linkage=""):
    return ("64bit", "ELF")


def python_version():
    return "3.13.0"


def python_version_tuple():
    return ("3", "13", "0")


def python_implementation():
    return "CPython"


def uname():
    return ("Linux", "localhost", "", "", "x86_64")
