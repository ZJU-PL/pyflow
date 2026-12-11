"""Bundled stub for ``argparse``."""

SUPPRESS = "==SUPPRESS=="
OPTIONAL = "?"
ZERO_OR_MORE = "*"
ONE_OR_MORE = "+"


class ArgumentError(Exception):
    pass


class Namespace:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__


class _Action:
    def __init__(self, option_strings=(), dest="", default=None, **kwargs):
        self.option_strings = list(option_strings)
        self.dest = dest
        self.default = default


class _SubParsersAction:
    def __init__(self, parser):
        self._parser = parser
        self._choices = {}

    def add_parser(self, name, **kwargs):
        sub = ArgumentParser(**kwargs)
        self._choices[name] = sub
        return sub


class _ArgumentGroup:
    def __init__(self, parser):
        self._parser = parser

    def add_argument(self, *args, **kwargs):
        return self._parser.add_argument(*args, **kwargs)

    def add_mutually_exclusive_group(self, **kwargs):
        return _ArgumentGroup(self._parser)


def _unset_type(_value):
    return None


class ArgumentParser:
    def __init__(self, *args, **kwargs):
        self._defaults = {}

    def add_argument(
        self,
        *name_or_flags,
        action=None,
        nargs=None,
        const=None,
        default=None,
        type=_unset_type,
        choices=None,
        required=False,
        help=None,
        metavar=None,
        dest=None,
        version=None,
        deprecated=False,
        **kwargs,
    ):
        if not dest and name_or_flags:
            raw = name_or_flags[-1]
            if isinstance(raw, str):
                dest = raw.lstrip("-").replace("-", "_")
        parsed_default = default
        if parsed_default is None and type is not None and type is not _unset_type:
            parsed_default = type("0")
        if dest:
            self._defaults[dest] = parsed_default
        return _Action(option_strings=name_or_flags, dest=dest or "", default=parsed_default)

    def add_argument_group(self, *args, **kwargs):
        return _ArgumentGroup(self)

    def add_mutually_exclusive_group(self, **kwargs):
        return _ArgumentGroup(self)

    def add_subparsers(self, **kwargs):
        dest = kwargs.get("dest")
        if dest:
            self._defaults[dest] = None
        return _SubParsersAction(self)

    def set_defaults(self, **kwargs):
        self._defaults.update(kwargs)

    def get_default(self, dest):
        return self._defaults.get(dest)

    def parse_args(self, args=None, namespace=None):
        ns = namespace or Namespace()
        for key, val in self._defaults.items():
            setattr(ns, key, val)
        return ns

    def parse_known_args(self, args=None, namespace=None):
        return (self.parse_args(args, namespace), [""])

    def error(self, message):
        raise SystemExit(2)

    def print_help(self, file=None):
        return None


class FileType:
    def __init__(self, mode="r", bufsize=-1, encoding=None, errors=None):
        self._mode = mode

    def __call__(self, string):
        return open(string, self._mode)


class RawDescriptionHelpFormatter:
    pass


class ArgumentDefaultsHelpFormatter:
    pass
