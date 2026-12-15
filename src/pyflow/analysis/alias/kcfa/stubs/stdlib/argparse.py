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


class Action:
    def __init__(self, option_strings=(), dest="", default=None, const=None, **kwargs):
        self.option_strings = list(option_strings)
        self.dest = dest
        self.default = default
        self.const = const
        self.type = kwargs.get("type")
        self.nargs = kwargs.get("nargs")

    def __call__(self, parser, namespace, values, option_string=None):
        # Builtin actions are summarized in add_argument.
        pass


class _SubParsersAction:
    def __init__(self, parser, dest=SUPPRESS):
        self._parser = parser
        self.dest = dest
        self._choices = {}
        self.choices = self._choices

    def add_parser(self, name, **kwargs):
        sub = ArgumentParser(**kwargs)
        self._choices[name] = sub
        self._parser._children.append(sub)
        if self.dest != SUPPRESS:
            self._parser._values[self.dest] = name
        for alias in kwargs.get("aliases", ()):
            self._choices[alias] = sub
            if self.dest != SUPPRESS:
                self._parser._values[self.dest] = alias
        return sub


class _ArgumentGroup:
    def __init__(self, parser):
        self._parser = parser

    def add_argument(self, *args, **kwargs):
        return self._parser.add_argument(*args, **kwargs)

    def add_mutually_exclusive_group(self, **kwargs):
        return _ArgumentGroup(self._parser)

    def set_defaults(self, **kwargs):
        self._parser.set_defaults(**kwargs)


def _unset_type(_value):
    return None


class ArgumentParser:
    def __init__(self, *args, parents=(), **kwargs):
        self._defaults = {}
        self._values = {}
        self._children = []
        help_action = Action(["-h", "--help"], "help")
        self._actions = [help_action]
        # Keep the owning parser with each action, including nested commands.
        self._invocations = [(help_action, self, None, "--help")]
        self._registries = {"type": {}, "action": {}}
        for parent in parents:
            self._defaults.update(parent._defaults)
            self._values.update(parent._values)
            self._children.extend(parent._children)
            self._actions.extend(parent._actions)
            self._invocations.extend(parent._invocations)

    def register(self, registry_name, value, obj):
        self._registries[registry_name][value] = obj

    def add_argument(
        self,
        *name_or_flags,
        action=None,
        dest=None,
        **options,
    ):
        nargs = options.get("nargs")
        const = options.get("const")
        default = options.get("default")
        type_spec = options.get("type", _unset_type)
        if not dest and name_or_flags:
            raw = name_or_flags[-1]
            if isinstance(raw, str):
                dest = raw.lstrip("-").replace("-", "_")
        converter = self._registries["type"].get(type_spec, type_spec)
        converted = converter("0") if callable(converter) else None
        if dest:
            self._defaults[dest] = default
            self._values[dest] = converted
            if const is not None:
                self._values[dest] = const
            # Repeated options and multi-value actions may produce a list
            # even when their default was a scalar or absent.
            if action in ("append", "append_const", "extend") or nargs not in (None, "?"):
                self._values[dest] = [converted, const]
                if action == "append" and nargs not in (None, "?"):
                    self._values[dest] = [[converted]]
        factory = self._registries["action"].get(action, action)
        if not callable(factory):
            factory = Action
        result = factory(option_strings=name_or_flags, dest=dest or "", **options)
        values = [converted] if nargs not in (None, "?") else converted
        self._invocations.append((result, self, values, name_or_flags[0]))
        self._actions.append(result)
        return result

    def add_argument_group(self, *args, **kwargs):
        return _ArgumentGroup(self)

    def add_mutually_exclusive_group(self, **kwargs):
        return _ArgumentGroup(self)

    def add_subparsers(self, *, dest=SUPPRESS, **kwargs):
        if dest != SUPPRESS:
            self._defaults[dest] = None
        return _SubParsersAction(self, dest)

    def set_defaults(self, **kwargs):
        self._defaults.update(kwargs)

    def get_default(self, dest):
        return self._defaults.get(dest)

    def _populate(self, ns, actions):
        # argv may select any registered subcommand. Join their namespace
        # effects at parse time, keeping each parser's own defaults separate.
        ns.__dict__.update(self._defaults)
        ns.__dict__.update(self._values)
        actions.extend(self._invocations)
        for child in self._children:
            ArgumentParser._populate(child, ns, actions)

    def parse_args(self, args=None, namespace=None):
        ns = namespace or Namespace()
        actions = []
        self._populate(ns, actions)
        for action, parser, values, flag in actions:
            action(parser, ns, values, flag)
        return ns

    def parse_known_args(self, args=None, namespace=None):
        return (self.parse_args(args, namespace), [""])

    def parse_intermixed_args(self, args=None, namespace=None):
        return self.parse_args(args, namespace)

    def parse_known_intermixed_args(self, args=None, namespace=None):
        return self.parse_known_args(args, namespace)

    def error(self, message):
        raise SystemExit(2)

    def print_help(self, file=None):
        return None

    def print_usage(self, file=None):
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
