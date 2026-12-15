def _default_identity(value):
    return value


def _default_object_pairs_hook(pairs):
    return dict(pairs)


class JSONDecodeError(ValueError):
    def __init__(self, msg, doc, pos):
        self.msg = msg
        self.doc = doc
        self.pos = pos


class JSONEncoder:
    def __init__(
        self,
        skipkeys=False,
        ensure_ascii=True,
        check_circular=True,
        allow_nan=True,
        sort_keys=False,
        indent=None,
        separators=None,
        default=None,
    ):
        self.skipkeys = skipkeys
        self.ensure_ascii = ensure_ascii
        self.check_circular = check_circular
        self.allow_nan = allow_nan
        self.sort_keys = sort_keys
        self.indent = indent
        self.separators = separators
        if default is not None:
            self.default = default

    def default(self, o):
        return o

    def encode(self, o):
        fallback = self.default(o)
        self._encode_children(o)
        self._encode_children(fallback)
        return str(fallback)

    def _encode_children(self, obj):
        if isinstance(obj, dict):
            for key in obj:
                child = obj[key]
                self.default(child)
                self._encode_children(child)
        if isinstance(obj, (list, tuple)):
            for child in obj:
                self.default(child)
                self._encode_children(child)

    def iterencode(self, o):
        return [self.encode(o)]


class JSONDecoder:
    def __init__(
        self,
        object_hook=_default_identity,
        parse_float=_default_identity,
        parse_int=_default_identity,
        parse_constant=_default_identity,
        strict=True,
        object_pairs_hook=_default_object_pairs_hook,
    ):
        self.object_hook = object_hook if object_hook is not None else _default_identity
        self.parse_float = parse_float
        self.parse_int = parse_int
        self.parse_constant = parse_constant
        self.strict = strict
        self.object_pairs_hook = (
            object_pairs_hook if object_pairs_hook is not None else _default_object_pairs_hook
        )

    def decode(self, s):
        # One abstract element cell joins possible JSON values. Arrays and
        # objects point back into that cell, so nesting needs no depth cutoff.
        text = str(s)
        values = [text, None, True, False, len(text), float(text)]
        if self.parse_float is not None:
            values.append(self.parse_float(text))
        if self.parse_int is not None:
            values.append(self.parse_int(text))
        if self.parse_constant is not None:
            values.append(self.parse_constant(text))
        array = []
        data = {}
        pairs = []
        for item in values:
            array.append(item)
            data[text] = item
            pairs.append((text, item))
        values.append(array)
        values.append(data)
        if self.object_pairs_hook is not None:
            values.append(self.object_pairs_hook(pairs))
        if self.object_hook is not None:
            values.append(self.object_hook(data))
        return next(iter(values))

    def raw_decode(self, s, idx=0):
        return self.decode(s), len(s)


def loads(
    s,
    cls=JSONDecoder,
    object_hook=_default_identity,
    parse_float=_default_identity,
    parse_int=_default_identity,
    parse_constant=_default_identity,
    object_pairs_hook=_default_object_pairs_hook,
    strict=True,
):
    decoder = cls(
        object_hook=object_hook,
        parse_float=parse_float,
        parse_int=parse_int,
        parse_constant=parse_constant,
        strict=strict,
        object_pairs_hook=object_pairs_hook,
    )
    return decoder.decode(s)


def dumps(
    obj,
    skipkeys=False,
    ensure_ascii=True,
    check_circular=True,
    allow_nan=True,
    cls=JSONEncoder,
    indent=None,
    separators=None,
    default=None,
    sort_keys=False,
):
    encoder = cls(
        skipkeys=skipkeys,
        ensure_ascii=ensure_ascii,
        check_circular=check_circular,
        allow_nan=allow_nan,
        sort_keys=sort_keys,
        indent=indent,
        separators=separators,
        default=default,
    )
    return encoder.encode(obj)


def load(
    fp,
    cls=JSONDecoder,
    object_hook=_default_identity,
    parse_float=_default_identity,
    parse_int=_default_identity,
    parse_constant=_default_identity,
    object_pairs_hook=_default_object_pairs_hook,
    strict=True,
):
    s = fp.read()
    return loads(
        s,
        cls=cls,
        object_hook=object_hook,
        parse_float=parse_float,
        parse_int=parse_int,
        parse_constant=parse_constant,
        object_pairs_hook=object_pairs_hook,
        strict=strict,
    )


def dump(
    obj,
    fp,
    skipkeys=False,
    ensure_ascii=True,
    check_circular=True,
    allow_nan=True,
    cls=JSONEncoder,
    indent=None,
    separators=None,
    default=None,
    sort_keys=False,
):
    s = dumps(
        obj,
        skipkeys=skipkeys,
        ensure_ascii=ensure_ascii,
        check_circular=check_circular,
        allow_nan=allow_nan,
        cls=cls,
        indent=indent,
        separators=separators,
        default=default,
        sort_keys=sort_keys,
    )
    fp.write(s)
    return None
