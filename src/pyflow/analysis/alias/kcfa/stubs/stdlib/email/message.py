"""Bundled stub for ``email.message``."""


class Message:
    def __init__(self, policy=None):
        self._headers = {}
        self._payload = None
        self._charset = None
        self.policy = policy
        self.preamble = None
        self.epilogue = None
        self.defects = []

    def __getitem__(self, name):
        return self._headers.get(name.lower())

    def __setitem__(self, name, val):
        self._headers[name.lower()] = val

    def __delitem__(self, name):
        del self._headers[name.lower()]

    def __contains__(self, name):
        return name.lower() in self._headers

    def keys(self):
        return self._headers.keys()

    def values(self):
        return self._headers.values()

    def items(self):
        return self._headers.items()

    def get(self, name, failobj=None):
        return self._headers.get(name.lower(), failobj)

    def get_all(self, name, failobj=None):
        val = self._headers.get(name.lower())
        return [val] if val is not None else failobj

    def add_header(self, _name, _value, **_params):
        self._headers[_name.lower()] = _value

    def replace_header(self, _name, _value):
        self._headers[_name.lower()] = _value

    def get_content_type(self):
        return self.get("content-type", "text/plain")

    def get_content_maintype(self):
        return self.get_content_type().split("/")[0]

    def get_content_subtype(self):
        ctype = self.get_content_type()
        parts = ctype.split("/")
        return parts[1] if len(parts) > 1 else ""

    def get_payload(self, i=None, decode=False):
        if i is not None and isinstance(self._payload, list):
            return self._payload[i]
        return self._payload

    def set_payload(self, payload, charset=None):
        self._payload = payload
        self._charset = charset

    def set_charset(self, charset):
        self._charset = charset

    def get_charset(self):
        return self._charset

    def is_multipart(self):
        return isinstance(self._payload, list)

    def get_boundary(self):
        return None

    def set_boundary(self, boundary):
        pass

    def walk(self):
        yield self
        if isinstance(self._payload, list):
            for part in self._payload:
                yield from part.walk()

    def as_string(self, unixfrom=False, maxheaderlen=0, policy=None):
        result = ""
        for name, value in self._headers.items():
            result += f"{name}: {value}\n"
        result += "\n"
        if self._payload:
            result += str(self._payload)
        return result

    def as_bytes(self, unixfrom=False, policy=None):
        return self.as_string(unixfrom).encode()

    def __str__(self):
        return self.as_string()


class EmailMessage(Message):
    def __init__(self, policy=None):
        super().__init__(policy)
        self._attachments = []

    def get_body(self, preferencelist=("related", "html", "plain")):
        return self

    def iter_attachments(self):
        return iter(self._attachments)

    def iter_parts(self):
        if isinstance(self._payload, list):
            return iter(self._payload)
        return iter([])

    def get_content(self, *args, **kwargs):
        return self._payload

    def set_content(self, *args, **kwargs):
        if args:
            self._payload = args[0]

    def add_related(self, *args, **kwargs):
        pass

    def add_alternative(self, *args, **kwargs):
        pass

    def add_attachment(self, *args, **kwargs):
        if args:
            self._attachments.append(args[0])

    def clear(self):
        self._headers.clear()
        self._payload = None

    def clear_content(self):
        self._payload = None
