"""Bundled stub for ``xml.etree.ElementTree``."""


class ParseError(SyntaxError):
    pass


class Element:
    def __init__(self, tag, attrib=None, **extra):
        self.tag = tag
        self.attrib = dict(attrib) if attrib is not None else {}
        self.attrib.update(extra)
        self.text = None
        self.tail = None
        self._children = []

    def append(self, subelement):
        self._children.append(subelement)

    def extend(self, elements):
        for el in elements:
            self._children.append(el)

    def insert(self, index, subelement):
        self._children.insert(index, subelement)

    def remove(self, subelement):
        self._children.remove(subelement)

    def get(self, key, default=None):
        return self.attrib.get(key, default)

    def set(self, key, value):
        self.attrib[key] = value

    def keys(self):
        return self.attrib.keys()

    def items(self):
        return self.attrib.items()

    def iter(self, tag=None):
        yield self
        for child in self._children:
            yield from child.iter(tag)

    def find(self, path, namespaces=None):
        return self._children[0] if self._children else self

    def findall(self, path, namespaces=None):
        return list(self._children)

    def findtext(self, path, default=None, namespaces=None):
        target = self.find(path, namespaces)
        return target.text if target is not None and target.text is not None else default

    def clear(self):
        self.attrib.clear()
        self._children.clear()
        self.text = None
        self.tail = None

    def __len__(self):
        return len(self._children)

    def __getitem__(self, index):
        return self._children[index]

    def __setitem__(self, index, element):
        self._children[index] = element

    def __delitem__(self, index):
        del self._children[index]

    def __iter__(self):
        return iter(self._children)


def SubElement(parent, tag, attrib=None, **extra):
    elem = Element(tag, attrib, **extra)
    parent.append(elem)
    return elem


class ElementTree:
    def __init__(self, element=None, file=None):
        self._root = element if element is not None else Element("root")
        if file is not None and hasattr(file, "read"):
            self._root.text = file.read()

    def getroot(self):
        return self._root

    def parse(self, source, parser=None):
        if hasattr(source, "read"):
            self._root.text = source.read()
        return self._root

    def find(self, path, namespaces=None):
        return self._root.find(path, namespaces)

    def findall(self, path, namespaces=None):
        return self._root.findall(path, namespaces)

    def findtext(self, path, default=None, namespaces=None):
        return self._root.findtext(path, default, namespaces)

    def iter(self, tag=None):
        return self._root.iter(tag)

    def write(
        self,
        file_or_filename,
        encoding="us-ascii",
        xml_declaration=None,
        default_namespace=None,
        method="xml",
        *,
        short_empty_elements=True,
    ):
        data = tostring(self._root, encoding=encoding)
        if hasattr(file_or_filename, "write"):
            file_or_filename.write(data)


def fromstring(text, parser=None):
    elem = Element("root")
    elem.text = text
    return elem


XML = fromstring


def fromstringlist(sequence, parser=None):
    elem = Element("root")
    elem.text = "".join(sequence)
    return elem


def parse(source, parser=None):
    return ElementTree(file=source)


def iterparse(source, events=None, parser=None):
    elem = Element("root")
    if hasattr(source, "read"):
        elem.text = source.read()
    yield ("end", elem)


def tostring(
    element,
    encoding="unicode",
    method="xml",
    *,
    xml_declaration=None,
    default_namespace=None,
    short_empty_elements=True,
):
    text = element.text or ""
    if encoding == "unicode":
        return str(text)
    return str(text).encode()


def tostringlist(element, encoding="unicode", method="xml"):
    return [tostring(element, encoding=encoding, method=method)]


def register_namespace(prefix, uri):
    pass
