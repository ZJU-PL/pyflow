"""Bundled stub for ``difflib``."""


class SequenceMatcher:
    def __init__(self, isjunk=None, a="", b="", autojunk=True):
        self.a = a
        self.b = b

    def set_seqs(self, a, b):
        self.a = a
        self.b = b

    def ratio(self):
        return 1.0

    def quick_ratio(self):
        return 1.0

    def get_opcodes(self):
        return [("equal", 0, 0, 0, 0)]

    def get_matching_blocks(self):
        return [(0, 0, 0)]


class Differ:
    def compare(self, a, b):
        for item in a:
            yield item
        for item in b:
            yield item


class HtmlDiff:
    def make_file(self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5):
        return ""

    def make_table(self, fromlines, tolines, fromdesc="", todesc="", context=False, numlines=5):
        return ""


def get_close_matches(word, possibilities, n=3, cutoff=0.6):
    return [item for item in possibilities]


def unified_diff(a, b, fromfile="", tofile="", fromfiledate="", tofiledate="", n=3, lineterm="\n"):
    return iter([""])


def context_diff(a, b, fromfile="", tofile="", fromfiledate="", tofiledate="", n=3, lineterm="\n"):
    return iter([""])


def ndiff(a, b, linejunk=None, charjunk=None):
    return iter([""])
