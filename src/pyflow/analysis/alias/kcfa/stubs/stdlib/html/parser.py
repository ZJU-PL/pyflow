"""Bundled stub for ``html.parser``."""


class HTMLParser:
    def __init__(self, *, convert_charrefs=True):
        self.convert_charrefs = convert_charrefs
        self._rawdata = ""

    def feed(self, data):
        self._rawdata = data
        self.handle_starttag("tag", [("data", data)])
        self.handle_startendtag("tag", [("data", data)])
        self.handle_data(data)
        self.handle_comment(data)
        self.handle_endtag("tag")

    def close(self):
        pass

    def reset(self):
        self._rawdata = ""

    def getpos(self):
        return (1, 0)

    def handle_starttag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        pass

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_data(self, data):
        pass

    def handle_comment(self, data):
        pass

    def handle_decl(self, decl):
        pass

    def handle_pi(self, data):
        pass
