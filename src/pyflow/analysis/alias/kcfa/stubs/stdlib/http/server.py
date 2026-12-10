"""Bundled stub for ``http.server``."""


class BaseHTTPRequestHandler:
    def __init__(self, request=None, client_address=("127.0.0.1", 0), server=None):
        self.request = request
        self.client_address = client_address
        self.server = server
        self.headers = {}
        self.path = "/"
        self.command = "GET"

    def send_response(self, code, message=None):
        pass

    def send_header(self, keyword, value):
        self.headers[keyword] = value

    def end_headers(self):
        pass

    def send_error(self, code, message=None, explain=None):
        pass


class SimpleHTTPRequestHandler(BaseHTTPRequestHandler):
    pass


class HTTPServer:
    def __init__(self, server_address, RequestHandlerClass, bind_and_activate=True):
        self.server_address = server_address
        self.RequestHandlerClass = RequestHandlerClass

    def serve_forever(self, poll_interval=0.5):
        handler = self.RequestHandlerClass(None, self.server_address, self)
        for name in ("do_GET", "do_POST", "do_PUT", "do_DELETE"):
            meth = getattr(handler, name, None)
            if callable(meth):
                meth()

    def handle_request(self):
        pass

    def shutdown(self):
        pass

    def server_close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type=None, exc=None, tb=None):
        self.server_close()
        return False


class ThreadingHTTPServer(HTTPServer):
    pass
