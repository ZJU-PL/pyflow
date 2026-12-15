import sys


class LogRecord:
    def __init__(
        self, name, level, pathname, lineno, msg, args, exc_info, func=None, sinfo=None, **kwargs
    ):
        self.name = name
        self.level = level
        self.pathname = pathname
        self.lineno = lineno
        self.msg = msg
        self.args = args
        self.exc_info = exc_info
        self.func = func
        self.funcName = func
        self.stack_info = sinfo
        self.levelno = level

    def getMessage(self):
        return str(self.msg)


_record_factory = LogRecord


def getLogRecordFactory():
    return _record_factory


def setLogRecordFactory(factory):
    global _record_factory
    _record_factory = factory


class Formatter:
    def __init__(self, fmt=None, datefmt=None, style="%"):
        self.fmt = fmt
        self.datefmt = datefmt
        self.style = style

    def format(self, record):
        return record.getMessage()


class Filter:
    def __init__(self, name=""):
        self.name = name

    def filter(self, record):
        return True


class Filterer:
    def __init__(self):
        self.filters = []

    def addFilter(self, filter):
        self.filters.append(filter)
        # Install the callback loop only on objects with a registered filter.
        self._filter_impl = self._run_filters

    def removeFilter(self, filter):
        self.filters.remove(filter)

    def filter(self, record):
        return self._filter_impl(record)

    def _filter_impl(self, record):
        return True

    def _run_filters(self, record):
        for fn in self.filters:
            callback = getattr(fn, "filter", fn)
            replacement = callback(record)
            if isinstance(replacement, LogRecord):
                record = replacement
        return record


class Handler(Filterer):
    def __init__(self, level=0):
        self.level = level
        self.formatter = Formatter()
        Filterer.__init__(self)

    def setLevel(self, level):
        self.level = level

    def setFormatter(self, formatter):
        self.formatter = formatter

    def format(self, record):
        return self.formatter.format(record)

    def emit(self, record):
        pass

    def handle(self, record):
        decision = self.filter(record)
        if isinstance(decision, LogRecord):
            record = decision
        if decision:
            self.emit(record)
        return decision


class StreamHandler(Handler):
    terminator = "\n"

    def __init__(self, stream=None):
        Handler.__init__(self)
        self.stream = sys.stderr if stream is None else stream

    def setStream(self, stream):
        old = self.stream
        self.flush()
        self.stream = stream
        return old

    def flush(self):
        self.stream.flush()

    def emit(self, record):
        self.stream.write(self.format(record) + self.terminator)
        self.flush()


class FileHandler(StreamHandler):
    def __init__(self, filename, mode="a", encoding=None, delay=False):
        StreamHandler.__init__(self, None)
        self.filename = filename
        self.mode = mode
        self.encoding = encoding


class NullHandler(Handler):
    def emit(self, record):
        pass


class _LogMethods:
    def debug(self, msg, *args, **kwargs):
        self.log(DEBUG, msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self.log(INFO, msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self.log(WARNING, msg, *args, **kwargs)

    def warn(self, msg, *args, **kwargs):
        self.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self.log(ERROR, msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        self.log(CRITICAL, msg, *args, **kwargs)

    def fatal(self, msg, *args, **kwargs):
        self.critical(msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        kwargs["exc_info"] = True
        self.error(msg, *args, **kwargs)


class LoggerAdapter(_LogMethods):
    def __init__(self, logger, extra=None, merge_extra=False):
        self.logger = logger
        self.extra = extra
        self.merge_extra = merge_extra

    def process(self, msg, kwargs):
        if self.merge_extra and "extra" in kwargs:
            kwargs["extra"] = {**self.extra, **kwargs["extra"]}
        else:
            kwargs["extra"] = self.extra
        return msg, kwargs

    def log(self, level, msg, *args, **kwargs):
        msg, kwargs = self.process(msg, kwargs)
        self.logger.log(level, msg, *args, **kwargs)


class Logger(Filterer, _LogMethods):
    def __init__(self, name, level=0):
        self.name = name
        self.level = level
        self.parent = None
        self.handlers = []
        Filterer.__init__(self)
        self.disabled = False
        self.propagate = True

    def setLevel(self, level):
        self.level = level

    def addHandler(self, hdlr):
        self.handlers.append(hdlr)

    def removeHandler(self, hdlr):
        self.handlers.remove(hdlr)

    def handle(self, record):
        decision = self.filter(record)
        if isinstance(decision, LogRecord):
            record = decision
        if decision:
            self.callHandlers(record)

    def callHandlers(self, record):
        handlers = list(self.handlers)
        if self is not root and self.propagate:
            handlers.extend(root.handlers)
        if not handlers and lastResort is not None:
            handlers.append(lastResort)
        for hdlr in handlers:
            hdlr.handle(record)

    def makeRecord(
        self, name, level, fn, lno, msg, args, exc_info, func=None, extra=None, sinfo=None
    ):
        record = _record_factory(name, level, fn, lno, msg, args, exc_info, func, sinfo)
        if extra is not None:
            record.__dict__.update(extra)
        return record

    def _log(self, level, msg, args, exc_info=None, extra=None):
        record = self.makeRecord(self.name, level, "", 0, msg, args, exc_info, extra=extra)
        self.handle(record)

    def log(self, level, msg, *args, **kwargs):
        self._log(level, msg, args, kwargs.get("exc_info"), kwargs.get("extra"))


lastResort = StreamHandler()
root = Logger("root")
_loggers = {"root": root}


def getLogger(name=None):
    if name is None:
        return root
    if name not in _loggers:
        _loggers[name] = Logger(name)
    return _loggers[name]


def basicConfig(**kwargs):
    if "stream" in kwargs:
        root.addHandler(StreamHandler(kwargs["stream"]))
    for handler in kwargs.get("handlers", ()):
        root.addHandler(handler)


def debug(msg, *args, **kwargs):
    getLogger().debug(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    getLogger().info(msg, *args, **kwargs)


def warning(msg, *args, **kwargs):
    getLogger().warning(msg, *args, **kwargs)


def warn(msg, *args, **kwargs):
    warning(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    getLogger().error(msg, *args, **kwargs)


def critical(msg, *args, **kwargs):
    getLogger().critical(msg, *args, **kwargs)


def fatal(msg, *args, **kwargs):
    critical(msg, *args, **kwargs)


def exception(msg, *args, **kwargs):
    getLogger().exception(msg, *args, **kwargs)


def log(level, msg, *args, **kwargs):
    getLogger().log(level, msg, *args, **kwargs)


CRITICAL = 50
FATAL = CRITICAL
ERROR = 40
WARNING = 30
WARN = WARNING
INFO = 20
DEBUG = 10
NOTSET = 0


_levels = {
    "CRITICAL": CRITICAL,
    "ERROR": ERROR,
    "WARNING": WARNING,
    "INFO": INFO,
    "DEBUG": DEBUG,
    "NOTSET": NOTSET,
    "FATAL": FATAL,
    "WARN": WARN,
}


def addLevelName(level, levelName):
    _levels[levelName] = level


def getLevelNamesMapping():
    return dict(_levels)
