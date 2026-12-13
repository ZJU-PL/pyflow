"""Bundled stub for ``sqlite3``."""

PARSE_DECLTYPES = 1
PARSE_COLNAMES = 2


class Error(Exception):
    pass


class DatabaseError(Error):
    pass


class OperationalError(DatabaseError):
    pass


class IntegrityError(DatabaseError):
    pass


class ProgrammingError(DatabaseError):
    pass


class Row(dict):
    def keys(self):
        return [""]


class Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = ()
        self.rowcount = 0
        self.lastrowid = 0
        self.arraysize = 1

    def execute(self, sql, parameters=()):
        return self

    def executemany(self, sql, seq_of_parameters):
        return self

    def executescript(self, sql_script):
        return self

    def fetchone(self):
        return tuple(["", 0, 0.0, b"", None])

    def fetchmany(self, size=1):
        return [tuple(["", 0, 0.0, b"", None])]

    def fetchall(self):
        return [tuple(["", 0, 0.0, b"", None])]

    def close(self):
        return None

    def __iter__(self):
        return iter([tuple(["", 0, 0.0, b"", None])])


class Connection:
    def __init__(self, database, **kwargs):
        self.database = database
        self.row_factory = None
        self.isolation_level = ""

    def cursor(self, factory=None):
        return Cursor(self)

    def execute(self, sql, parameters=()):
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql, seq_of_parameters):
        return self.cursor().executemany(sql, seq_of_parameters)

    def executescript(self, sql_script):
        return self.cursor().executescript(sql_script)

    def commit(self):
        return None

    def rollback(self):
        return None

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def connect(database, **kwargs):
    return Connection(database, **kwargs)
