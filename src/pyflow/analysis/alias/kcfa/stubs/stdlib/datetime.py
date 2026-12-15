class timedelta:
    def __init__(
        self, days=0, seconds=0, microseconds=0, milliseconds=0, minutes=0, hours=0, weeks=0
    ):
        self.days = days
        self.seconds = seconds
        self.microseconds = microseconds

    def total_seconds(self):
        return self.days * 86400 + self.seconds + self.microseconds / 1000000

    def __add__(self, other):
        if isinstance(other, date):
            return other + self
        return timedelta(self.days + other.days, self.seconds + other.seconds)

    def __sub__(self, other):
        return timedelta(self.days - other.days, self.seconds - other.seconds)

    def __mul__(self, other):
        return timedelta(self.days * other, self.seconds * other)

    def __str__(self):
        return f"{self.days} days, {self.seconds} seconds"


class date:
    def __init__(self, year, month, day):
        self.year = year
        self.month = month
        self.day = day

    @classmethod
    def today(cls):
        return cls(2024, 1, 1)

    @classmethod
    def fromtimestamp(cls, timestamp):
        return cls(2024, 1, 1)

    @classmethod
    def fromordinal(cls, ordinal):
        return cls(2024, 1, 1)

    def isoformat(self):
        return str(self)

    def replace(self, year=None, month=None, day=None):
        return date(
            year if year is not None else self.year,
            month if month is not None else self.month,
            day if day is not None else self.day,
        )

    def strftime(self, fmt):
        return fmt

    def __str__(self):
        return f"{self.year}-{self.month:02d}-{self.day:02d}"

    def __add__(self, other):
        # Preserve the timezone of aware datetimes across arithmetic.
        return self.replace()

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if isinstance(other, timedelta):
            return self.replace()
        return timedelta()


class time:
    def isoformat(self, timespec="auto"):
        return str(self)

    def __init__(self, hour=0, minute=0, second=0, microsecond=0, tzinfo=None, *, fold=0):
        self.hour = hour
        self.minute = minute
        self.second = second
        self.microsecond = microsecond
        self.tzinfo = tzinfo
        self.fold = fold

    def replace(
        self, hour=None, minute=None, second=None, microsecond=None, tzinfo=None, *, fold=None
    ):
        return time(
            hour if hour is not None else self.hour,
            minute if minute is not None else self.minute,
            second if second is not None else self.second,
            microsecond if microsecond is not None else self.microsecond,
            tzinfo if tzinfo is not None else self.tzinfo,
            fold=fold if fold is not None else self.fold,
        )

    def strftime(self, fmt):
        return fmt

    def __str__(self):
        return f"{self.hour:02d}:{self.minute:02d}:{self.second:02d}"


class datetime(date):
    def isoformat(self, sep="T", timespec="auto"):
        return str(self)

    def __init__(
        self, year, month, day, hour=0, minute=0, second=0, microsecond=0, tzinfo=None, *, fold=0
    ):
        date.__init__(self, year, month, day)
        self.hour = hour
        self.minute = minute
        self.second = second
        self.microsecond = microsecond
        self.tzinfo = tzinfo
        self.fold = fold

    @classmethod
    def now(cls, tz=None):
        return cls(2024, 1, 1, 0, 0, 0, 0, tz)

    @classmethod
    def utcnow(cls):
        return cls(2024, 1, 1, 0, 0, 0)

    @classmethod
    def today(cls):
        return cls(2024, 1, 1, 0, 0, 0)

    @classmethod
    def fromtimestamp(cls, timestamp, tz=None):
        return cls(2024, 1, 1, 0, 0, 0, 0, tz)

    @classmethod
    def utcfromtimestamp(cls, timestamp):
        return cls(2024, 1, 1, 0, 0, 0)

    @classmethod
    def combine(cls, date, time, tzinfo=...):
        return cls(
            date.year,
            date.month,
            date.day,
            time.hour,
            time.minute,
            time.second,
            time.microsecond,
            time.tzinfo if tzinfo is ... else tzinfo,
            fold=time.fold,
        )

    @classmethod
    def strptime(cls, date_string, format):
        return cls(2024, 1, 1)

    def date(self):
        return date(self.year, self.month, self.day)

    def time(self):
        return time(self.hour, self.minute, self.second, self.microsecond, fold=self.fold)

    def timetz(self):
        return time(
            self.hour, self.minute, self.second, self.microsecond, self.tzinfo, fold=self.fold
        )

    def astimezone(self, tz=None):
        if self.tzinfo is tz:
            return self
        return self.replace(tzinfo=tz)

    def replace(
        self,
        year=None,
        month=None,
        day=None,
        hour=None,
        minute=None,
        second=None,
        microsecond=None,
        tzinfo=None,
        *,
        fold=None,
    ):
        return datetime(
            year if year is not None else self.year,
            month if month is not None else self.month,
            day if day is not None else self.day,
            hour if hour is not None else self.hour,
            minute if minute is not None else self.minute,
            second if second is not None else self.second,
            microsecond if microsecond is not None else self.microsecond,
            tzinfo if tzinfo is not None else self.tzinfo,
            fold=fold if fold is not None else self.fold,
        )

    def timestamp(self):
        return 0.0

    def __str__(self):
        return f"{self.year}-{self.month:02d}-{self.day:02d} {self.hour:02d}:{self.minute:02d}:{self.second:02d}"


class tzinfo:
    def utcoffset(self, dt):
        return timedelta()

    def dst(self, dt):
        return timedelta()

    def tzname(self, dt):
        return ""


class timezone(tzinfo):
    def __init__(self, offset, name=None):
        self.offset = offset
        self.name = name

    def utcoffset(self, dt):
        return self.offset

    def tzname(self, dt):
        return self.name


MINYEAR = 1
MAXYEAR = 9999
date.min = date(MINYEAR, 1, 1)
date.max = date(MAXYEAR, 12, 31)
time.min = time()
time.max = time(23, 59, 59, 999999)
datetime.min = datetime(MINYEAR, 1, 1)
datetime.max = datetime(MAXYEAR, 12, 31, 23, 59, 59, 999999)
UTC = timezone(timedelta())
timezone.utc = UTC
