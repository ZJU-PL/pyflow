"""Bundled stub for ``decimal``."""

ROUND_HALF_UP = "ROUND_HALF_UP"
ROUND_HALF_EVEN = "ROUND_HALF_EVEN"
ROUND_DOWN = "ROUND_DOWN"
ROUND_UP = "ROUND_UP"


class DecimalException(ArithmeticError):
    pass


class InvalidOperation(DecimalException):
    pass


class Decimal:
    def __init__(self, value="0"):
        self._value = value

    def __add__(self, other):
        return Decimal()

    def __radd__(self, other):
        return Decimal()

    def __sub__(self, other):
        return Decimal()

    def __mul__(self, other):
        return Decimal()

    def __truediv__(self, other):
        return Decimal()

    def __floordiv__(self, other):
        return Decimal()

    def __mod__(self, other):
        return Decimal()

    def __neg__(self):
        return Decimal()

    def __abs__(self):
        return Decimal()

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0

    def quantize(self, exp, rounding=None):
        return Decimal()


class Context:
    def __init__(self, prec=28, rounding=ROUND_HALF_EVEN):
        self.prec = prec
        self.rounding = rounding


def getcontext():
    return Context()
