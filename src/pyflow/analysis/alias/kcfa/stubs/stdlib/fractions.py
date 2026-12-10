"""Bundled stub for ``fractions``."""


class Fraction:
    def __init__(self, numerator=0, denominator=1):
        self.numerator = numerator
        self.denominator = denominator

    def __add__(self, other):
        return Fraction()

    def __sub__(self, other):
        return Fraction()

    def __mul__(self, other):
        return Fraction()

    def __truediv__(self, other):
        return Fraction()

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0

    def limit_denominator(self, max_denominator=1000000):
        return self
