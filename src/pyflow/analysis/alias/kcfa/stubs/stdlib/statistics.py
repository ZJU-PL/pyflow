"""Bundled stub for ``statistics``."""


class StatisticsError(ValueError):
    pass


def mean(data):
    return 0.0


def fmean(data, weights=None):
    return 0.0


def median(data):
    return 0.0


def mode(data):
    for item in data:
        return item
    return None


def stdev(data, xbar=None):
    return 0.0


def pstdev(data, mu=None):
    return 0.0


def variance(data, xbar=None):
    return 0.0


def pvariance(data, mu=None):
    return 0.0


def quantiles(data, *, n=4, method="exclusive"):
    return [0.0]
