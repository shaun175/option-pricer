"""Contract parameters and exact call prices under geometric Brownian motion."""

import math
from dataclasses import dataclass


def check_integer(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Option:
    spot: float = 100.0
    strike: float = 100.0
    rate: float = 0.05
    sigma: float = 0.2
    maturity: float = 1.0
    dates: int = 252

    def __post_init__(self):
        check_integer("dates", self.dates, 1)
        for name in ("spot", "strike", "rate", "sigma", "maturity"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in ("spot", "strike") and value <= 0:
                raise ValueError(f"{name} must be positive")
            if name in ("sigma", "maturity") and value < 0:
                raise ValueError(f"{name} must be nonnegative")

    @property
    def discount(self):
        return math.exp(-self.rate * self.maturity)


def _normal_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def lognormal_call(mean, strike, variance):
    """Undiscounted call given the price mean and the variance of its log."""
    if variance == 0:
        return max(mean - strike, 0.0)
    sd = math.sqrt(variance)
    d2 = (math.log(mean / strike) - variance / 2) / sd
    return mean * _normal_cdf(d2 + sd) - strike * _normal_cdf(d2)


def european_call(option=Option()):
    """Black-Scholes price without dividends."""
    forward = option.spot / option.discount
    variance = option.sigma**2 * option.maturity
    return option.discount * lognormal_call(forward, option.strike, variance)


def geometric_call(option=Option()):
    """Exact call on the geometric mean of the m closing prices."""
    m = option.dates
    dt = option.maturity / m
    drift = (option.rate - option.sigma**2 / 2) * dt
    variance = option.sigma**2 * dt * (m + 1) * (2 * m + 1) / (6 * m)
    mean = option.spot * math.exp(drift * (m + 1) / 2 + variance / 2)
    return option.discount * lognormal_call(mean, option.strike, variance)
