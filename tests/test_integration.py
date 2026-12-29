import math

import pytest

from reference.formulas import Option, european_call
from reference.integration import arithmetic_call


def test_grid_convergence():
    prices = [arithmetic_call(intervals=n) for n in (256, 512, 1024, 2048, 4096)]
    changes = [abs(b - a) for a, b in zip(prices, prices[1:])]
    assert all(b < a for a, b in zip(changes, changes[1:]))
    assert changes[-1] < 1e-7
    assert round(prices[-1], 5) == 5.78182


def test_one_date_is_european():
    option = Option(dates=1, rate=-0.01, maturity=2, strike=90)
    assert arithmetic_call(option) == pytest.approx(european_call(option), abs=1e-12)


def test_two_dates_with_negative_rate():
    option = Option(spot=110, strike=98, rate=-0.03, maturity=0.7, sigma=0.31, dates=2)
    # Independent check from 128-point Gauss-Hermite quadrature over S1.
    # Given S1, the payoff is half a European call with strike 2K - S1.
    assert arithmetic_call(option) == pytest.approx(14.8218868296274, abs=1e-8)


def test_zero_volatility_excludes_starting_price():
    option = Option(sigma=0, dates=2, maturity=2)
    average = 100 * (math.exp(0.05) + math.exp(0.10)) / 2
    assert arithmetic_call(option) == pytest.approx((average - 100) * math.exp(-0.1))


@pytest.mark.parametrize("intervals", [0, 3, 101, 32.5])
def test_invalid_grid(intervals):
    with pytest.raises(ValueError, match="intervals"):
        arithmetic_call(intervals=intervals)
