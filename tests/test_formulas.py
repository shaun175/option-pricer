import math
from statistics import NormalDist

import pytest

from reference.formulas import Option, european_call, geometric_call


def test_black_scholes():
    assert european_call() == pytest.approx(10.4505835721856, abs=1e-11)


def test_geometric_two_dates():
    # The independent log increments have weights 1 and 1/2 in log(G).
    option = Option(spot=110, strike=98, rate=-0.03, maturity=0.7, sigma=0.31, dates=2)
    dt = option.maturity / 2
    mu = math.log(option.spot) + 1.5 * (option.rate - option.sigma**2 / 2) * dt
    variance = (1 + 0.5**2) * option.sigma**2 * dt
    d2 = (mu - math.log(option.strike)) / math.sqrt(variance)
    cdf = NormalDist().cdf
    expected = math.exp(mu + variance / 2) * cdf(d2 + math.sqrt(variance))
    expected -= option.strike * cdf(d2)
    assert geometric_call(option) == pytest.approx(option.discount * expected, abs=1e-11)


def test_one_date_is_european():
    option = Option(dates=1)
    assert geometric_call(option) == pytest.approx(european_call(option), abs=1e-12)


def test_zero_volatility():
    option = Option(sigma=0, dates=4)
    assert european_call(option) == pytest.approx(100 - 100 * math.exp(-0.05))
    geometric = 100 * math.exp(0.05 * (1 + 2 + 3 + 4) / 16)
    assert geometric_call(option) == pytest.approx((geometric - 100) * math.exp(-0.05))


@pytest.mark.parametrize("price", [european_call, geometric_call])
def test_extreme_strikes_and_immediate_expiry(price):
    assert price(Option(strike=1e6)) == 0
    assert price(Option(strike=1e-6, rate=0, dates=1)) == pytest.approx(100 - 1e-6)
    assert price(Option(strike=91, maturity=0)) == pytest.approx(9)


@pytest.mark.parametrize("field, value", [
    ("spot", 0), ("strike", -1), ("sigma", -0.01), ("maturity", -1),
    ("rate", math.inf), ("sigma", math.nan), ("dates", 0), ("dates", 1.5),
])
def test_invalid_option(field, value):
    with pytest.raises(ValueError, match=field):
        Option(**{field: value})
