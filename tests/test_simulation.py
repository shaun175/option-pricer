import math
import random
import statistics
import warnings

import numpy as np
import pytest

from reference import plain, vectorised
from reference.formulas import Option, european_call, geometric_call
from reference.integration import arithmetic_call


@pytest.fixture(params=[plain.simulate, vectorised.simulate], ids=["python", "numpy"])
def simulate(request):
    return request.param


@pytest.mark.parametrize("payoff, expected", [
    ("european", european_call()),
    ("geometric", geometric_call()),
    ("arithmetic", 5.78182),
])
def test_prices_and_agreement(payoff, expected):
    sample = plain.simulate(paths=4096, seed=42, payoff=payoff)
    vector = vectorised.simulate(paths=32768, seed=42, payoff=payoff)
    for result in (sample, vector):
        assert abs(result.price - expected) <= result.half_width
    combined = math.hypot(sample.half_width, vector.half_width)
    assert abs(sample.price - vector.price) <= combined


@pytest.mark.parametrize("payoff, exact", [
    ("european", european_call), ("geometric", geometric_call),
])
def test_interval_coverage(simulate, payoff, exact):
    option = Option(dates=4, strike=90)
    truth = exact(option)
    seeds = 200
    covered = 0
    for seed in range(seeds):
        result = simulate(option, paths=512, seed=seed, payoff=payoff)
        covered += abs(result.price - truth) <= result.half_width
    # Allow three binomial standard deviations around nominal 95% coverage.
    assert abs(covered / seeds - 0.95) <= 3 * math.sqrt(0.95 * 0.05 / seeds)


def test_one_date_same_paths(simulate):
    option = Option(dates=1)
    european = simulate(option, paths=1000, seed=7, payoff="european")
    for payoff in ("geometric", "arithmetic"):
        assert simulate(option, paths=1000, seed=7, payoff=payoff) == european


def test_reproducible(simulate):
    option = Option(dates=12)
    assert simulate(option, paths=100, seed=17) == simulate(option, paths=100, seed=17)


def test_sample_statistics(simulate):
    # Rebuild a small sample by multiplying two one-year price relatives.
    option = Option(spot=80, strike=75, rate=-0.01, sigma=0.3, dates=2, maturity=2)
    if simulate is plain.simulate:
        rng = random.Random(11)
        normals = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(9)]
    else:
        normals = np.random.default_rng(11).standard_normal((9, 2))
    values = []
    drift = option.rate - option.sigma**2 / 2
    for z1, z2 in normals:
        first = option.spot * math.exp(drift + option.sigma * z1)
        last = first * math.exp(drift + option.sigma * z2)
        values.append(option.discount * max((first + last) / 2 - option.strike, 0))

    result = simulate(option, paths=9, seed=11)
    error = statistics.stdev(values) / math.sqrt(len(values))
    assert result.price == pytest.approx(statistics.mean(values), abs=1e-12)
    assert result.standard_error == pytest.approx(error, abs=1e-12)
    assert result.half_width == pytest.approx(1.96 * error, abs=1e-12)


def test_uneven_batches():
    option = Option(dates=12)
    whole = vectorised.simulate(option, paths=101, seed=10)
    for size in (1, 20):
        batched = vectorised.simulate(option, paths=101, seed=10, batch_size=size)
        assert batched.paths == 101
        assert batched.price == pytest.approx(whole.price, abs=1e-12)
        assert batched.standard_error == pytest.approx(whole.standard_error, abs=1e-12)


@pytest.mark.parametrize("payoff", ["arithmetic", "geometric", "european"])
def test_zero_volatility(simulate, payoff):
    option = Option(sigma=0, dates=2, maturity=2)
    first, last = 100 * math.exp(0.05), 100 * math.exp(0.10)
    underlying = {
        "arithmetic": (first + last) / 2,
        "geometric": math.sqrt(first * last),
        "european": last,
    }[payoff]
    result = simulate(option, paths=121, seed=1, payoff=payoff)
    assert result.price == pytest.approx((underlying - 100) * math.exp(-0.10))
    assert result.standard_error == result.half_width == 0


def test_extreme_strikes(simulate):
    low = Option(strike=1e-6, dates=4)
    result = simulate(low, paths=2048, seed=42)
    mean = low.spot * sum(math.exp(low.rate * i / 4) for i in range(1, 5)) / 4
    assert abs(result.price - low.discount * (mean - low.strike)) <= result.half_width

    with pytest.warns(RuntimeWarning, match="unreliable"):
        zero = simulate(Option(strike=1e6), paths=100, seed=42)
    assert zero.price == 0
    assert math.isnan(zero.standard_error)
    assert math.isnan(zero.half_width)


@pytest.mark.parametrize("field, value", [
    ("paths", 1), ("paths", 10.5), ("seed", -1), ("payoff", "unknown"),
])
def test_invalid_simulation(simulate, field, value):
    params = {"paths": 10, "seed": 1, field: value}
    with pytest.raises(ValueError, match=field):
        simulate(**params)


def test_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        vectorised.simulate(paths=10, seed=1, batch_size=0)


def test_control_variate_price_and_narrower_interval():
    control = vectorised.simulate_control_variate(paths=32768, seed=42)
    ordinary = vectorised.simulate(paths=32768, seed=42)
    assert control.paths == 32768 and control.pilot_paths == 4096
    assert abs(control.price - 5.78182) <= control.half_width
    assert control.half_width == 1.96 * control.standard_error
    assert 20 * control.half_width <= ordinary.half_width


def test_control_variate_coverage():
    option = Option(dates=4, strike=90)
    truth = arithmetic_call(option)
    seeds = 200
    covered = 0
    for seed in range(seeds):
        result = vectorised.simulate_control_variate(option, paths=2048, seed=seed, pilot_paths=512)
        covered += abs(result.price - truth) <= result.half_width
    assert abs(covered / seeds - 0.95) <= 3 * math.sqrt(0.95 * 0.05 / seeds)


def test_control_variate_uses_plain_main_paths_and_a_separate_pilot():
    option = Option(dates=3)
    control = vectorised.simulate_control_variate(option, paths=1001, seed=17, pilot_paths=501)
    x = vectorised.simulate(option, paths=1001, seed=17).price
    g = vectorised.simulate(option, paths=1001, seed=17, payoff="geometric").price
    assert control.price == pytest.approx(x - control.b * (g - geometric_call(option)), abs=1e-12)

    # Rebuild b from the spawned pilot stream with an independent covariance.
    rng = np.random.default_rng(np.random.SeedSequence(17).spawn(1)[0])
    drift, diffusion = (0.05 - 0.02) / 3, 0.2 / math.sqrt(3)
    returns = np.cumsum(drift + diffusion * rng.standard_normal((501, 3)), axis=1)
    pilot_x = np.maximum(100 * np.exp(returns).mean(axis=1) - 100, 0)
    pilot_g = np.maximum(100 * np.exp(returns.mean(axis=1)) - 100, 0)
    covariance = np.cov(pilot_x, pilot_g)
    assert control.b == pytest.approx(covariance[0, 1] / covariance[1, 1], abs=1e-12)

    for size in (1, 20):
        batched = vectorised.simulate_control_variate(
            option, paths=1001, seed=17, pilot_paths=501, batch_size=size)
        assert batched.price == pytest.approx(control.price, abs=1e-12)
        assert batched.standard_error == pytest.approx(control.standard_error, abs=1e-12)
        assert batched.b == pytest.approx(control.b, abs=1e-12)


def test_control_variate_disables_an_unreliable_correction():
    for option in (Option(strike=130, dates=3), Option(sigma=0, dates=4), Option(strike=91, maturity=0)):
        control = vectorised.simulate_control_variate(option, paths=2048, seed=42, pilot_paths=101)
        ordinary = vectorised.simulate(option, paths=2048, seed=42)
        assert control.b == 0
        assert (control.price, control.half_width) == (ordinary.price, ordinary.half_width)


def test_control_variate_constant_pilot_despite_positive_volatility():
    # The volatility is positive but too small to change any price.
    for option in (Option(dates=1, rate=0, strike=90, sigma=1e-18), Option(dates=3, strike=90, sigma=1e-18)):
        control = vectorised.simulate_control_variate(option, paths=1000, seed=42)
        assert control.b == 0
        assert control.price == pytest.approx(arithmetic_call(option), abs=1e-12)


def test_control_variate_counts_positive_geometric_payoffs():
    # Every payoff is positive, so the smallest pilot has exactly 30.
    assert vectorised.simulate_control_variate(
        Option(strike=1e-6, dates=4), paths=10, seed=1, pilot_paths=30).b > 0
    # This pilot has 29 positive geometric payoffs and 33 arithmetic ones.
    assert vectorised.simulate_control_variate(
        Option(strike=130, dates=3), paths=2048, seed=15, pilot_paths=500).b == 0


@pytest.mark.parametrize("seed", [3, 554])
def test_control_variate_warns_only_if_every_arithmetic_payoff_is_zero(seed):
    # Seed 3 pays on the first path only. Seed 554 has no positive geometric payoff.
    option = Option(dates=4)
    arithmetic = vectorised.simulate(option, paths=2, seed=seed)
    assert arithmetic.price > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        control = vectorised.simulate_control_variate(option, paths=2, seed=seed, batch_size=1)
    assert math.isfinite(control.half_width)


def test_control_variate_one_date_and_all_zero_payoffs():
    twin = vectorised.simulate_control_variate(Option(dates=1), paths=1000, seed=7)
    assert twin.b == pytest.approx(1, abs=1e-12)
    assert twin.price == pytest.approx(european_call(), abs=1e-9)
    assert twin.half_width < 1e-9

    option = Option(strike=120, dates=4)
    with pytest.warns(RuntimeWarning, match="unreliable") as caught:
        control = vectorised.simulate_control_variate(option, paths=2, seed=1)
    assert caught[0].filename == __file__
    assert control.price == pytest.approx(control.b * geometric_call(option)) and control.price > 0
    assert math.isnan(control.standard_error) and math.isnan(control.half_width)


@pytest.mark.parametrize("field, value", [("paths", 1), ("seed", -1), ("pilot_paths", 29), ("batch_size", 0)])
def test_invalid_control_variate(field, value):
    with pytest.raises(ValueError, match=field):
        vectorised.simulate_control_variate(**{"paths": 10, "seed": 1, field: value})
