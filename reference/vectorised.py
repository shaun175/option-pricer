"""Vectorised Monte Carlo with memory bounded by the batch size."""

import math
from dataclasses import asdict, dataclass

import numpy as np

from .formulas import Option, check_integer, geometric_call
from .plain import Result, check_simulation, summarize

MIN_POSITIVE = 30


@dataclass(frozen=True)
class ControlResult(Result):
    pilot_paths: int
    b: float


class _Statistics:
    """Running mean and sum of squared deviations, updated a batch at a time."""

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.squared_deviations = 0.0

    def add(self, values, constant):
        # Averaging identical floats can otherwise introduce a spurious error.
        batch_mean = float(values[0]) if constant else float(values.mean())
        # Merge the within-batch and between-batch sums of squared deviations.
        delta = batch_mean - self.mean
        total = self.count + len(values)
        self.squared_deviations += float(np.sum((values - batch_mean) ** 2))
        self.squared_deviations += delta**2 * self.count * len(values) / total
        self.mean += delta * (len(values) / total)
        self.count = total


def _log_returns(option, rng, paths, batch_size):
    """Yield cumulative log returns with a row per path and a column per date."""
    dt = option.maturity / option.dates
    drift = (option.rate - option.sigma**2 / 2) * dt
    diffusion = option.sigma * math.sqrt(dt)
    for start in range(0, paths, batch_size):
        # Reuse the normals array for cumulative log returns.
        data = rng.standard_normal((min(batch_size, paths - start), option.dates))
        data *= diffusion
        data += drift
        np.cumsum(data, axis=1, out=data)
        yield data


def _discounted_call(option, underlying):
    return option.discount * np.maximum(underlying - option.strike, 0.0)


def _arithmetic_mean(option, data):
    """Overwrite the log returns with prices and average them over the dates."""
    np.exp(data, out=data)
    data *= option.spot
    return data.mean(axis=1)


def _is_constant(option):
    return option.sigma * math.sqrt(option.maturity / option.dates) == 0


def simulate(option=Option(), *, paths, seed, payoff="arithmetic", batch_size=4096):
    """Use a row per path and a column per averaging date."""
    check_simulation(paths, seed, payoff)
    check_integer("batch_size", batch_size, 1)
    statistics = _Statistics()
    for data in _log_returns(option, np.random.default_rng(seed), paths, batch_size):
        if payoff == "arithmetic":
            underlying = _arithmetic_mean(option, data)
        elif payoff == "geometric":
            underlying = option.spot * np.exp(data.mean(axis=1))
        else:
            underlying = option.spot * np.exp(data[:, -1])
        statistics.add(_discounted_call(option, underlying), _is_constant(option))

    return summarize(paths, statistics.mean, statistics.squared_deviations, statistics.mean == 0)


def _paired_payoffs(option, rng, paths, batch_size):
    """Yield arithmetic and geometric payoffs on the same paths."""
    for data in _log_returns(option, rng, paths, batch_size):
        # Take the geometric mean first because the prices overwrite the log returns.
        geometric = option.spot * np.exp(data.mean(axis=1))
        arithmetic = _arithmetic_mean(option, data)
        yield _discounted_call(option, arithmetic), _discounted_call(option, geometric)


def _estimate_b(option, rng, paths, batch_size):
    pilot = list(_paired_payoffs(option, rng, paths, batch_size))
    x, g = (np.concatenate(values) for values in zip(*pilot))
    deviations = g - g.mean()
    variance = np.dot(deviations, deviations)
    # Too few positive payoffs give a wild b. Compare g directly for a constant
    # sample because its computed mean can round to a slightly different value.
    if np.count_nonzero(g) < MIN_POSITIVE or np.ptp(g) == 0 or variance == 0:
        return 0.0
    return float(np.dot(x - x.mean(), deviations) / variance)


def simulate_control_variate(option=Option(), *, paths, seed, pilot_paths=4096, batch_size=4096):
    """Price the arithmetic call with the same control variate rules as the C++.

    The main paths match simulate() for the same seed. The pilot has its own stream.
    """
    check_simulation(paths, seed, "arithmetic")
    check_integer("pilot_paths", pilot_paths, MIN_POSITIVE)
    check_integer("batch_size", batch_size, 1)
    pilot_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    b = _estimate_b(option, pilot_rng, pilot_paths, batch_size)
    exact = geometric_call(option)

    statistics = _Statistics()
    all_zero = True
    for x, g in _paired_payoffs(option, np.random.default_rng(seed), paths, batch_size):
        all_zero = all_zero and not x.any()
        statistics.add(x - b * (g - exact), _is_constant(option))

    result = summarize(paths, statistics.mean, statistics.squared_deviations, all_zero)
    return ControlResult(**asdict(result), pilot_paths=pilot_paths, b=b)
