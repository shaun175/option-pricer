"""Plain Monte Carlo with one path at a time and only the standard library."""

import math
import random
import warnings
from dataclasses import dataclass

from .formulas import Option, check_integer


@dataclass(frozen=True)
class Result:
    price: float
    standard_error: float
    half_width: float
    paths: int


def check_simulation(paths, seed, payoff):
    check_integer("paths", paths, 2)
    check_integer("seed", seed, 0)
    if payoff not in ("european", "geometric", "arithmetic"):
        raise ValueError("payoff must be european, geometric or arithmetic")


def summarize(paths, mean, squared_deviations, all_zero):
    """Use the sample variance of discounted payoffs for the 95% interval."""
    if all_zero:
        warnings.warn(
            "All payoffs are zero. The error estimate is unreliable.",
            RuntimeWarning,
            stacklevel=3,
        )
        return Result(mean, math.nan, math.nan, paths)
    standard_error = math.sqrt(squared_deviations / (paths - 1) / paths)
    return Result(mean, standard_error, 1.96 * standard_error, paths)


def simulate(option=Option(), *, paths, seed, payoff="arithmetic"):
    """Price a call on the final price, geometric mean or arithmetic mean."""
    check_simulation(paths, seed, payoff)
    rng = random.Random(seed)
    dt = option.maturity / option.dates
    drift = (option.rate - option.sigma**2 / 2) * dt
    diffusion = option.sigma * math.sqrt(dt)
    discount = option.discount
    mean = 0.0
    squared_deviations = 0.0

    for count in range(1, paths + 1):
        log_return = 0.0
        total = 0.0
        for _ in range(option.dates):
            log_return += drift + diffusion * rng.gauss(0, 1)
            if payoff == "arithmetic":
                total += option.spot * math.exp(log_return)
            elif payoff == "geometric":
                total += log_return

        if payoff == "arithmetic":
            underlying = total / option.dates
        elif payoff == "geometric":
            underlying = option.spot * math.exp(total / option.dates)
        else:
            underlying = option.spot * math.exp(log_return)
        value = discount * max(underlying - option.strike, 0.0)

        # Welford's update keeps the sample variance without storing paths.
        delta = value - mean
        mean += delta / count
        squared_deviations += delta * (value - mean)

    return summarize(paths, mean, squared_deviations, mean == 0)
