"""Deterministic quadrature for a call on the discrete arithmetic mean."""

import math

import numpy as np

from .formulas import Option, check_integer, lognormal_call


def _cubic(values, positions):
    """Interpolate on a uniform grid using the four nearest surrounding nodes."""
    i = np.clip(np.floor(positions).astype(int), 1, len(values) - 3)
    t = positions - i
    linear = (1 - t) * values[i] + t * values[i + 1]
    left = values[i - 1] - 2 * values[i] + values[i + 1]
    right = values[i] - 2 * values[i + 1] + values[i + 2]
    return linear + t * (t - 1) / 6 * ((2 - t) * left + (1 + t) * right)


def arithmetic_call(option=Option(), *, intervals=4096):
    """Integrate out one independent lognormal return at a time.

    F[n] is the expected sum of n future prices relative to today's spot.
    Divide the random sum by F[n] to get a mean-one variable A[n]. Factoring
    out the first return gives the following equality in distribution, with
    Z an independent one-step return divided by its expectation.

        A[1] = Z
        A[n+1] = Z * (1 + F[n] * A[n]) / (1 + F[n])

    Work backwards from the payoff on A[m] until only A[1] remains.
    """
    check_integer("intervals", intervals, 4)
    if intervals % 2:
        raise ValueError("intervals must be even so zero is a grid point")

    m = option.dates
    dt = option.maturity / m
    sums = np.cumsum(np.exp(option.rate * dt * np.arange(1, m + 1)))
    mean = option.spot * float(sums[-1]) / m
    variance = option.sigma**2 * dt
    if variance == 0 or m == 1:
        return option.discount * lognormal_call(mean, option.strike, variance)

    # Grid in log(A). Keep nine standard deviations of the log returns.
    width = m * variance / 2 + 9 * math.sqrt(m * variance)
    grid, step = np.linspace(-width, width, intervals + 1, retstep=True)
    center = intervals // 2
    radius = math.ceil((variance / 2 + 9 * math.sqrt(variance)) / step)
    shifts = np.arange(-radius, radius + 1) * step
    weights = np.exp(-((shifts + variance / 2) ** 2) / (2 * variance))
    weights /= weights.sum()

    # Integrate the outermost Z analytically to smooth the payoff at the strike.
    values = np.array([
        lognormal_call(mean * math.exp(x), option.strike, variance) for x in grid
    ])
    deviations = np.expm1(grid)
    for total in reversed(sums[:-1]):
        log_factor = np.log1p(deviations * (total / (1 + total)))
        values = _cubic(values, center + log_factor / step)
        # At each node, average over log(Z) using the same Gaussian weights.
        padded = np.pad(values, radius, mode="edge")
        values = np.correlate(padded, weights, mode="valid")

    return option.discount * float(values[center])


if __name__ == "__main__":
    print("Intervals        Price")
    for size in (256, 512, 1024, 2048, 4096, 8192):
        print(f"{size:9d}  {arithmetic_call(intervals=size):11.8f}")
