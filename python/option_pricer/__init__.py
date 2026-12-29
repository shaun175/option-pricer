"""Price European and discrete Asian calls under geometric Brownian motion."""

from dataclasses import dataclass
from numbers import Integral, Real
from operator import index
import os
from typing import Literal

from . import _core

__all__ = ["Option", "Result", "european_call", "geometric_call", "simulate"]


def _integer(name: str, value: int) -> int:
    # Integral accepts NumPy integers without requiring NumPy at runtime.
    if isinstance(value, Integral) and not isinstance(value, bool):
        try:
            number = index(value)
        except TypeError:
            pass
        else:
            if -(1 << 63) <= number < 1 << 63:
                return number
    raise ValueError(f"{name} must be a signed 64-bit integer")


@dataclass(frozen=True, slots=True, kw_only=True)
class Option:
    """Call parameters. Use annual decimal rates and volatility, and maturity in years.

    Asian averages use equally spaced dates up to expiry, excluding the initial spot.
    """

    spot: float = 100.0
    strike: float = 100.0
    rate: float = 0.05
    sigma: float = 0.2
    maturity: float = 1.0
    dates: int = 252

    def __post_init__(self) -> None:
        object.__setattr__(self, "dates", _integer("dates", self.dates))
        for name in ("spot", "strike", "rate", "sigma", "maturity"):
            value = getattr(self, name)
            if isinstance(value, Integral):
                value = _integer(name, value)
            elif not isinstance(value, Real):
                raise ValueError(f"{name} must be a real number")
            object.__setattr__(self, name, float(value))
        _native(self).validate()


def _native(option: Option) -> _core.Option:
    if not isinstance(option, Option):
        raise ValueError("option must be an Option")
    return _core.Option(option.spot, option.strike, option.rate, option.sigma,
                        option.maturity, option.dates)


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Discounted estimate and uncertainty for the main sample.

    The approximate 95% interval is price ± half_width. Both error measures are
    NaN if all raw payoffs were zero. Only control methods report the independent
    pilot sample size and fitted coefficient b.
    """

    price: float
    standard_error: float
    half_width: float
    paths: int
    pilot_paths: int | None = None
    b: float | None = None


def european_call(option: Option = Option()) -> float:
    """Return the exact Black–Scholes call price without dividends."""
    return _core.european_call(_native(option))


def geometric_call(option: Option = Option()) -> float:
    """Return the exact call price on the geometric mean of the closing prices."""
    return _core.geometric_call(_native(option))


def simulate(
    option: Option = Option(),
    *,
    paths: int = 100_000,
    seed: int = 42,
    payoff: Literal["arithmetic", "geometric", "european"] = "arithmetic",
    method: Literal["plain", "control", "threaded", "simd"] = "control",
    pilot_paths: int | None = None,
    threads: int | None = None,
) -> Result:
    """Estimate a call price using at least two paths and a nonnegative seed.

    Plain Monte Carlo accepts every payoff. The other methods price arithmetic
    calls using a geometric control with 4,096 pilot paths by default (minimum 30).
    Threaded and SIMD use the CPUs available to the process unless a positive
    thread count is supplied. SIMD requires AVX2 and FMA. Each parallel method
    reproduces the same seeded sample across thread counts within one build.
    """
    if not isinstance(method, str) or method not in ("plain", "control", "threaded", "simd"):
        raise ValueError("method must be plain, control, threaded or simd")
    if not isinstance(payoff, str) or payoff not in ("arithmetic", "geometric", "european"):
        raise ValueError("payoff must be european, geometric or arithmetic")
    if method != "plain" and payoff != "arithmetic":
        raise ValueError('control variate requires the arithmetic payoff. Pass method="plain" for other payoffs.')
    if method == "plain" and pilot_paths is not None:
        raise ValueError("pilot paths require method control, threaded or simd")
    if method in ("threaded", "simd"):
        if threads is None:
            threads = os.process_cpu_count() or 1
    elif threads is not None:
        raise ValueError("threads require method threaded or simd")
    if pilot_paths is None:
        pilot_paths = _core.default_pilot_paths

    return Result(**_core.simulate(
        _native(option), method, payoff, _integer("paths", paths), _integer("seed", seed),
        _integer("pilot paths", pilot_paths), _integer("threads", threads) if threads is not None else 1,
    ))
