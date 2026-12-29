"""Exercise the installed wheel, including the native extension."""

import math
import os
import struct
import subprocess
import sys
import warnings

import numpy as np
import pytest

from reference import formulas

try:
    from option_pricer import Option, Result, _core, european_call, geometric_call, simulate
except ModuleNotFoundError as exc:
    if exc.name == "option_pricer":
        raise pytest.UsageError("Missing option-pricer. Run python -m pip install . first.") from exc
    raise


METHODS = ("plain", "control", "threaded", "simd")


@pytest.mark.parametrize("params", [{}, {"dates": 1}, {"rate": -0.03, "sigma": 0, "strike": 75},
                                    {"maturity": 0}, {"dates": 7, "spot": 123, "sigma": 0.4}])
def test_exact_prices(params):
    option = Option(**params)
    reference = formulas.Option(**params)
    assert european_call(option) == pytest.approx(formulas.european_call(reference), abs=1e-12)
    assert geometric_call(option) == pytest.approx(formulas.geometric_call(reference), abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_reference_price(method):
    result = simulate(paths=32768, method=method)
    assert abs(result.price - 5.78182) <= result.half_width
    assert result.half_width == 1.96 * result.standard_error


@pytest.mark.parametrize("payoff, exact", [("european", european_call), ("geometric", geometric_call)])
def test_plain_payoffs(payoff, exact):
    result = simulate(method="plain", paths=32768, payoff=payoff)
    assert abs(result.price - exact()) <= result.half_width
    assert result.b is result.pilot_paths is None


def test_defaults_and_result():
    result = simulate(Option(dates=3))
    assert result == simulate(Option(dates=3), method="control", paths=100000,
                              payoff="arithmetic", pilot_paths=4096, seed=42)
    assert isinstance(result, Result)
    assert result.paths == 100000 and result.pilot_paths == 4096 and result.b > 0
    assert "price=" in repr(result) and "half_width=" in repr(result)
    with pytest.raises(AttributeError):
        result.price = 0
    with pytest.raises(TypeError):
        simulate(Option(), 20)


def bits(value):
    return struct.pack("d", value)


@pytest.mark.parametrize("method", ["threaded", "simd"])
def test_thread_counts(method, monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 3)
    kwargs = dict(method=method, paths=6147, pilot_paths=4099, seed=(1 << 63) - 1)
    option = Option(dates=7)
    one = simulate(option, threads=1, **kwargs)
    for threads in (None, 2, 3, 8):
        many = simulate(option, threads=threads, **kwargs)
        for field in ("price", "standard_error", "half_width", "b"):
            assert bits(getattr(many, field)) == bits(getattr(one, field))


def test_cli_bit_for_bit(program):
    option = Option(dates=7, spot=110, strike=99, rate=-0.01, maturity=2, sigma=0.3)
    for method in METHODS:
        payoffs = ("arithmetic", "european", "geometric") if method == "plain" else ("arithmetic",)
        for payoff in payoffs:
            kwargs = dict(method=method, payoff=payoff, paths=4099, seed=123456)
            if method != "plain":
                kwargs["pilot_paths"] = 2051
            if method in ("threaded", "simd"):
                kwargs["threads"] = 3
            result = simulate(option, **kwargs)
            args = [program, "--precision", "17", "--dates", "7", "--spot", "110",
                    "--strike", "99", "--rate", "-0.01", "--maturity", "2", "--sigma", "0.3"]
            for name, value in kwargs.items():
                args.extend(["--" + name.replace("_", "-"), str(value)])
            output = subprocess.check_output(args, text=True)
            fields = dict(line.split(": ", 1) for line in output.splitlines())
            assert bits(result.price) == bits(float(fields["Price"]))
            error = float(fields["Standard error"])
            assert bits(result.standard_error) == bits(error)
            assert bits(result.half_width) == bits(1.96 * error)
            lower, upper = map(float, fields["95% range"].strip("[]").split(", "))
            assert bits(result.price - result.half_width) == bits(lower)
            assert bits(result.price + result.half_width) == bits(upper)
            assert result.paths == int(fields["Paths"])
            if method != "plain":
                assert result.pilot_paths == int(fields["Pilot paths"])
                assert bits(result.b) == bits(float(fields["b"]))


def test_numpy_scalars():
    option = Option(dates=np.int64(4), spot=np.float32(101), strike=np.uint64(98))
    assert simulate(option, paths=np.uint32(100), seed=np.int32(4), pilot_paths=np.int64(100),
                    threads=np.int16(2), method="threaded") == simulate(
        Option(dates=4, spot=101, strike=98), paths=100, seed=4, pilot_paths=100,
        threads=2, method="threaded")


@pytest.mark.parametrize("bad", [True, np.bool_(False), "42", 1 << 63, -(1 << 63) - 1,
                                 np.uint64(1 << 63), 42j, [42]])
def test_wrong_numeric_types(bad):
    for name in ("spot", "strike", "rate", "sigma", "maturity", "dates"):
        with pytest.raises(ValueError, match=name):
            Option(**{name: bad})
    for name in ("paths", "seed", "pilot_paths", "threads"):
        with pytest.raises(ValueError, match=name.replace("_", " ")):
            simulate(method="threaded", **{name: bad})


@pytest.mark.parametrize("bad", [10.5, np.float32(10.5), 10.0])
def test_fractional_or_float_counts(bad):
    with pytest.raises(ValueError, match="dates"):
        Option(dates=bad)
    for name in ("paths", "seed", "pilot_paths", "threads"):
        with pytest.raises(ValueError, match=name.replace("_", " ")):
            simulate(method="threaded", **{name: bad})


@pytest.mark.parametrize("name, value, message", [
    ("dates", 0, "dates must be at least 1"),
    ("spot", 0, "spot must be finite and positive"),
    ("strike", math.inf, "strike must be finite and positive"),
    ("rate", math.nan, "rate must be finite"),
    ("sigma", -1, "sigma must be finite and nonnegative"),
    ("maturity", -1, "maturity must be finite and nonnegative"),
])
def test_invalid_option_at_construction(name, value, message):
    with pytest.raises(ValueError, match=message):
        Option(**{name: value})


@pytest.mark.parametrize("kwargs, message", [
    ({"paths": 1}, "paths must be at least 2"),
    ({"seed": -1}, "seed must be nonnegative"),
    ({"pilot_paths": 29}, "pilot paths must be at least 30"),
    ({"threads": 0, "method": "threaded"}, "threads must be positive"),
    ({"threads": 1, "method": "plain"}, "threads"),
    ({"threads": 1}, "threads"),
    ({"method": "plain", "pilot_paths": 30}, "pilot paths"),
    ({"payoff": "geometric"}, 'method="plain"'),
    ({"method": "simd", "payoff": "european"}, 'method="plain"'),
    ({"payoff": "other"}, "payoff must be"),
    ({"payoff": False}, "payoff must be"),
    ({"method": []}, "method must be"),
    ({"method": "other"}, "method must be"),
    ({"option": {}}, "option must be"),
])
def test_invalid_simulation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate(**kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_zero_warning(method, capfd):
    option = Option(dates=4, strike=1e6 if method == "plain" else 120)
    with pytest.warns(RuntimeWarning, match="All payoffs are zero") as caught:
        line = sys._getframe().f_lineno + 1
        result = simulate(option, paths=2, seed=7, method=method)
    assert len(caught) == 1
    assert (caught[0].filename, caught[0].lineno) == (__file__, line)
    assert capfd.readouterr().err == ""
    assert math.isnan(result.standard_error) and math.isnan(result.half_width)
    if method != "plain":
        assert result.price == result.b * geometric_call(option) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="error estimate is unreliable"):
            simulate(option, paths=2, seed=7, method=method)


def test_cpu_guard():
    for features in [(False, True), (True, False), (False, False)]:
        with pytest.raises(RuntimeError, match="SIMD requires CPU support for both AVX2 and FMA"):
            _core.require_simd(*features)
    _core.require_simd(True, True)


@pytest.mark.parametrize("method", METHODS)
def test_gil_release_and_interrupt(method):
    # The helper needs the GIL to deliver SIGINT. Disable periodic Python thread
    # switches between opening the gate and entering C++. The subprocess timeout
    # only guards against deadlock, there is no elapsed-time assertion.
    script = """
import os
import signal
import sys
import threading
from option_pricer import simulate

method = sys.argv[1]
kwargs = {"threads": 2} if method in ("threaded", "simd") else {}
gate = threading.Lock()
gate.acquire()

def interrupt():
    with gate:
        os.kill(os.getpid(), signal.SIGINT)

helper = threading.Thread(target=interrupt)
helper.start()
sys.setswitchinterval(60)
gate.release()
try:
    simulate(method=method, paths=100_000_000, **kwargs)
except KeyboardInterrupt:
    helper.join()
else:
    raise AssertionError("simulation ignored SIGINT")
assert simulate(method=method, paths=10, **kwargs).paths == 10
"""
    subprocess.run([sys.executable, "-c", script, method], check=True, timeout=30)
