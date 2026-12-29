# Option pricer

[![Tests](https://github.com/shaun175/option-pricer/actions/workflows/tests.yml/badge.svg)](https://github.com/shaun175/option-pricer/actions/workflows/tests.yml)

This project prices Asian call options using Monte Carlo simulation. It's written in C++20 and can be used from Python.

An Asian option pays out based on the average price over its life, instead of the final price. I chose it because there is no simple exact formula for its price, so simulation is a practical way to value it. It also leaves a lot of room for optimisation, which was the main focus of this project.

The aim was a 95% confidence interval of about ±0.001, as fast as possible on my laptop. The final version takes 44 ms.

![Time for a target of ±0.001 for each version, from an estimated 16 minutes for plain C++ to 44 milliseconds for the final version](docs/images/time-to-target.svg)

## Results

| Version | Target ±0.001 | Target ±0.0001 |
|---|---:|---:|
| Plain C++, 1 thread | 16 min* | 26 hours* |
| Plain NumPy | 13 min* | 22 hours* |
| C++ with control variate, 1 thread | 757 ms | 74.1 s |
| NumPy with control variate | 632 ms | 61.5 s |
| C++ with control variate and SIMD, 1 thread | 206 ms | 20.1 s |
| C++ with control variate, 8 threads | 145 ms | 13.4 s |
| **C++ with control variate and SIMD, 8 threads** | **44 ms** | **3.95 s** |

\* Estimated from shorter runs. Everything else was timed in full. Each target uses a fixed number of paths, so a single run can end slightly above or below it.

Most of the speed-up came from the control variate. Plain simulation needs about 246 million paths to reach ±0.001. With the control variate, it needs about 187,000, which is 1,300 times fewer. Threads and SIMD then made the C++ another 17 times faster at that target.

At ±0.001, the final version is 14 times faster than single-threaded NumPy using the same method, or 3 times faster if it also uses one thread. Without threads or SIMD, my C++ was slower than NumPy.

## How it works

**Control variate.** If you average the prices geometrically instead of arithmetically, the option does have an exact price. I price both options on the same simulated paths. They move almost in step, so the error in the geometric price, which I can measure, tells me how to correct the arithmetic one.

**Threads.** Paths are split into blocks of 1,024. Each block has its own random numbers, and the results are always combined in the same order, so the answer is identical down to the last bit on any number of threads.

<img src="docs/images/thread-scaling.svg" alt="Speed-up by number of threads: 2.0 times on 2, 3.4 on 4 and 5.5 on 8" width="460">

This chart is for the C++ without SIMD at ±0.0001. Eight threads are about 5.5 times faster than one. It isn't 8 times, probably because four of the laptop's eight cores are slower and they all share the same power and cooling.

**SIMD.** The fastest version works on four paths at once with AVX2 instructions. Random numbers were the slowest part when I profiled it, so I replaced the standard library's generator with [Philox](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf), which suits this kind of code.

**Checking it.** The correct price, 5.78182, comes from numerical integration, which uses no random numbers. Every version is tested against it. Other tests check that about 95% of the 95% confidence intervals contain the true price. The tests run on every push, and the C++ is also checked for memory errors and data races.

## Try it

You need x86-64 Linux with glibc (I used Ubuntu), Python 3.13 or newer with its development headers, a recent g++, CMake 3.20 or newer, and Make. In a virtual environment:

```sh
git clone https://github.com/shaun175/option-pricer.git
cd option-pricer
python -m pip install .
```

```python
from option_pricer import Option, simulate

result = simulate(Option(strike=105), paths=200_000, method="simd")
print(f"{result.price:.4f} ± {result.half_width:.4f}")
```

`method="simd"` needs a processor with AVX2 and FMA. The default, `method="control"`, works without them.

[The guide](docs/GUIDE.md) covers the command-line program, the tests and how to repeat the benchmarks.

## Limits

- **Simulation isn't the fastest way to price this particular option.** With one stock, numerical integration is quicker, and there's a version in `reference/`. I used simulation because it can be extended to several stocks and more complicated payoffs, where integration quickly becomes impractical. This version only covers one stock.
- The model is the standard textbook one, with constant volatility and interest rates and no dividends.
- The benchmark uses one made-up option, with a price and strike of 100, 5% interest, 20% volatility, one year and 252 averaging dates.
- I took the timings on a ThinkPad X1 Carbon with a Core Ultra 7 258V, in Ubuntu on WSL 2. The control variate times are medians of 50 runs at ±0.001 and 10 at ±0.0001. The estimates come from 10 runs of 4 million paths. Native Linux may differ.

## What's here

I developed this in a private repository, in five stages, then published the finished version here, so the commit history is short. The [design notes](docs/NOTES.md) go through each stage.

| Folder | Contents |
|---|---|
| `cpp/` | The C++ code and its tests |
| `python/` | The Python package |
| `reference/` | Simple Python versions used to check the C++ |
| `benchmarks/` | The benchmark script and saved results |
| `tests/` | The Python tests |
| `docs/` | The guide, the spec and [notes on each design decision](docs/NOTES.md) |
