# Guide

How to build, test and run everything, and how to repeat the benchmarks. Run all commands from the root of the repository.

## Build and test

You need x86-64 Linux with glibc, a C++20 version of g++, CMake 3.20 or newer, Make and Git. The full tests, the `simd` method and any benchmark that includes it also need a processor with AVX2 and FMA. On Linux, `grep -o -w -m1 -e avx2 -e fma /proc/cpuinfo` lists the ones you have. The first build downloads [Catch2](https://github.com/catchorg/Catch2), which the C++ tests use.

```sh
cmake -S . -B ~/build/option-pricer/release -DCMAKE_BUILD_TYPE=Release
cmake --build ~/build/option-pricer/release --parallel
ctest --test-dir ~/build/option-pricer/release --output-on-failure
```

For a debug build, use `-DCMAKE_BUILD_TYPE=Debug` and a different folder. On WSL, keep build folders in your Linux home folder, as above, because building on the Windows drive is slow.

The Python tests need Python 3.13 or newer. They test the installed package, so install it again after changing the C++ or the package.

```sh
python -m pip install -r requirements.txt
python -m pip install .
python -m pytest -q --build-dir="$HOME/build/option-pricer/release"
```

`--build-dir` adds a check that the package and the command-line program give identical results. Without it, that one test is skipped.

## Command line

```sh
~/build/option-pricer/release/option_pricer --method simd --threads 8 --paths 186926
```

| Option | Meaning | Default |
|---|---|---|
| `--method` | `plain`, `control`, `threaded` or `simd` | `plain` |
| `--paths` | Number of simulated paths, at least 2, not counting the pilot | 100000 |
| `--seed` | Whole number from 0 to 2^63 - 1 | 42 |
| `--threads` | At least 1. Required for `threaded` and `simd`, not allowed otherwise | – |
| `--pilot-paths` | Extra paths used to set up the control variate, at least 30. Not allowed with `plain` | 4096 |
| `--payoff` | `arithmetic`, `geometric` or `european`. The last two need `plain` | `arithmetic` |
| `--spot`, `--strike` | Starting price and strike | 100 |
| `--rate`, `--sigma` | Yearly interest rate (continuously compounded) and volatility, as decimals | 0.05, 0.2 |
| `--maturity` | Years until the option expires | 1 |
| `--dates` | Number of equally spaced averaging dates. The starting price isn't included | 252 |
| `--precision` | Significant digits to print, 1 to 17 | 12 |
| `--help` | Show the options | – |

The program prints the price, its standard error, a 95% interval and the time taken. The time includes the pilot run. If every payoff in the main run is zero, it says the error can't be estimated instead of reporting zero. The control variate can still give a positive price in that case.

## Python

`option_pricer` has one `simulate` function with the same four methods, plus exact prices from `european_call` and `geometric_call`. It uses `control` unless you choose another method. With `threaded` and `simd`, you can set `threads` or let it choose. You can stop a long simulation with Ctrl+C.

Each result has the price, standard error, `half_width` and number of paths. The 95% interval is `price ± half_width`. If every payoff is zero, Python warns and both error values are `NaN`.

The versions in `reference/` are easier to read and work without the C++:

```python
from reference import plain, vectorised
from reference.formulas import Option

print(plain.simulate(Option(), paths=4096, seed=42))
print(vectorised.simulate(Option(), paths=32768, seed=42))
print(vectorised.simulate_control_variate(Option(), paths=32768, seed=42))
```

## Same seed, same answer

With the same build, method and inputs, a seed always gives the same result. For `threaded` and `simd`, the number of threads doesn't change it either. Paths are split into blocks of 1,024, and small runs use fewer threads than you ask for if there aren't enough blocks.

`plain` and `control` share the same paths. The other methods generate their own, so their prices differ slightly for the same seed. Another compiler or standard library may give slightly different numbers.

## The control variate

On each path, the program works out the discounted arithmetic payoff `X` and the discounted geometric payoff `G`, then uses

```
Y = X - b * (G - exact geometric price)
```

A separate pilot run estimates `b` as `cov(X, G) / var(G)`, so that fitting it doesn't bias the price. If `G` is positive on fewer than 30 pilot paths, or never changes, the program sets `b` to 0 and uses the uncorrected payoffs.

## Where 5.78182 comes from

`python -m reference.integration` works out the price without random numbers. Making its grid finer shows the answer settling down:

| Grid intervals | Price |
|---:|---:|
| 256 | 5.78175593 |
| 512 | 5.78181845 |
| 1,024 | 5.78182370 |
| 2,048 | 5.78182434 |
| 4,096 | 5.78182441 |
| 8,192 | 5.78182441 |

For other inputs, call `arithmetic_call(option, intervals=n)` from `reference.integration` and increase `n` until the price stops changing.

## Benchmarks

Plug the laptop in, close everything else and leave it alone. Start with a quick run, which only checks that everything works.

```sh
python -m benchmarks.benchmark --build-dir ~/build/option-pricer/release --versions numpy-control --quick
```

Then remove `--quick` for the real one.

| `--versions` | What it times |
|---|---|
| `numpy plain control` | Plain simulation in NumPy and C++, and the control variate (the default) |
| `control threaded` | 1, 2, 4 and 8 threads |
| `simd` | SIMD and threads together, on 1 and 8 threads |
| `numpy-control` | NumPy and C++ with the same control variate |

The last three each take about 35 minutes. You can also combine them.

A separate run first estimates how many paths each target needs, and every timed run uses that number. A single run can therefore end slightly above or below the target. Versions take turns, to spread the effects of heat and background work between them. Results go into a new folder in `benchmark-results/`: `summary.md` has the medians and `results.json` has every run. An interrupted run stays marked as incomplete. The results I published are in `benchmarks/results/`. The commit IDs saved with them refer to my private development repository.

The C++ times come from the program itself and include the pilot and starting the threads. The NumPy times cover only the simulation call. In `summary.md`, Q1–Q3 is the middle half of the runs, and a speed-up below 1× means slower.

Plain simulation would take hours at the tighter target, so it's timed on 4 million paths and scaled up. A run of 40 million paths checks that scaling. NumPy and C++ both took about 0.31% less time than predicted.

To redraw the README charts from the saved results:

```sh
python -m pip install ".[charts]"
python -m benchmarks.charts
```

To see how long random numbers and exponentials take before and after SIMD, run `~/build/option-pricer/release/profile_simd`. It times each part separately, so the parts don't add up exactly to the full pricing time.
