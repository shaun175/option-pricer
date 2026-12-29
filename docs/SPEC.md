# Option pricer: spec (version 1.2)

## Goal

Price an arithmetic-average Asian call option to within ±0.001 (a tenth of a cent, 95% confidence) as fast as possible on one laptop using Monte Carlo simulation, and show how much each improvement contributes.

Simulation is not the fastest way to price this one option: with a single stock, numerical integration is quicker. Simulation is worth studying because it extends easily to many stocks, more complex payoffs and other models.

## Model and test case

- The stock follows geometric Brownian motion, simulated with exact log-normal steps.
- Discounted payoff: `exp(-r*T) * max(A - K, 0)`, where `A` is the arithmetic mean of the prices on the averaging dates.
- The averaging dates are `t_i = i*T/m` for `i = 1..m`. The starting price is not included.

| Parameter | Value |
|---|---|
| Starting price `S0` | 100 |
| Strike `K` | 100 |
| Interest rate `r` | 5% a year, continuously compounded |
| Volatility `sigma` | 20% a year |
| Time to expiry `T` | 1 year |
| Averaging dates `m` | 252 |

These are the benchmark values. The code must accept others.

Reference price: **5.78182**. This came from numerical integration, which uses no random numbers. A separate simulation of 12 million paths gave 5.78185 ± 0.00013, which agrees. `reference/integration.py` reproduces the price.

## Control variate

Use the geometric-average Asian call on the same paths. Its exact price is:

```
dt = T / m
mu = ln(S0) + (r - sigma^2/2) * dt * (m + 1) / 2
v  = sigma^2 * dt * (m + 1) * (2m + 1) / (6m)
d2 = (mu - ln(K)) / sqrt(v)
d1 = d2 + sqrt(v)
price = exp(-r*T) * (exp(mu + v/2) * N(d1) - K * N(d2))
```

The estimate for each path is `Y = X - b * (G - price)`, where `X` and `G` are the discounted arithmetic and geometric payoffs. Estimate `b` from a separate pilot run, so that it doesn't bias the result. If `G` has no variation in the pilot, set `b = 0`. If `v = 0`, handle the exact price as a special case, because `d2` would divide by zero.

## Stages

Finish, test and review each stage before starting the next.

1. **Reference:** a simple, readable Python version, plus a sensible vectorised NumPy version.
2. **Plain C++:** single thread, no variance reduction.
3. **Control variate:** added to the C++ version.
4. **Faster code:** multiple threads, then SIMD. Profile first, and keep only changes that measurably help.
5. **Finish:** Python package, automated tests on GitHub, README with charts.
6. **Optional extra, only after stage 5:** quasi-random (scrambled Sobol) paths, combined with a Brownian bridge or principal components and the control variate. Estimate the error from independent scrambles. Judge it on time, not only on path count, because each path may cost more.

## Correctness checks

- European call prices match Black-Scholes, within the error range.
- Simulated geometric Asian prices match the exact formula, within the error range.
- Arithmetic Asian prices match the reference price, within the error range.
- All versions agree with each other, within their combined error ranges.
- Over many seeds, about 95% of the 95% confidence intervals contain the true price, for options where it is known exactly.
- The same seed gives an identical result with any number of threads. To do this, split the work into fixed blocks, give each block its own random stream, and combine the blocks in a fixed order.
- Edge cases behave sensibly: zero volatility, a very high or very low strike, one averaging date. Invalid inputs give a clear error. If every simulated payoff is zero, warn that the error estimate is unreliable instead of reporting ±0.

Automated tests use fixed seeds, so they don't fail at random.

## Benchmarks

- Main measure: time to reach a 95% confidence half-width of 0.001.
- For stage 4, also use a tighter target of 0.0001. At 0.001 the fast versions may finish too quickly to compare threads fairly.
- Measure each improvement separately, as well as all of them together.
- Compare against the vectorised NumPy version and the plain C++ version, not a slow Python loop.
- Use optimised builds, the median of at least 10 runs, and the same machine throughout.
- The versions without a control variate need about 250 million paths, which could take many minutes per run. Time them on fewer paths and scale up, since time grows in proportion to the number of paths. Confirm the scaling with one longer run.
- Run NumPy in batches, so that it doesn't run out of memory.
- Record the processor, compiler, build options and number of threads.
- Include the time taken by the pilot run.
- Take final timings on the ThinkPad, in Ubuntu on WSL 2.
- Mark any extrapolated time as extrapolated.

## Tools

C++20, CMake, Catch2 for C++ tests, pybind11 3.1.0 and scikit-build-core 1.2.1 for the Python package, pytest for Python tests, matplotlib for the README charts only.

## Not in version 1

A website, live market data, American options, GPU code.
