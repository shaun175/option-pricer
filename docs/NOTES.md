# Design notes

Why things are the way they are, in the order they were built. The project was
developed in a private repository, in the five stages below. This repository
holds the finished version. Some early decisions were replaced in later stages.

## Stage 1: Python reference versions

There are three Python versions: a plain loop, a vectorised NumPy version, and
a numerical integration that uses no random numbers.

The integration gives the reference price of 5.78182. The sum of future prices
can be factored by the first return, which leaves an integral over a single
variable at each of the 252 steps. Cubic interpolation between grid points
limits the smoothing that builds up over those steps, and the grid reaches nine
standard deviations into the tails. Making the grid finer shows the price
settling down.

Both simulations take the same option, payoff, path count and seed, and NumPy
also takes a batch size to limit memory. Each has its own local generator, so a
fixed seed repeats a run. The two generators produce different paths, so their
estimates are compared using the combined standard error of two independent
samples.

The 95% half-width is 1.96 times the standard error of the discounted payoffs.
To check that the intervals are honest, the tests run 200 fixed seeds on
options with an exact price. About 95% of the intervals should contain it, and
the tests allow three binomial standard deviations either side.

## Stage 2: plain C++

The C++ code is in `cpp/`, with one public header and a library that the
command-line program and the tests share. It uses C++20 and CMake, and the
tests use Catch2 v3.8.1, fetched at a fixed commit. Builds use the normal g++
Release and Debug settings with warnings on. Tuning for one machine was left
for later.

Prices and statistics are `double`, and counts and seeds are signed 64-bit
integers. Invalid inputs throw exceptions. The option is checked at every
pricing entry point, because its fields can change between calls. Results have
the same fields, standard error and all-zero warning as in Python.

Random numbers come from `std::mt19937_64` and
`std::normal_distribution<double>`. A seed repeats a run with the same build,
but another standard library can produce different normals. C++ and Python are
compared within their combined uncertainty.

The command line can change the option, payoff, path count and seed. By default
it prices the arithmetic option with 100,000 paths and seed 42, and it times
only the simulation.

There is one known limitation. When an arithmetic option is exactly at the money and its
price cannot move, rounding can leave a payoff near 1e-13 instead of zero, so
the all-zero warning does not appear. The Python version behaves the same way.

## Stage 3: control variate

The plain loop was left as it was, and the control variate was added as a
separate function. It uses the geometric-average Asian call, which has an exact
price, on the same paths as the arithmetic one. A pilot run estimates
`b = cov(X, G) / var(G)`, and the main run then uses
`Y = X - b * (G - exact price)`. The pilot is separate so that fitting `b`
doesn't bias the main estimate. Its time is included in the reported time.

The main run uses the user's seed, as the plain version does. The pilot uses
the same seed with bit 63 set. No valid seed has that bit set, so a pilot can
never reuse the main stream of another seed, even a neighbouring one. Each
generator has its own normal distribution, because a distribution can hold
back a draw for later.

The covariance and variance come from Welford updates. Their sample divisors
cancel in `b`, and a constant geometric payoff gives exactly zero variance.

The default pilot of 4,096 paths gives plenty of positive geometric payoffs on
the benchmark and adds only about 4% to the default 100,000 main paths. If the
pilot has fewer than 30 positive geometric payoffs, or they never vary, `b` is
set to 0. This stops the program fitting a coefficient from a handful of
values, although it can't guarantee accurate intervals when payoffs are rare.
Pilots smaller than 30 paths are rejected, because they would always switch the
control off.

If every arithmetic payoff in the main run is zero, the program warns and
reports NaN for the standard error. The correction on its own can still give a
positive constant, so the error estimate would mean nothing. The corrected mean
is still reported, so the estimator never depends on what the main sample
looks like.

## Stage 4: threads

The single-threaded versions stayed as baselines, and the threaded version was
added alongside them. It can run on one thread, which shows the cost of the new
block design separately from the gain from extra threads.

Both the pilot and the main run are split into blocks of 1,024 paths. At the
easier target that gives 183 blocks, enough to keep four fast and four slower
cores busy as each takes the next free block. Smaller blocks would set up more
generators, and larger ones would leave too few blocks for the last workers.
The size is fixed, because changing it changes the random samples.

Each block starts a fresh `std::mt19937_64`, seeded with `std::seed_seq` from
the full user seed and the block number, with bit 63 of the block number set
for the pilot. Seeding spreads these inputs over 624 words of generator state.
The code then copies the original inputs back into the state, away from the
first word, which loses some of its bits. Different seeds, phases and blocks
therefore always start from different states. That doesn't prove their streams
never overlap, so the tests compare the generated draws as well as the prices.

The pilot is threaded too, because its fixed cost matters more as the main run
gets faster. The calling thread works alongside `std::jthread` workers. Each
takes the next block number from an atomic counter and writes its results to
that block's own slot. Nothing is read until all the workers have joined,
which is also when an exception from any worker is passed on.

The block results are merged in block order, weighted by their actual path
counts, so a short last block counts correctly. Floating-point addition gives
slightly different answers in a different order, so merging in a fixed order is
what makes the result identical on any number of threads. The merged
statistics then go through the same rules for `b` as in stage 3.

Calculating paths is kept separate from handing out blocks, so the SIMD version
could reuse the same code for the second part.

### Benchmarks

The benchmarks time how long each version takes to reach a 95% half-width of
0.001, and of 0.0001. Plain and control C++ were each calibrated with one run
of 1,000,000 paths and seed 42. The half-width shrinks with the square root of
the number of paths, so that run gives the path count for each target, which is
then fixed for every timed run. NumPy uses the same count as plain C++, because
both estimate the same payoff. Pilot paths aren't included in the count.

NumPy's batch size was chosen by timing batches from 256 to 16,384 paths and
keeping the fastest. Each version then has a short warm-up and ten timed runs
with seeds 100 to 109. The order of the versions changes each round, so heat
and background work affect them all equally. The results give the median and
the middle half of the runs.

Plain simulation would take about a day at the tighter target, so plain NumPy
and C++ were timed on 4,000,000 paths and scaled up. These times are marked as
extrapolated. A separate run of 40,000,000 paths checked the scaling, and both
finished about 0.31% faster than predicted. The control versions were timed
directly, pilot included.

The C++ times come from the program itself. The NumPy times cover only the
simulation call. Every run is saved, and any price more than four standard
errors from 5.78182 is flagged. Published results come from the ThinkPad, in
Ubuntu on WSL 2.

The thread comparison runs serial control and the threaded version on 1, 2, 4
and 8 threads, at both targets. Its ten rounds follow a Williams design, so each
configuration runs once in every position and once straight after every other.
This spreads the heat from the eight-thread runs evenly. Slowdowns are
reported as well as speed-ups.

### SIMD

The SIMD version uses AVX2 to move four paths forward at once in double
precision, with FMA for the log-return step. It reuses the block runner, the
ordered merge and the pilot rules. A masked store skips the unused lanes in the
last group of four, so only real paths are counted.

Two cases are handled specially. With a single averaging date, the arithmetic
payoff is reused as the geometric one, so rounding can't move `b` away from
exactly 1. With zero volatility or zero maturity, the scalar threaded code runs
instead, because it gives the exact price.

Only `simd.cpp` is compiled with `-mavx2 -mfma`, and ordinary code checks that
the processor has AVX2 and FMA before calling it. The helpers in that file stay
local, so the linker can't use an AVX2 copy of a shared function in ordinary
code. Checking the compiled file with `nm` shows that `simd_payoffs` is the only
global symbol it defines. The tests and the profiler build a separate copy of
the same code that exposes the intermediate results.

#### Random numbers

The SIMD version uses
[Philox4x32-10](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf)
instead of the Mersenne Twister. Philox works from a key and a counter, so the
numbers for any path can be produced directly, four lanes at a time. The key is
the user's seed. The counter holds the path's overall number, with bit 63 set
for the pilot, and the number of the pair of dates being simulated. Different
seeds, phases, paths and date pairs therefore never share inputs, although two
random values can still happen to be equal.

Box–Muller turns each Philox output into two normal draws, one for each date in
the pair, with no rejection step. When the number of dates is odd, the final
spare draw is dropped. Each uniform is the midpoint of one of 2^52 equal bins,
so it never reaches 0 or 1, the logarithm stays finite, and the largest draw is
about 8.57 standard deviations. This is a close but finite approximation to the
normal distribution.

Square roots use the processor's instruction, and exp, log, sin and cos use
glibc's four-wide AVX2 functions. The tests allow them to differ from scalar
libm by up to four units in the last place, across the full input ranges and
including underflow and overflow of exp. This is an empirical check, and other
glibc versions or processors could differ.

The tests compare the generator with published Philox values, then check the
uniform endpoints, the moments up to order six, both tails out to four standard
deviations, the Kolmogorov–Smirnov distance to the normal distribution, and
correlations within and across pairs, lanes, blocks and phases. An error that
affected both payoffs equally could cancel out in the correction. So three
million uncorrected arithmetic and geometric payoffs are also compared with
their known prices.

#### Profiling and timing

Normal generation and exp were profiled separately on one thread, comparing the
old versions with the new ones. Both exp versions were given the same log
returns.

The SIMD benchmark uses the same ten-round design, with serial control,
threaded on 1 and 8 threads, and SIMD on 1 and 8 threads. Forty extra rounds at
the easier target, with seeds 110 to 149, give 50 runs for each short median
and 10 for each long one.

For each target, the results give two ratios. Threaded over SIMD, on the same
number of threads, measures the whole SIMD version, including its new
generator. Serial control over SIMD gives the total speed-up.

## Stage 5: Python package, tests and README

### Layout and package

CMake stayed at the root, so existing build folders kept working. The Python
versions moved into `reference/`, and the published results into
`benchmarks/results/`. New benchmark runs go into `benchmark-results/`, which
Git ignores.

The package installs as `option-pricer` and imports as `option_pricer`. The
wheel contains only the Python layer and its private `_core` extension. The
Python layer adds type hints, immutable options and a simple result. It checks
numeric types and 64-bit limits before handing values to C++, and accepts NumPy
numbers without needing NumPy installed. C++ still checks the option itself.

`simulate` takes the option, then keyword-only arguments with the same defaults
as the command line. It uses the control variate by default because of its
lower variance. `threaded` and `simd` use all the CPUs available to the process
unless told otherwise.

The package is built with scikit-build-core 1.2.1 and pybind11 3.1.0, for
Python 3.13 or newer on x86-64 Linux with glibc. Only package builds make the extension,
and they skip Catch2, the tests, the profiler and the command-line program, so
normal builds need no Python packages. Package builds also turn off link-time
optimisation, so the linker can't move AVX2 or FMA code into ordinary code.

Python is free to run other threads during a simulation, because the GIL is
released for both phases. The calling thread checks for Ctrl+C between blocks,
about every 100 ms, so a very long block can delay it. Serial runs check at the
same 1,024-path boundaries. A stop ends the scheduling and waits for the
workers before Python raises the exception. No Python objects reach the worker
code. The all-zero warning becomes a single Python `RuntimeWarning`, so the
usual warning filters apply.

The first version of the serial check used a callback for every path. With
g++ 15 that grew the inner loop over the dates from 23 instructions to 34,
because values moved between registers and memory, and serial control became
about 5% slower on the ThinkPad. The final version does one simple test every
1,024 paths and compiles back to 23 instructions. The threaded versions weren't
affected.

The Python tests run against the installed package. One compares it with the
command-line program, printing 17 significant digits so the numbers match
exactly. Another sends Ctrl+C from a second Python thread during a long run,
which only works if the GIL has been released.

### Automated tests

GitHub Actions runs on every branch push and on request. Pull requests aren't a
separate trigger, because they would repeat the same work. One job builds
Release and Debug on Ubuntu 26.04 with g++ 15 and Python 3.14, and another
builds Release on Ubuntu 24.04 with its default g++ and Python 3.13. Each prints
the processor and compiler first and fails if AVX2 or FMA is missing, so every
successful run covers SIMD. A third job runs ASan with UBSan, then TSan, on
Ubuntu 26.04. Warnings count as errors in our own normal builds. Only correctness is
tested, with no timings. The actions are pinned by commit and have read-only
access.

Our own code is compiled with `-march=x86-64`. Ubuntu 26.04 also ships a g++ 15
build that allows AVX2 and FMA in every file by default. The first run on 26.04
failed exact comparisons between methods, because that compiler fused
multiplications and additions differently in each loop. Compilers that already
target plain x86-64 produce the same code as before, so the published
benchmarks still apply.

### NumPy with the control variate

Most of the gain over plain NumPy comes from needing fewer paths. To measure the
gain from C++ alone, NumPy also got the control variate, with the same rules
for the pilot, `b`, the 30-payoff minimum and the all-zero warning. Its main
paths match the vectorised version for the same seed, and its pilot uses a
separate stream derived from the seed.

It was timed in one session with serial control, threaded on 8 threads, and
SIMD on 1 and 8 threads. It uses the same path counts as serial C++, because
both use the same estimator. NumPy runs on one thread, so SIMD on one thread is
the fair comparison for a single core, and SIMD on 8 threads for the whole
laptop.

The extra short rounds are now balanced for neighbours as well as positions.
In the earlier SIMD session they repeated one order, so SIMD on one thread
usually ran straight after an eight-thread run. The ten fully balanced rounds
from that session give a total speed-up of 17.26×, against 17.30× from all 50,
so its results stand.

### README and charts

The README is short enough to read in two minutes. Build options, every
command-line flag and the benchmark instructions are in `docs/GUIDE.md`.

Both charts are drawn from the saved results by `python -m benchmarks.charts`,
so no number is typed in by hand. matplotlib is an optional extra, because only
the charts need it. The script resets matplotlib's settings and fixes the SVG
salt, so the same version always draws identical files.

The main chart uses a log scale, because the times run from 44 ms to about 16
minutes. Hollow points mark the two extrapolated times. The control variate
times come from the `numpy-control` session, which timed all five versions
together. The plain times come from `baseline`, and the thread scaling from
`threads`.
