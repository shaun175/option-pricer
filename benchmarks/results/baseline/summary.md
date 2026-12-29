# Option pricer benchmark

Times in seconds across 10 runs. Control totals include the pilot.
Main path counts for each 95% half-width target come from calibration.

| Version | Target | Main paths | Pilot | µs/main path | Median | Q1–Q3 | Timing |
|---|---:|---:|---:|---:|---:|---:|---|
| NumPy | 0.001 | 245,564,427 | 0 | 3.21 | 788.24 | 786.56–788.89 | Extrapolated |
| Plain C++ | 0.001 | 245,564,427 | 0 | 3.853 | 946.11 | 945.02–947.79 | Extrapolated |
| Control C++ | 0.001 | 186,926 | 4,096 | 3.963 | 0.75732 | 0.75559–0.75806 | Measured |
| NumPy | 0.0001 | 24,556,442,635 | 0 | 3.21 | 78824 | 78656–78889 | Extrapolated |
| Plain C++ | 0.0001 | 24,556,442,635 | 0 | 3.853 | 94611 | 94502–94779 | Extrapolated |
| Control C++ | 0.0001 | 18,692,530 | 4,096 | 3.963 | 74.1 | 73.984–74.322 | Measured |

Control cost per main path is the slope between the two measured medians.

NumPy batch medians (s), selected **1024**

- 256 — 0.84961
- 1,024 — 0.84536
- 4,096 — 0.87306
- 16,384 — 0.90516

Scaling checks from 4,000,000 to 40,000,000 paths

- NumPy — short median 12.84 s (Q1–Q3 12.812–12.85 s), long run 128 s measured vs 128.4 s extrapolated (-0.31%)
- Plain C++ — short median 15.411 s (Q1–Q3 15.393–15.438 s), long run 153.63 s measured vs 154.11 s extrapolated (-0.31%)

## Environment

- Compiler — GNU 15.2.0
- Build type — Release
- Flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic
- Processor — Intel(R) Core(TM) Ultra 7 258V
- Threads — 1
- Python — 3.14.4
- NumPy — 2.5.5
- WSL — True
- Git commit — 27a0cb5266d0bd76ad9ba01b678378367558a042
- Uncommitted changes — clean
