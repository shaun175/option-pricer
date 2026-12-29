# Option pricer benchmark

Times in seconds across 10 runs. Control totals include the pilot.
Main path counts for each 95% half-width target come from calibration.

| Version | Target | Main paths | Pilot | µs/main path | Median | Q1–Q3 | Timing | vs control | vs threaded 1 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Control C++ | 0.001 | 186,926 | 4,096 | 3.977 | 0.76196 | 0.75524–0.7839 | Measured | — | — |
| Threaded C++ (1) | 0.001 | 186,926 | 4,096 | 3.984 | 0.7703 | 0.76248–0.79218 | Measured | 0.989× | 1.000× |
| Threaded C++ (2) | 0.001 | 186,926 | 4,096 | 2.043 | 0.39136 | 0.38622–0.39848 | Measured | 1.947× | 1.968× |
| Threaded C++ (4) | 0.001 | 186,926 | 4,096 | 1.174 | 0.21827 | 0.21735–0.21957 | Measured | 3.491× | 3.529× |
| Threaded C++ (8) | 0.001 | 186,926 | 4,096 | 0.7175 | 0.14884 | 0.14415–0.15057 | Measured | 5.119× | 5.175× |
| Control C++ | 0.0001 | 18,692,530 | 4,096 | 3.977 | 74.355 | 74.123–74.576 | Measured | — | — |
| Threaded C++ (1) | 0.0001 | 18,692,530 | 4,096 | 3.984 | 74.504 | 74.429–74.666 | Measured | 0.998× | 1.000× |
| Threaded C++ (2) | 0.0001 | 18,692,530 | 4,096 | 2.043 | 38.199 | 37.58–38.337 | Measured | 1.947× | 1.950× |
| Threaded C++ (4) | 0.0001 | 18,692,530 | 4,096 | 1.174 | 21.942 | 21.89–22.083 | Measured | 3.389× | 3.395× |
| Threaded C++ (8) | 0.0001 | 18,692,530 | 4,096 | 0.7175 | 13.426 | 13.365–13.449 | Measured | 5.538× | 5.549× |

Control cost per main path is the slope between the two measured medians.

Speedups divide each baseline median by the threaded median at the same path count. Values below 1× indicate a slowdown.

## Environment

- Compiler — GNU 15.2.0
- Build type — Release
- Flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic
- Processor — Intel(R) Core(TM) Ultra 7 258V
- Python — 3.14.4
- NumPy — 2.5.5
- WSL — True
- Git commit — 14fc2cecae5c20c8b27242d3970ee9a88c70f193
- Uncommitted changes — clean
- Threads — [1, 2, 4, 8]
