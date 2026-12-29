# Option pricer benchmark

Times in seconds. Control totals include the pilot.
Main path counts for each 95% half-width target come from calibration.

| Version | Target | Main paths | Pilot | Runs | µs/main path | Median | Q1–Q3 | Timing | vs NumPy control | vs control | vs threaded 1 | vs threaded (same thread count) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Control C++ | 0.001 | 186,926 | 4,096 | 50 | 3.964 | 0.75731 | 0.75569–0.7603 | Measured | 0.834× | — | — | — |
| NumPy control | 0.001 | 186,926 | 4,096 | 50 | 3.29 | 0.63155 | 0.62935–0.63541 | Measured | — | — | — | — |
| Threaded C++ (8) | 0.001 | 186,926 | 4,096 | 50 | 0.7139 | 0.14453 | 0.14356–0.14657 | Measured | 4.370× | 5.240× | — | — |
| SIMD C++ (1) | 0.001 | 186,926 | 4,096 | 50 | 1.073 | 0.20556 | 0.20488–0.2068 | Measured | 3.072× | 3.684× | — | — |
| SIMD C++ (8) | 0.001 | 186,926 | 4,096 | 50 | 0.211 | 0.044111 | 0.043214–0.044894 | Measured | 14.317× | 17.168× | — | 3.276× |
| Control C++ | 0.0001 | 18,692,530 | 4,096 | 10 | 3.964 | 74.118 | 74.034–74.222 | Measured | 0.830× | — | — | — |
| NumPy control | 0.0001 | 18,692,530 | 4,096 | 10 | 3.29 | 61.516 | 61.398–61.758 | Measured | — | — | — | — |
| Threaded C++ (8) | 0.0001 | 18,692,530 | 4,096 | 10 | 0.7139 | 13.355 | 13.294–13.409 | Measured | 4.606× | 5.550× | — | — |
| SIMD C++ (1) | 0.0001 | 18,692,530 | 4,096 | 10 | 1.073 | 20.055 | 20.003–20.099 | Measured | 3.067× | 3.696× | — | — |
| SIMD C++ (8) | 0.0001 | 18,692,530 | 4,096 | 10 | 0.211 | 3.9484 | 3.9448–3.9657 | Measured | 15.580× | 18.771× | — | 3.382× |

Control cost per main path is the slope between the two measured medians.

Speedups divide each baseline median by the row median at the same path count. Values below 1× indicate a slowdown.

NumPy batch medians (s), selected **1024**

- 256 — 0.89574
- 1,024 — 0.88193
- 4,096 — 0.9149
- 16,384 — 0.95157

## Environment

- Compiler — GNU 15.2.0
- Build type — Release
- Flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -march=x86-64
- Simd flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -march=x86-64 -mavx2 -mfma
- Processor — Intel(R) Core(TM) Ultra 7 258V
- Python — 3.14.4
- NumPy — 2.5.5
- WSL — True
- Git commit — d4a6cbf36bf92d988eb407939df8c1899665c661
- Uncommitted changes — clean
- Threads — [1, 8]
