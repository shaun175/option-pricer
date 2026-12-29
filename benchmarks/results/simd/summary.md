# Option pricer benchmark

Times in seconds. Control totals include the pilot.
Main path counts for each 95% half-width target come from calibration.

| Version | Target | Main paths | Pilot | Runs | µs/main path | Median | Q1–Q3 | Timing | vs control | vs threaded 1 | vs threaded (same thread count) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Control C++ | 0.001 | 186,926 | 4,096 | 50 | 3.983 | 0.761 | 0.75922–0.76572 | Measured | — | — | — |
| Threaded C++ (1) | 0.001 | 186,926 | 4,096 | 50 | 3.998 | 0.76275 | 0.7619–0.76629 | Measured | 0.998× | 1.000× | — |
| Threaded C++ (8) | 0.001 | 186,926 | 4,096 | 50 | 0.7142 | 0.1439 | 0.14267–0.1458 | Measured | 5.288× | 5.301× | — |
| SIMD C++ (1) | 0.001 | 186,926 | 4,096 | 50 | 1.072 | 0.20571 | 0.20516–0.20654 | Measured | 3.699× | — | 3.708× |
| SIMD C++ (8) | 0.001 | 186,926 | 4,096 | 50 | 0.211 | 0.043989 | 0.042838–0.044812 | Measured | 17.300× | — | 3.271× |
| Control C++ | 0.0001 | 18,692,530 | 4,096 | 10 | 3.983 | 74.475 | 74.47–74.739 | Measured | — | — | — |
| Threaded C++ (1) | 0.0001 | 18,692,530 | 4,096 | 10 | 3.998 | 74.752 | 74.672–74.882 | Measured | 0.996× | 1.000× | — |
| Threaded C++ (8) | 0.0001 | 18,692,530 | 4,096 | 10 | 0.7142 | 13.36 | 13.321–13.395 | Measured | 5.575× | 5.595× | — |
| SIMD C++ (1) | 0.0001 | 18,692,530 | 4,096 | 10 | 1.072 | 20.049 | 20–20.076 | Measured | 3.715× | — | 3.728× |
| SIMD C++ (8) | 0.0001 | 18,692,530 | 4,096 | 10 | 0.211 | 3.9483 | 3.9433–3.9897 | Measured | 18.863× | — | 3.384× |

Control cost per main path is the slope between the two measured medians.

Speedups divide each baseline median by the row median at the same path count. Values below 1× indicate a slowdown.

## Environment

- Compiler — GNU 15.2.0
- Build type — Release
- Flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic
- Simd flags — -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -mavx2 -mfma
- Processor — Intel(R) Core(TM) Ultra 7 258V
- Python — 3.14.4
- NumPy — 2.5.5
- WSL — True
- Git commit — 69c7c97e87714bca43f7b57af93eca1cb4480af4
- Uncommitted changes — clean
- Threads — [1, 8]
