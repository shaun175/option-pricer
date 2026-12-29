#pragma once

#include <stdint.h>

namespace pricer {
struct Option;

namespace detail {

// Only plain data crosses the boundary into the AVX2 translation unit.
struct PathInputs {
    double spot, strike, drift, diffusion, discount;
    int64_t dates;
};

PathInputs path_inputs(const Option& option);
void require_simd(bool avx2, bool fma);
void check_simd();

// first is the global path index with bit 63 set for the pilot.
void simd_payoffs(const PathInputs& inputs, uint64_t seed, uint64_t first,
                  int64_t count, double* arithmetic, double* geometric);

// Separate build of the same kernels for tests and profiling only.
namespace probe {
void words(uint64_t seed, uint64_t first, uint64_t pair, uint32_t* out);
void normals(uint64_t seed, uint64_t first, int64_t pairs, double* out);
void exponential(const double* x, int64_t count, double* out);
void math(const double* u, const double* angle, double* log, double* sin, double* cos);
void endpoints(const uint64_t* bits, double* u, double* out);
} // namespace probe

} // namespace detail
} // namespace pricer
