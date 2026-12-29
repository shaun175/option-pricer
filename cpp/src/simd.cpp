#include "simd.hpp"

#include <immintrin.h>

// glibc's four-double AVX2 vector ABI.
extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" __m256d _ZGVdN4v_log(__m256d);
extern "C" __m256d _ZGVdN4v_sin(__m256d);
extern "C" __m256d _ZGVdN4v_cos(__m256d);

namespace pricer::detail {
namespace {

struct Words {
    __m256i a, b, c, d;
};

__m256i paths(uint64_t first) {
    return _mm256_add_epi64(_mm256_set1_epi64x(first), _mm256_set_epi64x(3, 2, 1, 0));
}

// Philox4x32-10. Each 64-bit lane holds one 32-bit word so mul_epu32
// gives both halves of the product. Counter = (phase | path, date pair).
Words philox(uint64_t seed, __m256i path, __m256i pair) {
    const auto low = _mm256_set1_epi64x(0xffffffff);
    auto a = pair & low, b = _mm256_srli_epi64(pair, 32);
    auto c = path & low, d = _mm256_srli_epi64(path, 32);
    auto k0 = _mm256_set1_epi64x(uint32_t(seed));
    auto k1 = _mm256_set1_epi64x(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        const auto x = _mm256_mul_epu32(a, _mm256_set1_epi64x(0xd2511f53));
        const auto y = _mm256_mul_epu32(c, _mm256_set1_epi64x(0xcd9e8d57));
        a = _mm256_srli_epi64(y, 32) ^ b ^ k0;
        b = y & low;
        c = _mm256_srli_epi64(x, 32) ^ d ^ k1;
        d = x & low;
        k0 = _mm256_add_epi32(k0, _mm256_set1_epi64x(0x9e3779b9));
        k1 = _mm256_add_epi32(k1, _mm256_set1_epi64x(0xbb67ae85));
    }
    return {a, b, c, d};
}

__m256d uniform(__m256i bits) {
    // Set the exponent to 1.0, then shift to midpoints of 2^52 equal bins.
    auto one = _mm256_set1_epi64x(0x3ff0000000000000);
    return _mm256_castsi256_pd(one | _mm256_srli_epi64(bits, 12))
           - _mm256_set1_pd(1.0 - 0x1p-53);
}

struct Pair {
    __m256d first, second;
};

Pair box_muller(__m256d u, __m256d v) {
    const auto radius = _mm256_sqrt_pd(_mm256_set1_pd(-2.0) * _ZGVdN4v_log(u));
    const auto angle = _mm256_set1_pd(0x1.921fb54442d18p+2) * v; // 2 pi
    return {radius * _ZGVdN4v_cos(angle), radius * _ZGVdN4v_sin(angle)};
}

Pair normals4(uint64_t seed, __m256i path, __m256i pair) {
    const auto w = philox(seed, path, pair);
    return box_muller(uniform(_mm256_slli_epi64(w.a, 32) | w.b),
                      uniform(_mm256_slli_epi64(w.c, 32) | w.d));
}

} // namespace

#ifndef PRICER_SIMD_PROBES
void simd_payoffs(const PathInputs& p, uint64_t seed, uint64_t first,
                  int64_t count, double* arithmetic, double* geometric) {
    const auto zero = _mm256_setzero_pd();
    const auto spot = _mm256_set1_pd(p.spot), strike = _mm256_set1_pd(p.strike);
    const auto drift = _mm256_set1_pd(p.drift), diffusion = _mm256_set1_pd(p.diffusion);
    const auto dates = _mm256_set1_pd(p.dates), discount = _mm256_set1_pd(p.discount);
    for (int64_t i = 0; i < count; i += 4) {
        const auto path = paths(first + i);
        const auto active = _mm256_cmpgt_epi64(_mm256_set1_epi64x(count - i),
                                               _mm256_set_epi64x(3, 2, 1, 0));
        // Padding uses a reserved counter range and never writes a payoff.
        auto pair = _mm256_andnot_si256(active, _mm256_set1_epi64x(INT64_MIN));
        auto log_return = zero, total = zero, log_total = zero;
        auto step = [&](__m256d z) {
            log_return += _mm256_fmadd_pd(diffusion, z, drift);
            total += spot * _ZGVdN4v_exp(log_return);
            log_total += log_return;
        };
        for (int64_t j = 0; j < p.dates / 2; ++j) {
            const auto z = normals4(seed, path, pair);
            step(z.first);
            step(z.second);
            pair = _mm256_add_epi64(pair, _mm256_set1_epi64x(1));
        }
        if (p.dates % 2)
            step(normals4(seed, path, pair).first);
        const auto x = _mm256_max_pd(total / dates - strike, zero) * discount;
        // With one date both payoffs must round identically, even with FMA.
        const auto g = p.dates == 1 ? x :
            _mm256_max_pd(spot * _ZGVdN4v_exp(log_total / dates) - strike, zero) * discount;
        _mm256_maskstore_pd(arithmetic + i, active, x);
        _mm256_maskstore_pd(geometric + i, active, g);
    }
}
#else
#include "simd_probes.inc"
#endif

} // namespace pricer::detail
