// Included only by the test/profile build of simd.cpp. Keep vector types
// private even here so callers can check CPU features before entering.
namespace probe {
void words(uint64_t seed, uint64_t first, uint64_t pair, uint32_t* out) {
    const auto w = philox(seed, paths(first), _mm256_set1_epi64x(pair));
    for (int i = 0; i < 4; ++i) {
        out[4 * i] = w.a[i];
        out[4 * i + 1] = w.b[i];
        out[4 * i + 2] = w.c[i];
        out[4 * i + 3] = w.d[i];
    }
}

void normals(uint64_t seed, uint64_t first, int64_t pairs, double* out) {
    for (int64_t j = 0; j < pairs; ++j) {
        const auto z = normals4(seed, paths(first), _mm256_set1_epi64x(j));
        _mm256_storeu_pd(out + 8 * j, z.first);
        _mm256_storeu_pd(out + 8 * j + 4, z.second);
    }
}

void exponential(const double* x, int64_t count, double* out) {
    for (int64_t i = 0; i < count; i += 4)
        _mm256_storeu_pd(out + i, _ZGVdN4v_exp(_mm256_loadu_pd(x + i)));
}

void math(const double* u, const double* angle, double* log, double* sin, double* cos) {
    _mm256_storeu_pd(log, _ZGVdN4v_log(_mm256_loadu_pd(u)));
    _mm256_storeu_pd(sin, _ZGVdN4v_sin(_mm256_loadu_pd(angle)));
    _mm256_storeu_pd(cos, _ZGVdN4v_cos(_mm256_loadu_pd(angle)));
}

void endpoints(const uint64_t* bits, double* u, double* out) {
    const auto v = uniform(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bits)));
    const auto z = box_muller(v, v);
    _mm256_storeu_pd(u, v);
    _mm256_storeu_pd(out, z.first);
    _mm256_storeu_pd(out + 4, z.second);
}
} // namespace probe
