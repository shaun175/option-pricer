#include "../src/blocks.hpp"
#include "../src/simd.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <set>

using namespace pricer::detail;

TEST_CASE("Philox matches known answers and separates all stream coordinates") {
    check_simd();
    // Random123 Philox4x32-10 known-answer tests for zero and all-one inputs.
    using Four = std::array<uint32_t, 4>;
    uint32_t out[16];
    auto generate = [&](uint64_t seed, uint64_t first, uint64_t pair) {
        probe::words(seed, first, pair, out);
        return Four{out[0], out[1], out[2], out[3]};
    };
    CHECK(generate(0, 0, 0) == Four{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8});
    CHECK(generate(UINT64_MAX, UINT64_MAX, UINT64_MAX) ==
          Four{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd});

    std::set<Four> draws;
    constexpr uint64_t high = uint64_t{1} << 32;
    const uint64_t keys[] = {0, 1, high, high + 1, INT64_MAX};
    const uint64_t paths[] = {0, 4, block_size, high, high * block_size, INT64_MAX - 3};
    const uint64_t pairs[] = {0, 1, high, INT64_MAX / 2};
    for (auto seed : keys)
        for (auto first : paths)
            for (auto phase : {uint64_t{0}, uint64_t{1} << 63})
                for (auto pair : pairs) {
                    generate(seed, first | phase, pair);
                    for (int i = 0; i < 16; i += 4)
                        REQUIRE(draws.insert({out[i], out[i+1], out[i+2], out[i+3]}).second);
                }
}

TEST_CASE("Box-Muller stays finite even at both ends of the uniform grid") {
    check_simd();
    const uint64_t bits[] = {0, 4096, UINT64_MAX - 4096, UINT64_MAX};
    double u[4], out[8];
    probe::endpoints(bits, u, out);
    CHECK(u[0] == 0x1p-53);
    CHECK(u[3] == 1.0 - 0x1p-53);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::isfinite(out[i]));
        CHECK(std::isfinite(out[i+4]));
        CHECK(std::abs(std::hypot(out[i], out[i+4]) - std::sqrt(-2 * std::log(u[i]))) < 1e-14);
    }
}

TEST_CASE("SIMD normal moments, both tails and empirical CDF match the standard normal") {
    check_simd();
    constexpr int n = 1 << 21;
    std::vector<double> z(n);
    for (int i = 0; i < n; i += 1024)
        probe::normals(42, i / 256, 128, z.data() + i);
    REQUIRE(std::all_of(z.begin(), z.end(), [](double x) { return std::isfinite(x); }));

    // E[Z^k] and E[Z^(2k)] give the sampling error of each raw moment.
    const double expected[] = {0, 1, 0, 3, 0, 15};
    const double even[] = {1, 3, 15, 105, 945, 10395};
    double sums[6]{};
    for (double x : z) {
        double power = x;
        for (double& sum : sums) {
            sum += power;
            power *= x;
        }
    }
    for (int k = 0; k < 6; ++k) {
        CAPTURE(k);
        const double se = std::sqrt((even[k] - expected[k] * expected[k]) / n);
        CHECK(std::abs(sums[k] / n - expected[k]) <= 5 * se);
    }
    const double variance = (sums[1] - sums[0] * sums[0] / n) / (n - 1);
    CHECK(std::abs(variance - 1) <= 5 * std::sqrt(2.0 / (n - 1)));

    std::sort(z.begin(), z.end());
    auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    for (int k = 1; k <= 4; ++k) {
        const double p = cdf(-k);
        const double tolerance = 5 * std::sqrt(n * p * (1 - p));
        const auto left = std::lower_bound(z.begin(), z.end(), -k) - z.begin();
        const auto right = z.end() - std::upper_bound(z.begin(), z.end(), k);
        CAPTURE(k, left, right);
        CHECK(std::abs(left - n * p) <= tolerance);
        CHECK(std::abs(right - n * p) <= tolerance);
    }
    // Two-sided Kolmogorov-Smirnov statistic at both sides of each jump.
    double distance = 0;
    for (int i = 0; i < n; ++i) {
        const double p = cdf(z[i]);
        distance = std::max({distance, p - double(i) / n, double(i + 1) / n - p});
    }
    CHECK(distance < 2 / std::sqrt(double(n)));
}

TEST_CASE("Normals and their squares are uncorrelated within and between streams") {
    check_simd();
    constexpr int pairs = 65536;
    std::vector<double> z(8 * pairs), other(z.size());
    probe::normals(17, 0, pairs, z.data());
    auto check = [&](const double* x, const double* y, int stride, int n) {
        for (bool square : {false, true}) {
            double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
            for (int j = 0; j < n * stride; j += stride) {
                const double u = square ? x[j] * x[j] : x[j];
                const double v = square ? y[j] * y[j] : y[j];
                a += u;
                b += v;
                aa += u * u;
                bb += v * v;
                ab += u * v;
            }
            const double rho = (ab - a * b / n) / std::sqrt((aa - a*a/n) * (bb - b*b/n));
            CAPTURE(square, rho);
            CHECK(std::abs(rho) < 5 / std::sqrt(double(n)));
        }
    };
    for (int lane = 0; lane < 4; ++lane) {
        CAPTURE(lane);
        const auto x = z.data() + lane;
        check(x, x + 4, 8, pairs); // Within each Box-Muller pair.
        check(x + 4, x + 8, 8, pairs - 1); // Across pair boundaries.
        check(x, x + 8, 4, 2 * pairs - 2); // Same component of successive pairs.
        for (int next = lane + 1; next < 4; ++next)
            check(x, z.data() + next, 4, 2 * pairs);
    }
    for (uint64_t first : {uint64_t(block_size), uint64_t{1} << 63}) {
        CAPTURE(first);
        probe::normals(17, first, pairs, other.data());
        for (int lane = 0; lane < 4; ++lane)
            check(z.data() + lane, other.data() + lane, 4, 2 * pairs);
    }
}

TEST_CASE("Vector maths agrees with scalar libm across the simulation ranges") {
    check_simd();
    auto ulps = [](double a, double b) {
        if (a == b)
            return uint64_t{0};
        if (!std::isfinite(a) || !std::isfinite(b) || std::signbit(a) != std::signbit(b))
            return UINT64_MAX;
        auto x = std::bit_cast<uint64_t>(a), y = std::bit_cast<uint64_t>(b);
        return x > y ? x - y : y - x;
    };
    uint64_t exp_error = 0, log_error = 0, sin_error = 0, cos_error = 0;
    double max_trig_error = 0;
    constexpr int n = 1 << 16;
    for (int i = 0; i < n; i += 4) {
        double x[4], u[4], angle[4], e[4], l[4], s[4], c[4];
        for (int j = 0; j < 4; ++j) {
            const double t = double(i + j) / (n - 1);
            x[j] = -746 + 1456 * t; // Include underflow, subnormals and overflow.
            u[j] = std::min(1.0 - 0x1p-53, std::exp2(-53 * t));
            angle[j] = 2 * std::numbers::pi * t;
        }
        probe::exponential(x, 4, e);
        probe::math(u, angle, l, s, c);
        for (int j = 0; j < 4; ++j) {
            exp_error = std::max(exp_error, ulps(e[j], std::exp(x[j])));
            log_error = std::max(log_error, ulps(l[j], std::log(u[j])));
            sin_error = std::max(sin_error, ulps(s[j], std::sin(angle[j])));
            cos_error = std::max(cos_error, ulps(c[j], std::cos(angle[j])));
            max_trig_error = std::max({max_trig_error, std::abs(s[j] - std::sin(angle[j])),
                                       std::abs(c[j] - std::cos(angle[j]))});
        }
    }
    CAPTURE(exp_error, log_error, sin_error, cos_error);
    CHECK(exp_error <= 4);
    CHECK(log_error <= 4);
    CHECK(sin_error <= 4);
    CHECK(cos_error <= 4);
    CHECK(max_trig_error < 5e-16);
}
