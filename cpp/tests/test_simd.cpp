#include "pricer.hpp"
#include "../src/blocks.hpp"
#include "../src/simd.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <bit>
#include <cmath>
#include <iostream>
#include <sstream>

using namespace pricer;
using detail::block_size;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("SIMD checks both CPU features before entering vector code") {
    for (auto [avx2, fma] : {std::pair{false, false}, {true, false}, {false, true}})
        CHECK_THROWS_WITH(detail::require_simd(avx2, fma), ContainsSubstring("AVX2 and FMA"));
    CHECK_NOTHROW(detail::require_simd(true, true));
}

TEST_CASE("SIMD rejects invalid inputs") {
    for (int n : {0, -1})
        CHECK_THROWS_WITH(simulate_control_variate_simd({}, 10, 1, n), ContainsSubstring("threads"));
    for (auto payoff : {Payoff::Geometric, Payoff::European, static_cast<Payoff>(99)})
        CHECK_THROWS_WITH(simulate_control_variate_simd({}, 10, 1, 2, payoff), ContainsSubstring("arithmetic"));
    CHECK_THROWS_WITH(simulate_control_variate_simd({}, 10, 1, 2, Payoff::Arithmetic, 29),
                      ContainsSubstring("pilot paths must be at least 30"));
    CHECK_THROWS_WITH(simulate_control_variate_simd({}, 1, 1, 2), ContainsSubstring("paths"));
    CHECK_THROWS_WITH(simulate_control_variate_simd({}, 10, -1, 2), ContainsSubstring("seed"));
    CHECK_THROWS_WITH(simulate_control_variate_simd({.dates = 0}, 10, 1, 2), ContainsSubstring("dates"));
}

TEST_CASE("SIMD results repeat bit for bit across worker counts and partial vectors") {
    detail::check_simd();
    auto bits = [](double x) { return std::bit_cast<uint64_t>(x); };
    for (int64_t seed : {int64_t{0}, int64_t{17}, INT64_MAX}) {
        for (int n : {2, 1024, 1025, 2050, 17411}) {
            const auto run = [&](int threads) {
                return simulate_control_variate_simd({.dates = 3}, n, seed, threads,
                                                     Payoff::Arithmetic, n + 4096);
            };
            const auto one = run(1);
            for (int threads : {2, 3, 4, 8, 12}) {
                CAPTURE(seed, n, threads);
                const auto many = run(threads);
                CHECK(many.result.paths == n);
                CHECK(many.pilot_paths == n + 4096);
                CHECK(bits(one.b) == bits(many.b));
                CHECK(bits(one.result.price) == bits(many.result.price));
                CHECK(bits(one.result.standard_error) == bits(many.result.standard_error));
                CHECK(bits(one.result.half_width) == bits(many.result.half_width));
            }
        }
    }
}

TEST_CASE("SIMD short vectors write only requested payoffs and use exactly three dates") {
    detail::check_simd();
    const detail::PathInputs p{100, 90, 0.01, 0.2, 0.95, 3};
    for (int count = 1; count <= 8; ++count) {
        double x[9]{}, g[9]{};
        x[count] = g[count] = -1;
        detail::simd_payoffs(p, 123, block_size, count, x, g);
        CHECK(x[count] == -1);
        CHECK(g[count] == -1);
        for (int i = 0; i < count; ++i) {
            double z[16];
            detail::probe::normals(123, block_size + i, 2, z);
            double log_return = 0, total = 0, log_total = 0;
            for (int date = 0; date < 3; ++date) {
                log_return += std::fma(p.diffusion, z[4 * date], p.drift);
                total += p.spot * std::exp(log_return);
                log_total += log_return;
            }
            const auto payoff = [&](double price) { return p.discount * std::max(price - p.strike, 0.0); };
            CHECK(std::abs(x[i] - payoff(total / 3)) < 1e-12);
            CHECK(std::abs(g[i] - payoff(p.spot * std::exp(log_total / 3))) < 1e-12);
        }
    }
}

TEST_CASE("SIMD partial pilot and main blocks match an independent two-pass calculation") {
    detail::check_simd();
    const Option option{.dates = 5};
    const auto inputs = detail::path_inputs(option);
    constexpr int pilot = block_size + 1, main = 2 * block_size + 3;
    constexpr int64_t seed = INT64_MAX;
    double x[main], g[main];
    detail::simd_payoffs(inputs, seed, uint64_t{1} << 63, pilot, x, g);
    double mean_x = 0, mean_g = 0, cross = 0, squares = 0;
    for (int i = 0; i < pilot; ++i) {
        mean_x += x[i] / pilot;
        mean_g += g[i] / pilot;
    }
    for (int i = 0; i < pilot; ++i) {
        cross += (x[i] - mean_x) * (g[i] - mean_g);
        squares += (g[i] - mean_g) * (g[i] - mean_g);
    }
    const double b = cross / squares;
    detail::simd_payoffs(inputs, seed, 0, main, x, g);
    const double exact = geometric_call(option);
    double mean = 0, deviations = 0;
    for (int i = 0; i < main; ++i) {
        x[i] -= b * (g[i] - exact);
        mean += x[i] / main;
    }
    for (double y : x)
        deviations += (y - mean) * (y - mean);
    const auto call = simulate_control_variate_simd(option, main, seed, 8, Payoff::Arithmetic, pilot);
    CHECK(std::abs(call.b - b) < 1e-12);
    CHECK(std::abs(call.result.price - mean) < 1e-12);
    CHECK(std::abs(call.result.standard_error - std::sqrt(deviations / (main - 1) / main)) < 1e-12);
}

TEST_CASE("Raw SIMD payoffs agree with both independent prices before correction") {
    detail::check_simd();
    struct Totals {
        double x = 0, xx = 0, g = 0, gg = 0;
        void merge(const Totals& other) {
            x += other.x;
            xx += other.xx;
            g += other.g;
            gg += other.gg;
        }
    };
    constexpr int n = 3'000'000;
    const auto p = detail::path_inputs(Option{});
    auto totals = detail::run_blocks<Totals>(n, 8, [&](int64_t index, int64_t count) {
        double x[block_size], g[block_size];
        detail::simd_payoffs(p, 42, index * block_size, count, x, g);
        Totals t;
        for (int i = 0; i < count; ++i) {
            t.x += x[i];
            t.xx += x[i] * x[i];
            t.g += g[i];
            t.gg += g[i] * g[i];
        }
        return t;
    });
    auto check = [](double sum, double squares, double price) {
        const double mean = sum / n;
        const double se = std::sqrt((squares - sum * mean) / (n - 1) / n);
        CAPTURE(mean, se, price);
        CHECK(std::abs(mean - price) <= 1.96 * se);
    };
    check(totals.x, totals.xx, 5.78182);
    check(totals.g, totals.gg, geometric_call());
}

TEST_CASE("SIMD control agrees with the reference and covers the integration price") {
    detail::check_simd();
    const auto result = simulate_control_variate_simd({}, 32768, 42, 8).result;
    REQUIRE(result.standard_error > 0);
    CHECK(result.half_width == 1.96 * result.standard_error);
    CHECK(std::abs(result.price - 5.78182) <= result.half_width);
    const Option option{.strike = 90, .dates = 4};
    constexpr double truth = 13.581455147159641; // integration.arithmetic_call, 8192 intervals
    constexpr int seeds = 200;
    int covered = 0;
    for (int seed = 0; seed < seeds; ++seed) {
        const auto sample = simulate_control_variate_simd(
            option, 16 * block_size + 7, seed, 4, Payoff::Arithmetic, 16 * block_size);
        if (std::abs(sample.result.price - truth) <= sample.result.half_width)
            ++covered;
    }
    CAPTURE(covered);
    CHECK(std::abs(double(covered) / seeds - 0.95) <= 3 * std::sqrt(0.95 * 0.05 / seeds));
}

TEST_CASE("SIMD handles deterministic options, one date, low strikes and sparse pilots") {
    detail::check_simd();
    for (auto option : {Option{.sigma = 0, .dates = 4}, Option{.strike = 91, .maturity = 0}}) {
        const auto call = simulate_control_variate_simd(option, 2051, 1, 8);
        CHECK(call.b == 0);
        CHECK(call.result == simulate(option, 2051, 1));
    }
    const auto one = simulate_control_variate_simd({.dates = 1}, 2049, 7, 8);
    CHECK(one.b == 1);
    CHECK(std::abs(one.result.price - european_call()) < 1e-12);
    CHECK(one.result.standard_error < 1e-12);
    const auto sparse = simulate_control_variate_simd(
        {.strike = 130, .dates = 3}, 2048, 42, 4, Payoff::Arithmetic, 101);
    CHECK(sparse.b == 0);
    CHECK(sparse.result.price > 0);
    const Option low{.strike = 1e-6, .dates = 4};
    const auto call = simulate_control_variate_simd(low, 2048, 42, 4, Payoff::Arithmetic, 30);
    CHECK(call.b > 0);
    double mean = 0;
    for (int i = 1; i <= 4; ++i)
        mean += low.spot * std::exp(0.0125 * i) / 4;
    CHECK(std::abs(call.result.price - low.discount() * (mean - low.strike)) <= call.result.half_width);
}

TEST_CASE("SIMD warns once for raw zeros even with a nonzero correction") {
    detail::check_simd();
    for (double strike : {1e6, 120.0}) {
        std::ostringstream warnings;
        const auto call = [&] {
            struct Restore {
                std::streambuf* original;
                ~Restore() { std::cerr.rdbuf(original); }
            } restore{std::cerr.rdbuf(warnings.rdbuf())};
            return simulate_control_variate_simd({.strike = strike, .dates = 4},
                                                 strike == 120 ? 2 : 4097, 7, 8);
        }();
        CHECK(warnings.str() == "Warning: All payoffs are zero. The error estimate is unreliable.\n");
        CHECK((call.b > 0) == (strike == 120));
        CHECK(call.result.price == call.b * geometric_call({.strike = strike, .dates = 4}));
        CHECK(std::isnan(call.result.standard_error));
        CHECK(std::isnan(call.result.half_width));
    }
}
