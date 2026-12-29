#include "pricer.hpp"
#include "../src/blocks.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace pricer;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using detail::block_size;

TEST_CASE("Different user seeds, phases and block numbers produce different streams") {
    std::set<std::array<std::uint64_t, 8>> streams;
    constexpr std::int64_t high = std::int64_t{1} << 32;
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    const std::int64_t seeds[] = {0, 1, high, high + 1, maximum};
    const std::int64_t blocks[] = {0, 1, high, high + 1, maximum / block_size};
    for (auto seed : seeds) {
        for (auto phase : {detail::Phase::Main, detail::Phase::Pilot}) {
            for (auto index : blocks) {
                detail::BlockSeed key(seed, phase, index);
                std::mt19937_64 rng(key);
                std::array<std::uint64_t, 8> draws;
                for (auto& draw : draws)
                    draw = rng();
                CHECK(streams.insert(draws).second);
            }
        }
    }
}

TEST_CASE("Every result field repeats bit for bit across thread counts") {
    const Option option{.dates = 3};
    const std::int64_t seeds[] = {0, 17, std::numeric_limits<std::int64_t>::max()};
    const std::int64_t counts[] = {2, block_size, block_size + 1, 8 * block_size, 17 * block_size + 7};
    constexpr auto pilot = 4 * block_size + 1;
    auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    for (auto seed : seeds) {
        for (auto paths : counts) {
            const auto run = [&](int threads) {
                return simulate_control_variate_threaded(option, paths, seed, threads,
                                                         Payoff::Arithmetic, pilot);
            };
            const auto single = run(1);
            REQUIRE(single.b > 0);
            for (int threads : {2, 3, 4, 8, 12}) {
                CAPTURE(seed, paths, threads);
                const auto multi = run(threads);
                CHECK(multi.result.paths == paths);
                CHECK(multi.pilot_paths == pilot);
                CHECK(bits(multi.b) == bits(single.b));
                CHECK(bits(multi.result.price) == bits(single.result.price));
                CHECK(bits(multi.result.standard_error) == bits(single.result.standard_error));
                CHECK(bits(multi.result.half_width) == bits(single.result.half_width));
            }
        }
    }
}

TEST_CASE("Partial blocks agree with a two-pass calculation of both phases") {
    // Two one-year steps with zero log drift, so the geometric average is sqrt(S1 * S2).
    const Option option{.strike = 90, .rate = 0.125, .sigma = 0.5, .maturity = 2, .dates = 2};
    constexpr auto paths = 2 * block_size + 17;
    constexpr auto pilot_paths = block_size + 73;
    auto replay = [&](detail::Phase phase, std::int64_t n) {
        std::vector<std::pair<double, double>> values;
        for (std::int64_t i = 0; i < n; i += block_size) {
            detail::BlockSeed key(17, phase, i / block_size);
            std::mt19937_64 rng(key);
            std::normal_distribution<double> normal;
            for (std::int64_t j = 0; j < std::min(block_size, n - i); ++j) {
                const double first = option.spot * std::exp(option.sigma * normal(rng));
                const double second = first * std::exp(option.sigma * normal(rng));
                values.emplace_back(std::max((first + second) / 2 - option.strike, 0.0),
                                    std::max(std::sqrt(first * second) - option.strike, 0.0));
            }
        }
        return values;
    };

    const auto pilot = replay(detail::Phase::Pilot, pilot_paths);
    double mean_x = 0, mean_g = 0;
    for (auto [x, g] : pilot) {
        mean_x += x / pilot_paths;
        mean_g += g / pilot_paths;
    }
    double cross = 0, squares = 0;
    for (auto [x, g] : pilot) {
        cross += (x - mean_x) * (g - mean_g);
        squares += (g - mean_g) * (g - mean_g);
    }
    const double b = cross / squares;
    const auto main = replay(detail::Phase::Main, paths);
    const auto corrected = [&](double x, double g) {
        return option.discount() * (x - b * g) + b * geometric_call(option);
    };
    double mean = 0, deviations = 0;
    for (auto [x, g] : main)
        mean += corrected(x, g) / paths;
    for (auto [x, g] : main) {
        const double delta = corrected(x, g) - mean;
        deviations += delta * delta;
    }
    const auto control = simulate_control_variate_threaded(
        option, paths, 17, 8, Payoff::Arithmetic, pilot_paths);
    CHECK_THAT(control.b, WithinAbs(b, 1e-12));
    CHECK_THAT(control.result.price, WithinAbs(mean, 1e-12));
    CHECK_THAT(control.result.standard_error, WithinAbs(std::sqrt(deviations / (paths - 1) / paths), 1e-12));
}

TEST_CASE("Threaded control agrees with the benchmark and covers the integration price") {
    const auto result = simulate_control_variate_threaded({}, 32768, 42, 8).result;
    REQUIRE(result.standard_error > 0);
    CHECK_THAT(result.half_width, WithinAbs(1.96 * result.standard_error, 1e-12));
    CHECK_THAT(result.price, WithinAbs(5.78182, result.half_width));

    const Option option{.strike = 90, .dates = 4};
    constexpr double truth = 13.581455147159641; // integration.arithmetic_call, 8192 intervals
    constexpr int seeds = 200;
    int covered = 0;
    for (int seed = 0; seed < seeds; ++seed) {
        const auto sample = simulate_control_variate_threaded(
            option, 16 * block_size + 7, seed, 4, Payoff::Arithmetic, 16 * block_size);
        if (std::abs(sample.result.price - truth) <= sample.result.half_width)
            ++covered;
    }
    const double tolerance = 3 * std::sqrt(0.95 * 0.05 / seeds);
    CHECK_THAT(double(covered) / seeds, WithinAbs(0.95, tolerance));
}

TEST_CASE("Threaded control handles deterministic and sparse pilots and one date") {
    for (auto option : {Option{.sigma = 0, .dates = 4}, Option{.strike = 91, .maturity = 0}}) {
        const auto control = simulate_control_variate_threaded(option, 2051, 1, 8);
        CHECK(control.b == 0);
        CHECK(control.result == simulate(option, 2051, 1));
    }
    const auto sparse = simulate_control_variate_threaded(
        {.strike = 130, .dates = 3}, 2048, 42, 4, Payoff::Arithmetic, 101);
    CHECK(sparse.b == 0);
    CHECK(sparse.result.price > 0);

    const Option low{.strike = 1e-6, .dates = 4};
    const auto control = simulate_control_variate_threaded(low, 2048, 42, 4, Payoff::Arithmetic, 30);
    CHECK(control.b > 0);
    const double mean = 100 * (std::exp(0.0125) + std::exp(0.025)
                               + std::exp(0.0375) + std::exp(0.05)) / 4;
    CHECK_THAT(control.result.price, WithinAbs(low.discount() * (mean - low.strike),
                                               control.result.half_width));
    const Option one_date{.dates = 1};
    const auto twin = simulate_control_variate_threaded(one_date, 2049, 7, 8);
    CHECK(twin.b == 1);
    CHECK_THAT(twin.result.price, WithinAbs(european_call(one_date), 1e-12));
    CHECK_THAT(twin.result.standard_error, WithinAbs(0, 1e-12));
}

TEST_CASE("Threaded control warns once based on raw payoffs across the whole run") {
    const Option high{.strike = 1e6, .dates = 4};
    std::ostringstream warnings;
    const auto zero = [&] {
        struct Restore {
            std::streambuf* original;
            ~Restore() { std::cerr.rdbuf(original); }
        } restore{std::cerr.rdbuf(warnings.rdbuf())};
        return simulate_control_variate_threaded(high, 4097, 42, 8);
    }();
    CHECK(warnings.str() == "Warning: All payoffs are zero. The error estimate is unreliable.\n");
    CHECK(zero.b == 0);
    CHECK(zero.result.price == 0);
    CHECK(std::isnan(zero.result.standard_error));
    CHECK(std::isnan(zero.result.half_width));

    const Option option{.strike = 120, .dates = 4};
    const auto corrected = simulate_control_variate_threaded(option, 2, 7, 4);
    REQUIRE(corrected.b > 0);
    CHECK(corrected.result.price == corrected.b * geometric_call(option));
    CHECK(std::isnan(corrected.result.standard_error));
    CHECK(std::isnan(corrected.result.half_width));
}

TEST_CASE("Threaded control rejects invalid inputs") {
    for (int threads : {-1, 0})
        CHECK_THROWS_WITH(simulate_control_variate_threaded({}, 10, 1, threads), ContainsSubstring("threads"));
    for (auto payoff : {Payoff::Geometric, Payoff::European, static_cast<Payoff>(99)})
        CHECK_THROWS_WITH(simulate_control_variate_threaded({}, 10, 1, 2, payoff), ContainsSubstring("arithmetic"));
    CHECK_THROWS_WITH(simulate_control_variate_threaded({}, 10, 1, 2, Payoff::Arithmetic, 29),
                      ContainsSubstring("pilot paths must be at least 30"));
    CHECK_THROWS_WITH(simulate_control_variate_threaded({}, 1, 1, 2), ContainsSubstring("paths"));
    CHECK_THROWS_WITH(simulate_control_variate_threaded({}, 10, -1, 2), ContainsSubstring("seed"));
    CHECK_THROWS_WITH(simulate_control_variate_threaded({.dates = 0}, 10, 1, 2), ContainsSubstring("dates"));
}

TEST_CASE("A worker exception reaches the caller after joining") {
    struct Stats { void merge(const Stats&) {} };
    const auto caller = std::this_thread::get_id();
    std::barrier ready(2);
    auto calculate = [&](std::int64_t, std::int64_t) {
        ready.arrive_and_wait();
        if (std::this_thread::get_id() != caller)
            throw std::runtime_error("failed block");
        return Stats{};
    };
    CHECK_THROWS_WITH(detail::run_blocks<Stats>(2 * block_size, 2, calculate), "failed block");
}

TEST_CASE("Only the caller polls for cancellation, including during the pilot") {
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> wrong_thread{false};
    int checks = 0;
    SimulationHooks hooks;
    hooks.stop_requested = [&] {
        if (std::this_thread::get_id() != caller) {
            wrong_thread = true;
            return false;
        }
        return ++checks == 2;
    };
    const Option option{.dates = 3};
    CHECK_THROWS_AS(simulate(option, 1025, 42, Payoff::Arithmetic, hooks), SimulationStopped);
    checks = 0;
    CHECK_THROWS_AS(simulate_control_variate(option, 2, 42, Payoff::Arithmetic, 4096, hooks),
                    SimulationStopped);
    checks = 0;
    CHECK_THROWS_AS(simulate_control_variate_threaded(option, 2, 42, 3, Payoff::Arithmetic, 4096, hooks),
                    SimulationStopped);
    CHECK_FALSE(wrong_thread.load());
}
