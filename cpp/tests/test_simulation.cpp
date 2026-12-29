#include "pricer.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <random>

using namespace pricer;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

TEST_CASE("Simulated prices agree with known prices and both Python estimates") {
    // Python price and 95% half-width from the default option, seed 42.
    // reference.plain used 4096 paths and reference.vectorised used 32768.
    struct Comparison {
        Payoff payoff;
        double expected;
        double python_price;
        double python_half_width;
        double numpy_price;
        double numpy_half_width;
    };
    const Comparison cases[] = {
        {Payoff::European, european_call(), 10.407869515801528, 0.46190102759681806,
         10.494388773973915, 0.16066316350219925},
        {Payoff::Geometric, geometric_call(), 5.437061789186185, 0.23861284265823113,
         5.58098590010501, 0.08390556808919002},
        {Payoff::Arithmetic, 5.78182, 5.648993218902773, 0.24743447264667792,
         5.7988309202571635, 0.08693782217645483},
    };
    for (const auto& test : cases) {
        CAPTURE(test.payoff);
        const auto result = simulate({}, 32768, 42, test.payoff);
        REQUIRE(result.paths == 32768);
        REQUIRE(result.standard_error > 0);
        REQUIRE(std::isfinite(result.half_width));
        CHECK_THAT(result.half_width, WithinAbs(1.96 * result.standard_error, 1e-12));
        CHECK_THAT(result.price, WithinAbs(test.expected, result.half_width));
        CHECK_THAT(result.price, WithinAbs(test.python_price,
                   std::hypot(result.half_width, test.python_half_width)));
        CHECK_THAT(result.price, WithinAbs(test.numpy_price,
                   std::hypot(result.half_width, test.numpy_half_width)));
    }
}

TEST_CASE("95% intervals cover the exact price across fixed seeds") {
    const Option option{.strike = 90, .dates = 4};
    constexpr int seeds = 200;
    for (auto payoff : {Payoff::European, Payoff::Geometric}) {
        CAPTURE(payoff);
        const double truth = payoff == Payoff::European ? european_call(option) : geometric_call(option);
        int covered = 0;
        for (int seed = 0; seed < seeds; ++seed) {
            const auto result = simulate(option, 512, seed, payoff);
            if (std::abs(result.price - truth) <= result.half_width)
                ++covered;
        }
        const double tolerance = 3 * std::sqrt(0.95 * 0.05 / seeds);
        CHECK_THAT(static_cast<double>(covered) / seeds, WithinAbs(0.95, tolerance));
    }
}

TEST_CASE("The seed repeats a run and one date gives identical payoffs") {
    const Option option{.dates = 12};
    CHECK(simulate(option, 100, 17) == simulate(option, 100, 17));
    const Option one_date{.dates = 1};
    const auto european = simulate(one_date, 1000, 7, Payoff::European);
    CHECK(simulate(one_date, 1000, 7, Payoff::Arithmetic) == european);
    CHECK(simulate(one_date, 1000, 7, Payoff::Geometric) == european);
}

TEST_CASE("The standard error uses sample variance") {
    // Set the strike halfway between two closing prices by replaying the same seed.
    // For payoffs zero and x, the mean and the sample standard error both equal x/2.
    Option option{.strike = 1e-6, .rate = 0, .dates = 1};
    option.strike += simulate(option, 2, 11).price;
    const auto result = simulate(option, 2, 11);
    REQUIRE(result.price > 0);
    CHECK_THAT(result.standard_error, WithinAbs(result.price, 1e-12));
    CHECK_THAT(result.half_width, WithinAbs(1.96 * result.price, 1e-12));
}

TEST_CASE("Deterministic prices exclude the starting price") {
    const Option option{.sigma = 0, .maturity = 2, .dates = 2};
    const double average = 100 * (std::exp(0.05) + std::exp(0.10)) / 2;
    for (auto payoff : {Payoff::European, Payoff::Geometric, Payoff::Arithmetic}) {
        const auto result = simulate(option, 121, 1, payoff);
        double expected = option.discount() * (average - option.strike);
        if (payoff == Payoff::European) expected = european_call(option);
        if (payoff == Payoff::Geometric) expected = geometric_call(option);
        CHECK_THAT(result.price, WithinAbs(expected, 1e-12));
        CHECK(result.standard_error == 0);
        CHECK(result.half_width == 0);
        CHECK(simulate({.strike = 91, .maturity = 0}, 10, 1, payoff).price == 9);
    }
}

TEST_CASE("Extreme strikes and unreliable uncertainty for all-zero payoffs") {
    const Option low{.strike = 1e-6, .dates = 4};
    const double mean = 100 * (std::exp(0.0125) + std::exp(0.025)
                               + std::exp(0.0375) + std::exp(0.05)) / 4;
    const auto result = simulate(low, 2048, 42);
    CHECK_THAT(result.price, WithinAbs(low.discount() * (mean - low.strike), result.half_width));

    const auto zero = simulate({.strike = 1e6}, 100, 42);
    CHECK(zero.price == 0);
    CHECK(std::isnan(zero.standard_error));
    CHECK(std::isnan(zero.half_width));
}

TEST_CASE("Control variate covers the benchmark with a much narrower interval") {
    const auto plain = simulate({}, 32768, 42);
    const auto control = simulate_control_variate({}, 32768, 42);
    const auto& result = control.result;
    CHECK(result.paths == plain.paths);
    CHECK(control.pilot_paths == 4096);
    REQUIRE(result.standard_error > 0);
    CHECK_THAT(result.half_width, WithinAbs(1.96 * result.standard_error, 1e-12));
    CHECK_THAT(result.price, WithinAbs(5.78182, result.half_width));
    CHECK(20 * result.half_width <= plain.half_width);
}

TEST_CASE("Control variate intervals cover the integration price across fixed seeds") {
    const Option option{.strike = 90, .dates = 4};
    // integration.arithmetic_call(Option(strike=90, dates=4), intervals=8192)
    // agreed with 4096 intervals to ten decimal places.
    constexpr double truth = 13.581455147159641;
    constexpr int seeds = 200;
    int covered = 0;
    for (int seed = 0; seed < seeds; ++seed) {
        const auto control = simulate_control_variate(option, 2048, seed, Payoff::Arithmetic, 512);
        if (std::abs(control.result.price - truth) <= control.result.half_width)
            ++covered;
    }
    const double tolerance = 3 * std::sqrt(0.95 * 0.05 / seeds);
    CHECK_THAT(static_cast<double>(covered) / seeds, WithinAbs(0.95, tolerance));
}

TEST_CASE("Control variate repeats exactly and uses the plain main paths") {
    const Option option{.dates = 3};
    // An odd number of pilot draws can leave a cached normal in the distribution.
    const auto control = simulate_control_variate(option, 1000, 17, Payoff::Arithmetic, 501);
    CHECK(control == simulate_control_variate(option, 1000, 17, Payoff::Arithmetic, 501));
    CHECK(control.pilot_paths == 501);
    REQUIRE(control.b > 0);
    const double x = simulate(option, 1000, 17).price;
    const double g = simulate(option, 1000, 17, Payoff::Geometric).price;
    CHECK_THAT(control.result.price, WithinAbs(x - control.b * (g - geometric_call(option)), 1e-12));
}

TEST_CASE("The coefficient comes from the separate pilot seed") {
    // Two one-year steps with zero log drift. Check the online estimate against
    // a two-pass calculation. The common discount cancels in the ratio.
    const Option option{.strike = 1, .rate = 0.125, .sigma = 0.5, .maturity = 2, .dates = 2};
    constexpr int paths = 30;
    std::mt19937_64 rng((std::uint64_t{1} << 63) | 17);
    std::normal_distribution<double> normal;
    std::array<double, paths> x, g;
    double mean_x = 0, mean_g = 0;
    for (int i = 0; i < paths; ++i) {
        const double first = option.spot * std::exp(option.sigma * normal(rng));
        const double second = first * std::exp(option.sigma * normal(rng));
        x[i] = (first + second) / 2 - option.strike;
        g[i] = std::sqrt(first * second) - option.strike;
        REQUIRE(g[i] > 0);
        mean_x += x[i] / paths;
        mean_g += g[i] / paths;
    }
    double cross = 0, squares = 0;
    for (int i = 0; i < paths; ++i) {
        cross += (x[i] - mean_x) * (g[i] - mean_g);
        squares += (g[i] - mean_g) * (g[i] - mean_g);
    }
    const auto control = simulate_control_variate(option, 100, 17, Payoff::Arithmetic, paths);
    CHECK_THAT(control.b, WithinAbs(cross / squares, 1e-12));
}

TEST_CASE("Sparse geometric payoffs disable the control and reproduce plain results exactly") {
    // With libstdc++ only 2 of these 101 pilot paths have a positive geometric payoff.
    const Option option{.strike = 130, .dates = 3};
    const auto control = simulate_control_variate(option, 2048, 42, Payoff::Arithmetic, 101);
    CHECK(control.b == 0);
    CHECK(control.result == simulate(option, 2048, 42));
}

TEST_CASE("All-zero raw arithmetic payoffs warn even when the correction is positive") {
    const Option option{.strike = 120, .dates = 4};
    REQUIRE(simulate(option, 2, 7).price == 0);
    const auto control = simulate_control_variate(option, 2, 7);
    REQUIRE(control.b > 0);
    CHECK(control.result.price == control.b * geometric_call(option));
    CHECK(control.result.price > 0);
    CHECK(std::isnan(control.result.standard_error));
    CHECK(std::isnan(control.result.half_width));
}

TEST_CASE("A constant positive geometric payoff gives zero pilot variance") {
    for (auto option : {Option{.sigma = 0, .dates = 4}, Option{.strike = 91, .maturity = 0}}) {
        const auto control = simulate_control_variate(option, 100, 1);
        CHECK(control.b == 0);
        CHECK(control.result == simulate(option, 100, 1));
        CHECK(control.result.standard_error == 0);
        CHECK(control.result.half_width == 0);
    }
}

TEST_CASE("Control variate handles extreme strikes and one date") {
    const Option low{.strike = 1e-6, .dates = 4};
    const double mean = 100 * (std::exp(0.0125) + std::exp(0.025)
                               + std::exp(0.0375) + std::exp(0.05)) / 4;
    const auto control = simulate_control_variate(low, 2048, 42, Payoff::Arithmetic, 30);
    CHECK(control.b > 0);
    CHECK_THAT(control.result.price, WithinAbs(low.discount() * (mean - low.strike),
                                               control.result.half_width));

    const auto high = simulate_control_variate({.strike = 1e6, .dates = 4}, 100, 42);
    CHECK(high.b == 0);
    CHECK(high.result.price == 0);
    CHECK(std::isnan(high.result.standard_error));
    CHECK(std::isnan(high.result.half_width));

    const Option one_date{.dates = 1};
    const auto twin = simulate_control_variate(one_date, 1000, 7);
    CHECK(twin.b == 1);
    CHECK_THAT(twin.result.price, WithinAbs(european_call(one_date), 1e-12));
    CHECK_THAT(twin.result.standard_error, WithinAbs(0, 1e-12));
    CHECK_THAT(twin.result.half_width, WithinAbs(0, 1e-12));
}

TEST_CASE("Control variate rejects invalid inputs before simulation") {
    for (auto payoff : {Payoff::Geometric, Payoff::European, static_cast<Payoff>(99)})
        CHECK_THROWS_WITH(simulate_control_variate({}, 10, 1, payoff), ContainsSubstring("arithmetic"));
    for (int pilot : {-1, 0, 1, 29})
        CHECK_THROWS_WITH(simulate_control_variate({}, 10, 1, Payoff::Arithmetic, pilot),
                          ContainsSubstring("pilot paths must be at least 30"));
    CHECK_THROWS_WITH(simulate_control_variate({}, 1, 1), ContainsSubstring("paths"));
    CHECK_THROWS_WITH(simulate_control_variate({}, 10, -1), ContainsSubstring("seed"));
    CHECK_THROWS_WITH(simulate_control_variate({.dates = 0}, 10, 1), ContainsSubstring("dates"));
}
