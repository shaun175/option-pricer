#include "pricer.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>

using namespace pricer;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;

TEST_CASE("Default prices match Black-Scholes and the Python geometric formula") {
    CHECK_THAT(european_call(), WithinAbs(10.4505835721856, 1e-11));
    CHECK_THAT(geometric_call(), WithinAbs(5.56550883134935, 1e-11));
}

TEST_CASE("Two closing dates and a negative rate") {
    const Option option{.spot = 110, .strike = 98, .rate = -0.03,
                        .sigma = 0.31, .maturity = 0.7, .dates = 2};
    // Independent two-date calculation in tests/test_formulas.py.
    CHECK_THAT(geometric_call(option), WithinAbs(14.511128389369413, 1e-11));
}

TEST_CASE("One closing date gives the European call") {
    const Option option{.dates = 1};
    CHECK_THAT(geometric_call(option), WithinAbs(european_call(option), 1e-12));
}

TEST_CASE("Zero volatility gives deterministic prices") {
    const Option option{.sigma = 0, .dates = 4};
    const double discount = std::exp(-0.05);
    const double geometric = 100 * std::exp(0.05 * (1 + 2 + 3 + 4) / 16);
    CHECK_THAT(european_call(option), WithinAbs(100 - 100 * discount, 1e-12));
    CHECK_THAT(geometric_call(option), WithinAbs((geometric - 100) * discount, 1e-12));
}

TEST_CASE("Extreme strikes and immediate expiry") {
    for (auto price : {european_call, geometric_call}) {
        CHECK(price({.strike = 1e6}) == 0);
        CHECK_THAT(price({.strike = 1e-6, .rate = 0, .dates = 1}), WithinAbs(100 - 1e-6, 1e-12));
        CHECK(price({.strike = 91, .maturity = 0}) == 9);
        CHECK(price({.strike = 110, .maturity = 0}) == 0);
    }
}

TEST_CASE("Invalid option inputs are rejected before pricing") {
    const auto check_invalid = [](const Option& option, const char* field) {
        CHECK_THROWS_WITH(european_call(option), ContainsSubstring(field));
        CHECK_THROWS_WITH(geometric_call(option), ContainsSubstring(field));
        CHECK_THROWS_WITH(simulate(option, 10, 1), ContainsSubstring(field));
    };
    check_invalid({.spot = 0}, "spot");
    check_invalid({.strike = -1}, "strike");
    check_invalid({.sigma = -0.01}, "sigma");
    check_invalid({.maturity = -1}, "maturity");
    check_invalid({.dates = 0}, "dates");
    for (double value : {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        check_invalid({.spot = value}, "spot");
        check_invalid({.strike = value}, "strike");
        check_invalid({.rate = value}, "rate");
        check_invalid({.sigma = value}, "sigma");
        check_invalid({.maturity = value}, "maturity");
    }
}

TEST_CASE("Invalid simulation inputs are rejected before the loop") {
    CHECK_THROWS_WITH(simulate({}, 1, 1), ContainsSubstring("paths"));
    CHECK_THROWS_WITH(simulate({}, 10, -1), ContainsSubstring("seed"));
    CHECK_THROWS_WITH(simulate({}, 10, 1, static_cast<Payoff>(99)), ContainsSubstring("payoff"));
}
