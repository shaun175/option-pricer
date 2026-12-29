#include "pricer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pricer {

void Option::validate() const {
    if (!std::isfinite(spot) || spot <= 0)
        throw std::invalid_argument("spot must be finite and positive");
    if (!std::isfinite(strike) || strike <= 0)
        throw std::invalid_argument("strike must be finite and positive");
    if (!std::isfinite(rate))
        throw std::invalid_argument("rate must be finite");
    if (!std::isfinite(sigma) || sigma < 0)
        throw std::invalid_argument("sigma must be finite and nonnegative");
    if (!std::isfinite(maturity) || maturity < 0)
        throw std::invalid_argument("maturity must be finite and nonnegative");
    if (dates < 1)
        throw std::invalid_argument("dates must be at least 1");
}

double Option::discount() const {
    return std::exp(-rate * maturity);
}

namespace {

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// Undiscounted call. The variance is for the log of the underlying price.
double lognormal_call(double mean, double strike, double variance) {
    if (variance == 0)
        return std::max(mean - strike, 0.0);

    const double sd = std::sqrt(variance);
    const double d2 = (std::log(mean / strike) - variance / 2) / sd;
    return mean * normal_cdf(d2 + sd) - strike * normal_cdf(d2);
}

} // namespace

double european_call(const Option& option) {
    option.validate();
    const double discount = option.discount();
    const double variance = option.sigma * option.sigma * option.maturity;
    return discount * lognormal_call(option.spot / discount, option.strike, variance);
}

double geometric_call(const Option& option) {
    option.validate();
    const double m = option.dates;
    const double dt = option.maturity / m;
    const double sigma2 = option.sigma * option.sigma;
    const double drift = (option.rate - sigma2 / 2) * dt;
    const double variance = sigma2 * dt * (m + 1) * (2 * m + 1) / (6 * m);
    const double mean = option.spot * std::exp(drift * (m + 1) / 2 + variance / 2);
    return option.discount() * lognormal_call(mean, option.strike, variance);
}

} // namespace pricer
