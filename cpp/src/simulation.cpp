#include "pricer.hpp"
#include "blocks.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace pricer {

namespace {

void validate_run(const Option& option, std::int64_t paths, std::int64_t seed) {
    option.validate();
    if (paths < 2)
        throw std::invalid_argument("paths must be at least 2");
    if (seed < 0)
        throw std::invalid_argument("seed must be nonnegative");
}

Result summarize(double mean, double squared_deviations, std::int64_t paths, bool all_zero,
                 const SimulationHooks& hooks) {
    if (all_zero) {
        constexpr auto message = "All payoffs are zero. The error estimate is unreliable.";
        if (hooks.warning)
            hooks.warning(message);
        else
            std::cerr << "Warning: " << message << '\n';
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {mean, nan, nan, paths};
    }
    const double standard_error = std::sqrt(squared_deviations / (paths - 1) / paths);
    return {mean, standard_error, 1.96 * standard_error, paths};
}

} // namespace

Result simulate(const Option& option, std::int64_t paths, std::int64_t seed, Payoff payoff,
                const SimulationHooks& hooks) {
    validate_run(option, paths, seed);
    if (payoff != Payoff::European && payoff != Payoff::Geometric && payoff != Payoff::Arithmetic)
        throw std::invalid_argument("payoff must be european, geometric or arithmetic");

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double dt = option.maturity / option.dates;
    const double drift = (option.rate - option.sigma * option.sigma / 2) * dt;
    const double diffusion = option.sigma * std::sqrt(dt);
    const double discount = option.discount();
    double mean = 0.0;
    double squared_deviations = 0.0;

    for (std::int64_t i = 0; i < paths; ++i) {
        // Keep this a plain test. Wrapping the path in a callback slowed the date loop.
        if (i % detail::block_size == 0)
            hooks.check_stop();
        const auto count = i + 1;
        // 1. Start a new path
        double log_return = 0.0;
        double total = 0.0;

        // 2. Visit each averaging date
        for (std::int64_t date = 0; date < option.dates; ++date) {
            log_return += drift + diffusion * normal(rng);
            if (payoff == Payoff::Arithmetic)
                total += option.spot * std::exp(log_return);
            else if (payoff == Payoff::Geometric)
                total += log_return;
        }

        // 3. Pick the price to use
        double final_value;
        if (payoff == Payoff::Arithmetic)
            final_value = total / option.dates;
        else if (payoff == Payoff::Geometric)
            final_value = option.spot * std::exp(total / option.dates);
        else
            final_value = option.spot * std::exp(log_return);

        // 4. Work out the payoff in today's money
        const double value = std::max(final_value - option.strike, 0.0) * discount;

        // 5. Update the running mean and spread
        const double change = value - mean;
        mean += change / count;
        squared_deviations += change * (value - mean);
    }

    return summarize(mean, squared_deviations, paths, mean == 0, hooks);
}

namespace {

constexpr std::int64_t min_positive = 30;

struct Payoffs {
    double arithmetic;
    double geometric;
};

class AsianPaths {
    const Option& option;
    std::mt19937_64 rng;
    std::normal_distribution<double> normal{0.0, 1.0};
    const double dt = option.maturity / option.dates;
    const double drift = (option.rate - option.sigma * option.sigma / 2) * dt;
    const double diffusion = option.sigma * std::sqrt(dt);
    const double discount = option.discount();

public:
    AsianPaths(const Option& option, std::uint64_t seed) : option(option), rng(seed) {}

    AsianPaths(const Option& option, detail::BlockSeed seed) : option(option), rng(seed) {}

    Payoffs next() {
        double log_return = 0.0;
        double total = 0.0;
        double log_total = 0.0;
        for (std::int64_t date = 0; date < option.dates; ++date) {
            log_return += drift + diffusion * normal(rng);
            total += option.spot * std::exp(log_return);
            log_total += log_return;
        }
        const double arithmetic = total / option.dates;
        const double geometric = option.spot * std::exp(log_total / option.dates);
        return {std::max(arithmetic - option.strike, 0.0) * discount,
                std::max(geometric - option.strike, 0.0) * discount};
    }
};

double estimate_b(const Option& option, std::int64_t pilot_paths, std::int64_t seed,
                  const SimulationHooks& hooks) {
    // All valid main seeds have bit 63 clear. The pilot also has its own normal cache.
    constexpr std::uint64_t pilot_bit = std::uint64_t{1} << 63;
    AsianPaths pilot(option, pilot_bit | static_cast<std::uint64_t>(seed));
    std::int64_t positive = 0;
    double mean_x = 0.0, mean_g = 0.0;
    double cross_deviations = 0.0, squared_deviations = 0.0;
    for (std::int64_t i = 0; i < pilot_paths; ++i) {
        if (i % detail::block_size == 0)
            hooks.check_stop();
        const auto [x, g] = pilot.next();
        if (g > 0)
            ++positive;

        // Welford updates. The sample covariance and variance share a divisor.
        const double dx = x - mean_x;
        const double dg = g - mean_g;
        mean_x += dx / (i + 1);
        mean_g += dg / (i + 1);
        cross_deviations += dx * (g - mean_g);
        squared_deviations += dg * (g - mean_g);
    }
    if (positive < min_positive || squared_deviations == 0.0)
        return 0.0;
    return cross_deviations / squared_deviations;
}

} // namespace

ControlVariateResult simulate_control_variate(const Option& option, std::int64_t paths,
                                             std::int64_t seed, Payoff payoff,
                                             std::int64_t pilot_paths, const SimulationHooks& hooks) {
    validate_run(option, paths, seed);
    if (payoff != Payoff::Arithmetic)
        throw std::invalid_argument("control variate requires the arithmetic payoff");
    if (pilot_paths < min_positive)
        throw std::invalid_argument("pilot paths must be at least 30");

    const double b = estimate_b(option, pilot_paths, seed, hooks);
    const double exact = geometric_call(option);
    AsianPaths main_run(option, seed);
    bool all_zero = true;
    double mean = 0.0;
    double squared_deviations = 0.0;
    for (std::int64_t i = 0; i < paths; ++i) {
        if (i % detail::block_size == 0)
            hooks.check_stop();
        const auto [x, g] = main_run.next();
        if (x != 0.0)
            all_zero = false;
        const double y = x - b * (g - exact);
        const double change = y - mean;
        mean += change / (i + 1);
        squared_deviations += change * (y - mean);
    }
    return {summarize(mean, squared_deviations, paths, all_zero, hooks), pilot_paths, b};
}

namespace {

struct PilotStats {
    std::int64_t count = 0, positive = 0;
    double mean_x = 0.0, mean_g = 0.0;
    double cross = 0.0, squares = 0.0;

    void add(Payoffs p) {
        ++count;
        if (p.geometric > 0)
            ++positive;
        const double dx = p.arithmetic - mean_x;
        const double dg = p.geometric - mean_g;
        mean_x += dx / count;
        mean_g += dg / count;
        cross += dx * (p.geometric - mean_g);
        squares += dg * (p.geometric - mean_g);
    }

    void merge(const PilotStats& other) {
        // Parallel Welford: add both within-block and between-block deviations.
        const double weight = double(other.count) / (count + other.count);
        const double dx = other.mean_x - mean_x;
        const double dg = other.mean_g - mean_g;
        cross += other.cross + dx * dg * count * weight;
        squares += other.squares + dg * dg * count * weight;
        mean_x += dx * weight;
        mean_g += dg * weight;
        count += other.count;
        positive += other.positive;
    }
};

struct MainStats {
    std::int64_t count = 0;
    bool all_zero = true;
    double mean = 0.0, squares = 0.0;

    void add(Payoffs p, double b, double exact) {
        if (p.arithmetic != 0.0)
            all_zero = false;
        const double y = p.arithmetic - b * (p.geometric - exact);
        const double change = y - mean;
        ++count;
        mean += change / count;
        squares += change * (y - mean);
    }

    void merge(const MainStats& other) {
        const double weight = double(other.count) / (count + other.count);
        const double change = other.mean - mean;
        squares += other.squares + change * change * count * weight;
        mean += change * weight;
        count += other.count;
        all_zero = all_zero && other.all_zero;
    }
};

void validate_threaded(const Option& option, std::int64_t paths, std::int64_t seed,
                       std::int64_t threads, Payoff payoff, std::int64_t pilot_paths) {
    validate_run(option, paths, seed);
    if (threads < 1)
        throw std::invalid_argument("threads must be positive");
    if (payoff != Payoff::Arithmetic)
        throw std::invalid_argument("control variate requires the arithmetic payoff");
    if (pilot_paths < min_positive)
        throw std::invalid_argument("pilot paths must be at least 30");
}

template<class Generate>
ControlVariateResult run_control(const Option& option, std::int64_t paths, std::int64_t threads,
                                  std::int64_t pilot_paths, const SimulationHooks& hooks,
                                  Generate generate) {
    const auto pilot = detail::run_blocks<PilotStats>(pilot_paths, threads,
        [&](std::int64_t index, std::int64_t count) {
            PilotStats stats;
            generate(detail::Phase::Pilot, index, count, [&](Payoffs p) { stats.add(p); });
            return stats;
        }, hooks);
    const double b = pilot.positive < min_positive || pilot.squares == 0.0
        ? 0.0 : pilot.cross / pilot.squares;
    const double exact = geometric_call(option);
    const auto main = detail::run_blocks<MainStats>(paths, threads,
        [&](std::int64_t index, std::int64_t count) {
            MainStats stats;
            generate(detail::Phase::Main, index, count, [&](Payoffs p) { stats.add(p, b, exact); });
            return stats;
        }, hooks);
    return {summarize(main.mean, main.squares, main.count, main.all_zero, hooks), pilot_paths, b};
}

} // namespace

ControlVariateResult simulate_control_variate_threaded(
    const Option& option, std::int64_t paths, std::int64_t seed, std::int64_t threads,
    Payoff payoff, std::int64_t pilot_paths, const SimulationHooks& hooks) {
    validate_threaded(option, paths, seed, threads, payoff, pilot_paths);
    return run_control(option, paths, threads, pilot_paths, hooks,
        [&](detail::Phase phase, std::int64_t index, std::int64_t count, auto add) {
            AsianPaths block(option, detail::BlockSeed(seed, phase, index));
            for (std::int64_t i = 0; i < count; ++i)
                add(block.next());
        });
}

void detail::require_simd(bool avx2, bool fma) {
    if (!avx2 || !fma)
        throw std::runtime_error("SIMD requires CPU support for both AVX2 and FMA");
}

void detail::check_simd() {
    require_simd(__builtin_cpu_supports("avx2"), __builtin_cpu_supports("fma"));
}

detail::PathInputs detail::path_inputs(const Option& option) {
    const double dt = option.maturity / option.dates;
    return {option.spot, option.strike, (option.rate - option.sigma * option.sigma / 2) * dt,
            option.sigma * std::sqrt(dt), option.discount(), option.dates};
}

ControlVariateResult simulate_control_variate_simd(
    const Option& option, std::int64_t paths, std::int64_t seed, std::int64_t threads,
    Payoff payoff, std::int64_t pilot_paths, const SimulationHooks& hooks) {
    validate_threaded(option, paths, seed, threads, payoff, pilot_paths);
    detail::check_simd();
    // Keep deterministic prices bit-identical to the scalar exp and summation.
    if (option.sigma == 0 || option.maturity == 0)
        return simulate_control_variate_threaded(option, paths, seed, threads, payoff, pilot_paths, hooks);

    const auto inputs = detail::path_inputs(option);
    return run_control(option, paths, threads, pilot_paths, hooks,
        [&](detail::Phase phase, std::int64_t index, std::int64_t count, auto add) {
            double x[detail::block_size], g[detail::block_size];
            const auto first = static_cast<std::uint64_t>(index * detail::block_size);
            const auto pilot_bit = phase == detail::Phase::Pilot ? std::uint64_t{1} << 63 : 0;
            detail::simd_payoffs(inputs, seed, pilot_bit | first, count, x, g);
            for (std::int64_t i = 0; i < count; ++i)
                add(Payoffs{x[i], g[i]});
        });
}

} // namespace pricer
