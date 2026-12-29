#pragma once

#include <cstdint>
#include <functional>

namespace pricer {

struct Option {
    double spot = 100.0;
    double strike = 100.0;
    double rate = 0.05;
    double sigma = 0.2;
    double maturity = 1.0;
    std::int64_t dates = 252;

    void validate() const;
    double discount() const;
};

enum class Payoff { European, Geometric, Arithmetic };

struct Result {
    double price;
    double standard_error;
    double half_width;
    std::int64_t paths;

    bool operator==(const Result&) const = default;
};

inline constexpr std::int64_t default_pilot_paths = 4096;

struct ControlVariateResult {
    Result result;
    std::int64_t pilot_paths;
    double b;

    bool operator==(const ControlVariateResult&) const = default;
};

struct SimulationStopped {};

// Both callbacks run on the caller, never on a background worker.
struct SimulationHooks {
    std::function<void(const char*)> warning;
    std::function<bool()> stop_requested;

    void check_stop() const {
        if (stop_requested && stop_requested())
            throw SimulationStopped{};
    }
};

double european_call(const Option& option = {});
double geometric_call(const Option& option = {});

Result simulate(const Option& option, std::int64_t paths, std::int64_t seed,
                Payoff payoff = Payoff::Arithmetic, const SimulationHooks& hooks = {});

ControlVariateResult simulate_control_variate(
    const Option& option, std::int64_t paths, std::int64_t seed,
    Payoff payoff = Payoff::Arithmetic, std::int64_t pilot_paths = default_pilot_paths,
    const SimulationHooks& hooks = {});

ControlVariateResult simulate_control_variate_threaded(
    const Option& option, std::int64_t paths, std::int64_t seed, std::int64_t threads,
    Payoff payoff = Payoff::Arithmetic, std::int64_t pilot_paths = default_pilot_paths,
    const SimulationHooks& hooks = {});

ControlVariateResult simulate_control_variate_simd(
    const Option& option, std::int64_t paths, std::int64_t seed, std::int64_t threads,
    Payoff payoff = Payoff::Arithmetic, std::int64_t pilot_paths = default_pilot_paths,
    const SimulationHooks& hooks = {});

} // namespace pricer
