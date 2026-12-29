#include "pricer.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

template<typename T>
void read_number(std::string_view name, std::string_view text, T& value) {
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("Invalid value for " + std::string(name));
}

pricer::Payoff read_payoff(std::string_view text) {
    if (text == "european") return pricer::Payoff::European;
    if (text == "geometric") return pricer::Payoff::Geometric;
    if (text == "arithmetic") return pricer::Payoff::Arithmetic;
    throw std::invalid_argument("payoff must be european, geometric or arithmetic");
}

} // namespace

int main(int argc, char* argv[]) {
    pricer::Option option;
    auto payoff = pricer::Payoff::Arithmetic;
    std::int64_t paths = 100000;
    std::int64_t seed = 42;
    std::string_view method = "plain";
    std::int64_t pilot_paths = pricer::default_pilot_paths;
    bool pilot_specified = false;
    std::int64_t threads = 0;
    bool threads_specified = false;
    int precision = 12;

    try {
        for (int i = 1; i < argc; i += 2) {
            const std::string_view name = argv[i];
            if (name == "--help") {
                std::cout << "Usage: option_pricer [--paths N] [--seed N] "
                             "[--payoff arithmetic|geometric|european]\n"
                             "       [--method plain|control|threaded|simd] [--pilot-paths N] [--threads N]\n"
                             "       [--spot S] [--strike K] [--rate R] [--sigma V] "
                             "[--maturity T] [--dates M] [--precision N]\n"
                             "Precision: 1 to 17 significant digits (default 12).\n"
                             "Default method: plain. Threaded and SIMD require --threads N (N >= 1).\n"
                             "All control methods require arithmetic and at least "
                             "30 pilot paths (default " << pricer::default_pilot_paths << ").\n";
                return 0;
            }
            if (i + 1 == argc)
                throw std::invalid_argument("Missing value for " + std::string(name));
            const std::string_view value = argv[i + 1];
            if (name == "--paths") read_number(name, value, paths);
            else if (name == "--precision") {
                read_number(name, value, precision);
                if (precision < 1 || precision > std::numeric_limits<double>::max_digits10)
                    throw std::invalid_argument("precision must be between 1 and 17");
            }
            else if (name == "--seed") read_number(name, value, seed);
            else if (name == "--method") method = value;
            else if (name == "--threads") {
                read_number(name, value, threads);
                threads_specified = true;
            }
            else if (name == "--pilot-paths") {
                read_number(name, value, pilot_paths);
                pilot_specified = true;
            }
            else if (name == "--payoff") payoff = read_payoff(value);
            else if (name == "--spot") read_number(name, value, option.spot);
            else if (name == "--strike") read_number(name, value, option.strike);
            else if (name == "--rate") read_number(name, value, option.rate);
            else if (name == "--sigma") read_number(name, value, option.sigma);
            else if (name == "--maturity") read_number(name, value, option.maturity);
            else if (name == "--dates") read_number(name, value, option.dates);
            else throw std::invalid_argument("Unknown option " + std::string(name));
        }

        const bool parallel = method == "threaded" || method == "simd";
        if (method != "plain" && method != "control" && !parallel)
            throw std::invalid_argument("method must be plain, control, threaded or simd");
        if (method == "plain" && pilot_specified)
            throw std::invalid_argument("--pilot-paths requires --method control, threaded or simd");
        if (parallel && !threads_specified)
            throw std::invalid_argument("--method " + std::string(method) + " requires --threads");
        if (!parallel && threads_specified)
            throw std::invalid_argument("--threads requires --method threaded or simd");

        pricer::Result result;
        double b = 0.0;
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        if (method != "plain") {
            const auto simulate_parallel = method == "simd" ? pricer::simulate_control_variate_simd
                                                            : pricer::simulate_control_variate_threaded;
            const auto control = parallel
                ? simulate_parallel(option, paths, seed, threads, payoff, pilot_paths, {})
                : pricer::simulate_control_variate(option, paths, seed, payoff, pilot_paths);
            result = control.result;
            b = control.b;
        } else {
            result = pricer::simulate(option, paths, seed, payoff);
        }
        const std::chrono::duration<double> elapsed = Clock::now() - start;

        std::cout << std::setprecision(precision) << "Price: " << result.price << '\n';
        if (std::isnan(result.half_width)) {
            std::cout << "Standard error: unreliable\n95% range: unreliable\n";
        } else {
            std::cout << "Standard error: " << result.standard_error << '\n'
                      << "95% range: [" << result.price - result.half_width
                      << ", " << result.price + result.half_width << "]\n";
        }
        std::cout << "Paths: " << result.paths << '\n';
        if (method != "plain")
            std::cout << "Pilot paths: " << pilot_paths << "\nb: " << b << '\n';
        if (parallel)
            std::cout << "Threads: " << threads << '\n';
        std::cout << "Time (seconds): " << elapsed.count() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
