#include "pricer.hpp"
#include "blocks.hpp"
#include "simd.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>

using namespace pricer;

namespace {

constexpr int paths = 16 * detail::block_size;
constexpr int dates = 252;
constexpr int values = paths * dates;
constexpr int rounds = 11;
double checksum = 0;

template<class Old, class New>
void compare(std::string_view name, std::string_view units, int count, Old old_code, New new_code,
             std::span<const double> output = {}) {
    using Clock = std::chrono::steady_clock;
    double old_times[rounds], new_times[rounds];
    auto time = [&](auto& run) {
        const auto start = Clock::now();
        run();
        const auto elapsed = Clock::now() - start;
        // Consume both implementations' results outside the timed region.
        for (double x : output)
            checksum += x;
        return std::chrono::duration<double, std::nano>(elapsed).count() / count;
    };
    old_code();
    new_code();
    for (int i = 0; i < rounds; ++i) {
        if (i % 2 == 0) {
            old_times[i] = time(old_code);
            new_times[i] = time(new_code);
        } else {
            new_times[i] = time(new_code);
            old_times[i] = time(old_code);
        }
    }
    std::sort(old_times, old_times + rounds);
    std::sort(new_times, new_times + rounds);
    const double old_median = old_times[rounds / 2], new_median = new_times[rounds / 2];
    std::cout << name << " (" << units << ")  old " << old_median << "  SIMD " << new_median
              << "  speedup " << old_median / new_median << "x\n";
}

} // namespace

int main() try {
    detail::check_simd();
    std::cout << std::fixed << std::setprecision(3) << "One thread, medians of " << rounds << " runs\n";
    std::vector<double> inputs(values), out(values);
    std::mt19937_64 rng(42);
    std::normal_distribution<double> normal;
    for (double& x : inputs)
        x = 0.03 + 0.2 * normal(rng);
    compare("Normals", "ns/draw", values, [&] {
        for (int i = 0; i < paths; i += detail::block_size) {
            detail::BlockSeed key(42, detail::Phase::Main, i / detail::block_size);
            std::mt19937_64 engine(key);
            std::normal_distribution<double> draw;
            for (int j = 0; j < detail::block_size * dates; ++j)
                out[i * dates + j] = draw(engine);
        }
    }, [&] {
        for (int i = 0; i < paths; i += 4)
            detail::probe::normals(42, i, dates / 2, out.data() + i * dates);
    }, out);

    compare("exp", "ns/value", values, [&] {
        for (int i = 0; i < values; ++i)
            out[i] = std::exp(inputs[i]);
    }, [&] { detail::probe::exponential(inputs.data(), values, out.data()); }, out);

    compare("Pricing with pilot", "ns/main path", paths,
        [] { checksum += simulate_control_variate_threaded({}, paths, 42, 1).result.price; },
        [] { checksum += simulate_control_variate_simd({}, paths, 42, 1).result.price; });
    std::cout << "Checksum " << checksum << '\n';
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
