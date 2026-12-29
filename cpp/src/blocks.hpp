#pragma once

#include "pricer.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <thread>
#include <vector>

namespace pricer::detail {

inline constexpr std::int64_t block_size = 1024;
enum class Phase { Pilot, Main };

// mt19937_64 takes pairs of 32-bit words, low word first. Mix the whole
// key, then retain it outside state word zero, whose low 31 bits are lost.
class BlockSeed final : public std::seed_seq {
public:
    using std::seed_seq::seed_seq;

    // Block numbers come from nonnegative signed path counts, leaving bit 63 free.
    BlockSeed(std::uint64_t seed, Phase phase, std::uint64_t block)
        : std::seed_seq{static_cast<result_type>(seed), static_cast<result_type>(seed >> 32),
                        static_cast<result_type>(block),
                        static_cast<result_type>(block >> 32) | (phase == Phase::Pilot ? 0x80000000u : 0u)} {}

    template<class Iterator>
    void generate(Iterator first, Iterator last) {
        std::seed_seq::generate(first, last);
        if (last - first >= static_cast<std::ptrdiff_t>(2 + size()))
            param(first + 2);
    }
};

template<class Stats, class Calculate>
Stats run_blocks(std::int64_t paths, std::int64_t threads, Calculate calculate,
                 const SimulationHooks& hooks = {}) {
    const auto blocks = 1 + (paths - 1) / block_size;
    const auto workers = std::min(threads, blocks);
    std::vector<Stats> results(blocks);
    std::vector<std::exception_ptr> errors(workers);
    std::atomic<std::int64_t> next{0};

    auto work = [&](std::int64_t worker) {
        try {
            for (;;) {
                // A stop uses the same shutdown and join path as a failed block.
                if (worker == 0)
                    hooks.check_stop();
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= blocks)
                    break;
                const auto count = std::min(block_size, paths - index * block_size);
                results[index] = calculate(index, count);
            }
        } catch (...) {
            errors[worker] = std::current_exception();
            next.store(blocks, std::memory_order_relaxed);
        }
    };

    {
        // Count the caller as one worker. jthread also joins on launch failure.
        std::vector<std::jthread> pool;
        for (std::int64_t i = 1; i < workers; ++i)
            pool.emplace_back(work, i);
        work(0);
    }
    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);

    Stats total = results.front();
    for (std::int64_t i = 1; i < blocks; ++i)
        total.merge(results[i]);
    return total;
}

} // namespace pricer::detail
