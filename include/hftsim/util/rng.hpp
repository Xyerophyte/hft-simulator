#pragma once

// Small deterministic PRNG (xoshiro256**, seeded through SplitMix64).
//
// The standard library's engines are portable but its distributions are not:
// std::uniform_int_distribution may give different sequences on different
// standard libraries. Synthetic data and tests need bit-identical streams
// everywhere, so the few distributions used are written out here.

#include <cstdint>

namespace hftsim {

class Rng {
public:
    explicit Rng(std::uint64_t seed) noexcept
    {
        for (std::uint64_t& word : state_) {
            // SplitMix64
            seed += 0x9E37'79B9'7F4A'7C15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBULL;
            word = z ^ (z >> 31);
        }
    }

    [[nodiscard]] std::uint64_t next() noexcept
    {
        const std::uint64_t result = rotl(state_[1] * 5, 7) * 9;
        const std::uint64_t t = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = rotl(state_[3], 45);
        return result;
    }

    /// Uniform integer in [0, n). n must be > 0. (Multiply-shift; the bias is
    /// below 2^-32 for the small ranges used here.)
    [[nodiscard]] std::uint32_t below(std::uint32_t n) noexcept
    {
        return static_cast<std::uint32_t>(((next() >> 32) * n) >> 32);
    }

    /// Uniform integer in [lo, hi].
    [[nodiscard]] std::uint32_t between(std::uint32_t lo, std::uint32_t hi) noexcept
    {
        return lo + below(hi - lo + 1);
    }

    /// Uniform double in [0, 1).
    [[nodiscard]] double unit() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    [[nodiscard]] static constexpr std::uint64_t rotl(std::uint64_t x, int k) noexcept
    {
        return (x << k) | (x >> (64 - k));
    }

    std::uint64_t state_[4]{};
};

} // namespace hftsim
