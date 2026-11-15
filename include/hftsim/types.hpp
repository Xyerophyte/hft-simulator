#pragma once

#include <cstdint>

namespace hftsim {

/// Price in units of 1/10,000 of a dollar, the native fixed-point scale of
/// ITCH 5.0. Prices are never held as floating point anywhere in the book or
/// the simulator; only reporting code converts to dollars.
using Price = std::int64_t;

/// Share quantity.
using Qty = std::int64_t;

/// Nanoseconds since midnight (exchange clock), as carried by ITCH.
using Timestamp = std::uint64_t;

inline constexpr Price kPriceScale = 10'000;

inline constexpr Timestamp kNanosPerSecond = 1'000'000'000ULL;

enum class Side : std::uint8_t { Buy = 0, Sell = 1 };

[[nodiscard]] constexpr Side opposite(Side s) noexcept
{
    return s == Side::Buy ? Side::Sell : Side::Buy;
}

/// +1 for a buy, -1 for a sell: the sign a fill applies to position.
[[nodiscard]] constexpr int sign(Side s) noexcept
{
    return s == Side::Buy ? 1 : -1;
}

[[nodiscard]] constexpr double to_dollars(Price p) noexcept
{
    return static_cast<double>(p) / static_cast<double>(kPriceScale);
}

[[nodiscard]] constexpr Timestamp time_of_day(unsigned hours, unsigned minutes, unsigned seconds = 0) noexcept
{
    return (static_cast<Timestamp>(hours) * 3600 + static_cast<Timestamp>(minutes) * 60 + seconds) *
           kNanosPerSecond;
}

} // namespace hftsim
