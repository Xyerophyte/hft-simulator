#pragma once

// Big-endian (network order) loads and stores. ITCH is big-endian on the wire.
//
// Everything goes through memcpy, so there is no alignment or strict-aliasing
// undefined behaviour; compilers turn each of these into a single load plus a
// byte-swap instruction.

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hftsim {

[[nodiscard]] constexpr std::uint16_t byteswap(std::uint16_t v) noexcept
{
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(v << 8) | static_cast<std::uint16_t>(v >> 8));
}

[[nodiscard]] constexpr std::uint32_t byteswap(std::uint32_t v) noexcept
{
    return ((v & 0x0000'00FFu) << 24) | ((v & 0x0000'FF00u) << 8) | ((v & 0x00FF'0000u) >> 8) |
           ((v & 0xFF00'0000u) >> 24);
}

[[nodiscard]] constexpr std::uint64_t byteswap(std::uint64_t v) noexcept
{
    return (static_cast<std::uint64_t>(byteswap(static_cast<std::uint32_t>(v))) << 32) |
           byteswap(static_cast<std::uint32_t>(v >> 32));
}

template <std::unsigned_integral T>
[[nodiscard]] inline T load_be(const std::byte* p) noexcept
{
    T v;
    std::memcpy(&v, p, sizeof(T));
    if constexpr (sizeof(T) > 1) {
        if constexpr (std::endian::native == std::endian::little) {
            v = byteswap(v);
        }
    }
    return v;
}

template <std::unsigned_integral T>
inline void store_be(std::byte* p, T v) noexcept
{
    if constexpr (sizeof(T) > 1) {
        if constexpr (std::endian::native == std::endian::little) {
            v = byteswap(v);
        }
    }
    std::memcpy(p, &v, sizeof(T));
}

/// 48-bit big-endian unsigned integer (the ITCH timestamp field).
[[nodiscard]] inline std::uint64_t load_be48(const std::byte* p) noexcept
{
    return (static_cast<std::uint64_t>(load_be<std::uint16_t>(p)) << 32) | load_be<std::uint32_t>(p + 2);
}

inline void store_be48(std::byte* p, std::uint64_t v) noexcept
{
    store_be<std::uint16_t>(p, static_cast<std::uint16_t>(v >> 32));
    store_be<std::uint32_t>(p + 2, static_cast<std::uint32_t>(v));
}

} // namespace hftsim
