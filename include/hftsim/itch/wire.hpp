#pragma once

// Wire-format archives for ITCH messages.
//
// A message's `fields()` function visits its members in wire order. Passing a
// different archive to the same function yields a decoder (WireReader), an
// encoder (WireWriter) or the layout's byte size (WireSizer).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "hftsim/endian.hpp"
#include "hftsim/itch/messages.hpp"

namespace hftsim::itch {

/// Bytes of the per-message framing used by Nasdaq's binary files: each
/// message is preceded by its length as a big-endian 16-bit integer.
inline constexpr std::size_t kLengthPrefixSize = 2;

// --- decode ----------------------------------------------------------------

class WireReader {
public:
    explicit WireReader(const std::byte* p) noexcept : p_(p) {}

    void operator()(Header& h) noexcept
    {
        h.locate = load_be<std::uint16_t>(p_);
        h.tracking = load_be<std::uint16_t>(p_ + 2);
        h.timestamp = load_be48(p_ + 4);
        p_ += 10;
    }
    void operator()(std::uint16_t& v) noexcept
    {
        v = load_be<std::uint16_t>(p_);
        p_ += 2;
    }
    void operator()(std::uint32_t& v) noexcept
    {
        v = load_be<std::uint32_t>(p_);
        p_ += 4;
    }
    void operator()(std::uint64_t& v) noexcept
    {
        v = load_be<std::uint64_t>(p_);
        p_ += 8;
    }
    void operator()(char& c) noexcept
    {
        c = static_cast<char>(*p_);
        p_ += 1;
    }
    void operator()(Side& s) noexcept
    {
        s = static_cast<char>(*p_) == 'B' ? Side::Buy : Side::Sell;
        p_ += 1;
    }
    template <std::size_t N>
    void operator()(std::array<char, N>& a) noexcept
    {
        std::memcpy(a.data(), p_, N);
        p_ += N;
    }
    void operator()(Symbol& s) noexcept { (*this)(s.chars); }

private:
    const std::byte* p_;
};

/// Decode a message body. `body` points at the message-type byte and must have
/// at least `M::kSize` readable bytes.
template <class M>
[[nodiscard]] inline M decode(const std::byte* body) noexcept
{
    M m;
    WireReader reader(body + 1); // skip the type byte
    M::fields(reader, m);
    return m;
}

// --- encode ----------------------------------------------------------------

class WireWriter {
public:
    explicit WireWriter(std::byte* p) noexcept : p_(p) {}

    void operator()(const Header& h) noexcept
    {
        store_be<std::uint16_t>(p_, h.locate);
        store_be<std::uint16_t>(p_ + 2, h.tracking);
        store_be48(p_ + 4, h.timestamp);
        p_ += 10;
    }
    void operator()(std::uint16_t v) noexcept
    {
        store_be<std::uint16_t>(p_, v);
        p_ += 2;
    }
    void operator()(std::uint32_t v) noexcept
    {
        store_be<std::uint32_t>(p_, v);
        p_ += 4;
    }
    void operator()(std::uint64_t v) noexcept
    {
        store_be<std::uint64_t>(p_, v);
        p_ += 8;
    }
    void operator()(char c) noexcept
    {
        *p_ = static_cast<std::byte>(c);
        p_ += 1;
    }
    void operator()(Side s) noexcept
    {
        *p_ = static_cast<std::byte>(s == Side::Buy ? 'B' : 'S');
        p_ += 1;
    }
    template <std::size_t N>
    void operator()(const std::array<char, N>& a) noexcept
    {
        std::memcpy(p_, a.data(), N);
        p_ += N;
    }
    void operator()(const Symbol& s) noexcept { (*this)(s.chars); }

private:
    std::byte* p_;
};

/// Append `m` to `out` in file framing: 2-byte big-endian length, then body.
template <class M>
inline void encode(std::vector<std::byte>& out, const M& m)
{
    const std::size_t start = out.size();
    out.resize(start + kLengthPrefixSize + M::kSize);
    std::byte* p = out.data() + start;
    store_be<std::uint16_t>(p, static_cast<std::uint16_t>(M::kSize));
    p[kLengthPrefixSize] = static_cast<std::byte>(M::kType);
    WireWriter writer(p + kLengthPrefixSize + 1);
    M::fields(writer, m);
}

// --- size check ------------------------------------------------------------

class WireSizer {
public:
    constexpr void operator()(const Header&) noexcept { n_ += 10; }
    constexpr void operator()(std::uint16_t) noexcept { n_ += 2; }
    constexpr void operator()(std::uint32_t) noexcept { n_ += 4; }
    constexpr void operator()(std::uint64_t) noexcept { n_ += 8; }
    constexpr void operator()(char) noexcept { n_ += 1; }
    constexpr void operator()(Side) noexcept { n_ += 1; }
    template <std::size_t N>
    constexpr void operator()(const std::array<char, N>&) noexcept
    {
        n_ += N;
    }
    constexpr void operator()(const Symbol&) noexcept { n_ += 8; }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return n_; }

private:
    std::size_t n_ = 1; // the message-type byte
};

/// Size in bytes of M's wire layout, computed from its field list.
template <class M>
[[nodiscard]] constexpr std::size_t wire_size() noexcept
{
    WireSizer sizer;
    const M m{};
    M::fields(sizer, m);
    return sizer.size();
}

// The field lists must add up to the sizes given in the ITCH 5.0 specification.
static_assert(wire_size<SystemEvent>() == SystemEvent::kSize);
static_assert(wire_size<StockDirectory>() == StockDirectory::kSize);
static_assert(wire_size<StockTradingAction>() == StockTradingAction::kSize);
static_assert(wire_size<RegShoRestriction>() == RegShoRestriction::kSize);
static_assert(wire_size<MarketParticipantPosition>() == MarketParticipantPosition::kSize);
static_assert(wire_size<MwcbDeclineLevel>() == MwcbDeclineLevel::kSize);
static_assert(wire_size<MwcbStatus>() == MwcbStatus::kSize);
static_assert(wire_size<IpoQuotingPeriod>() == IpoQuotingPeriod::kSize);
static_assert(wire_size<LuldAuctionCollar>() == LuldAuctionCollar::kSize);
static_assert(wire_size<OperationalHalt>() == OperationalHalt::kSize);
static_assert(wire_size<AddOrder>() == AddOrder::kSize);
static_assert(wire_size<AddOrderMpid>() == AddOrderMpid::kSize);
static_assert(wire_size<OrderExecuted>() == OrderExecuted::kSize);
static_assert(wire_size<OrderExecutedWithPrice>() == OrderExecutedWithPrice::kSize);
static_assert(wire_size<OrderCancel>() == OrderCancel::kSize);
static_assert(wire_size<OrderDelete>() == OrderDelete::kSize);
static_assert(wire_size<OrderReplace>() == OrderReplace::kSize);
static_assert(wire_size<Trade>() == Trade::kSize);
static_assert(wire_size<CrossTrade>() == CrossTrade::kSize);
static_assert(wire_size<BrokenTrade>() == BrokenTrade::kSize);
static_assert(wire_size<Noii>() == Noii::kSize);
static_assert(wire_size<Rpii>() == Rpii::kSize);
static_assert(wire_size<DirectListingPriceDiscovery>() == DirectListingPriceDiscovery::kSize);

} // namespace hftsim::itch
