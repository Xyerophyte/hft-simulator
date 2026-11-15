#pragma once

// ITCH 5.0 parser for Nasdaq's length-prefixed binary file format.
//
// The parser is a function template over a handler type, so dispatch is a
// plain switch with every handler call inlined: there are no virtual calls
// and a handler that ignores a message type pays nothing for it.
//
//   struct Counter : itch::NullHandler {
//       using NullHandler::on;                 // ignore everything else
//       void on(const itch::AddOrder&) { ++adds; }
//       std::uint64_t adds = 0;
//   };
//   Counter c;
//   itch::ParseResult r = itch::parse(bytes, c);

#include <cstddef>
#include <cstdint>
#include <span>

#include "hftsim/endian.hpp"
#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/wire.hpp"

namespace hftsim::itch {

/// Base for handlers: ignores every message type. Derive, add
/// `using NullHandler::on;`, and overload `on` for the types you care about.
struct NullHandler {
    template <class M>
    constexpr void on(const M&) const noexcept
    {
    }
};

struct ParseResult {
    std::size_t consumed = 0;    ///< Bytes of complete messages consumed from the input.
    std::uint64_t messages = 0;  ///< Messages dispatched to the handler.
    std::uint64_t unknown = 0;   ///< Messages with an unrecognised type byte (skipped).
    std::uint64_t malformed = 0; ///< Messages whose length disagrees with their type (skipped).

    ParseResult& operator+=(const ParseResult& o) noexcept
    {
        consumed += o.consumed;
        messages += o.messages;
        unknown += o.unknown;
        malformed += o.malformed;
        return *this;
    }
};

enum class Dispatch : std::uint8_t { Handled, Unknown, Malformed };

/// Decode one message body (starting at its type byte, `length` bytes long)
/// and pass it to `handler`.
template <class Handler>
inline Dispatch dispatch(const std::byte* body, std::size_t length, Handler& handler)
{
#define HFTSIM_ITCH_CASE(Msg)                                                                              \
    case Msg::kType:                                                                                       \
        if (length != Msg::kSize) [[unlikely]] {                                                           \
            return Dispatch::Malformed;                                                                    \
        }                                                                                                  \
        handler.on(decode<Msg>(body));                                                                     \
        return Dispatch::Handled

    if (length == 0) [[unlikely]] {
        return Dispatch::Malformed;
    }
    switch (static_cast<char>(body[0])) {
        HFTSIM_ITCH_CASE(AddOrder);
        HFTSIM_ITCH_CASE(OrderDelete);
        HFTSIM_ITCH_CASE(OrderReplace);
        HFTSIM_ITCH_CASE(OrderExecuted);
        HFTSIM_ITCH_CASE(OrderCancel);
        HFTSIM_ITCH_CASE(AddOrderMpid);
        HFTSIM_ITCH_CASE(OrderExecutedWithPrice);
        HFTSIM_ITCH_CASE(Trade);
        HFTSIM_ITCH_CASE(Noii);
        HFTSIM_ITCH_CASE(CrossTrade);
        HFTSIM_ITCH_CASE(BrokenTrade);
        HFTSIM_ITCH_CASE(SystemEvent);
        HFTSIM_ITCH_CASE(StockDirectory);
        HFTSIM_ITCH_CASE(StockTradingAction);
        HFTSIM_ITCH_CASE(RegShoRestriction);
        HFTSIM_ITCH_CASE(MarketParticipantPosition);
        HFTSIM_ITCH_CASE(MwcbDeclineLevel);
        HFTSIM_ITCH_CASE(MwcbStatus);
        HFTSIM_ITCH_CASE(IpoQuotingPeriod);
        HFTSIM_ITCH_CASE(LuldAuctionCollar);
        HFTSIM_ITCH_CASE(OperationalHalt);
        HFTSIM_ITCH_CASE(Rpii);
        HFTSIM_ITCH_CASE(DirectListingPriceDiscovery);
    default:
        return Dispatch::Unknown;
    }
#undef HFTSIM_ITCH_CASE
}

/// Parse every complete message in `data`.
///
/// Stops at the first incomplete message; `ParseResult::consumed` says how
/// many bytes were used, so a streaming caller can carry the remainder over
/// to its next read. Unknown and malformed messages are counted and skipped:
/// the length prefix keeps the stream in step regardless of content.
template <class Handler>
inline ParseResult parse(std::span<const std::byte> data, Handler& handler)
{
    ParseResult result;
    const std::byte* p = data.data();
    const std::byte* const end = p + data.size();

    while (static_cast<std::size_t>(end - p) >= kLengthPrefixSize) {
        const std::size_t length = load_be<std::uint16_t>(p);
        if (static_cast<std::size_t>(end - p) < kLengthPrefixSize + length) {
            break; // incomplete message at the tail
        }
        switch (dispatch(p + kLengthPrefixSize, length, handler)) {
        case Dispatch::Handled:
            ++result.messages;
            break;
        case Dispatch::Unknown:
            ++result.unknown;
            break;
        case Dispatch::Malformed:
            ++result.malformed;
            break;
        }
        p += kLengthPrefixSize + length;
    }

    result.consumed = static_cast<std::size_t>(p - data.data());
    return result;
}

} // namespace hftsim::itch
