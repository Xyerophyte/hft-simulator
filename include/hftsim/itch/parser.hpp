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

// ---------------------------------------------------------------------------
// Lookahead
// ---------------------------------------------------------------------------
//
// Rebuilding the books of a whole market is dominated by cache misses. With
// close to two million orders live, neither the slot in the reference index
// nor the order it points to is likely to be in cache when a message arrives,
// and each miss costs about as much as everything else the message needs put
// together.
//
// The messages, however, are sitting in the buffer. The parser can read a few
// of them ahead, without decoding them fully, and tell the handler which
// orders are coming. The handler uses that to start the memory loads early,
// so they overlap with the work on the current message instead of stalling
// it.
//
// The second load depends on the result of the first (index slot -> order),
// so the announcements come in two stages at decreasing distance: by the time
// the near stage runs, the slot the far stage asked for has arrived and can
// be read without waiting.

/// What the parser knows about an order message it has not processed yet.
struct Upcoming {
    char type = 0;             ///< Message type: A, F, E, C, X, D or U.
    std::uint64_t ref = 0;     ///< Order reference; for a replace, the order being replaced.
    std::uint64_t new_ref = 0; ///< Replace only: reference of the replacement order.

    [[nodiscard]] bool is_add() const noexcept { return type == AddOrder::kType || type == AddOrderMpid::kType; }
    [[nodiscard]] bool is_replace() const noexcept { return type == OrderReplace::kType; }
};

/// How far ahead of the message an announcement is made.
enum class Stage : std::uint8_t {
    Far = 0,  ///< Nothing about the order is in cache yet.
    Near = 1, ///< What the far stage asked for has arrived.
};

inline constexpr std::size_t kStages = 2;

/// A handler that wants upcoming order messages announced to it.
template <class Handler>
concept PrefetchingHandler = requires(Handler& h, const Upcoming& u) { h.prefetch(u, Stage::Far); };

/// Announcement distance of each stage, in messages. Zero switches a stage off.
struct LookaheadDistances {
    unsigned far = 16;
    unsigned near = 4;
};

/// Walks a buffer of framed messages, one message per call to next().
class Cursor {
public:
    explicit Cursor(std::span<const std::byte> data) noexcept
        : p_(data.data()), end_(data.data() + data.size()), ahead_{p_, p_}
    {
    }

    void set_lookahead(const LookaheadDistances& d) noexcept
    {
        distance_[0] = d.far;
        distance_[1] = d.near;
    }

    /// True if a complete message is available.
    [[nodiscard]] bool has_next() const noexcept
    {
        const auto remaining = static_cast<std::size_t>(end_ - p_);
        return remaining >= kLengthPrefixSize && remaining >= kLengthPrefixSize + load_be<std::uint16_t>(p_);
    }

    /// Decode the next message and pass it to `handler`. Requires has_next().
    template <class Handler>
    Dispatch next(Handler& handler)
    {
        if constexpr (PrefetchingHandler<Handler>) {
            // Keep the position of each stage its configured number of
            // messages in front. In steady state each advances by exactly one
            // message per call, so every order message is announced once per
            // stage.
            for (std::size_t s = 0; s < kStages; ++s) {
                while (lead_[s] < distance_[s]) {
                    Upcoming upcoming;
                    const Peek seen = peek(ahead_[s], upcoming);
                    if (seen == Peek::NoData) {
                        break;
                    }
                    if (seen == Peek::Order) {
                        handler.prefetch(upcoming, static_cast<Stage>(s));
                    }
                    ++lead_[s];
                }
            }
        }

        const std::size_t length = load_be<std::uint16_t>(p_);
        const Dispatch outcome = dispatch(p_ + kLengthPrefixSize, length, handler);
        p_ += kLengthPrefixSize + length;

        // Leads are counted from the current message, which has just moved on.
        for (std::size_t s = 0; s < kStages; ++s) {
            if (lead_[s] > 0) {
                --lead_[s];
            } else {
                ahead_[s] = p_;
            }
        }
        return outcome;
    }

    /// Start of the next unread message.
    [[nodiscard]] const std::byte* position() const noexcept { return p_; }

private:
    enum class Peek : std::uint8_t { NoData, Other, Order };

    // Offsets within a message body (which starts at the type byte).
    static constexpr std::size_t kRefOffset = 11;    // A F E C X D U: after type, locate, tracking, timestamp
    static constexpr std::size_t kNewRefOffset = 19; // U

    /// Look at the message at `q` without dispatching it, fill in `out` if it
    /// is an order message, and step `q` past it. Returns NoData, leaving `q`
    /// alone, if the message is not completely in the buffer. Reads only
    /// bytes that belong to the message.
    [[nodiscard]] Peek peek(const std::byte*& q, Upcoming& out) const noexcept
    {
        const auto remaining = static_cast<std::size_t>(end_ - q);
        if (remaining < kLengthPrefixSize) {
            return Peek::NoData;
        }
        const std::size_t length = load_be<std::uint16_t>(q);
        if (remaining < kLengthPrefixSize + length) {
            return Peek::NoData; // incomplete tail: it will be seen again with the next chunk
        }
        const std::byte* body = q + kLengthPrefixSize;
        q += kLengthPrefixSize + length;

        if (length == 0) {
            return Peek::Other;
        }
        const char type = static_cast<char>(body[0]);
        std::size_t expected = 0;
        switch (type) {
        case AddOrder::kType:
            expected = AddOrder::kSize;
            break;
        case AddOrderMpid::kType:
            expected = AddOrderMpid::kSize;
            break;
        case OrderExecuted::kType:
            expected = OrderExecuted::kSize;
            break;
        case OrderExecutedWithPrice::kType:
            expected = OrderExecutedWithPrice::kSize;
            break;
        case OrderCancel::kType:
            expected = OrderCancel::kSize;
            break;
        case OrderDelete::kType:
            expected = OrderDelete::kSize;
            break;
        case OrderReplace::kType:
            expected = OrderReplace::kSize;
            break;
        default:
            return Peek::Other;
        }
        if (length != expected) {
            return Peek::Other; // malformed: dispatch will reject it too
        }

        out.type = type;
        out.ref = load_be<std::uint64_t>(body + kRefOffset);
        if (type == OrderReplace::kType) {
            out.new_ref = load_be<std::uint64_t>(body + kNewRefOffset);
        }
        return Peek::Order;
    }

    const std::byte* p_;
    const std::byte* end_;
    const std::byte* ahead_[kStages];
    unsigned distance_[kStages] = {LookaheadDistances{}.far, LookaheadDistances{}.near};
    unsigned lead_[kStages] = {0, 0};
};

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
    Cursor cursor(data);

    while (cursor.has_next()) {
        switch (cursor.next(handler)) {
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
    }

    result.consumed = static_cast<std::size_t>(cursor.position() - data.data());
    return result;
}

} // namespace hftsim::itch
