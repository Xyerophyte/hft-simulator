#pragma once

// Nasdaq TotalView-ITCH 5.0 message definitions.
//
// Each message struct declares its wire layout exactly once, in `fields()`.
// The decoder, the encoder and the compile-time size check are all generated
// from that single description (see wire.hpp), so a decoder and an encoder
// can never disagree about a layout, and every layout's total size is checked
// against the specification at compile time.
//
// Every message starts with the same 11 bytes:
//   type(1)  stock locate(2)  tracking number(2)  timestamp(6, ns since midnight)

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "hftsim/types.hpp"

namespace hftsim::itch {

/// Fields common to every message, after the one-byte message type.
struct Header {
    std::uint16_t locate = 0;   ///< Per-day integer id of the security.
    std::uint16_t tracking = 0; ///< Nasdaq internal tracking number.
    Timestamp timestamp = 0;    ///< Nanoseconds since midnight.

    friend bool operator==(const Header&, const Header&) = default;
};

/// Eight-character, space-padded ticker.
struct Symbol {
    std::array<char, 8> chars{' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '};

    Symbol() = default;

    explicit Symbol(std::string_view s) noexcept
    {
        for (std::size_t i = 0; i < chars.size() && i < s.size(); ++i) {
            chars[i] = s[i];
        }
    }

    /// The ticker without its trailing padding.
    [[nodiscard]] std::string_view view() const noexcept
    {
        std::size_t n = chars.size();
        while (n > 0 && chars[n - 1] == ' ') {
            --n;
        }
        return {chars.data(), n};
    }

    friend bool operator==(const Symbol&, const Symbol&) = default;
};

// ---------------------------------------------------------------------------
// System and reference data
// ---------------------------------------------------------------------------

struct SystemEvent {
    static constexpr char kType = 'S';
    static constexpr std::size_t kSize = 12;

    Header h;
    char event_code = ' '; ///< O start of messages, S system hours, Q market open, M market close, E, C.

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.event_code);
    }
    friend bool operator==(const SystemEvent&, const SystemEvent&) = default;
};

struct StockDirectory {
    static constexpr char kType = 'R';
    static constexpr std::size_t kSize = 39;

    Header h;
    Symbol stock;
    char market_category = ' ';
    char financial_status = ' ';
    std::uint32_t round_lot_size = 0;
    char round_lots_only = ' ';
    char issue_classification = ' ';
    std::array<char, 2> issue_subtype{' ', ' '};
    char authenticity = ' ';
    char short_sale_threshold = ' ';
    char ipo_flag = ' ';
    char luld_tier = ' ';
    char etp_flag = ' ';
    std::uint32_t etp_leverage = 0;
    char inverse_indicator = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.market_category);
        ar(m.financial_status);
        ar(m.round_lot_size);
        ar(m.round_lots_only);
        ar(m.issue_classification);
        ar(m.issue_subtype);
        ar(m.authenticity);
        ar(m.short_sale_threshold);
        ar(m.ipo_flag);
        ar(m.luld_tier);
        ar(m.etp_flag);
        ar(m.etp_leverage);
        ar(m.inverse_indicator);
    }
    friend bool operator==(const StockDirectory&, const StockDirectory&) = default;
};

struct StockTradingAction {
    static constexpr char kType = 'H';
    static constexpr std::size_t kSize = 25;

    Header h;
    Symbol stock;
    char trading_state = ' '; ///< H halted, P paused, Q quotation only, T trading.
    char reserved = ' ';
    std::array<char, 4> reason{' ', ' ', ' ', ' '};

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.trading_state);
        ar(m.reserved);
        ar(m.reason);
    }
    friend bool operator==(const StockTradingAction&, const StockTradingAction&) = default;
};

struct RegShoRestriction {
    static constexpr char kType = 'Y';
    static constexpr std::size_t kSize = 20;

    Header h;
    Symbol stock;
    char action = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.action);
    }
    friend bool operator==(const RegShoRestriction&, const RegShoRestriction&) = default;
};

struct MarketParticipantPosition {
    static constexpr char kType = 'L';
    static constexpr std::size_t kSize = 26;

    Header h;
    std::array<char, 4> mpid{' ', ' ', ' ', ' '};
    Symbol stock;
    char primary_market_maker = ' ';
    char market_maker_mode = ' ';
    char participant_state = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.mpid);
        ar(m.stock);
        ar(m.primary_market_maker);
        ar(m.market_maker_mode);
        ar(m.participant_state);
    }
    friend bool operator==(const MarketParticipantPosition&, const MarketParticipantPosition&) = default;
};

struct MwcbDeclineLevel {
    static constexpr char kType = 'V';
    static constexpr std::size_t kSize = 35;

    Header h;
    std::uint64_t level1 = 0; ///< Fixed point, 8 decimals.
    std::uint64_t level2 = 0;
    std::uint64_t level3 = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.level1);
        ar(m.level2);
        ar(m.level3);
    }
    friend bool operator==(const MwcbDeclineLevel&, const MwcbDeclineLevel&) = default;
};

struct MwcbStatus {
    static constexpr char kType = 'W';
    static constexpr std::size_t kSize = 12;

    Header h;
    char breached_level = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.breached_level);
    }
    friend bool operator==(const MwcbStatus&, const MwcbStatus&) = default;
};

struct IpoQuotingPeriod {
    static constexpr char kType = 'K';
    static constexpr std::size_t kSize = 28;

    Header h;
    Symbol stock;
    std::uint32_t release_time = 0; ///< Seconds since midnight.
    char release_qualifier = ' ';
    std::uint32_t ipo_price = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.release_time);
        ar(m.release_qualifier);
        ar(m.ipo_price);
    }
    friend bool operator==(const IpoQuotingPeriod&, const IpoQuotingPeriod&) = default;
};

struct LuldAuctionCollar {
    static constexpr char kType = 'J';
    static constexpr std::size_t kSize = 35;

    Header h;
    Symbol stock;
    std::uint32_t reference_price = 0;
    std::uint32_t upper_price = 0;
    std::uint32_t lower_price = 0;
    std::uint32_t extension = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.reference_price);
        ar(m.upper_price);
        ar(m.lower_price);
        ar(m.extension);
    }
    friend bool operator==(const LuldAuctionCollar&, const LuldAuctionCollar&) = default;
};

struct OperationalHalt {
    static constexpr char kType = 'h';
    static constexpr std::size_t kSize = 21;

    Header h;
    Symbol stock;
    char market_code = ' ';
    char action = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.market_code);
        ar(m.action);
    }
    friend bool operator==(const OperationalHalt&, const OperationalHalt&) = default;
};

// ---------------------------------------------------------------------------
// Order book messages
// ---------------------------------------------------------------------------

/// A new displayed order. 'A' carries no attribution; 'F' (AddOrderMpid) adds
/// the market participant id.
struct AddOrder {
    static constexpr char kType = 'A';
    static constexpr std::size_t kSize = 36;

    Header h;
    std::uint64_t order_ref = 0;
    Side side = Side::Buy;
    std::uint32_t shares = 0;
    Symbol stock;
    std::uint32_t price = 0; ///< 4 implied decimals.

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.side);
        ar(m.shares);
        ar(m.stock);
        ar(m.price);
    }
    friend bool operator==(const AddOrder&, const AddOrder&) = default;
};

struct AddOrderMpid {
    static constexpr char kType = 'F';
    static constexpr std::size_t kSize = 40;

    Header h;
    std::uint64_t order_ref = 0;
    Side side = Side::Buy;
    std::uint32_t shares = 0;
    Symbol stock;
    std::uint32_t price = 0;
    std::array<char, 4> attribution{' ', ' ', ' ', ' '};

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.side);
        ar(m.shares);
        ar(m.stock);
        ar(m.price);
        ar(m.attribution);
    }
    friend bool operator==(const AddOrderMpid&, const AddOrderMpid&) = default;
};

/// A resting order was executed, in whole or in part, at its own price.
struct OrderExecuted {
    static constexpr char kType = 'E';
    static constexpr std::size_t kSize = 31;

    Header h;
    std::uint64_t order_ref = 0;
    std::uint32_t executed_shares = 0;
    std::uint64_t match_number = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.executed_shares);
        ar(m.match_number);
    }
    friend bool operator==(const OrderExecuted&, const OrderExecuted&) = default;
};

/// A resting order was executed at a price different from its display price.
/// `printable == 'N'` marks executions that are reported in bulk elsewhere
/// (opening/closing/halt crosses) and must not be counted as separate trades.
struct OrderExecutedWithPrice {
    static constexpr char kType = 'C';
    static constexpr std::size_t kSize = 36;

    Header h;
    std::uint64_t order_ref = 0;
    std::uint32_t executed_shares = 0;
    std::uint64_t match_number = 0;
    char printable = 'Y';
    std::uint32_t execution_price = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.executed_shares);
        ar(m.match_number);
        ar(m.printable);
        ar(m.execution_price);
    }
    friend bool operator==(const OrderExecutedWithPrice&, const OrderExecutedWithPrice&) = default;
};

/// Partial cancel: `cancelled_shares` are removed from the order.
struct OrderCancel {
    static constexpr char kType = 'X';
    static constexpr std::size_t kSize = 23;

    Header h;
    std::uint64_t order_ref = 0;
    std::uint32_t cancelled_shares = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.cancelled_shares);
    }
    friend bool operator==(const OrderCancel&, const OrderCancel&) = default;
};

/// The order is removed from the book entirely.
struct OrderDelete {
    static constexpr char kType = 'D';
    static constexpr std::size_t kSize = 19;

    Header h;
    std::uint64_t order_ref = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
    }
    friend bool operator==(const OrderDelete&, const OrderDelete&) = default;
};

/// Cancel-replace. The new order keeps the side and security of the original
/// but gets a new reference number and loses its time priority.
struct OrderReplace {
    static constexpr char kType = 'U';
    static constexpr std::size_t kSize = 35;

    Header h;
    std::uint64_t original_ref = 0;
    std::uint64_t new_ref = 0;
    std::uint32_t shares = 0;
    std::uint32_t price = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.original_ref);
        ar(m.new_ref);
        ar(m.shares);
        ar(m.price);
    }
    friend bool operator==(const OrderReplace&, const OrderReplace&) = default;
};

// ---------------------------------------------------------------------------
// Trade messages
// ---------------------------------------------------------------------------

/// Execution against a non-displayed order. It never touches the visible book.
struct Trade {
    static constexpr char kType = 'P';
    static constexpr std::size_t kSize = 44;

    Header h;
    std::uint64_t order_ref = 0;
    Side side = Side::Buy;
    std::uint32_t shares = 0;
    Symbol stock;
    std::uint32_t price = 0;
    std::uint64_t match_number = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.order_ref);
        ar(m.side);
        ar(m.shares);
        ar(m.stock);
        ar(m.price);
        ar(m.match_number);
    }
    friend bool operator==(const Trade&, const Trade&) = default;
};

struct CrossTrade {
    static constexpr char kType = 'Q';
    static constexpr std::size_t kSize = 40;

    Header h;
    std::uint64_t shares = 0;
    Symbol stock;
    std::uint32_t cross_price = 0;
    std::uint64_t match_number = 0;
    char cross_type = ' '; ///< O opening, C closing, H halt/IPO.

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.shares);
        ar(m.stock);
        ar(m.cross_price);
        ar(m.match_number);
        ar(m.cross_type);
    }
    friend bool operator==(const CrossTrade&, const CrossTrade&) = default;
};

struct BrokenTrade {
    static constexpr char kType = 'B';
    static constexpr std::size_t kSize = 19;

    Header h;
    std::uint64_t match_number = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.match_number);
    }
    friend bool operator==(const BrokenTrade&, const BrokenTrade&) = default;
};

// ---------------------------------------------------------------------------
// Auction and retail interest
// ---------------------------------------------------------------------------

/// Net order imbalance indicator.
struct Noii {
    static constexpr char kType = 'I';
    static constexpr std::size_t kSize = 50;

    Header h;
    std::uint64_t paired_shares = 0;
    std::uint64_t imbalance_shares = 0;
    char imbalance_direction = ' ';
    Symbol stock;
    std::uint32_t far_price = 0;
    std::uint32_t near_price = 0;
    std::uint32_t reference_price = 0;
    char cross_type = ' ';
    char price_variation = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.paired_shares);
        ar(m.imbalance_shares);
        ar(m.imbalance_direction);
        ar(m.stock);
        ar(m.far_price);
        ar(m.near_price);
        ar(m.reference_price);
        ar(m.cross_type);
        ar(m.price_variation);
    }
    friend bool operator==(const Noii&, const Noii&) = default;
};

/// Retail price improvement indicator.
struct Rpii {
    static constexpr char kType = 'N';
    static constexpr std::size_t kSize = 20;

    Header h;
    Symbol stock;
    char interest_flag = ' ';

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.interest_flag);
    }
    friend bool operator==(const Rpii&, const Rpii&) = default;
};

/// Direct listing with capital raise price discovery.
struct DirectListingPriceDiscovery {
    static constexpr char kType = 'O';
    static constexpr std::size_t kSize = 48;

    Header h;
    Symbol stock;
    char open_eligibility = ' ';
    std::uint32_t min_price = 0;
    std::uint32_t max_price = 0;
    std::uint32_t near_execution_price = 0;
    std::uint64_t near_execution_time = 0;
    std::uint32_t lower_collar = 0;
    std::uint32_t upper_collar = 0;

    template <class Ar, class Self>
    static constexpr void fields(Ar& ar, Self& m)
    {
        ar(m.h);
        ar(m.stock);
        ar(m.open_eligibility);
        ar(m.min_price);
        ar(m.max_price);
        ar(m.near_execution_price);
        ar(m.near_execution_time);
        ar(m.lower_collar);
        ar(m.upper_collar);
    }
    friend bool operator==(const DirectListingPriceDiscovery&, const DirectListingPriceDiscovery&) = default;
};

} // namespace hftsim::itch
