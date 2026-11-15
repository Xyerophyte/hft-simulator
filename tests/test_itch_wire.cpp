// Wire-format tests.
//
// Two independent kinds of evidence:
//   1. Golden bytes. Messages laid out by hand from the ITCH 5.0
//      specification's offset tables are decoded and compared field by field,
//      then re-encoded and compared byte by byte. These would catch a field
//      listed in the wrong order or with the wrong width.
//   2. Round trips. Every message type is filled with random values, encoded,
//      parsed back and compared.

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/itch/wire.hpp"
#include "hftsim/util/rng.hpp"

using namespace hftsim;
using namespace hftsim::itch;

namespace {

std::vector<std::byte> bytes(std::initializer_list<unsigned> values)
{
    std::vector<std::byte> out;
    out.reserve(values.size());
    for (const unsigned v : values) {
        out.push_back(static_cast<std::byte>(v));
    }
    return out;
}

/// Body bytes of an encoded message, without the 2-byte length prefix.
template <class M>
std::vector<std::byte> encode_body(const M& m)
{
    std::vector<std::byte> framed;
    encode(framed, m);
    REQUIRE(framed.size() == M::kSize + kLengthPrefixSize);
    REQUIRE(load_be<std::uint16_t>(framed.data()) == M::kSize);
    return {framed.begin() + static_cast<std::ptrdiff_t>(kLengthPrefixSize), framed.end()};
}

// Common header used by the golden messages:
//   locate 0x1234, tracking 0x0002, timestamp 0x010203040506 ns.
constexpr std::uint16_t kLocate = 0x1234;
constexpr std::uint16_t kTracking = 0x0002;
constexpr Timestamp kTime = 0x010203040506ULL;

void check_header(const Header& h)
{
    CHECK(h.locate == kLocate);
    CHECK(h.tracking == kTracking);
    CHECK(h.timestamp == kTime);
}

} // namespace

TEST_CASE("golden bytes: Add Order (A)", "[itch][wire]")
{
    const auto raw = bytes({
        'A',                                            // 0  message type
        0x12, 0x34,                                     // 1  stock locate
        0x00, 0x02,                                     // 3  tracking number
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06,             // 5  timestamp
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // 11 order reference number
        'B',                                            // 19 buy/sell indicator
        0x00, 0x00, 0x01, 0x2C,                         // 20 shares = 300
        'A', 'A', 'P', 'L', ' ', ' ', ' ', ' ',         // 24 stock
        0x00, 0x16, 0xE3, 0x60,                         // 32 price = 1,500,000 ($150.0000)
    });
    REQUIRE(raw.size() == AddOrder::kSize);

    const AddOrder m = decode<AddOrder>(raw.data());
    check_header(m.h);
    CHECK(m.order_ref == 0x1122334455667788ULL);
    CHECK(m.side == Side::Buy);
    CHECK(m.shares == 300);
    CHECK(m.stock.view() == "AAPL");
    CHECK(m.price == 1'500'000);

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: Add Order with MPID (F)", "[itch][wire]")
{
    const auto raw = bytes({
        'F', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2A, // 11 order reference = 42
        'S',                                            // 19 sell
        0x00, 0x00, 0x00, 0x64,                         // 20 shares = 100
        'M', 'S', 'F', 'T', ' ', ' ', ' ', ' ',         // 24 stock
        0x00, 0x0F, 0x42, 0x40,                         // 32 price = 1,000,000
        'G', 'S', 'C', 'O',                             // 36 attribution
    });
    REQUIRE(raw.size() == AddOrderMpid::kSize);

    const AddOrderMpid m = decode<AddOrderMpid>(raw.data());
    check_header(m.h);
    CHECK(m.order_ref == 42);
    CHECK(m.side == Side::Sell);
    CHECK(m.shares == 100);
    CHECK(m.stock.view() == "MSFT");
    CHECK(m.price == 1'000'000);
    CHECK(m.attribution == std::array<char, 4>{'G', 'S', 'C', 'O'});

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: Order Executed (E)", "[itch][wire]")
{
    const auto raw = bytes({
        'E', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, // 11 order reference = 256
        0x00, 0x00, 0x00, 0x32,                         // 19 executed shares = 50
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, // 23 match number = 7
    });
    REQUIRE(raw.size() == OrderExecuted::kSize);

    const OrderExecuted m = decode<OrderExecuted>(raw.data());
    check_header(m.h);
    CHECK(m.order_ref == 256);
    CHECK(m.executed_shares == 50);
    CHECK(m.match_number == 7);

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: Order Executed With Price (C)", "[itch][wire]")
{
    const auto raw = bytes({
        'C', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, // 11 order reference = 256
        0x00, 0x00, 0x00, 0x32,                         // 19 executed shares = 50
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, // 23 match number = 7
        'N',                                            // 31 printable
        0x00, 0x01, 0x86, 0xA0,                         // 32 execution price = 100,000
    });
    REQUIRE(raw.size() == OrderExecutedWithPrice::kSize);

    const OrderExecutedWithPrice m = decode<OrderExecutedWithPrice>(raw.data());
    check_header(m.h);
    CHECK(m.order_ref == 256);
    CHECK(m.executed_shares == 50);
    CHECK(m.match_number == 7);
    CHECK(m.printable == 'N');
    CHECK(m.execution_price == 100'000);

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: Order Cancel (X) and Order Delete (D)", "[itch][wire]")
{
    const auto cancel_raw = bytes({
        'X', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, // 11 order reference = 9
        0x00, 0x00, 0x00, 0x19,                         // 19 cancelled shares = 25
    });
    REQUIRE(cancel_raw.size() == OrderCancel::kSize);
    const OrderCancel x = decode<OrderCancel>(cancel_raw.data());
    check_header(x.h);
    CHECK(x.order_ref == 9);
    CHECK(x.cancelled_shares == 25);
    CHECK(encode_body(x) == cancel_raw);

    const auto delete_raw = bytes({
        'D', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE, // 11 order reference
    });
    REQUIRE(delete_raw.size() == OrderDelete::kSize);
    const OrderDelete d = decode<OrderDelete>(delete_raw.data());
    check_header(d.h);
    CHECK(d.order_ref == 0xFFFFFFFFFFFFFFFEULL);
    CHECK(encode_body(d) == delete_raw);
}

TEST_CASE("golden bytes: Order Replace (U)", "[itch][wire]")
{
    const auto raw = bytes({
        'U', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0A, // 11 original order reference = 10
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0B, // 19 new order reference = 11
        0x00, 0x00, 0x00, 0xC8,                         // 27 shares = 200
        0x00, 0x0F, 0x42, 0xA4,                         // 31 price = 1,000,100
    });
    REQUIRE(raw.size() == OrderReplace::kSize);

    const OrderReplace m = decode<OrderReplace>(raw.data());
    check_header(m.h);
    CHECK(m.original_ref == 10);
    CHECK(m.new_ref == 11);
    CHECK(m.shares == 200);
    CHECK(m.price == 1'000'100);

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: Trade (P)", "[itch][wire]")
{
    const auto raw = bytes({
        'P', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 11 order reference = 0
        'B',                                            // 19 buy/sell
        0x00, 0x00, 0x03, 0xE8,                         // 20 shares = 1000
        'S', 'P', 'Y', ' ', ' ', ' ', ' ', ' ',         // 24 stock
        0x00, 0x2D, 0xC6, 0xC0,                         // 32 price = 3,000,000
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x39, // 36 match number = 12345
    });
    REQUIRE(raw.size() == Trade::kSize);

    const Trade m = decode<Trade>(raw.data());
    check_header(m.h);
    CHECK(m.order_ref == 0);
    CHECK(m.side == Side::Buy);
    CHECK(m.shares == 1000);
    CHECK(m.stock.view() == "SPY");
    CHECK(m.price == 3'000'000);
    CHECK(m.match_number == 12345);

    CHECK(encode_body(m) == raw);
}

TEST_CASE("golden bytes: System Event (S) and Stock Directory (R)", "[itch][wire]")
{
    const auto sys_raw = bytes({'S', 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 'Q'});
    REQUIRE(sys_raw.size() == SystemEvent::kSize);
    const SystemEvent s = decode<SystemEvent>(sys_raw.data());
    CHECK(s.h.locate == 0);
    CHECK(s.h.timestamp == kTime);
    CHECK(s.event_code == 'Q');
    CHECK(encode_body(s) == sys_raw);

    const auto dir_raw = bytes({
        'R', 0x12, 0x34, 0x00, 0x02, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        'A', 'A', 'P', 'L', ' ', ' ', ' ', ' ', // 11 stock
        'Q',                                    // 19 market category
        'N',                                    // 20 financial status
        0x00, 0x00, 0x00, 0x64,                 // 21 round lot size = 100
        'N',                                    // 25 round lots only
        'C',                                    // 26 issue classification
        'Z', ' ',                               // 27 issue sub-type
        'P',                                    // 29 authenticity
        'N',                                    // 30 short sale threshold
        'N',                                    // 31 IPO flag
        '1',                                    // 32 LULD reference price tier
        'N',                                    // 33 ETP flag
        0x00, 0x00, 0x00, 0x00,                 // 34 ETP leverage factor
        'N',                                    // 38 inverse indicator
    });
    REQUIRE(dir_raw.size() == StockDirectory::kSize);
    const StockDirectory r = decode<StockDirectory>(dir_raw.data());
    check_header(r.h);
    CHECK(r.stock.view() == "AAPL");
    CHECK(r.market_category == 'Q');
    CHECK(r.financial_status == 'N');
    CHECK(r.round_lot_size == 100);
    CHECK(r.round_lots_only == 'N');
    CHECK(r.issue_classification == 'C');
    CHECK(r.issue_subtype == std::array<char, 2>{'Z', ' '});
    CHECK(r.authenticity == 'P');
    CHECK(r.luld_tier == '1');
    CHECK(r.etp_leverage == 0);
    CHECK(r.inverse_indicator == 'N');
    CHECK(encode_body(r) == dir_raw);
}

// ---------------------------------------------------------------------------
// Round trips for every message type
// ---------------------------------------------------------------------------

namespace {

/// Archive that fills a message with random but valid field values.
class Randomizer {
public:
    explicit Randomizer(Rng& rng) : rng_(rng) {}

    void operator()(Header& h)
    {
        h.locate = static_cast<std::uint16_t>(rng_.next());
        h.tracking = static_cast<std::uint16_t>(rng_.next());
        h.timestamp = rng_.next() & 0xFFFF'FFFF'FFFFULL; // 48 bits on the wire
    }
    void operator()(std::uint16_t& v) { v = static_cast<std::uint16_t>(rng_.next()); }
    void operator()(std::uint32_t& v) { v = static_cast<std::uint32_t>(rng_.next()); }
    void operator()(std::uint64_t& v) { v = rng_.next(); }
    void operator()(char& c) { c = static_cast<char>('A' + rng_.below(26)); }
    void operator()(Side& s) { s = rng_.below(2) == 0 ? Side::Buy : Side::Sell; }
    template <std::size_t N>
    void operator()(std::array<char, N>& a)
    {
        for (char& c : a) {
            (*this)(c);
        }
    }
    void operator()(Symbol& s) { (*this)(s.chars); }

private:
    Rng& rng_;
};

template <class M>
struct Capture : NullHandler {
    using NullHandler::on;
    void on(const M& m)
    {
        got = m;
        ++count;
    }
    M got{};
    int count = 0;
};

} // namespace

TEMPLATE_TEST_CASE("every message type survives encode -> parse", "[itch][wire]", SystemEvent, StockDirectory,
                   StockTradingAction, RegShoRestriction, MarketParticipantPosition, MwcbDeclineLevel, MwcbStatus,
                   IpoQuotingPeriod, LuldAuctionCollar, OperationalHalt, AddOrder, AddOrderMpid, OrderExecuted,
                   OrderExecutedWithPrice, OrderCancel, OrderDelete, OrderReplace, Trade, CrossTrade, BrokenTrade,
                   Noii, Rpii, DirectListingPriceDiscovery)
{
    Rng rng(0xC0FFEE);
    for (int trial = 0; trial < 200; ++trial) {
        TestType original{};
        Randomizer randomizer(rng);
        TestType::fields(randomizer, original);

        std::vector<std::byte> framed;
        encode(framed, original);
        REQUIRE(framed.size() == TestType::kSize + kLengthPrefixSize);
        REQUIRE(static_cast<char>(framed[kLengthPrefixSize]) == TestType::kType);

        Capture<TestType> capture;
        const ParseResult result = parse(std::span<const std::byte>(framed), capture);

        REQUIRE(result.messages == 1);
        REQUIRE(result.unknown == 0);
        REQUIRE(result.malformed == 0);
        REQUIRE(result.consumed == framed.size());
        REQUIRE(capture.count == 1);
        REQUIRE(capture.got == original);
    }
}

TEST_CASE("message type bytes are all distinct", "[itch][wire]")
{
    const std::array<char, 23> types{
        SystemEvent::kType,        StockDirectory::kType,         StockTradingAction::kType,
        RegShoRestriction::kType,  MarketParticipantPosition::kType, MwcbDeclineLevel::kType,
        MwcbStatus::kType,         IpoQuotingPeriod::kType,       LuldAuctionCollar::kType,
        OperationalHalt::kType,    AddOrder::kType,               AddOrderMpid::kType,
        OrderExecuted::kType,      OrderExecutedWithPrice::kType, OrderCancel::kType,
        OrderDelete::kType,        OrderReplace::kType,           Trade::kType,
        CrossTrade::kType,         BrokenTrade::kType,            Noii::kType,
        Rpii::kType,               DirectListingPriceDiscovery::kType};
    for (std::size_t i = 0; i < types.size(); ++i) {
        for (std::size_t j = i + 1; j < types.size(); ++j) {
            CHECK(types[i] != types[j]);
        }
    }
}

TEST_CASE("Symbol trims padding and truncates long tickers", "[itch][wire]")
{
    CHECK(Symbol("AAPL").view() == "AAPL");
    CHECK(Symbol("").view().empty());
    CHECK(Symbol("ABCDEFGH").view() == "ABCDEFGH");
    CHECK(Symbol("ABCDEFGHIJ").view() == "ABCDEFGH");
    CHECK(Symbol("BRK A").view() == "BRK A"); // interior spaces are kept
}
