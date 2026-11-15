#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/book/itch_book_handler.hpp"
#include "hftsim/itch/generator.hpp"
#include "hftsim/itch/parser.hpp"

using namespace hftsim;
using namespace hftsim::itch;

namespace {

/// Applies the stream to a fresh BookBuilder and checks, after every message,
/// the properties a real feed guarantees.
struct CheckingHandler : NullHandler {
    using NullHandler::on;

    explicit CheckingHandler(BookBuilder& b) : inner(b) {}

    template <class M>
    void apply(const M& m)
    {
        if (m.h.timestamp < last_timestamp) {
            ++time_went_backwards;
        }
        last_timestamp = m.h.timestamp;
        inner.on(m);
        if (inner.builder.book(m.h.locate).crossed_or_locked()) {
            ++crossed;
        }
        ++order_messages;
    }

    void on(const AddOrder& m) { apply(m); }
    void on(const AddOrderMpid& m) { apply(m); }
    void on(const OrderExecuted& m) { apply(m); }
    void on(const OrderExecutedWithPrice& m) { apply(m); }
    void on(const OrderCancel& m) { apply(m); }
    void on(const OrderDelete& m) { apply(m); }
    void on(const OrderReplace& m) { apply(m); }
    void on(const StockDirectory&) { ++directories; }
    void on(const SystemEvent& m) { events.push_back(m.event_code); }
    void on(const Trade&) { ++hidden_trades; }

    ItchBookHandler inner;
    Timestamp last_timestamp = 0;
    std::uint64_t order_messages = 0;
    std::uint64_t time_went_backwards = 0;
    std::uint64_t crossed = 0;
    std::uint64_t directories = 0;
    std::uint64_t hidden_trades = 0;
    std::vector<char> events;
};

bool same_levels(const OrderBook& a, const OrderBook& b, Side side)
{
    const auto la = a.levels(side);
    const auto lb = b.levels(side);
    if (la.size() != lb.size()) {
        return false;
    }
    for (std::size_t i = 0; i < la.size(); ++i) {
        if (la[i].price != lb[i].price || la[i].qty != lb[i].qty || la[i].order_count != lb[i].order_count) {
            return false;
        }
    }
    return true;
}

} // namespace

TEST_CASE("generator: same seed gives identical bytes, different seed differs", "[generator]")
{
    GeneratorConfig config;
    config.order_messages = 5'000;
    config.seed = 123;

    const std::vector<std::byte> a = generate(config);
    const std::vector<std::byte> b = generate(config);
    CHECK(a == b);

    config.seed = 124;
    const std::vector<std::byte> c = generate(config);
    CHECK(a != c);
}

TEST_CASE("generator: output does not depend on how it is chunked", "[generator]")
{
    GeneratorConfig config;
    config.order_messages = 5'000;

    const std::vector<std::byte> whole = generate(config);

    Generator generator(config);
    std::vector<std::byte> pieces;
    while (generator.next(pieces, 17)) {
    }
    CHECK(pieces == whole);
    CHECK_FALSE(generator.next(pieces, 17)); // finished: nothing more is appended
    CHECK(pieces == whole);
}

TEST_CASE("generator: the stream is a valid, consistent ITCH feed", "[generator]")
{
    GeneratorConfig config;
    config.seed = 99;
    config.symbols = 5;
    config.order_messages = 200'000;

    Generator generator(config);
    std::vector<std::byte> stream;
    while (generator.next(stream, 50'000)) {
    }

    BookBuilder rebuilt;
    CheckingHandler handler(rebuilt);
    const ParseResult result = parse(std::span<const std::byte>(stream), handler);

    // Framing and typing.
    CHECK(result.consumed == stream.size());
    CHECK(result.unknown == 0);
    CHECK(result.malformed == 0);

    // Administrative messages.
    CHECK(handler.directories == config.symbols);
    CHECK(handler.events == std::vector<char>{'O', 'S', 'Q', 'M', 'E', 'C'});
    CHECK(handler.hidden_trades > 0);

    // Roughly the requested amount of order flow (seeding adds a little).
    CHECK(handler.order_messages + handler.hidden_trades >= config.order_messages);
    CHECK(handler.order_messages + handler.hidden_trades < config.order_messages + 1'000);

    // Every event referred to a live order and stayed within its size.
    const BookBuilder::Stats& stats = rebuilt.stats();
    CHECK(stats.unknown_refs == 0);
    CHECK(stats.duplicate_refs == 0);
    CHECK(stats.zero_qty_adds == 0);
    CHECK(stats.overfills == 0);

    // Every event type occurs.
    CHECK(stats.adds > 0);
    CHECK(stats.executions > 0);
    CHECK(stats.cancels > 0);
    CHECK(stats.deletes > 0);
    CHECK(stats.replaces > 0);

    // Feed-level guarantees.
    CHECK(handler.time_went_backwards == 0);
    CHECK(handler.crossed == 0);
    CHECK(handler.last_timestamp <= config.end);

    // The rebuilt books are structurally sound and identical to the
    // generator's own view of what it described.
    for (std::uint32_t i = 1; i <= config.symbols; ++i) {
        const auto locate = static_cast<std::uint16_t>(i);
        CAPTURE(locate);
        const OrderBook& book = rebuilt.book(locate);
        REQUIRE(book.check_invariants(rebuilt.pool()));
        CHECK(book.best(Side::Buy) != nullptr);
        CHECK(book.best(Side::Sell) != nullptr);
        CHECK(same_levels(book, generator.books().book(locate), Side::Buy));
        CHECK(same_levels(book, generator.books().book(locate), Side::Sell));
    }
    CHECK(rebuilt.live_orders() == generator.books().live_orders());
}

TEST_CASE("generator: rejects impossible configurations", "[generator]")
{
    GeneratorConfig config;

    config.symbols = 0;
    CHECK_THROWS(Generator(config));
    config.symbols = 4;

    config.tick = 0;
    CHECK_THROWS(Generator(config));
    config.tick = 100;

    config.initial_mid = 500; // five ticks: no room for a book
    CHECK_THROWS(Generator(config));
    config.initial_mid = 1'000'000;

    config.end = config.start;
    CHECK_THROWS(Generator(config));
}
