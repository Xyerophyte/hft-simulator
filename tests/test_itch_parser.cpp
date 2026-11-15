#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/book/itch_book_handler.hpp"
#include "hftsim/itch/generator.hpp"
#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/itch/reader.hpp"
#include "hftsim/itch/wire.hpp"

using namespace hftsim;
using namespace hftsim::itch;

namespace {

struct Counter : NullHandler {
    using NullHandler::on;
    void on(const AddOrder& m)
    {
        ++adds;
        last_add_ref = m.order_ref;
    }
    void on(const OrderDelete&) { ++deletes; }
    void on(const OrderExecuted&) { ++executions; }

    std::uint64_t adds = 0;
    std::uint64_t deletes = 0;
    std::uint64_t executions = 0;
    std::uint64_t last_add_ref = 0;
};

/// Counts every message, whatever its type.
struct CountAll {
    template <class M>
    void on(const M&)
    {
        ++total;
    }
    std::uint64_t total = 0;
};

AddOrder make_add(std::uint64_t ref)
{
    AddOrder m;
    m.h.locate = 1;
    m.h.timestamp = 1000 + ref;
    m.order_ref = ref;
    m.side = Side::Buy;
    m.shares = 100;
    m.stock = Symbol("TEST");
    m.price = 1'000'000;
    return m;
}

OrderDelete make_delete(std::uint64_t ref)
{
    OrderDelete m;
    m.h.locate = 1;
    m.h.timestamp = 2000 + ref;
    m.order_ref = ref;
    return m;
}

std::vector<std::byte> three_messages()
{
    std::vector<std::byte> buf;
    encode(buf, make_add(1));
    encode(buf, make_add(2));
    encode(buf, make_delete(1));
    return buf;
}

void append_raw(std::vector<std::byte>& buf, std::uint16_t length, char type)
{
    buf.push_back(static_cast<std::byte>(length >> 8));
    buf.push_back(static_cast<std::byte>(length & 0xFF));
    if (length > 0) {
        buf.push_back(static_cast<std::byte>(type));
        buf.insert(buf.end(), static_cast<std::size_t>(length) - 1, std::byte{0});
    }
}

} // namespace

TEST_CASE("parser: empty input", "[itch][parser]")
{
    Counter counter;
    const ParseResult r = parse(std::span<const std::byte>{}, counter);
    CHECK(r.consumed == 0);
    CHECK(r.messages == 0);
}

TEST_CASE("parser: dispatches each message to its overload", "[itch][parser]")
{
    const std::vector<std::byte> buf = three_messages();
    Counter counter;
    const ParseResult r = parse(std::span<const std::byte>(buf), counter);

    CHECK(r.consumed == buf.size());
    CHECK(r.messages == 3);
    CHECK(r.unknown == 0);
    CHECK(r.malformed == 0);
    CHECK(counter.adds == 2);
    CHECK(counter.deletes == 1);
    CHECK(counter.executions == 0);
    CHECK(counter.last_add_ref == 2);
}

TEST_CASE("parser: stops cleanly at any truncation point and resumes", "[itch][parser]")
{
    const std::vector<std::byte> buf = three_messages();
    const std::size_t first = AddOrder::kSize + kLengthPrefixSize;
    const std::size_t second = 2 * first;

    for (std::size_t cut = 0; cut <= buf.size(); ++cut) {
        CAPTURE(cut);
        Counter counter;

        // First read: only `cut` bytes are available.
        const ParseResult a = parse(std::span<const std::byte>(buf.data(), cut), counter);

        // Only whole messages are consumed.
        const std::size_t expected_consumed = cut >= buf.size() ? buf.size() : cut >= second ? second : cut >= first ? first : 0;
        REQUIRE(a.consumed == expected_consumed);
        REQUIRE(a.malformed == 0);
        REQUIRE(a.unknown == 0);

        // Second read: everything from where the first stopped.
        const ParseResult b =
            parse(std::span<const std::byte>(buf.data() + a.consumed, buf.size() - a.consumed), counter);
        REQUIRE(a.consumed + b.consumed == buf.size());
        REQUIRE(a.messages + b.messages == 3);
        REQUIRE(counter.adds == 2);
        REQUIRE(counter.deletes == 1);
    }
}

TEST_CASE("parser: unknown message types are skipped using the length prefix", "[itch][parser]")
{
    std::vector<std::byte> buf;
    encode(buf, make_add(1));
    append_raw(buf, 7, 'z'); // not an ITCH 5.0 type
    encode(buf, make_add(2));

    Counter counter;
    const ParseResult r = parse(std::span<const std::byte>(buf), counter);
    CHECK(r.consumed == buf.size());
    CHECK(r.messages == 2);
    CHECK(r.unknown == 1);
    CHECK(r.malformed == 0);
    CHECK(counter.adds == 2);
}

TEST_CASE("parser: a known type with the wrong length is rejected, not decoded", "[itch][parser]")
{
    std::vector<std::byte> buf;
    append_raw(buf, static_cast<std::uint16_t>(AddOrder::kSize - 1), 'A'); // one byte short
    append_raw(buf, static_cast<std::uint16_t>(AddOrder::kSize + 1), 'A'); // one byte long
    append_raw(buf, 0, 'A');                                               // zero-length frame
    encode(buf, make_add(5));

    Counter counter;
    const ParseResult r = parse(std::span<const std::byte>(buf), counter);
    CHECK(r.consumed == buf.size());
    CHECK(r.malformed == 3);
    CHECK(r.messages == 1);
    CHECK(counter.adds == 1);
    CHECK(counter.last_add_ref == 5);
}

TEST_CASE("StreamReader: chunked reading gives the same result as one in-memory parse", "[itch][parser]")
{
    GeneratorConfig config;
    config.seed = 7;
    config.symbols = 3;
    config.order_messages = 20'000;
    const std::vector<std::byte> stream = generate(config);

    CountAll in_memory;
    const ParseResult expected = parse(std::span<const std::byte>(stream), in_memory);
    REQUIRE(expected.consumed == stream.size());
    REQUIRE(expected.messages > 20'000);

    std::FILE* file = std::tmpfile();
    REQUIRE(file != nullptr);
    REQUIRE(std::fwrite(stream.data(), 1, stream.size(), file) == stream.size());

    SECTION("clean file")
    {
        std::rewind(file);
        // The smallest allowed buffer forces many chunk boundaries to fall
        // in the middle of messages.
        StreamReader reader(file, StreamReader::kMinBufferSize);
        CountAll streamed;
        const StreamResult r = reader.run(streamed);

        CHECK(r.bytes_read == stream.size());
        CHECK(r.trailing_bytes == 0);
        CHECK(r.parse.messages == expected.messages);
        CHECK(r.parse.consumed == stream.size());
        CHECK(streamed.total == in_memory.total);
    }

    SECTION("file cut off mid-message reports the leftover bytes")
    {
        const std::byte partial[3] = {std::byte{0x00}, std::byte{0x24}, std::byte{'A'}};
        REQUIRE(std::fwrite(partial, 1, sizeof(partial), file) == sizeof(partial));
        std::rewind(file);

        StreamReader reader(file, StreamReader::kMinBufferSize);
        CountAll streamed;
        const StreamResult r = reader.run(streamed);

        CHECK(r.parse.messages == expected.messages);
        CHECK(r.trailing_bytes == 3);
    }

    std::fclose(file);
}

// ---------------------------------------------------------------------------
// Lookahead (announcements of upcoming order messages)
// ---------------------------------------------------------------------------

namespace {

/// Records what the parser announces at each stage and checks every
/// announcement against the message that then arrives.
struct Announcements : NullHandler {
    using NullHandler::on;

    void prefetch(const Upcoming& u, Stage stage) { pending[static_cast<std::size_t>(stage)][u.ref].push_back(u); }

    /// The message announced as `expected` has arrived.
    void arrived(const Upcoming& expected)
    {
        ++dispatched;
        for (std::size_t s = 0; s < kStages; ++s) {
            if (!stage_enabled[s]) {
                continue;
            }
            std::deque<Upcoming>& queue = pending[s][expected.ref];
            if (queue.empty()) {
                ++unannounced;
                continue;
            }
            const Upcoming got = queue.front();
            queue.pop_front();
            if (got.type != expected.type || got.ref != expected.ref || got.new_ref != expected.new_ref) {
                ++wrong;
            }
        }
    }

    template <class M>
    static Upcoming describe(const M&, std::uint64_t ref, std::uint64_t new_ref = 0)
    {
        Upcoming u;
        u.type = M::kType;
        u.ref = ref;
        u.new_ref = new_ref;
        return u;
    }

    void on(const AddOrder& m) { arrived(describe(m, m.order_ref)); }
    void on(const AddOrderMpid& m) { arrived(describe(m, m.order_ref)); }
    void on(const OrderExecuted& m) { arrived(describe(m, m.order_ref)); }
    void on(const OrderExecutedWithPrice& m) { arrived(describe(m, m.order_ref)); }
    void on(const OrderCancel& m) { arrived(describe(m, m.order_ref)); }
    void on(const OrderDelete& m) { arrived(describe(m, m.order_ref)); }
    void on(const OrderReplace& m) { arrived(describe(m, m.original_ref, m.new_ref)); }

    /// Announcements that were never followed by their message.
    [[nodiscard]] std::uint64_t leftover() const
    {
        std::uint64_t n = 0;
        for (const auto& stage : pending) {
            for (const auto& [ref, queue] : stage) {
                n += queue.size();
            }
        }
        return n;
    }

    bool stage_enabled[kStages] = {true, true};
    std::unordered_map<std::uint64_t, std::deque<Upcoming>> pending[kStages];
    std::uint64_t dispatched = 0;
    std::uint64_t unannounced = 0;
    std::uint64_t wrong = 0;
};

static_assert(PrefetchingHandler<Announcements>);
static_assert(!PrefetchingHandler<Counter>);

std::vector<std::byte> small_stream()
{
    GeneratorConfig config;
    config.seed = 31;
    config.symbols = 2;
    config.order_messages = 3'000;
    return generate(config);
}

} // namespace

TEST_CASE("lookahead: every order message is announced once per stage, correctly, before it arrives",
          "[itch][parser][prefetch]")
{
    const std::vector<std::byte> stream = small_stream();

    // Distances including zero (stage off), one, the near stage further ahead
    // than the far one, and far beyond anything the stream needs.
    const LookaheadDistances cases[] = {{16, 4}, {1, 1}, {2, 7}, {64, 32}, {5000, 5000}, {8, 0}, {0, 3}, {0, 0}};
    for (const LookaheadDistances& d : cases) {
        CAPTURE(d.far, d.near);
        Announcements handler;
        handler.stage_enabled[0] = d.far > 0;
        handler.stage_enabled[1] = d.near > 0;

        Cursor cursor{std::span<const std::byte>(stream)};
        cursor.set_lookahead(d);
        std::uint64_t messages = 0;
        while (cursor.has_next()) {
            cursor.next(handler);
            ++messages;
        }

        CHECK(cursor.position() == stream.data() + stream.size());
        CHECK(messages > 3'000);
        CHECK(handler.dispatched >= 3'000 - 100); // all but the few non-displayed trades
        CHECK(handler.unannounced == 0);
        CHECK(handler.wrong == 0);
        CHECK(handler.leftover() == 0);
    }
}

TEST_CASE("lookahead: stays inside the buffer at every truncation point", "[itch][parser][prefetch]")
{
    // The buffer handed to the cursor is an exact-size copy, so under
    // AddressSanitizer any read past its end fails the test run.
    const std::vector<std::byte> stream = small_stream();
    const std::size_t limit = 4'000; // the first ~110 messages, cut at every byte

    for (std::size_t cut = 0; cut <= limit; ++cut) {
        const std::vector<std::byte> truncated(stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(cut));
        Announcements handler;
        Cursor cursor{std::span<const std::byte>(truncated)};
        while (cursor.has_next()) {
            cursor.next(handler);
        }
        // Only whole messages were consumed, each one announced first, and
        // nothing was announced from the incomplete tail.
        REQUIRE(handler.unannounced == 0);
        REQUIRE(handler.wrong == 0);
        REQUIRE(handler.leftover() == 0);
        REQUIRE(static_cast<std::size_t>(cursor.position() - truncated.data()) <= cut);
    }
}

TEST_CASE("lookahead: malformed and zero-length frames are skipped, not announced", "[itch][parser][prefetch]")
{
    std::vector<std::byte> buf;
    encode(buf, make_add(1));
    append_raw(buf, 0, 'A');                                               // zero-length frame
    append_raw(buf, 5, 'D');                                               // a delete too short to hold a reference
    append_raw(buf, static_cast<std::uint16_t>(AddOrder::kSize + 1), 'A'); // an add of the wrong size
    append_raw(buf, 7, 'z');                                               // unknown type
    encode(buf, make_add(2));
    encode(buf, make_delete(1));

    Announcements handler;
    const ParseResult r = parse(std::span<const std::byte>(buf), handler);
    CHECK(r.consumed == buf.size());
    CHECK(r.messages == 3);
    CHECK(r.malformed == 3);
    CHECK(r.unknown == 1);
    CHECK(handler.dispatched == 3);
    CHECK(handler.unannounced == 0);
    CHECK(handler.wrong == 0);
    CHECK(handler.leftover() == 0); // the malformed frames were never announced
}

TEST_CASE("prefetching builds exactly the same books", "[itch][parser][prefetch]")
{
    GeneratorConfig config;
    config.seed = 77;
    config.symbols = 6;
    config.order_messages = 150'000;
    const std::vector<std::byte> stream = generate(config);

    BookBuilder plain;
    ItchBookHandler plain_handler(plain);
    const ParseResult a = parse(std::span<const std::byte>(stream), plain_handler);

    BookBuilder hinted;
    PrefetchingItchBookHandler hinted_handler(hinted);
    const ParseResult b = parse(std::span<const std::byte>(stream), hinted_handler);

    CHECK(a.messages == b.messages);
    CHECK(a.consumed == b.consumed);
    CHECK(plain.live_orders() == hinted.live_orders());
    CHECK(plain.next_seq() == hinted.next_seq());
    CHECK(plain.stats().adds == hinted.stats().adds);
    CHECK(plain.stats().executions == hinted.stats().executions);
    CHECK(plain.stats().unknown_refs == 0);
    CHECK(hinted.stats().unknown_refs == 0);

    for (std::uint32_t i = 1; i <= config.symbols; ++i) {
        const auto locate = static_cast<std::uint16_t>(i);
        for (const Side side : {Side::Buy, Side::Sell}) {
            const auto x = plain.book(locate).levels(side);
            const auto y = hinted.book(locate).levels(side);
            REQUIRE(x.size() == y.size());
            for (std::size_t n = 0; n < x.size(); ++n) {
                REQUIRE(x[n].price == y[n].price);
                REQUIRE(x[n].qty == y[n].qty);
                REQUIRE(x[n].order_count == y[n].order_count);
            }
        }
        REQUIRE(hinted.book(locate).check_invariants(hinted.pool()));
    }
}

TEST_CASE("book hints are safe for orders that do not exist", "[book][prefetch]")
{
    BookBuilder b;
    b.add(1, 10, Side::Buy, 100, 10'000);

    // None of these may crash or change anything.
    b.prefetch_index(999);
    b.prefetch_order(999);
    b.prefetch_index(10);
    b.prefetch_order(10);

    CHECK(b.live_orders() == 1);
    CHECK(b.stats().unknown_refs == 0);
    CHECK(b.book(1).qty_at(Side::Buy, 10'000) == 100);
    CHECK(b.book(1).check_invariants(b.pool()));
}
