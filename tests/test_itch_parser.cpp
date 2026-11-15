#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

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
