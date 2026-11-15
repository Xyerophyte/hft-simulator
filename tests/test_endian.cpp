#include <array>
#include <cstddef>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/endian.hpp"

using namespace hftsim;

TEST_CASE("byteswap reverses byte order", "[endian]")
{
    STATIC_REQUIRE(byteswap(std::uint16_t{0x1234}) == 0x3412);
    STATIC_REQUIRE(byteswap(std::uint32_t{0x12345678}) == 0x78563412u);
    STATIC_REQUIRE(byteswap(std::uint64_t{0x0102030405060708ULL}) == 0x0807060504030201ULL);
    STATIC_REQUIRE(byteswap(byteswap(std::uint64_t{0xDEADBEEFCAFEF00DULL})) == 0xDEADBEEFCAFEF00DULL);
}

TEST_CASE("big-endian loads read the most significant byte first", "[endian]")
{
    const std::array<std::byte, 8> bytes{std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04},
                                         std::byte{0x05}, std::byte{0x06}, std::byte{0x07}, std::byte{0x08}};

    REQUIRE(load_be<std::uint16_t>(bytes.data()) == 0x0102);
    REQUIRE(load_be<std::uint32_t>(bytes.data()) == 0x01020304u);
    REQUIRE(load_be<std::uint64_t>(bytes.data()) == 0x0102030405060708ULL);
    REQUIRE(load_be48(bytes.data()) == 0x010203040506ULL);

    // Unaligned reads are fine.
    REQUIRE(load_be<std::uint32_t>(bytes.data() + 1) == 0x02030405u);
    REQUIRE(load_be48(bytes.data() + 1) == 0x020304050607ULL);
}

TEST_CASE("big-endian stores round-trip through loads", "[endian]")
{
    std::array<std::byte, 16> buf{};

    store_be<std::uint16_t>(buf.data() + 1, 0xBEEF);
    REQUIRE(buf[1] == std::byte{0xBE});
    REQUIRE(buf[2] == std::byte{0xEF});
    REQUIRE(load_be<std::uint16_t>(buf.data() + 1) == 0xBEEF);

    store_be<std::uint32_t>(buf.data() + 3, 0xCAFEF00Du);
    REQUIRE(load_be<std::uint32_t>(buf.data() + 3) == 0xCAFEF00Du);

    store_be<std::uint64_t>(buf.data() + 7, 0x1122334455667788ULL);
    REQUIRE(load_be<std::uint64_t>(buf.data() + 7) == 0x1122334455667788ULL);

    store_be48(buf.data(), 0xA1B2C3D4E5F6ULL);
    REQUIRE(buf[0] == std::byte{0xA1});
    REQUIRE(buf[5] == std::byte{0xF6});
    REQUIRE(load_be48(buf.data()) == 0xA1B2C3D4E5F6ULL);
}
