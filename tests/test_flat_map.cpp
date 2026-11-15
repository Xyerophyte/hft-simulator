#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/flat_map.hpp"
#include "hftsim/util/rng.hpp"

using namespace hftsim;

TEST_CASE("FlatMap64: insert, find, erase", "[flat_map]")
{
    FlatMap64 map;
    CHECK(map.empty());
    CHECK(map.find(1) == FlatMap64::npos);
    CHECK(map.erase(1) == FlatMap64::npos);

    CHECK(map.insert(1, 10));
    CHECK(map.insert(2, 20));
    CHECK(map.size() == 2);
    CHECK(map.find(1) == 10);
    CHECK(map.find(2) == 20);
    CHECK(map.contains(2));
    CHECK_FALSE(map.contains(3));

    // No overwrite on duplicate insert.
    CHECK_FALSE(map.insert(1, 99));
    CHECK(map.find(1) == 10);
    CHECK(map.size() == 2);

    CHECK(map.erase(1) == 10);
    CHECK(map.find(1) == FlatMap64::npos);
    CHECK(map.find(2) == 20);
    CHECK(map.size() == 1);

    // A key can be reinserted after erase.
    CHECK(map.insert(1, 11));
    CHECK(map.find(1) == 11);
}

TEST_CASE("FlatMap64: extreme keys and value 0", "[flat_map]")
{
    FlatMap64 map;
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();

    CHECK(map.insert(0, 0));
    CHECK(map.insert(max, 1));
    CHECK(map.find(0) == 0);
    CHECK(map.find(max) == 1);
    CHECK(map.erase(0) == 0);
    CHECK(map.find(0) == FlatMap64::npos);
    CHECK(map.find(max) == 1);
}

TEST_CASE("FlatMap64: grows and keeps every element", "[flat_map]")
{
    FlatMap64 map(4);
    const std::size_t initial_capacity = map.capacity();
    const std::uint32_t n = 200'000;

    for (std::uint32_t i = 0; i < n; ++i) {
        REQUIRE(map.insert(1'000'000ULL + i, i));
    }
    CHECK(map.size() == n);
    CHECK(map.capacity() > initial_capacity);
    CHECK(map.capacity() >= 2 * static_cast<std::size_t>(n)); // load factor <= 1/2

    for (std::uint32_t i = 0; i < n; ++i) {
        REQUIRE(map.find(1'000'000ULL + i) == i);
    }
    CHECK(map.find(999'999) == FlatMap64::npos);
    CHECK(map.find(1'000'000ULL + n) == FlatMap64::npos);
}

TEST_CASE("FlatMap64: clear and reserve", "[flat_map]")
{
    FlatMap64 map;
    for (std::uint32_t i = 0; i < 100; ++i) {
        map.insert(i, i);
    }
    map.clear();
    CHECK(map.empty());
    CHECK(map.find(5) == FlatMap64::npos);
    CHECK(map.insert(5, 50));

    map.reserve(10'000);
    const std::size_t cap = map.capacity();
    CHECK(cap >= 20'000);
    CHECK(map.find(5) == 50); // survives the rehash
    for (std::uint32_t i = 100; i < 10'000; ++i) {
        map.insert(i, i);
    }
    CHECK(map.capacity() == cap); // no further growth needed
}

namespace {

/// Random inserts, erases and lookups, checked against std::unordered_map
/// after every operation.
void differential(std::size_t expected_elements, std::uint64_t key_space, std::uint64_t key_stride, int operations,
                  std::uint64_t seed)
{
    FlatMap64 map(expected_elements);
    std::unordered_map<std::uint64_t, std::uint32_t> reference;
    Rng rng(seed);

    for (int op = 0; op < operations; ++op) {
        const std::uint64_t key = (rng.next() % key_space) * key_stride;
        const std::uint32_t action = rng.below(10);

        if (action < 5) {
            const auto value = static_cast<std::uint32_t>(rng.below(1'000'000));
            const bool inserted = map.insert(key, value);
            const bool expected = reference.emplace(key, value).second;
            REQUIRE(inserted == expected);
        } else if (action < 9) {
            const std::uint32_t removed = map.erase(key);
            const auto it = reference.find(key);
            if (it == reference.end()) {
                REQUIRE(removed == FlatMap64::npos);
            } else {
                REQUIRE(removed == it->second);
                reference.erase(it);
            }
        } else {
            const auto it = reference.find(key);
            REQUIRE(map.find(key) == (it == reference.end() ? FlatMap64::npos : it->second));
        }
        REQUIRE(map.size() == reference.size());
    }

    // Everything the reference holds must still be findable, and nothing else.
    for (const auto& [key, value] : reference) {
        REQUIRE(map.find(key) == value);
    }
    for (std::uint64_t k = 0; k < key_space; ++k) {
        const std::uint64_t key = k * key_stride;
        REQUIRE(map.contains(key) == (reference.count(key) != 0));
    }
}

} // namespace

TEST_CASE("FlatMap64: matches std::unordered_map under random churn", "[flat_map]")
{
    SECTION("tiny table: long probe runs that wrap around the end of the array")
    {
        // At most 8 distinct keys in a 16-slot table.
        differential(8, 8, 1, 200'000, 1);
    }
    SECTION("sequential keys, like ITCH order references")
    {
        differential(64, 5'000, 1, 300'000, 2);
    }
    SECTION("keys that differ only in their high bits")
    {
        differential(64, 2'000, std::uint64_t{1} << 40, 200'000, 3);
    }
    SECTION("keys with a large common factor")
    {
        differential(64, 2'000, 1'000'003, 200'000, 4);
    }
}

TEST_CASE("FlatMap64: erase keeps later elements of the same probe run reachable", "[flat_map]")
{
    // Fill a small table to its load limit, then erase in several orders and
    // confirm the survivors after every single erase.
    for (std::uint64_t seed = 0; seed < 50; ++seed) {
        FlatMap64 map(8);
        Rng rng(seed);
        std::vector<std::uint64_t> keys;
        while (keys.size() < 8) {
            const std::uint64_t key = rng.next();
            if (map.insert(key, static_cast<std::uint32_t>(keys.size()))) {
                keys.push_back(key);
            }
        }
        REQUIRE(map.capacity() == 16);

        std::vector<bool> alive(keys.size(), true);
        for (std::size_t removed = 0; removed < keys.size(); ++removed) {
            std::size_t victim = rng.below(static_cast<std::uint32_t>(keys.size()));
            while (!alive[victim]) {
                victim = (victim + 1) % keys.size();
            }
            REQUIRE(map.erase(keys[victim]) == victim);
            alive[victim] = false;

            for (std::size_t i = 0; i < keys.size(); ++i) {
                REQUIRE(map.find(keys[i]) == (alive[i] ? static_cast<std::uint32_t>(i) : FlatMap64::npos));
            }
        }
        REQUIRE(map.empty());
    }
}
