// Micro-benchmarks (Google Benchmark) for the two data-structure choices
// that DESIGN.md argues for:
//
//   * FlatMap64 against std::unordered_map as the order-reference index
//   * the sorted-vector price ladder against a std::map of price levels
//
// Each pair runs the same workload: the insert/lookup/erase churn of a live
// order book, with orders arriving in reference order and leaving at random.

#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

#include <benchmark/benchmark.h>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/flat_map.hpp"
#include "hftsim/util/rng.hpp"

using namespace hftsim;

namespace {

// --- order-reference index ---------------------------------------------------

/// Keep `live` orders resident; each iteration looks one up, erases it and
/// inserts a new one with the next reference number.
template <class Insert, class Find, class Erase>
void index_churn(benchmark::State& state, Insert&& insert, Find&& find, Erase&& erase)
{
    const auto live = static_cast<std::size_t>(state.range(0));
    std::vector<std::uint64_t> refs(live);
    std::uint64_t next_ref = 1;
    for (std::size_t i = 0; i < live; ++i) {
        refs[i] = next_ref++;
        insert(refs[i], static_cast<std::uint32_t>(i));
    }
    Rng rng(1);
    std::uint64_t sink = 0;
    for (auto _ : state) {
        const std::size_t slot = rng.below(static_cast<std::uint32_t>(live));
        sink += find(refs[slot]);
        erase(refs[slot]);
        refs[slot] = next_ref++;
        insert(refs[slot], static_cast<std::uint32_t>(slot));
    }
    benchmark::DoNotOptimize(sink);
    state.SetItemsProcessed(state.iterations());
}

void BM_Index_FlatMap64(benchmark::State& state)
{
    FlatMap64 map(static_cast<std::size_t>(state.range(0)));
    index_churn(
        state, [&](std::uint64_t k, std::uint32_t v) { map.insert(k, v); },
        [&](std::uint64_t k) { return map.find(k); }, [&](std::uint64_t k) { map.erase(k); });
}

void BM_Index_UnorderedMap(benchmark::State& state)
{
    std::unordered_map<std::uint64_t, std::uint32_t> map;
    map.reserve(static_cast<std::size_t>(state.range(0)) * 2);
    index_churn(
        state, [&](std::uint64_t k, std::uint32_t v) { map.emplace(k, v); },
        [&](std::uint64_t k) { return map.find(k)->second; }, [&](std::uint64_t k) { map.erase(k); });
}

BENCHMARK(BM_Index_FlatMap64)->Arg(1 << 10)->Arg(1 << 16)->Arg(1 << 20)->Arg(1 << 22);
BENCHMARK(BM_Index_UnorderedMap)->Arg(1 << 10)->Arg(1 << 16)->Arg(1 << 20)->Arg(1 << 22);

// --- price ladder ------------------------------------------------------------

/// Offsets from the touch, in ticks, with most of the mass near zero, like
/// real order flow.
std::uint32_t ticks_from_touch(Rng& rng)
{
    const std::uint32_t r = rng.below(100);
    if (r < 60) {
        return rng.below(3);
    }
    if (r < 90) {
        return 3 + rng.below(10);
    }
    return 13 + rng.below(200);
}

/// One book, `live` resting orders; each iteration deletes a random order and
/// adds a new one at a random distance from the touch.
void BM_Ladder_SortedVector(benchmark::State& state)
{
    const auto live = static_cast<std::size_t>(state.range(0));
    BookBuilder builder(live * 2);
    Rng rng(2);
    std::vector<std::uint64_t> refs(live);
    std::uint64_t next_ref = 1;
    const auto add = [&](std::size_t slot) {
        const Side side = rng.below(2) == 0 ? Side::Buy : Side::Sell;
        const std::uint32_t offset = 100 * ticks_from_touch(rng);
        const std::uint32_t price = side == Side::Buy ? 1'000'000 - offset : 1'000'100 + offset;
        refs[slot] = next_ref++;
        builder.add(1, refs[slot], side, 100, price);
    };
    for (std::size_t i = 0; i < live; ++i) {
        add(i);
    }
    for (auto _ : state) {
        const std::size_t slot = rng.below(static_cast<std::uint32_t>(live));
        builder.remove(refs[slot]);
        add(slot);
    }
    state.SetItemsProcessed(state.iterations() * 2);
}

/// The same book with one thing changed: price levels live in a std::map
/// instead of a sorted vector. Order storage, the reference index and the
/// per-level FIFO queues are identical to the real book, so the difference
/// between the two benchmarks is the ladder container and nothing else.
class MapLadderBook {
public:
    explicit MapLadderBook(std::size_t expected) : index_(expected), pool_(expected) {}

    void add(std::uint64_t ref, Side side, std::uint32_t shares, std::uint32_t price)
    {
        const std::uint32_t idx = pool_.allocate();
        index_.insert(ref, idx);
        OrderNode& node = pool_[idx];
        node.seq = next_seq_++;
        node.price = price;
        node.qty = shares;
        node.side = side;

        Level& level = (side == Side::Buy ? bids_ : asks_)[price];
        level.price = price;
        node.prev = level.tail;
        node.next = kNullIndex;
        if (level.tail != kNullIndex) {
            pool_[level.tail].next = idx;
        } else {
            level.head = idx;
        }
        level.tail = idx;
        level.qty += shares;
        ++level.order_count;
    }

    void remove(std::uint64_t ref)
    {
        const std::uint32_t idx = index_.erase(ref);
        const OrderNode& node = pool_[idx];
        auto& levels = node.side == Side::Buy ? bids_ : asks_;
        const auto it = levels.find(node.price);
        Level& level = it->second;
        if (node.prev != kNullIndex) {
            pool_[node.prev].next = node.next;
        } else {
            level.head = node.next;
        }
        if (node.next != kNullIndex) {
            pool_[node.next].prev = node.prev;
        } else {
            level.tail = node.prev;
        }
        level.qty -= node.qty;
        if (--level.order_count == 0) {
            levels.erase(it);
        }
        pool_.release(idx);
    }

private:
    FlatMap64 index_;
    OrderPool pool_;
    std::map<std::uint32_t, Level> bids_;
    std::map<std::uint32_t, Level> asks_;
    std::uint64_t next_seq_ = 1;
};

void BM_Ladder_StdMap(benchmark::State& state)
{
    const auto live = static_cast<std::size_t>(state.range(0));
    MapLadderBook book(live * 2);
    Rng rng(2);
    std::vector<std::uint64_t> refs(live);
    std::uint64_t next_ref = 1;
    const auto add = [&](std::size_t slot) {
        const Side side = rng.below(2) == 0 ? Side::Buy : Side::Sell;
        const std::uint32_t offset = 100 * ticks_from_touch(rng);
        const std::uint32_t price = side == Side::Buy ? 1'000'000 - offset : 1'000'100 + offset;
        refs[slot] = next_ref++;
        book.add(refs[slot], side, 100, price);
    };
    for (std::size_t i = 0; i < live; ++i) {
        add(i);
    }
    for (auto _ : state) {
        const std::size_t slot = rng.below(static_cast<std::uint32_t>(live));
        book.remove(refs[slot]);
        add(slot);
    }
    state.SetItemsProcessed(state.iterations() * 2);
}

// A few hundred to a few thousand resting orders is the size of one liquid
// security's book.
BENCHMARK(BM_Ladder_SortedVector)->Arg(1 << 8)->Arg(1 << 10)->Arg(1 << 12)->Arg(1 << 14);
BENCHMARK(BM_Ladder_StdMap)->Arg(1 << 8)->Arg(1 << 10)->Arg(1 << 12)->Arg(1 << 14);

} // namespace
