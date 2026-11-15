#pragma once

// Price levels for one security: the full depth, with every order in
// price-time (FIFO) priority.
//
// Layout
//   Each side is a std::vector<Level> sorted from the worst price to the best,
//   so the touch is the last element. Almost all order flow lands within a
//   few levels of the touch; with this layout those operations read and write
//   the end of one contiguous array, and adding or removing a level near the
//   touch moves only the few elements behind it. A node-based tree
//   (std::map) costs a pointer chase per step and an allocation per level.
//
//   Within a level, orders form a doubly linked FIFO queue threaded through
//   the OrderPool by index, so removing an order from the middle of a queue
//   (a cancel) is O(1).
//
// Finding a level probes a few entries back from the touch, then falls back
// to binary search, so orders far from the market still cost O(log levels).

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "hftsim/book/order_pool.hpp"
#include "hftsim/types.hpp"

namespace hftsim {

struct Level {
    std::uint64_t qty = 0;             ///< Total displayed shares at this price.
    std::uint32_t price = 0;           ///< 1/10,000 dollar.
    std::uint32_t order_count = 0;
    std::uint32_t head = kNullIndex;   ///< Oldest order: first to trade.
    std::uint32_t tail = kNullIndex;   ///< Newest order.
};

static_assert(sizeof(Level) == 24);

class OrderBook {
public:
    /// Append node `idx` to the back of the queue at its price. The node's
    /// side, price and qty must already be set.
    void add(OrderPool& pool, std::uint32_t idx)
    {
        OrderNode& node = pool[idx];
        assert(node.qty > 0);
        std::vector<Level>& levels = side(node.side);
        const std::size_t pos = locate(levels, node.side, node.price);
        if (pos == levels.size() || levels[pos].price != node.price) {
            Level fresh;
            fresh.price = node.price;
            levels.insert(levels.begin() + static_cast<std::ptrdiff_t>(pos), fresh);
        }
        Level& level = levels[pos];

        node.prev = level.tail;
        node.next = kNullIndex;
        if (level.tail != kNullIndex) {
            pool[level.tail].next = idx;
        } else {
            level.head = idx;
        }
        level.tail = idx;
        level.qty += node.qty;
        ++level.order_count;
    }

    /// Take `qty` shares off node `idx`, which keeps its place in the queue.
    /// `qty` must be less than the node's remaining quantity; use remove()
    /// to take an order out entirely.
    void reduce(OrderPool& pool, std::uint32_t idx, std::uint32_t qty) noexcept
    {
        OrderNode& node = pool[idx];
        assert(qty < node.qty);
        std::vector<Level>& levels = side(node.side);
        const std::size_t pos = locate(levels, node.side, node.price);
        assert(pos < levels.size() && levels[pos].price == node.price);
        levels[pos].qty -= qty;
        node.qty -= qty;
    }

    /// Unlink node `idx` from the book. The caller still owns the node.
    void remove(OrderPool& pool, std::uint32_t idx) noexcept
    {
        const OrderNode& node = pool[idx];
        std::vector<Level>& levels = side(node.side);
        const std::size_t pos = locate(levels, node.side, node.price);
        assert(pos < levels.size() && levels[pos].price == node.price);
        Level& level = levels[pos];

        if (node.prev != kNullIndex) {
            pool[node.prev].next = node.next;
        } else {
            level.head = node.next;
        }
        if (node.next != kNullIndex) {
            pool[node.next].prev = node.prev;
        } else {
            level.tail = node.prev;
        }
        level.qty -= node.qty;
        --level.order_count;

        if (level.order_count == 0) {
            levels.erase(levels.begin() + static_cast<std::ptrdiff_t>(pos));
        }
    }

    // --- queries -----------------------------------------------------------

    /// Levels of one side, ordered from the worst price to the best.
    [[nodiscard]] std::span<const Level> levels(Side s) const noexcept { return side(s); }

    [[nodiscard]] std::size_t depth(Side s) const noexcept { return side(s).size(); }

    /// The best level of a side, or nullptr if the side is empty.
    [[nodiscard]] const Level* best(Side s) const noexcept
    {
        const std::vector<Level>& v = side(s);
        return v.empty() ? nullptr : &v.back();
    }

    /// The n-th best level of a side (0 is the touch), or nullptr.
    [[nodiscard]] const Level* level_from_best(Side s, std::size_t n) const noexcept
    {
        const std::vector<Level>& v = side(s);
        return n < v.size() ? &v[v.size() - 1 - n] : nullptr;
    }

    /// The level at exactly `price`, or nullptr.
    [[nodiscard]] const Level* find_level(Side s, std::uint32_t price) const noexcept
    {
        const std::vector<Level>& v = side(s);
        const std::size_t pos = locate(v, s, price);
        return (pos < v.size() && v[pos].price == price) ? &v[pos] : nullptr;
    }

    /// Displayed shares resting at exactly `price` (0 if there is no level).
    [[nodiscard]] std::uint64_t qty_at(Side s, std::uint32_t price) const noexcept
    {
        const Level* level = find_level(s, price);
        return level != nullptr ? level->qty : 0;
    }

    [[nodiscard]] bool empty() const noexcept { return bids_.empty() && asks_.empty(); }

    /// True if both sides are quoted and the bid is at or above the ask.
    [[nodiscard]] bool crossed_or_locked() const noexcept
    {
        return !bids_.empty() && !asks_.empty() && bids_.back().price >= asks_.back().price;
    }

    /// Full structural check, for tests: levels strictly ordered and
    /// non-empty, queue links consistent, and per-level totals equal to the
    /// sum of their orders.
    [[nodiscard]] bool check_invariants(const OrderPool& pool) const noexcept
    {
        return check_side(pool, Side::Buy) && check_side(pool, Side::Sell);
    }

private:
    static constexpr std::size_t kLinearProbes = 8;

    /// Maps a price to a value that increases towards the touch on either
    /// side: bids improve upwards, asks improve downwards.
    [[nodiscard]] static constexpr std::uint32_t rank(Side s, std::uint32_t price) noexcept
    {
        return s == Side::Buy ? price : ~price;
    }

    /// Index of the level at `price`, or of the position where it belongs.
    [[nodiscard]] static std::size_t locate(const std::vector<Level>& levels, Side s, std::uint32_t price) noexcept
    {
        const std::uint32_t target = rank(s, price);
        const std::size_t n = levels.size();

        // Count, without branching, how many of the last few levels are at or
        // better than the target. The levels are sorted, so those are exactly
        // the trailing `at_or_better` entries. A loop with an early exit would
        // mispredict on almost every call, because which level an order hits
        // is close to random; this one has a fixed trip count.
        const std::size_t window = n < kLinearProbes ? n : kLinearProbes;
        std::size_t at_or_better = 0;
        for (std::size_t j = 0; j < window; ++j) {
            at_or_better += static_cast<std::size_t>(rank(s, levels[n - 1 - j].price) >= target);
        }
        if (at_or_better < window) {
            return n - at_or_better;
        }

        // Further from the touch than the window: binary search the rest.
        std::size_t lo = 0;
        std::size_t hi = n - window;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (rank(s, levels[mid].price) < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    [[nodiscard]] std::vector<Level>& side(Side s) noexcept { return s == Side::Buy ? bids_ : asks_; }
    [[nodiscard]] const std::vector<Level>& side(Side s) const noexcept { return s == Side::Buy ? bids_ : asks_; }

    [[nodiscard]] bool check_side(const OrderPool& pool, Side s) const noexcept
    {
        const std::vector<Level>& v = side(s);
        for (std::size_t i = 0; i < v.size(); ++i) {
            const Level& level = v[i];
            if (i > 0 && rank(s, v[i - 1].price) >= rank(s, level.price)) {
                return false; // not strictly ordered worst -> best
            }
            if (level.order_count == 0 || level.head == kNullIndex || level.tail == kNullIndex) {
                return false; // empty level left behind
            }
            std::uint64_t qty = 0;
            std::uint32_t count = 0;
            std::uint32_t prev = kNullIndex;
            std::uint64_t prev_seq = 0;
            for (std::uint32_t idx = level.head; idx != kNullIndex; idx = pool[idx].next) {
                const OrderNode& node = pool[idx];
                if (node.prev != prev || node.price != level.price || node.side != s || node.qty == 0) {
                    return false;
                }
                if (count > 0 && node.seq <= prev_seq) {
                    return false; // queue is not in arrival order
                }
                prev_seq = node.seq;
                qty += node.qty;
                ++count;
                prev = idx;
                if (count > level.order_count) {
                    return false; // cycle or miscount
                }
            }
            if (prev != level.tail || qty != level.qty || count != level.order_count) {
                return false;
            }
        }
        return true;
    }

    std::vector<Level> bids_; ///< Ascending price: best (highest) bid last.
    std::vector<Level> asks_; ///< Descending price: best (lowest) ask last.
};

} // namespace hftsim
