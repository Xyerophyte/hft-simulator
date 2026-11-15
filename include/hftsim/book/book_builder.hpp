#pragma once

// Rebuilds limit order books from market-by-order events.
//
// The builder owns the order storage, the order-reference index and one
// OrderBook per security (indexed by ITCH stock locate). It applies the five
// book-changing events: add, execute, cancel, delete and replace.
//
// Bad input never corrupts a book. Events that refer to an unknown order, add
// a duplicate reference, add zero shares or remove more shares than an order
// has are counted in Stats and otherwise ignored or clamped.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hftsim/book/order_book.hpp"
#include "hftsim/book/order_pool.hpp"
#include "hftsim/flat_map.hpp"
#include "hftsim/types.hpp"
#include "hftsim/util/prefetch.hpp"

namespace hftsim {

class BookBuilder {
public:
    struct Stats {
        std::uint64_t adds = 0;
        std::uint64_t executions = 0;
        std::uint64_t cancels = 0;
        std::uint64_t deletes = 0;
        std::uint64_t replaces = 0;

        std::uint64_t unknown_refs = 0;   ///< Event for an order that is not in the book.
        std::uint64_t duplicate_refs = 0; ///< Add for a reference that is already live.
        std::uint64_t zero_qty_adds = 0;  ///< Add (or replace) with no shares.
        std::uint64_t overfills = 0;      ///< Execute/cancel for more shares than the order had.
    };

    static constexpr std::size_t kMaxSecurities = 65'536; // stock locate is 16 bits

    explicit BookBuilder(std::size_t expected_live_orders = std::size_t{1} << 16)
        : index_(expected_live_orders), pool_(expected_live_orders), books_(kMaxSecurities)
    {
    }

    /// New resting order. Returns false if it was rejected (see Stats).
    bool add(std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t shares, std::uint32_t price)
    {
        if (!insert(locate, ref, side, shares, price)) {
            return false;
        }
        ++stats_.adds;
        return true;
    }

    /// Execution against a resting order. Returns the shares actually removed.
    std::uint32_t execute(std::uint64_t ref, std::uint32_t shares)
    {
        ++stats_.executions;
        return take(ref, shares);
    }

    /// Partial cancel. Returns the shares actually removed.
    std::uint32_t cancel(std::uint64_t ref, std::uint32_t shares)
    {
        ++stats_.cancels;
        return take(ref, shares);
    }

    /// Delete an order outright. Returns false if it was not in the book.
    bool remove(std::uint64_t ref)
    {
        ++stats_.deletes;
        const std::uint32_t idx = index_.erase(ref);
        if (idx == FlatMap64::npos) {
            ++stats_.unknown_refs;
            return false;
        }
        books_[pool_[idx].locate].remove(pool_, idx);
        pool_.release(idx);
        return true;
    }

    /// Cancel-replace: the original order leaves the book and a new order,
    /// with the same side and security, joins the back of the queue at
    /// `price`. Returns false if the original was not in the book.
    bool replace(std::uint64_t old_ref, std::uint64_t new_ref, std::uint32_t shares, std::uint32_t price)
    {
        ++stats_.replaces;
        const std::uint32_t idx = index_.erase(old_ref);
        if (idx == FlatMap64::npos) {
            ++stats_.unknown_refs;
            return false;
        }
        const std::uint16_t locate = pool_[idx].locate;
        const Side side = pool_[idx].side;
        books_[locate].remove(pool_, idx);
        pool_.release(idx);
        insert(locate, new_ref, side, shares, price);
        return true;
    }

    // --- cache hints -------------------------------------------------------
    // None of these changes any state; they only start memory loads early so
    // that a later event finds its data in cache. Each one reads what the
    // previous one fetched, so they are meant to be called in this order with
    // a few events in between (see the lookahead in itch/parser.hpp).

    /// An event for `ref` is coming: fetch its slot in the reference index.
    HFTSIM_ALWAYS_INLINE void prefetch_index(std::uint64_t ref) const noexcept { index_.prefetch(ref); }

    /// The index slot has arrived: look the order up and fetch the order.
    HFTSIM_ALWAYS_INLINE void prefetch_order(std::uint64_t ref) const noexcept
    {
        const std::uint32_t idx = index_.find(ref);
        if (idx != FlatMap64::npos) {
            prefetch_read(&pool_[idx]);
        }
    }

    // --- queries -----------------------------------------------------------

    /// The live order with this reference, or nullptr. The pointer is
    /// invalidated by the next call that modifies the builder.
    [[nodiscard]] const OrderNode* find(std::uint64_t ref) const noexcept
    {
        const std::uint32_t idx = index_.find(ref);
        return idx == FlatMap64::npos ? nullptr : &pool_[idx];
    }

    /// Pool index of the live order with this reference, or kNullIndex.
    [[nodiscard]] std::uint32_t index_of(std::uint64_t ref) const noexcept { return index_.find(ref); }

    [[nodiscard]] const OrderBook& book(std::uint16_t locate) const noexcept { return books_[locate]; }
    [[nodiscard]] const OrderPool& pool() const noexcept { return pool_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::size_t live_orders() const noexcept { return index_.size(); }

    /// The arrival sequence number the next accepted order will receive.
    /// An order with a lower `seq` arrived earlier.
    [[nodiscard]] std::uint64_t next_seq() const noexcept { return next_seq_; }

private:
    bool insert(std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t shares, std::uint32_t price)
    {
        if (shares == 0) {
            ++stats_.zero_qty_adds;
            return false;
        }
        const std::uint32_t idx = pool_.allocate();
        if (!index_.insert(ref, idx)) {
            pool_.release(idx);
            ++stats_.duplicate_refs;
            return false;
        }
        OrderNode& node = pool_[idx];
        node.seq = next_seq_++;
        node.price = price;
        node.qty = shares;
        node.locate = locate;
        node.side = side;
        books_[locate].add(pool_, idx);
        return true;
    }

    std::uint32_t take(std::uint64_t ref, std::uint32_t shares)
    {
        const std::uint32_t idx = index_.find(ref);
        if (idx == FlatMap64::npos) {
            ++stats_.unknown_refs;
            return 0;
        }
        OrderNode& node = pool_[idx];
        if (shares < node.qty) {
            books_[node.locate].reduce(pool_, idx, shares);
            return shares;
        }
        if (shares > node.qty) {
            ++stats_.overfills;
        }
        const std::uint32_t removed = node.qty;
        books_[node.locate].remove(pool_, idx);
        index_.erase(ref);
        pool_.release(idx);
        return removed;
    }

    FlatMap64 index_;
    OrderPool pool_;
    std::vector<OrderBook> books_;
    Stats stats_;
    std::uint64_t next_seq_ = 1;
};

} // namespace hftsim
