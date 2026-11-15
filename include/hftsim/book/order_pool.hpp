#pragma once

// Storage for resting orders.
//
// Orders live in one contiguous vector and refer to each other by 32-bit
// index rather than by pointer. That halves the size of the links, keeps a
// node at 32 bytes (two per cache line), and means the vector can grow
// without invalidating anything. Freed nodes go on an intrusive free list, so
// after warm-up the book performs no heap allocation per message.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hftsim/types.hpp"
#include "hftsim/util/huge_page_allocator.hpp"

namespace hftsim {

inline constexpr std::uint32_t kNullIndex = 0xFFFF'FFFFu;

struct OrderNode {
    std::uint64_t seq = 0;            ///< Arrival sequence: lower means earlier, i.e. ahead in the queue.
    std::uint32_t price = 0;          ///< 1/10,000 dollar.
    std::uint32_t qty = 0;            ///< Remaining displayed shares.
    std::uint32_t prev = kNullIndex;  ///< Neighbour towards the front of the price level's queue.
    std::uint32_t next = kNullIndex;  ///< Neighbour towards the back; doubles as the free-list link.
    std::uint16_t locate = 0;         ///< Which security's book the order is in.
    Side side = Side::Buy;
};

static_assert(sizeof(OrderNode) == 32, "OrderNode is expected to fill half a cache line");

class OrderPool {
public:
    explicit OrderPool(std::size_t reserve = 0) { nodes_.reserve(reserve); }

    /// Index of a node to use. Its contents are unspecified.
    [[nodiscard]] std::uint32_t allocate()
    {
        ++live_;
        if (free_head_ != kNullIndex) {
            const std::uint32_t idx = free_head_;
            free_head_ = nodes_[idx].next;
            return idx;
        }
        assert(nodes_.size() < kNullIndex);
        nodes_.emplace_back();
        return static_cast<std::uint32_t>(nodes_.size() - 1);
    }

    void release(std::uint32_t idx) noexcept
    {
        assert(idx < nodes_.size());
        assert(live_ > 0);
        nodes_[idx].next = free_head_;
        free_head_ = idx;
        --live_;
    }

    [[nodiscard]] OrderNode& operator[](std::uint32_t idx) noexcept
    {
        assert(idx < nodes_.size());
        return nodes_[idx];
    }
    [[nodiscard]] const OrderNode& operator[](std::uint32_t idx) const noexcept
    {
        assert(idx < nodes_.size());
        return nodes_[idx];
    }

    [[nodiscard]] std::size_t live() const noexcept { return live_; }
    [[nodiscard]] std::size_t high_water() const noexcept { return nodes_.size(); }

private:
    std::vector<OrderNode, HugePageAllocator<OrderNode>> nodes_; ///< Backed by 2 MB pages once it is large.
    std::uint32_t free_head_ = kNullIndex;
    std::size_t live_ = 0;
};

} // namespace hftsim
