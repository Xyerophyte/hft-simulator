#pragma once

// Open-addressing hash map from a 64-bit key to a 32-bit value.
//
// This is the order-reference -> order-node index, the hottest lookup in the
// book: every execute, cancel, delete and replace message starts here.
//
// Design
//   * One flat array of 16-byte slots and linear probing, so a lookup
//     normally touches a single cache line. std::unordered_map allocates a
//     node per element and chases a pointer per lookup.
//   * Fibonacci hashing (multiply, keep the high bits). ITCH order references
//     are close to sequential; the multiply spreads them across the table.
//   * Deletion by backward shift (Knuth 6.4, Algorithm R). There are no
//     tombstones, so the table does not degrade under the constant
//     insert/erase churn of an order book.
//   * Load factor is kept at or below 1/2.
//
// The value `npos` is reserved to mark an empty slot.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hftsim/util/huge_page_allocator.hpp"
#include "hftsim/util/prefetch.hpp"

namespace hftsim {

class FlatMap64 {
public:
    using Key = std::uint64_t;
    using Value = std::uint32_t;

    static constexpr Value npos = 0xFFFF'FFFFu;

    explicit FlatMap64(std::size_t expected_elements = 1024) { rebuild(capacity_for(expected_elements)); }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }

    /// Value stored for `key`, or `npos`.
    [[nodiscard]] Value find(Key key) const noexcept
    {
        std::size_t i = home(key);
        for (;;) {
            const Slot& s = slots_[i];
            if (s.value == npos) {
                return npos;
            }
            if (s.key == key) {
                return s.value;
            }
            i = (i + 1) & mask_;
        }
    }

    [[nodiscard]] bool contains(Key key) const noexcept { return find(key) != npos; }

    /// Hint that `key` is about to be looked up: start loading its slot.
    HFTSIM_ALWAYS_INLINE void prefetch(Key key) const noexcept { prefetch_read(slots_.data() + home(key)); }

    /// Insert a new key. Returns false, leaving the map unchanged, if the key
    /// is already present.
    bool insert(Key key, Value value)
    {
        assert(value != npos);
        std::size_t i = home(key);
        while (slots_[i].value != npos) {
            if (slots_[i].key == key) {
                return false;
            }
            i = (i + 1) & mask_;
        }
        if ((size_ + 1) * 2 > slots_.size()) {
            // Grow only when a new key is really being added, then find its
            // slot again in the rebuilt table.
            rebuild(slots_.size() * 2);
            i = home(key);
            while (slots_[i].value != npos) {
                i = (i + 1) & mask_;
            }
        }
        slots_[i].key = key;
        slots_[i].value = value;
        ++size_;
        return true;
    }

    /// Remove `key`. Returns its value, or `npos` if it was not present.
    Value erase(Key key) noexcept
    {
        std::size_t i = home(key);
        for (;;) {
            const Slot& s = slots_[i];
            if (s.value == npos) {
                return npos;
            }
            if (s.key == key) {
                break;
            }
            i = (i + 1) & mask_;
        }
        const Value removed = slots_[i].value;

        // Backward shift: close the gap at i by moving back any later element
        // of the same probe run whose home position is at or before the gap.
        std::size_t j = i;
        for (;;) {
            j = (j + 1) & mask_;
            if (slots_[j].value == npos) {
                break;
            }
            const std::size_t k = home(slots_[j].key);
            // The element at j may stay if its home k lies cyclically in (i, j].
            const bool stays = (i <= j) ? (i < k && k <= j) : (i < k || k <= j);
            if (stays) {
                continue;
            }
            slots_[i] = slots_[j];
            i = j;
        }
        slots_[i].value = npos;
        --size_;
        return removed;
    }

    void clear() noexcept
    {
        for (Slot& s : slots_) {
            s.value = npos;
        }
        size_ = 0;
    }

    /// Make room for `expected_elements` without further rehashing.
    void reserve(std::size_t expected_elements)
    {
        const std::size_t wanted = capacity_for(expected_elements);
        if (wanted > slots_.size()) {
            rebuild(wanted);
        }
    }

private:
    struct Slot {
        Key key = 0;
        Value value = npos;
    };
    using SlotVector = std::vector<Slot, HugePageAllocator<Slot>>; ///< Backed by 2 MB pages once it is large.

    static std::size_t capacity_for(std::size_t elements) noexcept
    {
        std::size_t cap = 16;
        while (cap < elements * 2) {
            cap *= 2;
        }
        return cap;
    }

    [[nodiscard]] std::size_t home(Key key) const noexcept
    {
        return static_cast<std::size_t>((key * 0x9E37'79B9'7F4A'7C15ULL) >> shift_);
    }

    void rebuild(std::size_t new_capacity)
    {
        SlotVector old;
        old.swap(slots_);
        slots_.assign(new_capacity, Slot{});
        mask_ = new_capacity - 1;
        shift_ = 64;
        for (std::size_t c = new_capacity; c > 1; c /= 2) {
            --shift_;
        }
        size_ = 0;
        for (const Slot& s : old) {
            if (s.value != npos) {
                insert(s.key, s.value);
            }
        }
    }

    SlotVector slots_;
    std::size_t mask_ = 0;
    unsigned shift_ = 64;
    std::size_t size_ = 0;
};

} // namespace hftsim
