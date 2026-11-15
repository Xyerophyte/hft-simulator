#pragma once

// Allocator that asks the kernel to back large blocks with 2 MB pages.
//
// The order store and the reference index are tens of megabytes each and are
// accessed at random. With ordinary 4 KB pages that is tens of thousands of
// pages, far more than the CPU's translation cache (TLB) can hold, so most
// accesses first need a page-table walk before the data itself can even be
// fetched. Inside a virtual machine each walk is several times more
// expensive still. With 2 MB pages the same memory is a few dozen pages and
// stays in the TLB.
//
// On Linux the request is made with madvise(MADV_HUGEPAGE), which works when
// transparent huge pages are set to "madvise" or "always". It is advisory: if
// the kernel cannot or will not provide huge pages the memory is still valid
// and everything behaves the same, only slower. On other platforms this is
// an ordinary allocator.

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace hftsim {

inline constexpr std::size_t kHugePageSize = std::size_t{2} << 20;

/// Huge pages are requested unless the environment variable
/// HFTSIM_HUGE_PAGES is set to 0. The switch exists so their effect can be
/// measured: run a benchmark once with it and once without.
[[nodiscard]] inline bool huge_pages_enabled() noexcept
{
    static const bool enabled = [] {
        const char* value = std::getenv("HFTSIM_HUGE_PAGES");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <class T>
class HugePageAllocator {
public:
    using value_type = T;

    HugePageAllocator() noexcept = default;
    template <class U>
    HugePageAllocator(const HugePageAllocator<U>&) noexcept
    {
    }

    [[nodiscard]] T* allocate(std::size_t n)
    {
        static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        const std::size_t bytes = n * sizeof(T);
#if defined(__linux__)
        if (bytes >= kHugePageSize) {
            // Aligned to, and a whole number of, huge pages, so the kernel
            // can back the entire block with them.
            const std::size_t rounded = (bytes + kHugePageSize - 1) & ~(kHugePageSize - 1);
            void* p = std::aligned_alloc(kHugePageSize, rounded);
            if (p == nullptr) {
                throw std::bad_alloc();
            }
            if (huge_pages_enabled()) {
                (void)::madvise(p, rounded, MADV_HUGEPAGE);
            }
            return static_cast<T*>(p);
        }
#endif
        return static_cast<T*>(::operator new(bytes));
    }

    void deallocate(T* p, std::size_t n) noexcept
    {
#if defined(__linux__)
        if (n * sizeof(T) >= kHugePageSize) {
            std::free(p);
            return;
        }
#endif
        (void)n;
        ::operator delete(p);
    }

    template <class U>
    friend bool operator==(const HugePageAllocator&, const HugePageAllocator<U>&) noexcept
    {
        return true;
    }
};

} // namespace hftsim
