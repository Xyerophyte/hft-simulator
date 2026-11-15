#pragma once

// Software prefetch, done in a way the optimiser cannot throw away.
//
// A prefetch has no effect on program state, only on what is in the CPU's
// cache. That makes it look like dead code: GCC's interprocedural analysis
// marks a function whose only "work" is a prefetch as side-effect free, and
// then deletes every call to it whose result is unused, which is all of them.
// This happened to this project: a refactoring moved the prefetches into a
// slightly larger function, the compiler stopped inlining it early, and the
// whole optimisation silently vanished from the binary. Nothing failed; the
// program was simply as slow as before.
//
// Two defences:
//   * every function on the path to a prefetch is HFTSIM_ALWAYS_INLINE, so
//     the instruction ends up in the body of the caller's loop, where it is
//     never removed;
//   * the test script disassembles the release binary and fails if it
//     contains no prefetch instruction (scripts/test.sh).

#if defined(__GNUC__) || defined(__clang__)
#define HFTSIM_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HFTSIM_ALWAYS_INLINE inline
#endif

namespace hftsim {

/// Ask the CPU to start loading the cache line at `address`.
HFTSIM_ALWAYS_INLINE void prefetch_read(const void* address) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address);
#else
    (void)address;
#endif
}

} // namespace hftsim
