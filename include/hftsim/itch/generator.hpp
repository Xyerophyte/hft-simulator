#pragma once

// Synthetic ITCH 5.0 stream generator.
//
// Produces a byte stream in exactly the format of Nasdaq's files, driven by a
// simple random order-flow model. It exists so that the parser, the book and
// the simulator can be tested and benchmarked end to end, deterministically,
// without a multi-gigabyte download.
//
// It is NOT a model of a real market: order flow is random and carries no
// information, so strategy results on synthetic data say nothing about real
// profitability. Use it to check that the machinery is correct.
//
// The stream is always internally consistent: every execute, cancel, delete
// and replace refers to a live order, ordinary executions hit the front of
// the queue at the best price, and the book is never crossed.
//
// It also reproduces one feature of the real feed that matters to a
// simulator: now and then an order that is NOT at the front of its queue is
// executed at a price one tick better than the one it is displayed at, the
// way Nasdaq reports an order that is ranked at a more aggressive price than
// it shows.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/types.hpp"
#include "hftsim/util/rng.hpp"

namespace hftsim::itch {

struct GeneratorConfig {
    std::uint64_t seed = 42;
    std::uint32_t symbols = 4;               ///< Securities, with stock locates 1..symbols.
    std::uint64_t order_messages = 100'000;  ///< Book-changing messages to emit (approximate).
    Timestamp start = time_of_day(9, 0);     ///< First order message.
    Timestamp end = time_of_day(16, 0);      ///< Last order message.
    std::uint32_t tick = 100;                ///< Price increment: 100 = one cent.
    std::uint32_t initial_mid = 1'000'000;   ///< $100.00
    std::uint32_t seed_levels = 10;          ///< Price levels per side placed before random flow starts.

    /// Shape of the book. A new order is priced k ticks from the opposite
    /// touch, k >= 1, where each further tick is taken with this probability
    /// (in percent). Higher values give a deeper, sparser book.
    std::uint32_t depth_decay_pct = 88;
    std::uint32_t max_depth_ticks = 40;

    // Relative weights of the event types. Adds outnumber removals, so each
    // book fills up to a fixed cap of live orders and then hovers there, with
    // further adds turned into deletes. Executions are deliberately more
    // frequent than on a real feed so that prices move within a short stream.
    std::uint32_t weight_add = 50;
    std::uint32_t weight_delete = 20;
    std::uint32_t weight_execute = 12;
    std::uint32_t weight_replace = 12;
    std::uint32_t weight_cancel = 6;
    std::uint32_t weight_hidden_trade = 1;
};

class Generator {
public:
    explicit Generator(const GeneratorConfig& config);

    /// Append up to `max_order_messages` more order messages (plus any
    /// administrative messages due) to `out`. Returns false once the stream
    /// is complete; the final call also appends the end-of-day messages.
    bool next(std::vector<std::byte>& out, std::uint64_t max_order_messages);

    [[nodiscard]] std::uint64_t order_messages_emitted() const noexcept { return emitted_; }

    /// The generator's own view of the books it has described so far.
    [[nodiscard]] const BookBuilder& books() const noexcept { return builder_; }

private:
    void emit_preamble(std::vector<std::byte>& out);
    void emit_epilogue(std::vector<std::byte>& out);
    void seed_book(std::vector<std::byte>& out, std::uint16_t locate);
    void step(std::vector<std::byte>& out);

    void do_add(std::vector<std::byte>& out, std::uint16_t locate);
    bool do_delete(std::vector<std::byte>& out, std::uint16_t locate);
    bool do_cancel(std::vector<std::byte>& out, std::uint16_t locate);
    bool do_replace(std::vector<std::byte>& out, std::uint16_t locate);
    bool do_execute(std::vector<std::byte>& out, std::uint16_t locate);
    bool do_ranked_execute(std::vector<std::byte>& out, std::uint16_t locate, Side side);
    void do_hidden_trade(std::vector<std::byte>& out, std::uint16_t locate);

    void emit_add(std::vector<std::byte>& out, std::uint16_t locate, Side side, std::uint32_t shares,
                  std::uint32_t price);
    [[nodiscard]] std::uint32_t pick_price(std::uint16_t locate, Side side);
    [[nodiscard]] std::uint32_t pick_shares();
    /// A live order of `locate`, or 0 if none could be found.
    [[nodiscard]] std::uint64_t pick_live(std::uint16_t locate);
    void remember(std::uint16_t locate, std::uint64_t ref);

    GeneratorConfig config_;
    Rng rng_;
    BookBuilder builder_;
    std::vector<std::vector<std::uint64_t>> live_;  ///< Per locate: refs that may still be live.
    std::vector<std::uint64_t> ref_of_node_;        ///< Pool index -> order reference.
    std::uint64_t next_ref_ = 1;
    std::uint64_t next_match_ = 1;
    std::uint64_t emitted_ = 0;
    Timestamp now_ = 0;
    Timestamp mean_gap_ = 1;
    std::uint32_t total_weight_ = 0;
    bool preamble_done_ = false;
    bool finished_ = false;
};

/// Convenience: the whole stream in memory.
[[nodiscard]] std::vector<std::byte> generate(const GeneratorConfig& config);

} // namespace hftsim::itch
