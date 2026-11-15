#pragma once

// Parser handlers that feed ITCH order messages into a BookBuilder.

#include <cstdint>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/util/prefetch.hpp"

namespace hftsim {

/// Applies every order message to the builder.
struct ItchBookHandler : itch::NullHandler {
    using itch::NullHandler::on;

    explicit ItchBookHandler(BookBuilder& b) noexcept : builder(b) {}

    void on(const itch::AddOrder& m) { builder.add(m.h.locate, m.order_ref, m.side, m.shares, m.price); }
    void on(const itch::AddOrderMpid& m) { builder.add(m.h.locate, m.order_ref, m.side, m.shares, m.price); }
    void on(const itch::OrderExecuted& m) { builder.execute(m.order_ref, m.executed_shares); }
    void on(const itch::OrderExecutedWithPrice& m) { builder.execute(m.order_ref, m.executed_shares); }
    void on(const itch::OrderCancel& m) { builder.cancel(m.order_ref, m.cancelled_shares); }
    void on(const itch::OrderDelete& m) { builder.remove(m.order_ref); }
    void on(const itch::OrderReplace& m) { builder.replace(m.original_ref, m.new_ref, m.shares, m.price); }

    BookBuilder& builder;
};

/// The same, and additionally asks the parser to announce upcoming messages
/// so the memory they will touch can be fetched ahead of time (see the
/// lookahead in itch/parser.hpp). It builds exactly the same books; only the
/// timing of memory loads differs.
///
///   Far    fetch the index slot of the order (and of a replacement order)
///   Near   the slot has arrived: look the order up and fetch the order
struct PrefetchingItchBookHandler : ItchBookHandler {
    using ItchBookHandler::ItchBookHandler;

    HFTSIM_ALWAYS_INLINE void prefetch(const itch::Upcoming& u, itch::Stage stage) const noexcept
    {
        switch (stage) {
        case itch::Stage::Far:
            builder.prefetch_index(u.ref);
            if (u.is_replace()) {
                builder.prefetch_index(u.new_ref);
            }
            break;
        case itch::Stage::Near:
            // An order that is about to be added is not in the index yet, so
            // there is nothing to look up for it.
            if (!u.is_add()) {
                builder.prefetch_order(u.ref);
            }
            break;
        }
    }
};

static_assert(!itch::PrefetchingHandler<ItchBookHandler>);
static_assert(itch::PrefetchingHandler<PrefetchingItchBookHandler>);

} // namespace hftsim
