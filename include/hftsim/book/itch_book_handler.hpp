#pragma once

// Parser handler that feeds ITCH order messages into a BookBuilder.

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/parser.hpp"

namespace hftsim {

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

} // namespace hftsim
