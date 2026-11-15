#include "hftsim/sim/simulator.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace hftsim {

namespace {

constexpr Timestamp kNever = std::numeric_limits<Timestamp>::max();
constexpr Price kMaxOrderPrice = 4'000'000'000LL; // must fit the book's 32-bit price

/// True if an order on `side` at `price` is priced more aggressively than `other`.
constexpr bool better(Side side, Price price, Price other) noexcept
{
    return side == Side::Buy ? price > other : price < other;
}

/// True if a buy at `bid` and a sell at `ask` could trade with each other.
constexpr bool crosses(Price bid, Price ask) noexcept
{
    return bid >= ask;
}

} // namespace

Simulator::Simulator(const SimConfig& config, Strategy& strategy)
    : config_(config), strategy_(&strategy), strategy_name_(strategy.name()), api_(*this),
      builder_(std::size_t{1} << 12)
{
    if (config_.tick <= 0) {
        throw std::invalid_argument("SimConfig: tick must be positive");
    }
    if (config_.trading_end <= config_.trading_start) {
        throw std::invalid_argument("SimConfig: trading_end must be after trading_start");
    }
    if (config_.markout_horizons_ns.size() > kMaxMarkouts) {
        throw std::invalid_argument("SimConfig: too many markout horizons");
    }
    for (const Timestamp h : config_.markout_horizons_ns) {
        if (h == 0) {
            throw std::invalid_argument("SimConfig: markout horizons must be positive");
        }
    }
    next_snapshot_ = config_.trading_start;
}

void Simulator::set_locate(std::uint16_t locate)
{
    if (saw_message_) {
        throw std::logic_error("Simulator::set_locate: messages have already been processed");
    }
    config_.locate = locate;
}

// ---------------------------------------------------------------------------
// ITCH input
// ---------------------------------------------------------------------------

void Simulator::on(const itch::AddOrder& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_add(m.side, m.shares, m.price);
    builder_.add(config_.locate, m.order_ref, m.side, m.shares, m.price);
    end_event();
}

void Simulator::on(const itch::AddOrderMpid& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_add(m.side, m.shares, m.price);
    builder_.add(config_.locate, m.order_ref, m.side, m.shares, m.price);
    end_event();
}

void Simulator::on(const itch::OrderExecuted& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_execution(m.order_ref, m.executed_shares, true, 0);
    builder_.execute(m.order_ref, m.executed_shares);
    end_event();
}

void Simulator::on(const itch::OrderExecutedWithPrice& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_execution(m.order_ref, m.executed_shares, m.printable == 'Y', m.execution_price);
    builder_.execute(m.order_ref, m.executed_shares);
    end_event();
}

void Simulator::on(const itch::OrderCancel& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_removal(m.order_ref, m.cancelled_shares, false);
    builder_.cancel(m.order_ref, m.cancelled_shares);
    end_event();
}

void Simulator::on(const itch::OrderDelete& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    on_real_removal(m.order_ref, 0, true);
    builder_.remove(m.order_ref);
    end_event();
}

void Simulator::on(const itch::OrderReplace& m)
{
    if (!mine(m.h)) {
        return;
    }
    begin_event(m.h.timestamp);
    if (const OrderNode* node = builder_.find(m.original_ref); node != nullptr) {
        // A replace is the old order leaving and a new one arriving at the
        // back of the queue (possibly at a new price).
        const Side side = node->side;
        on_real_removal(m.original_ref, 0, true);
        if (m.shares > 0) {
            on_real_add(side, m.shares, m.price);
        }
    }
    builder_.replace(m.original_ref, m.new_ref, m.shares, m.price);
    end_event();
}

void Simulator::on(const itch::StockTradingAction& m)
{
    if (!mine(m.h)) {
        return;
    }
    saw_message_ = true;
    const Timestamp ts = std::max(m.h.timestamp, now_);
    advance_time(ts);
    now_ = ts;

    const bool halted = m.trading_state != 'T';
    if (halted && !halted_) {
        // Pull everything we have resting; orders still in flight are
        // rejected when they arrive.
        const std::vector<std::uint32_t> resting = live_;
        for (const std::uint32_t idx : resting) {
            finish_order(idx, OrderState::Cancelled);
            ++counters_.orders_cancelled;
        }
    }
    halted_ = halted;
}

void Simulator::finish()
{
    if (finished_) {
        return;
    }
    finished_ = true;
    if (started_ && !ended_) {
        end_trading(now_); // the data ended before the configured close
    }
    ended_ = true;
    // Anything still in flight arrives after the close and is turned away.
    while (!pending_.empty()) {
        const PendingAction action = pending_.top();
        pending_.pop();
        activate(action);
    }
    if (config_.snapshot_interval_ns != 0) {
        take_snapshot(std::max(now_, snapshots_.empty() ? now_ : snapshots_.back().ts));
    }
}

bool Simulator::done() const noexcept
{
    return ended_ && next_markout_due() == kNever;
}

// ---------------------------------------------------------------------------
// Per-message flow
// ---------------------------------------------------------------------------

void Simulator::begin_event(Timestamp ts)
{
    saw_message_ = true;
    ++counters_.book_messages;
    ts = std::max(ts, now_); // tolerate a feed whose clock steps backwards
    const bool new_instant = ts > now_;
    advance_time(ts);
    now_ = ts;
    if (new_instant && !live_.empty()) {
        remember_market_before();
    }
}

/// Called once per timestamp, after our own actions due before it have taken
/// effect and before its first message is applied. Only resting orders can be
/// filled passively, so there is nothing to remember when we have none.
void Simulator::remember_market_before()
{
    const OrderBook& bk = book();
    const Level* bid = bk.best(Side::Buy);
    const Level* ask = bk.best(Side::Sell);
    before_.bid = bid != nullptr ? static_cast<Price>(bid->price) : 0;
    before_.bid_qty = bid != nullptr ? static_cast<Qty>(bid->qty) : 0;
    before_.ask = ask != nullptr ? static_cast<Price>(ask->price) : 0;
    before_.ask_qty = ask != nullptr ? static_cast<Qty>(ask->qty) : 0;
    for (const std::uint32_t idx : live_) {
        OwnOrder& o = orders_[idx];
        o.queue_ahead_before = o.queue_ahead;
        o.level_qty_before = static_cast<Qty>(bk.qty_at(o.side, static_cast<std::uint32_t>(o.price)));
    }
}

void Simulator::end_event()
{
    update_mid();
    deliver_fills();
    if (trading_active()) {
        ++counters_.strategy_calls;
        strategy_->on_book_update(api_);
    }
}

/// Process everything scheduled up to the market message stamped `ts`, in
/// time order. Order arrivals and cancels need a due time strictly before
/// `ts`; the passive observers (markouts, snapshots, session boundaries) fire
/// at or before `ts` and see the book as it stood just before that message.
void Simulator::advance_time(Timestamp ts)
{
    enum class Kind { None, Start, Markout, Snapshot, End, Action };

    for (;;) {
        Kind kind = Kind::None;
        Timestamp when = kNever;
        // Strict '<': among events due at the same instant, the one
        // considered first wins.
        const auto consider = [&](Kind k, Timestamp t) {
            if (t < when) {
                when = t;
                kind = k;
            }
        };

        if (!started_ && config_.trading_start <= ts) {
            consider(Kind::Start, config_.trading_start);
        }
        if (const Timestamp due = next_markout_due(); due <= ts) {
            consider(Kind::Markout, due);
        }
        if (config_.snapshot_interval_ns != 0 && next_snapshot_ <= ts && next_snapshot_ <= config_.trading_end) {
            consider(Kind::Snapshot, next_snapshot_);
        }
        if (!ended_ && config_.trading_end <= ts) {
            consider(Kind::End, config_.trading_end);
        }
        if (!pending_.empty() && pending_.top().due < ts) {
            consider(Kind::Action, pending_.top().due);
        }
        if (kind == Kind::None) {
            return;
        }

        now_ = std::max(now_, when);
        switch (kind) {
        case Kind::Start:
            start_trading(now_);
            break;
        case Kind::Markout:
            sample_markouts(when);
            break;
        case Kind::Snapshot:
            take_snapshot(next_snapshot_);
            next_snapshot_ += config_.snapshot_interval_ns;
            break;
        case Kind::End:
            end_trading(now_);
            break;
        case Kind::Action: {
            const PendingAction action = pending_.top();
            pending_.pop();
            activate(action);
            break;
        }
        case Kind::None:
            break;
        }
    }
}

void Simulator::update_mid()
{
    const OrderBook& bk = book();
    const Level* bid = bk.best(Side::Buy);
    const Level* ask = bk.best(Side::Sell);
    if (bid == nullptr || ask == nullptr || bid->price >= ask->price) {
        return; // one-sided or crossed: keep the last good mid
    }
    const Price mid2 = static_cast<Price>(bid->price) + static_cast<Price>(ask->price);
    // Inventory P&L: the position held across the move times the move.
    inventory2_ += position_ * (mid2 - mid2_);
    mid2_ = mid2;
}

void Simulator::deliver_fills()
{
    while (undelivered_fill_ < fills_.size()) {
        const Fill fill = fills_[undelivered_fill_++]; // copy: the callback may not hold a reference into fills_
        strategy_->on_fill(api_, fill);
    }
}

// ---------------------------------------------------------------------------
// Effects of market events on our resting orders
// ---------------------------------------------------------------------------

void Simulator::sorted_live(Side side, std::vector<std::uint32_t>& out) const
{
    out.clear();
    for (const std::uint32_t idx : live_) {
        if (orders_[idx].side == side) {
            out.push_back(idx);
        }
    }
    // Exchange priority among our own orders: best price, then arrival.
    std::sort(out.begin(), out.end(), [&](std::uint32_t a, std::uint32_t b) {
        const OwnOrder& x = orders_[a];
        const OwnOrder& y = orders_[b];
        if (x.price != y.price) {
            return better(side, x.price, y.price);
        }
        return x.join_seq != y.join_seq ? x.join_seq < y.join_seq : x.id < y.id;
    });
}

/// A real resting order was executed. `execution_price` is the price the
/// trade happened at when the feed reports one (Order Executed With Price),
/// or 0 when the order traded at its own displayed price.
///
/// The two can differ. Nasdaq displays some orders at one price while ranking
/// them at a more aggressive one (for example an order that would lock
/// another exchange's quote is shown one tick back). Such an order trades at
/// its ranked price, ahead of everything displayed at the price it is shown
/// at. Seen from the displayed price it looks as if an order at the back of
/// the queue traded before the front, but the trade happened at a better
/// price and says nothing about that queue. What counts for our fills is
/// where the trade happened, not where the order was displayed.
void Simulator::on_real_execution(std::uint64_t ref, std::uint32_t shares, bool printable,
                                  std::uint32_t execution_price)
{
    if (live_.empty()) {
        return;
    }
    const OrderNode* node = builder_.find(ref);
    if (node == nullptr) {
        return;
    }
    const Qty executed = std::min<Qty>(shares, node->qty);
    if (executed <= 0) {
        return;
    }
    const Side side = node->side;
    const Price displayed = node->price;
    const Price traded = execution_price != 0 ? static_cast<Price>(execution_price) : displayed;
    const std::uint64_t seq = node->seq;

    sorted_live(side, scratch_);
    Qty available = executed;
    for (const std::uint32_t idx : scratch_) {
        OwnOrder& o = orders_[idx];

        // Queue position is about the displayed queue: if the order that
        // traded was ahead of us there, the queue in front of us shrinks,
        // whatever price it traded at.
        const bool was_ahead = o.price == displayed && seq < o.join_seq;
        if (was_ahead) {
            o.queue_ahead = std::max<Qty>(0, o.queue_ahead - executed);
        }

        // Would the aggressor have reached us before the order it hit?
        bool reached_us;
        if (better(side, o.price, traded)) {
            reached_us = true; // it traded through our price
        } else if (o.price != traded) {
            reached_us = false; // it traded at a better price than ours: no information about our level
        } else if (traded == displayed) {
            reached_us = !was_ahead; // same queue: only if the order it hit was behind us
        } else {
            // The order it hit was only ranked at our price, not displayed
            // there. Displayed orders go first, so we would have traded,
            // provided nothing displayed was still ahead of us.
            reached_us = o.queue_ahead == 0;
        }
        if (!reached_us || !printable || available == 0) {
            continue;
        }
        if (o.queue_ahead > 0) {
            ++counters_.fills_out_of_queue_order;
        }
        const Qty qty = std::min(o.remaining(), available);
        apply_fill(idx, qty, o.price, true);
        available -= qty;
    }
}

void Simulator::on_real_removal(std::uint64_t ref, std::uint32_t shares, bool whole_order)
{
    if (live_.empty()) {
        return;
    }
    const OrderNode* node = builder_.find(ref);
    if (node == nullptr) {
        return;
    }
    const Qty removed = whole_order ? static_cast<Qty>(node->qty) : std::min<Qty>(shares, node->qty);
    for (const std::uint32_t idx : live_) {
        OwnOrder& o = orders_[idx];
        if (o.side == node->side && o.price == static_cast<Price>(node->price) && node->seq < o.join_seq) {
            o.queue_ahead = std::max<Qty>(0, o.queue_ahead - removed);
        }
    }
}

void Simulator::on_real_add(Side side, std::uint32_t shares, std::uint32_t price)
{
    if (live_.empty()) {
        return;
    }
    // A new real order that crosses one of our quotes would have traded with
    // us rather than rest: best-priced of ours first, at our price.
    const Side ours = opposite(side);
    sorted_live(ours, scratch_);
    Qty available = shares;
    for (const std::uint32_t idx : scratch_) {
        if (available == 0) {
            break;
        }
        OwnOrder& o = orders_[idx];
        const bool crossed = ours == Side::Buy ? crosses(o.price, price) : crosses(price, o.price);
        if (!crossed) {
            break; // sorted best first: the rest are priced further away
        }
        const Qty qty = std::min(o.remaining(), available);
        apply_fill(idx, qty, o.price, true);
        available -= qty;
    }
}

// ---------------------------------------------------------------------------
// Scheduled events
// ---------------------------------------------------------------------------

void Simulator::start_trading(Timestamp /*ts*/)
{
    started_ = true;
    strategy_->on_start(api_);
}

void Simulator::end_trading(Timestamp ts)
{
    ended_ = true;

    const std::vector<std::uint32_t> resting = live_;
    for (const std::uint32_t idx : resting) {
        finish_order(idx, OrderState::Cancelled);
        ++counters_.orders_cancelled;
    }

    if (config_.flatten_at_end && position_ != 0) {
        OwnOrder o;
        o.id = orders_.size() + 1;
        o.side = position_ > 0 ? Side::Sell : Side::Buy;
        o.kind = OrderKind::ImmediateOrCancel;
        o.qty = position_ > 0 ? position_ : -position_;
        o.submit_ts = ts;
        o.live_ts = ts;
        orders_.push_back(o);
        ++counters_.orders_submitted;

        const auto idx = static_cast<std::uint32_t>(orders_.size() - 1);
        take_liquidity(idx, false);
        if (orders_[idx].state == OrderState::PendingNew) {
            finish_order(idx, OrderState::Cancelled); // the book ran out before the position did
        }
    }

    deliver_fills();
    strategy_->on_end(api_);
}

void Simulator::activate(const PendingAction& action)
{
    const std::uint32_t idx = action.order_index;

    if (action.is_cancel) {
        OwnOrder& o = orders_[idx];
        switch (o.state) {
        case OrderState::Live:
            finish_order(idx, OrderState::Cancelled);
            ++counters_.orders_cancelled;
            break;
        case OrderState::PendingNew:
            o.cancel_on_arrival = true;
            break;
        case OrderState::Filled:
            ++counters_.late_cancels; // too slow: the order had already traded
            break;
        case OrderState::Cancelled:
        case OrderState::Rejected:
            break;
        }
        return;
    }

    OwnOrder& o = orders_[idx];
    if (o.state != OrderState::PendingNew) {
        return;
    }
    o.live_ts = now_;

    if (o.cancel_on_arrival) {
        finish_order(idx, OrderState::Cancelled);
        ++counters_.orders_cancelled;
        return;
    }
    if (!trading_active()) {
        finish_order(idx, OrderState::Rejected);
        ++counters_.rejected_other;
        return;
    }

    if (o.kind == OrderKind::ImmediateOrCancel) {
        take_liquidity(idx, true);
        if (orders_[idx].state == OrderState::PendingNew) {
            finish_order(idx, OrderState::Cancelled); // unfilled remainder
        }
        deliver_fills();
        return;
    }

    // Post-only: must not trade on arrival, against the market or ourselves.
    const OrderBook& bk = book();
    const Level* opp = bk.best(opposite(o.side));
    if (opp != nullptr) {
        const Price opp_price = opp->price;
        const bool would_cross = o.side == Side::Buy ? crosses(o.price, opp_price) : crosses(opp_price, o.price);
        if (would_cross) {
            finish_order(idx, OrderState::Rejected);
            ++counters_.rejected_would_cross;
            return;
        }
    }
    for (const std::uint32_t other_idx : live_) {
        const OwnOrder& other = orders_[other_idx];
        if (other.side == o.side) {
            continue;
        }
        const bool self_cross = o.side == Side::Buy ? crosses(o.price, other.price) : crosses(other.price, o.price);
        if (self_cross) {
            finish_order(idx, OrderState::Rejected);
            ++counters_.rejected_other;
            return;
        }
    }

    o.state = OrderState::Live;
    o.join_seq = builder_.next_seq();
    o.queue_ahead_at_join = static_cast<Qty>(bk.qty_at(o.side, static_cast<std::uint32_t>(o.price)));
    o.queue_ahead = o.queue_ahead_at_join;
    live_.push_back(idx);
    ++counters_.orders_live;
}

void Simulator::take_snapshot(Timestamp ts)
{
    Snapshot s;
    s.ts = ts;
    s.position = position_;
    s.mid2 = mid2_;
    s.cash = cash_;
    s.spread_capture2 = spread2_;
    s.inventory2 = inventory2_;
    s.fees = fees_;
    snapshots_.push_back(s);
}

Timestamp Simulator::next_markout_due() const noexcept
{
    Timestamp due = kNever;
    for (std::size_t h = 0; h < config_.markout_horizons_ns.size(); ++h) {
        if (markout_cursor_[h] < fills_.size()) {
            due = std::min(due, fills_[markout_cursor_[h]].ts + config_.markout_horizons_ns[h]);
        }
    }
    return due;
}

void Simulator::sample_markouts(Timestamp ts)
{
    // Fills are stored in time order, so each horizon needs only a cursor.
    for (std::size_t h = 0; h < config_.markout_horizons_ns.size(); ++h) {
        std::size_t& cursor = markout_cursor_[h];
        while (cursor < fills_.size() && fills_[cursor].ts + config_.markout_horizons_ns[h] <= ts) {
            Fill& fill = fills_[cursor];
            fill.mid2_after[h] = mid2_;
            fill.has_markout[h] = mid2_ != 0;
            ++cursor;
        }
    }
}

// ---------------------------------------------------------------------------
// Orders
// ---------------------------------------------------------------------------

std::uint64_t Simulator::submit(Side side, Price price, Qty qty, OrderKind kind)
{
    if (qty <= 0) {
        throw std::invalid_argument("submit: quantity must be positive");
    }
    if (price <= 0 || price > kMaxOrderPrice || price % config_.tick != 0) {
        throw std::invalid_argument("submit: price must be a positive multiple of the tick");
    }

    OwnOrder o;
    o.id = orders_.size() + 1;
    o.side = side;
    o.kind = kind;
    o.price = price;
    o.qty = qty;
    o.submit_ts = now_;
    orders_.push_back(o);
    ++counters_.orders_submitted;

    PendingAction action;
    action.due = now_ + config_.order_latency_ns;
    action.seq = next_action_seq_++;
    action.order_index = static_cast<std::uint32_t>(orders_.size() - 1);
    action.is_cancel = false;
    pending_.push(action);
    return o.id;
}

void Simulator::cancel(std::uint64_t order_id)
{
    if (order_id == 0 || order_id > orders_.size()) {
        throw std::out_of_range("cancel: unknown order id");
    }
    OwnOrder& o = orders_[order_id - 1];
    if (!o.working() || o.cancel_requested) {
        return;
    }
    o.cancel_requested = true;

    PendingAction action;
    action.due = now_ + config_.cancel_latency_ns;
    action.seq = next_action_seq_++;
    action.order_index = static_cast<std::uint32_t>(order_id - 1);
    action.is_cancel = true;
    pending_.push(action);
}

const OwnOrder& Simulator::order(std::uint64_t order_id) const
{
    if (order_id == 0 || order_id > orders_.size()) {
        throw std::out_of_range("order: unknown order id");
    }
    return orders_[order_id - 1];
}

/// Trade an order against displayed liquidity, best level first. Nothing is
/// removed from the replayed book (no market impact).
void Simulator::take_liquidity(std::uint32_t order_index, bool price_limited)
{
    const OrderBook& bk = book();
    const Side side = orders_[order_index].side;
    const Price limit = orders_[order_index].price;
    const Side book_side = opposite(side);

    for (std::size_t n = 0; orders_[order_index].remaining() > 0; ++n) {
        const Level* level = bk.level_from_best(book_side, n);
        if (level == nullptr) {
            break;
        }
        const Price price = level->price;
        if (price_limited && better(book_side, limit, price)) {
            break; // the next level is beyond our limit
        }
        const Qty qty = std::min(orders_[order_index].remaining(), static_cast<Qty>(level->qty));
        apply_fill(order_index, qty, price, false);
    }
}

void Simulator::apply_fill(std::uint32_t order_index, Qty qty, Price price, bool maker)
{
    if (qty <= 0) {
        return;
    }
    OwnOrder& o = orders_[order_index];
    const Qty direction = sign(o.side);

    position_ += direction * qty;
    cash_ -= direction * qty * price;
    // Edge against the mid at the moment of the trade, in half price units:
    // a buy below the mid, or a sell above it, is positive.
    spread2_ += direction * qty * (mid2_ - 2 * price);
    const double fee = static_cast<double>(qty) * (maker ? config_.maker_fee_per_share : config_.taker_fee_per_share);
    fees_ += fee;

    max_position_ = std::max(max_position_, position_);
    min_position_ = std::min(min_position_, position_);

    o.filled += qty;

    Fill fill;
    fill.order_id = o.id;
    fill.ts = now_;
    fill.side = o.side;
    fill.price = price;
    fill.qty = qty;
    fill.maker = maker;
    fill.fee = fee;
    fill.position_after = position_;
    fill.mid2 = mid2_;
    fill.queue_time_ns = maker ? now_ - o.live_ts : 0;
    fill.queue_ahead_at_join = maker ? o.queue_ahead_at_join : 0;
    if (maker) {
        fill.before = before_;
        fill.queue_ahead_before = o.queue_ahead_before;
        fill.queue_behind_before = std::max<Qty>(0, o.level_qty_before - o.queue_ahead_before);
    }
    fills_.push_back(fill);

    if (maker) {
        ++counters_.maker_fills;
    } else {
        ++counters_.taker_fills;
    }
    if (o.remaining() == 0) {
        finish_order(order_index, OrderState::Filled);
        ++counters_.orders_filled;
    }
}

void Simulator::finish_order(std::uint32_t order_index, OrderState state)
{
    OwnOrder& o = orders_[order_index];
    o.state = state;
    o.done_ts = now_;
    const auto it = std::find(live_.begin(), live_.end(), order_index);
    if (it != live_.end()) {
        live_.erase(it);
    }
}

// ---------------------------------------------------------------------------
// P&L
// ---------------------------------------------------------------------------

double Simulator::gross_pnl() const noexcept
{
    return static_cast<double>(2 * cash_ + position_ * mid2_) / (2.0 * static_cast<double>(kPriceScale));
}

double Simulator::spread_capture() const noexcept
{
    return static_cast<double>(spread2_) / (2.0 * static_cast<double>(kPriceScale));
}

double Simulator::inventory_pnl() const noexcept
{
    return static_cast<double>(inventory2_) / (2.0 * static_cast<double>(kPriceScale));
}

} // namespace hftsim
