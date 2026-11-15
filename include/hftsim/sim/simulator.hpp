#pragma once

// Event-driven backtest of one strategy trading one security against a
// replayed ITCH feed.
//
// The simulator is an ITCH handler. For every message of the traded security
// it (1) delivers anything of ours that is due to reach the exchange before
// that message, (2) works out what the message means for our resting orders,
// (3) applies the message to the reconstructed book, and (4) lets the
// strategy react. The strategy can only ever see state up to "now".
//
// How our orders are filled
// -------------------------
// Our orders are not in the historical data, so fills have to be inferred.
// Because ITCH is market-by-order, the inference needs no probabilistic queue
// model: every real order has an arrival sequence, we record ours when we
// join, and that fixes exactly who is ahead of us.
//
//   * A real order AHEAD of us (same price, arrived earlier) trades or is
//     cancelled: our queue position improves. No fill.
//   * A real order BEHIND us (same price, arrived later) trades: the
//     aggressor would have reached us first, so we are filled, up to the
//     executed quantity.
//   * A real order at a WORSE price than ours trades: the aggressor traded
//     through our price, so we are filled, up to the executed quantity.
//   * "Price" in these rules is the price the trade happened at. The feed
//     reports it separately when it differs from the order's displayed
//     price (orders shown at one price but ranked at a better one); such a
//     trade says nothing about the queue at the displayed price.
//   * A real order is ADDED on the other side at a price that crosses ours:
//     it would have matched against us instead of resting. We are filled, up
//     to its size, at our price.
//
// Latency
// -------
// A strategy acts on the book as of event time t. Its order or cancel takes
// effect at t + latency: by then the book may have moved, a post-only order
// may be rejected for crossing, and a cancel may arrive after the fill it was
// meant to prevent. The single latency figure stands for the whole loop
// (feed -> decision -> order entry). An action due at time T takes effect
// after every market message stamped at or before T and before the first one
// stamped later: ties go to the market, so even with zero latency an order
// can never overtake events carrying the timestamp it reacted to.
//
// Known simplifications (see DESIGN.md)
//   * No market impact: the historical order flow does not react to our
//     orders, and liquidity we take is not removed from the replayed book.
//   * Order state changes (fills, cancels) are visible to the strategy as
//     soon as they happen at the exchange; only the outbound leg is delayed.
//   * Executions flagged non-printable (auction crosses) never fill us.

#include <array>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/types.hpp"

namespace hftsim {

class Simulator;

inline constexpr std::size_t kMaxMarkouts = 4;

enum class OrderKind : std::uint8_t {
    PostOnly,          ///< Rests in the book; rejected if it would trade on arrival.
    ImmediateOrCancel, ///< Trades against displayed liquidity up to its limit; the rest is cancelled.
};

enum class OrderState : std::uint8_t { PendingNew, Live, Filled, Cancelled, Rejected };

struct SimConfig {
    std::uint16_t locate = 0; ///< ITCH stock locate of the traded security.
    Price tick = 100;         ///< Minimum price increment (100 = one cent).

    Timestamp order_latency_ns = 50'000;  ///< Decision to order live at the exchange.
    Timestamp cancel_latency_ns = 50'000; ///< Decision to cancel effective at the exchange.

    /// Fees in dollars per share; a negative value is a rebate.
    double maker_fee_per_share = -0.0020;
    double taker_fee_per_share = 0.0030;

    Timestamp trading_start = time_of_day(9, 35); ///< The strategy is first called at or after this time.
    Timestamp trading_end = time_of_day(15, 55);  ///< Orders are pulled and the position closed here.
    bool flatten_at_end = true;

    /// Horizons at which the mid price is sampled after each fill.
    std::vector<Timestamp> markout_horizons_ns{kNanosPerSecond, 10 * kNanosPerSecond, 60 * kNanosPerSecond};

    Timestamp snapshot_interval_ns = kNanosPerSecond; ///< P&L time-series sampling period (0 disables).
};

struct OwnOrder {
    std::uint64_t id = 0;
    Side side = Side::Buy;
    OrderKind kind = OrderKind::PostOnly;
    OrderState state = OrderState::PendingNew;
    bool cancel_requested = false;  ///< A cancel has been sent (it may still be in flight).
    bool cancel_on_arrival = false; ///< The cancel reached the exchange before the order did.
    Price price = 0;
    Qty qty = 0;
    Qty filled = 0;
    Timestamp submit_ts = 0;         ///< When the strategy sent it.
    Timestamp live_ts = 0;           ///< When it reached the exchange.
    Timestamp done_ts = 0;           ///< When it was filled, cancelled or rejected.
    std::uint64_t join_seq = 0;      ///< Arrival sequence: real orders with a lower seq are ahead of us.
    Qty queue_ahead_at_join = 0;     ///< Displayed shares ahead of us at our price when we joined.
    Qty queue_ahead = 0;             ///< Of those, how many are still ahead.
    Qty queue_ahead_before = 0;      ///< queue_ahead as it stood before the current instant (see MarketBefore).
    Qty level_qty_before = 0;        ///< Displayed shares at our price at that moment.

    [[nodiscard]] Qty remaining() const noexcept { return qty - filled; }
    [[nodiscard]] bool working() const noexcept
    {
        return state == OrderState::PendingNew || state == OrderState::Live;
    }
};

/// The top of the book as it stood before the first message carrying the
/// current timestamp: the last state a strategy could have reacted to before
/// whatever happens at this instant. One aggressive order shows up in the feed
/// as several messages with one timestamp, so the book in the middle of that
/// burst is not something anyone could have acted on; this is.
struct MarketBefore {
    Price bid = 0; ///< 0 if that side was empty.
    Price ask = 0;
    Qty bid_qty = 0;
    Qty ask_qty = 0;
};

struct Fill {
    std::uint64_t order_id = 0;
    Timestamp ts = 0;
    Side side = Side::Buy;
    Price price = 0;
    Qty qty = 0;
    bool maker = true;
    double fee = 0.0;                 ///< Dollars; negative is a rebate.
    Qty position_after = 0;
    Price mid2 = 0;                   ///< Best bid + best ask (twice the mid) just before the fill.
    Timestamp queue_time_ns = 0;      ///< Maker fills: time the order had rested.
    Qty queue_ahead_at_join = 0;      ///< Maker fills: shares that were ahead when it joined.
    MarketBefore before;              ///< Maker fills: the top of the book just before this instant.
    Qty queue_ahead_before = 0;       ///< Maker fills: shares ahead of the order at that moment.
    Qty queue_behind_before = 0;      ///< Maker fills: shares behind it at its price at that moment.
    std::array<Price, kMaxMarkouts> mid2_after{};   ///< Twice the mid at each markout horizon.
    std::array<bool, kMaxMarkouts> has_markout{};   ///< False if the data ended before the horizon.
};

struct Snapshot {
    Timestamp ts = 0;
    Qty position = 0;
    Price mid2 = 0;
    std::int64_t cash = 0;            ///< 1/10,000 dollar; excludes fees.
    std::int64_t spread_capture2 = 0; ///< 1/20,000 dollar (kept doubled so mid arithmetic stays exact).
    std::int64_t inventory2 = 0;      ///< 1/20,000 dollar.
    double fees = 0.0;                ///< Dollars.
};

struct SimCounters {
    std::uint64_t book_messages = 0;        ///< Order messages seen for the traded security.
    std::uint64_t strategy_calls = 0;
    std::uint64_t orders_submitted = 0;
    std::uint64_t orders_live = 0;          ///< Reached the book as resting orders.
    std::uint64_t orders_filled = 0;        ///< Fully filled.
    std::uint64_t orders_cancelled = 0;
    std::uint64_t rejected_would_cross = 0; ///< Post-only order that would have traded on arrival.
    std::uint64_t rejected_other = 0;       ///< Arrived outside trading hours, during a halt, or self-crossing.
    std::uint64_t late_cancels = 0;         ///< Cancel that reached the exchange after the order was filled.
    std::uint64_t maker_fills = 0;
    std::uint64_t taker_fills = 0;

    /// Maker fills at our own price while orders that were ahead of us were
    /// still resting. A first-in-first-out queue cannot produce one, so this
    /// must stay at zero; anything else means the feed did something the
    /// fill rules do not model. It was not zero at first: see the note on
    /// execution prices in Simulator::on_real_execution.
    std::uint64_t fills_out_of_queue_order = 0;
};

/// The part of the simulator a strategy is allowed to touch.
class TradingApi {
public:
    explicit TradingApi(Simulator& sim) noexcept : sim_(&sim) {}

    [[nodiscard]] Timestamp now() const noexcept;
    [[nodiscard]] const OrderBook& book() const noexcept;
    [[nodiscard]] Price tick() const noexcept;
    [[nodiscard]] Qty position() const noexcept;

    /// Send an order. It reaches the exchange `order_latency_ns` from now.
    /// Returns the order's id. Throws std::invalid_argument for a
    /// non-positive quantity or a price that is not a positive tick multiple.
    std::uint64_t submit(Side side, Price price, Qty qty, OrderKind kind = OrderKind::PostOnly);

    /// Request a cancel. It takes effect `cancel_latency_ns` from now, if the
    /// order is still working by then.
    void cancel(std::uint64_t order_id);

    /// Current state of one of our orders. The reference is invalidated by submit().
    [[nodiscard]] const OwnOrder& order(std::uint64_t order_id) const;

private:
    Simulator* sim_;
};

class Strategy {
public:
    virtual ~Strategy() = default;

    [[nodiscard]] virtual std::string name() const = 0;

    /// Trading hours have begun.
    virtual void on_start(TradingApi&) {}
    /// The book of the traded security changed (called during trading hours only).
    virtual void on_book_update(TradingApi& api) = 0;
    /// One of our orders traded.
    virtual void on_fill(TradingApi&, const Fill&) {}
    /// Trading hours are over; our orders have been pulled and the position closed.
    virtual void on_end(TradingApi&) {}
};

class Simulator : public itch::NullHandler {
public:
    using itch::NullHandler::on;

    Simulator(const SimConfig& config, Strategy& strategy);

    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;

    /// Choose the security to trade. Only valid before any of its messages
    /// have been processed.
    void set_locate(std::uint16_t locate);

    // --- ITCH input ----------------------------------------------------------
    void on(const itch::AddOrder& m);
    void on(const itch::AddOrderMpid& m);
    void on(const itch::OrderExecuted& m);
    void on(const itch::OrderExecutedWithPrice& m);
    void on(const itch::OrderCancel& m);
    void on(const itch::OrderDelete& m);
    void on(const itch::OrderReplace& m);
    void on(const itch::StockTradingAction& m);

    /// Call once after the last message: closes the trading session if the
    /// data ended early and records the final snapshot.
    void finish();

    /// True once nothing further in the data can change the results (trading
    /// has ended and every markout has been sampled).
    [[nodiscard]] bool done() const noexcept;

    // --- results -------------------------------------------------------------
    [[nodiscard]] const SimConfig& config() const noexcept { return config_; }
    [[nodiscard]] const std::vector<Fill>& fills() const noexcept { return fills_; }
    [[nodiscard]] const std::vector<OwnOrder>& orders() const noexcept { return orders_; }
    [[nodiscard]] const std::vector<Snapshot>& snapshots() const noexcept { return snapshots_; }
    [[nodiscard]] const SimCounters& counters() const noexcept { return counters_; }
    [[nodiscard]] const BookBuilder& builder() const noexcept { return builder_; }
    [[nodiscard]] const OrderBook& book() const noexcept { return builder_.book(config_.locate); }
    [[nodiscard]] const std::string& strategy_name() const noexcept { return strategy_name_; }

    [[nodiscard]] Timestamp now() const noexcept { return now_; }
    [[nodiscard]] Qty position() const noexcept { return position_; }
    [[nodiscard]] Qty max_position() const noexcept { return max_position_; }
    [[nodiscard]] Qty min_position() const noexcept { return min_position_; }
    [[nodiscard]] Price mid2() const noexcept { return mid2_; }

    /// P&L in dollars. `gross` excludes fees; the two components always add up to it exactly.
    [[nodiscard]] double gross_pnl() const noexcept;
    [[nodiscard]] double spread_capture() const noexcept;
    [[nodiscard]] double inventory_pnl() const noexcept;
    [[nodiscard]] double fees() const noexcept { return fees_; }
    [[nodiscard]] double net_pnl() const noexcept { return gross_pnl() - fees_; }

    /// Raw integer accounting, for exact checks: 2*cash + position*mid2 == spread2 + inventory2.
    [[nodiscard]] std::int64_t cash() const noexcept { return cash_; }
    [[nodiscard]] std::int64_t spread_capture2() const noexcept { return spread2_; }
    [[nodiscard]] std::int64_t inventory2() const noexcept { return inventory2_; }

private:
    friend class TradingApi;

    struct PendingAction {
        Timestamp due = 0;
        std::uint64_t seq = 0; ///< Tie-break: actions with the same due time apply in the order they were sent.
        std::uint32_t order_index = 0;
        bool is_cancel = false;

        friend bool operator>(const PendingAction& a, const PendingAction& b) noexcept
        {
            return a.due != b.due ? a.due > b.due : a.seq > b.seq;
        }
    };

    // Trading API (reached through TradingApi).
    std::uint64_t submit(Side side, Price price, Qty qty, OrderKind kind);
    void cancel(std::uint64_t order_id);
    [[nodiscard]] const OwnOrder& order(std::uint64_t order_id) const;

    // Per-message flow.
    [[nodiscard]] bool mine(const itch::Header& h) const noexcept { return h.locate == config_.locate; }
    void begin_event(Timestamp ts);
    void end_event();
    void advance_time(Timestamp ts);
    void remember_market_before();

    // Effects of market events on our resting orders.
    void on_real_execution(std::uint64_t ref, std::uint32_t shares, bool printable, std::uint32_t execution_price);
    void on_real_removal(std::uint64_t ref, std::uint32_t shares, bool whole_order);
    void on_real_add(Side side, std::uint32_t shares, std::uint32_t price);

    // Internal scheduled events.
    void start_trading(Timestamp ts);
    void end_trading(Timestamp ts);
    void activate(const PendingAction& action);
    void take_snapshot(Timestamp ts);
    void sample_markouts(Timestamp ts);
    [[nodiscard]] Timestamp next_markout_due() const noexcept;

    // Order handling.
    void take_liquidity(std::uint32_t order_index, bool price_limited);
    void apply_fill(std::uint32_t order_index, Qty qty, Price price, bool maker);
    void finish_order(std::uint32_t order_index, OrderState state);
    void sorted_live(Side side, std::vector<std::uint32_t>& out) const;
    void update_mid();
    void deliver_fills();
    [[nodiscard]] bool trading_active() const noexcept
    {
        return started_ && !ended_ && !halted_;
    }

    SimConfig config_;
    Strategy* strategy_;
    std::string strategy_name_;
    TradingApi api_;
    BookBuilder builder_;

    std::vector<OwnOrder> orders_;
    std::vector<std::uint32_t> live_; ///< Indices into orders_ of orders resting in the book.
    std::priority_queue<PendingAction, std::vector<PendingAction>, std::greater<>> pending_;
    std::uint64_t next_action_seq_ = 0;

    std::vector<Fill> fills_;
    std::vector<Snapshot> snapshots_;
    std::array<std::size_t, kMaxMarkouts> markout_cursor_{}; ///< Next fill to sample, per horizon.
    std::size_t undelivered_fill_ = 0;                       ///< Next fill to report to the strategy.
    std::vector<std::uint32_t> scratch_;

    Timestamp now_ = 0;
    Timestamp next_snapshot_ = 0;
    bool started_ = false;
    bool ended_ = false;
    bool halted_ = false;
    bool finished_ = false;
    bool saw_message_ = false;

    Qty position_ = 0;
    Qty max_position_ = 0;
    Qty min_position_ = 0;
    std::int64_t cash_ = 0;      ///< 1/10,000 dollar.
    std::int64_t spread2_ = 0;   ///< 1/20,000 dollar.
    std::int64_t inventory2_ = 0;
    Price mid2_ = 0;
    double fees_ = 0.0;
    MarketBefore before_;

    SimCounters counters_;
};

// --- TradingApi inline forwarding --------------------------------------------

inline Timestamp TradingApi::now() const noexcept { return sim_->now(); }
inline const OrderBook& TradingApi::book() const noexcept { return sim_->book(); }
inline Price TradingApi::tick() const noexcept { return sim_->config().tick; }
inline Qty TradingApi::position() const noexcept { return sim_->position(); }
inline std::uint64_t TradingApi::submit(Side side, Price price, Qty qty, OrderKind kind)
{
    return sim_->submit(side, price, qty, kind);
}
inline void TradingApi::cancel(std::uint64_t order_id) { sim_->cancel(order_id); }
inline const OwnOrder& TradingApi::order(std::uint64_t order_id) const { return sim_->order(order_id); }

} // namespace hftsim
