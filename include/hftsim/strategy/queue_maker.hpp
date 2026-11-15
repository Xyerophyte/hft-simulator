#pragma once

// Queue-aware market maker.
//
// The naive market maker joins the best bid and offer and takes whatever
// fills come. Measured on real data, those fills lose money, and how much
// depends on where the order stood in its queue just before it traded:
//
//   * an order left alone at its price, after everything else there has gone,
//     is hit by the next order to arrive and loses the most;
//   * an order that trades with little resting behind it was the end of a
//     level that was being used up, and the price follows through;
//   * an order that trades from the front of a level with plenty still behind
//     it is close to breaking even: the level usually survives the trade.
//
// So this strategy quotes the same prices as the naive one but decides, on
// every book update, whether each order is still worth having:
//
//   join   at the best price of a side, only into a level that already holds
//          at least `min_level` shares and (optionally) only when that side
//          holds at least `min_share` of the size at the touch
//   keep   while the market has not moved more than `keep_ticks` away; an
//          order the market has moved away from keeps its place in the queue
//          for when the price comes back
//   leave  when the order is ahead of the market (alone inside the spread),
//          when its level has shrunk below `min_level`, or when it is about
//          to trade (`front` shares or fewer ahead) without at least
//          `min_behind` shares behind it
//
// Everything it uses is visible to a real participant: the public book and
// the position of its own order.

#include <cstdint>
#include <string>

#include "hftsim/sim/simulator.hpp"
#include "hftsim/types.hpp"

namespace hftsim {

struct QueueMakerConfig {
    Qty quote_size = 100;    ///< Shares per quote.
    Qty max_position = 500;  ///< Absolute position limit, in shares.
    Qty min_level = 300;     ///< Smallest level, in displayed shares, worth joining or staying in.
    Qty front = 200;         ///< An order with this many shares ahead or fewer is about to trade.
    Qty min_behind = 500;    ///< Shares that must be behind an order that is about to trade.
    double min_share = 0.0;  ///< Join only if our side holds at least this share of the touch size (0 = any).
    int keep_ticks = 2;      ///< Keep an order the market has moved away from by up to this many ticks.
    int max_spread_ticks = 1; ///< Join only when the spread is at most this wide.
};

class QueueMaker final : public Strategy {
public:
    enum class Verdict : std::uint8_t { Keep, Leave };

    explicit QueueMaker(const QueueMakerConfig& config);

    [[nodiscard]] std::string name() const override;
    void on_book_update(TradingApi& api) override;

    /// Should a new order join `side` of this book? Pure function, exposed for tests.
    [[nodiscard]] bool should_join(const OrderBook& book, Price tick, Side side, Qty position) const;

    /// Is a resting order at `price` with `queue_ahead` shares in front of it still worth having?
    [[nodiscard]] Verdict judge(const OrderBook& book, Price tick, Side side, Price price, Qty queue_ahead,
                                Qty position) const;

    [[nodiscard]] const QueueMakerConfig& config() const noexcept { return config_; }

private:
    void manage(TradingApi& api, Side side, std::uint64_t& working_id);

    QueueMakerConfig config_;
    std::uint64_t bid_id_ = 0;
    std::uint64_t ask_id_ = 0;
};

} // namespace hftsim
