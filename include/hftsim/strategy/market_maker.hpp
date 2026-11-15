#pragma once

// Inventory-aware market maker.
//
// Each time the book changes the strategy computes a two-sided quote:
//
//   fair        = mid price, or the size-weighted "microprice"
//                   (bid * ask_size + ask * bid_size) / (bid_size + ask_size),
//                 which leans towards the side with less resting size, i.e.
//                 the direction the next price move is more likely to take
//   reservation = fair - skew * inventory            (inventory in quote lots)
//   bid         = round_down(reservation - half_spread)
//   ask         = round_up  (reservation + half_spread)
//
// The reservation price is the Avellaneda-Stoikov idea in its simplest form:
// holding inventory makes us shade both quotes so the market is more likely
// to take the position off our hands than to add to it. Quotes are then
// clamped so they are always passive (post-only), and a side is switched off
// when a fill there would breach the position limit.
//
// With use_microprice = false and skew = 0 this is the naive baseline:
// always join the best bid and the best ask.

#include <cstdint>
#include <string>

#include "hftsim/book/order_book.hpp"
#include "hftsim/sim/simulator.hpp"
#include "hftsim/types.hpp"

namespace hftsim {

struct MarketMakerConfig {
    Qty quote_size = 100;             ///< Shares per quote.
    Qty max_position = 500;           ///< Absolute position limit, in shares.
    bool use_microprice = true;       ///< false: fair value is the plain mid.
    double half_spread_ticks = 0.5;   ///< Each quote's minimum distance from the reservation price.
    double skew_ticks_per_lot = 0.25; ///< Reservation shift, in ticks, per quote_size of inventory.
    bool allow_improve = false;       ///< May quote inside the spread when it is wider than one tick.
};

class MarketMaker final : public Strategy {
public:
    struct Quotes {
        bool bid = false;
        bool ask = false;
        Price bid_price = 0;
        Price ask_price = 0;
    };

    explicit MarketMaker(const MarketMakerConfig& config);

    [[nodiscard]] std::string name() const override;
    void on_book_update(TradingApi& api) override;

    /// The quotes the strategy wants for this book and position. Pure
    /// function of its arguments; exposed so it can be tested directly.
    [[nodiscard]] Quotes desired_quotes(const OrderBook& book, Price tick, Qty position) const;

    [[nodiscard]] const MarketMakerConfig& config() const noexcept { return config_; }

private:
    void manage(TradingApi& api, Side side, bool want, Price price, std::uint64_t& working_id);

    MarketMakerConfig config_;
    std::uint64_t bid_id_ = 0; ///< Our working bid, or 0.
    std::uint64_t ask_id_ = 0; ///< Our working ask, or 0.
};

} // namespace hftsim
