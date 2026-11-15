#include "hftsim/strategy/market_maker.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace hftsim {

namespace {

// Guards against a value that is mathematically on a tick boundary landing a
// hair to the wrong side of it in floating point.
constexpr double kRoundingSlack = 1e-9;

Price floor_to_tick(double price, Price tick) noexcept
{
    return static_cast<Price>(std::floor(price / static_cast<double>(tick) + kRoundingSlack)) * tick;
}

Price ceil_to_tick(double price, Price tick) noexcept
{
    return static_cast<Price>(std::ceil(price / static_cast<double>(tick) - kRoundingSlack)) * tick;
}

} // namespace

MarketMaker::MarketMaker(const MarketMakerConfig& config) : config_(config)
{
    if (config_.quote_size <= 0) {
        throw std::invalid_argument("MarketMaker: quote_size must be positive");
    }
    if (config_.max_position < config_.quote_size) {
        throw std::invalid_argument("MarketMaker: max_position must be at least quote_size");
    }
    if (config_.half_spread_ticks < 0.0 || config_.skew_ticks_per_lot < 0.0) {
        throw std::invalid_argument("MarketMaker: half_spread_ticks and skew_ticks_per_lot must not be negative");
    }
}

std::string MarketMaker::name() const
{
    std::ostringstream os;
    os << "market_maker(size=" << config_.quote_size << ", max_position=" << config_.max_position
       << ", fair=" << (config_.use_microprice ? "microprice" : "mid") << ", half_spread_ticks="
       << config_.half_spread_ticks << ", skew_ticks_per_lot=" << config_.skew_ticks_per_lot
       << ", improve=" << (config_.allow_improve ? "yes" : "no") << ")";
    return os.str();
}

MarketMaker::Quotes MarketMaker::desired_quotes(const OrderBook& book, Price tick, Qty position) const
{
    Quotes q;
    const Level* bid = book.best(Side::Buy);
    const Level* ask = book.best(Side::Sell);
    if (bid == nullptr || ask == nullptr || bid->price >= ask->price) {
        return q; // no orderly two-sided market: stay out
    }
    const Price best_bid = bid->price;
    const Price best_ask = ask->price;
    const auto tick_d = static_cast<double>(tick);

    double fair = 0.5 * static_cast<double>(best_bid + best_ask);
    if (config_.use_microprice) {
        const auto bid_size = static_cast<double>(bid->qty);
        const auto ask_size = static_cast<double>(ask->qty);
        fair = (static_cast<double>(best_bid) * ask_size + static_cast<double>(best_ask) * bid_size) /
               (bid_size + ask_size);
    }

    const double lots = static_cast<double>(position) / static_cast<double>(config_.quote_size);
    const double reservation = fair - config_.skew_ticks_per_lot * tick_d * lots;

    Price bid_price = floor_to_tick(reservation - config_.half_spread_ticks * tick_d, tick);
    Price ask_price = ceil_to_tick(reservation + config_.half_spread_ticks * tick_d, tick);

    // Stay passive: never at or through the other side, and (unless allowed
    // to improve) never ahead of the current touch.
    const Price highest_bid = config_.allow_improve ? best_ask - tick : best_bid;
    const Price lowest_ask = config_.allow_improve ? best_bid + tick : best_ask;
    bid_price = std::min(bid_price, highest_bid);
    ask_price = std::max(ask_price, lowest_ask);
    if (bid_price >= ask_price) {
        ask_price = bid_price + tick; // only possible with a zero half-spread
    }

    q.bid_price = bid_price;
    q.ask_price = ask_price;
    q.bid = bid_price > 0 && position + config_.quote_size <= config_.max_position;
    q.ask = position - config_.quote_size >= -config_.max_position;
    return q;
}

void MarketMaker::on_book_update(TradingApi& api)
{
    const Quotes q = desired_quotes(api.book(), api.tick(), api.position());
    manage(api, Side::Buy, q.bid, q.bid_price, bid_id_);
    manage(api, Side::Sell, q.ask, q.ask_price, ask_id_);
}

/// Keep at most one working order per side. If the working order is no
/// longer wanted at its price, cancel it and wait for the cancel to take
/// effect before quoting again, so we are never exposed twice on one side.
void MarketMaker::manage(TradingApi& api, Side side, bool want, Price price, std::uint64_t& working_id)
{
    if (working_id != 0) {
        const OwnOrder& working = api.order(working_id);
        if (working.working()) {
            if (!want || working.price != price) {
                api.cancel(working_id); // a no-op if a cancel is already in flight
            }
            return;
        }
        working_id = 0; // filled, cancelled or rejected
    }
    if (want) {
        working_id = api.submit(side, price, config_.quote_size, OrderKind::PostOnly);
    }
}

} // namespace hftsim
