#include "hftsim/strategy/queue_maker.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace hftsim {

namespace {

/// Both sides quoted and not crossed.
bool orderly(const Level* bid, const Level* ask) noexcept
{
    return bid != nullptr && ask != nullptr && bid->price < ask->price;
}

} // namespace

QueueMaker::QueueMaker(const QueueMakerConfig& config) : config_(config)
{
    if (config_.quote_size <= 0) {
        throw std::invalid_argument("QueueMaker: quote_size must be positive");
    }
    if (config_.max_position < config_.quote_size) {
        throw std::invalid_argument("QueueMaker: max_position must be at least quote_size");
    }
    if (config_.min_level < 0 || config_.front < 0 || config_.min_behind < 0) {
        throw std::invalid_argument("QueueMaker: min_level, front and min_behind must not be negative");
    }
    if (config_.min_share < 0.0 || config_.min_share >= 1.0) {
        throw std::invalid_argument("QueueMaker: min_share must be in [0, 1)");
    }
    if (config_.keep_ticks < 0 || config_.max_spread_ticks < 1) {
        throw std::invalid_argument("QueueMaker: keep_ticks must not be negative and max_spread_ticks at least 1");
    }
}

std::string QueueMaker::name() const
{
    std::ostringstream os;
    os << "queue_maker(size=" << config_.quote_size << ", max_position=" << config_.max_position
       << ", min_level=" << config_.min_level << ", front=" << config_.front << ", min_behind=" << config_.min_behind
       << ", min_share=" << config_.min_share << ", keep_ticks=" << config_.keep_ticks
       << ", max_spread_ticks=" << config_.max_spread_ticks << ")";
    return os.str();
}

bool QueueMaker::should_join(const OrderBook& book, Price tick, Side side, Qty position) const
{
    const Level* bid = book.best(Side::Buy);
    const Level* ask = book.best(Side::Sell);
    if (!orderly(bid, ask)) {
        return false;
    }
    // A fill must not take us past the position limit.
    if (side == Side::Buy ? position + config_.quote_size > config_.max_position
                          : position - config_.quote_size < -config_.max_position) {
        return false;
    }
    if (static_cast<Price>(ask->price) - static_cast<Price>(bid->price) > config_.max_spread_ticks * tick) {
        return false;
    }
    const auto own = static_cast<Qty>(side == Side::Buy ? bid->qty : ask->qty);
    const auto other = static_cast<Qty>(side == Side::Buy ? ask->qty : bid->qty);
    if (own < config_.min_level) {
        return false;
    }
    return static_cast<double>(own) >= config_.min_share * static_cast<double>(own + other);
}

QueueMaker::Verdict QueueMaker::judge(const OrderBook& book, Price tick, Side side, Price price, Qty queue_ahead,
                                      Qty position) const
{
    const Level* bid = book.best(Side::Buy);
    const Level* ask = book.best(Side::Sell);
    if (!orderly(bid, ask)) {
        return Verdict::Leave;
    }
    if (side == Side::Buy ? position + config_.quote_size > config_.max_position
                          : position - config_.quote_size < -config_.max_position) {
        return Verdict::Leave;
    }

    // How far behind the best price of our side we are, in ticks. Negative
    // means we are better than every displayed order: alone inside the spread.
    const Price touch = side == Side::Buy ? static_cast<Price>(bid->price) : static_cast<Price>(ask->price);
    const Price behind_touch = side == Side::Buy ? touch - price : price - touch;
    if (behind_touch < 0) {
        return Verdict::Leave;
    }
    if (behind_touch > 0) {
        return behind_touch <= config_.keep_ticks * tick ? Verdict::Keep : Verdict::Leave;
    }

    // We are part of the best level.
    const auto level = static_cast<Qty>(book.qty_at(side, static_cast<std::uint32_t>(price)));
    if (level < config_.min_level) {
        return Verdict::Leave;
    }
    const Qty behind = std::max<Qty>(0, level - queue_ahead);
    if (queue_ahead <= config_.front && behind < config_.min_behind) {
        return Verdict::Leave; // about to trade with nothing to stop the price following through
    }
    return Verdict::Keep;
}

void QueueMaker::on_book_update(TradingApi& api)
{
    manage(api, Side::Buy, bid_id_);
    manage(api, Side::Sell, ask_id_);
}

/// At most one working order per side. A cancel is given time to take effect
/// before the side is quoted again, so we are never exposed twice.
void QueueMaker::manage(TradingApi& api, Side side, std::uint64_t& working_id)
{
    const OrderBook& book = api.book();
    if (working_id != 0) {
        const OwnOrder& working = api.order(working_id);
        if (working.working()) {
            // An order still on its way has no queue position yet: judge it
            // as if it stood at the very back.
            const Qty ahead = working.state == OrderState::Live
                                  ? working.queue_ahead
                                  : static_cast<Qty>(book.qty_at(side, static_cast<std::uint32_t>(working.price)));
            if (judge(book, api.tick(), side, working.price, ahead, api.position()) == Verdict::Leave) {
                api.cancel(working_id); // a no-op if a cancel is already in flight
            }
            return;
        }
        working_id = 0; // filled, cancelled or rejected
    }
    if (should_join(book, api.tick(), side, api.position())) {
        const Level* level = book.best(side);
        working_id = api.submit(side, static_cast<Price>(level->price), config_.quote_size, OrderKind::PostOnly);
    }
}

} // namespace hftsim
