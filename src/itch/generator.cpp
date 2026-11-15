#include "hftsim/itch/generator.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/wire.hpp"

namespace hftsim::itch {

namespace {

constexpr std::size_t kMaxLivePerSymbol = 600;

Symbol make_symbol(std::uint16_t locate)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "SYN%03u", static_cast<unsigned>(locate));
    return Symbol(buf);
}

Header make_header(std::uint16_t locate, Timestamp ts)
{
    Header h;
    h.locate = locate;
    h.tracking = 0;
    h.timestamp = ts;
    return h;
}

} // namespace

Generator::Generator(const GeneratorConfig& config) : config_(config), rng_(config.seed)
{
    if (config_.symbols == 0 || config_.symbols > 60'000) {
        throw std::invalid_argument("Generator: symbols must be in [1, 60000]");
    }
    if (config_.tick == 0) {
        throw std::invalid_argument("Generator: tick must be positive");
    }
    if (config_.initial_mid / config_.tick < 1'000) {
        throw std::invalid_argument("Generator: initial_mid must be at least 1000 ticks");
    }
    if (config_.end <= config_.start) {
        throw std::invalid_argument("Generator: end must be after start");
    }
    total_weight_ = config_.weight_add + config_.weight_delete + config_.weight_execute + config_.weight_replace +
                    config_.weight_cancel + config_.weight_hidden_trade;
    if (config_.weight_add == 0) {
        throw std::invalid_argument("Generator: weight_add must be positive");
    }

    live_.resize(static_cast<std::size_t>(config_.symbols) + 1);
    now_ = config_.start;
    mean_gap_ = std::max<Timestamp>(1, (config_.end - config_.start) / std::max<std::uint64_t>(1, config_.order_messages));
}

bool Generator::next(std::vector<std::byte>& out, std::uint64_t max_order_messages)
{
    if (finished_) {
        return false;
    }
    if (!preamble_done_) {
        emit_preamble(out);
        preamble_done_ = true;
    }

    const std::uint64_t begin = emitted_;
    unsigned stalled = 0;
    while (emitted_ < config_.order_messages && emitted_ - begin < max_order_messages) {
        const std::uint64_t before = emitted_;
        step(out);
        if (emitted_ == before) {
            if (++stalled > 10'000) {
                throw std::runtime_error("Generator: order flow stalled");
            }
        } else {
            stalled = 0;
        }
    }

    if (emitted_ >= config_.order_messages) {
        emit_epilogue(out);
        finished_ = true;
        return false;
    }
    return true;
}

void Generator::emit_preamble(std::vector<std::byte>& out)
{
    SystemEvent start_of_messages;
    start_of_messages.h = make_header(0, config_.start);
    start_of_messages.event_code = 'O';
    encode(out, start_of_messages);

    for (std::uint32_t i = 1; i <= config_.symbols; ++i) {
        const auto locate = static_cast<std::uint16_t>(i);

        StockDirectory dir;
        dir.h = make_header(locate, config_.start);
        dir.stock = make_symbol(locate);
        dir.market_category = 'Q';
        dir.financial_status = 'N';
        dir.round_lot_size = 100;
        dir.round_lots_only = 'N';
        dir.issue_classification = 'C';
        dir.issue_subtype = {'Z', ' '};
        dir.authenticity = 'T'; // test issue
        dir.short_sale_threshold = 'N';
        dir.ipo_flag = 'N';
        dir.luld_tier = '1';
        dir.etp_flag = 'N';
        dir.etp_leverage = 0;
        dir.inverse_indicator = 'N';
        encode(out, dir);

        StockTradingAction action;
        action.h = make_header(locate, config_.start);
        action.stock = dir.stock;
        action.trading_state = 'T';
        encode(out, action);
    }

    for (const char code : {'S', 'Q'}) {
        SystemEvent ev;
        ev.h = make_header(0, config_.start);
        ev.event_code = code;
        encode(out, ev);
    }

    for (std::uint32_t i = 1; i <= config_.symbols; ++i) {
        seed_book(out, static_cast<std::uint16_t>(i));
    }
}

void Generator::emit_epilogue(std::vector<std::byte>& out)
{
    const Timestamp ts = std::max(now_, config_.end);
    for (const char code : {'M', 'E', 'C'}) {
        SystemEvent ev;
        ev.h = make_header(0, ts);
        ev.event_code = code;
        encode(out, ev);
    }
}

void Generator::seed_book(std::vector<std::byte>& out, std::uint16_t locate)
{
    for (std::uint32_t level = 1; level <= config_.seed_levels; ++level) {
        const std::uint32_t offset = level * config_.tick;
        for (int n = 0; n < 2; ++n) {
            emit_add(out, locate, Side::Buy, pick_shares(), config_.initial_mid - offset);
            emit_add(out, locate, Side::Sell, pick_shares(), config_.initial_mid + offset);
        }
    }
}

void Generator::step(std::vector<std::byte>& out)
{
    now_ = std::min(config_.end, now_ + 1 + rng_.next() % (2 * mean_gap_ - 1));

    const auto locate = static_cast<std::uint16_t>(1 + rng_.below(config_.symbols));
    std::uint32_t r = rng_.below(total_weight_);

    if (r < config_.weight_add) {
        // Keep books at a realistic, bounded size: once a security has many
        // live orders, turn further adds into deletes.
        if (live_[locate].size() > kMaxLivePerSymbol && do_delete(out, locate)) {
            return;
        }
        do_add(out, locate);
        return;
    }
    r -= config_.weight_add;

    bool done = false;
    if (r < config_.weight_delete) {
        done = do_delete(out, locate);
    } else if ((r -= config_.weight_delete) < config_.weight_execute) {
        done = do_execute(out, locate);
    } else if ((r -= config_.weight_execute) < config_.weight_replace) {
        done = do_replace(out, locate);
    } else if ((r -= config_.weight_replace) < config_.weight_cancel) {
        done = do_cancel(out, locate);
    } else {
        do_hidden_trade(out, locate);
        done = true;
    }
    if (!done) {
        do_add(out, locate);
    }
}

void Generator::emit_add(std::vector<std::byte>& out, std::uint16_t locate, Side side, std::uint32_t shares,
                         std::uint32_t price)
{
    const std::uint64_t ref = next_ref_++;
    if (rng_.below(8) == 0) {
        AddOrderMpid m;
        m.h = make_header(locate, now_);
        m.order_ref = ref;
        m.side = side;
        m.shares = shares;
        m.stock = make_symbol(locate);
        m.price = price;
        m.attribution = {'S', 'Y', 'N', 'T'};
        encode(out, m);
    } else {
        AddOrder m;
        m.h = make_header(locate, now_);
        m.order_ref = ref;
        m.side = side;
        m.shares = shares;
        m.stock = make_symbol(locate);
        m.price = price;
        encode(out, m);
    }
    builder_.add(locate, ref, side, shares, price);
    live_[locate].push_back(ref);
    remember(locate, ref);
    ++emitted_;
}

void Generator::remember(std::uint16_t /*locate*/, std::uint64_t ref)
{
    const std::uint32_t idx = builder_.index_of(ref);
    if (idx == kNullIndex) {
        return;
    }
    if (idx >= ref_of_node_.size()) {
        ref_of_node_.resize(static_cast<std::size_t>(idx) + 1, 0);
    }
    ref_of_node_[idx] = ref;
}

std::uint32_t Generator::pick_shares()
{
    if (rng_.below(100) < 15) {
        return rng_.between(1, 99); // odd lot
    }
    return 100 * rng_.between(1, 5);
}

std::uint32_t Generator::pick_price(std::uint16_t locate, Side side)
{
    const OrderBook& book = builder_.book(locate);
    const Level* own = book.best(side);
    const Level* opp = book.best(opposite(side));
    const auto tick = static_cast<std::int64_t>(config_.tick);
    const std::int64_t away = side == Side::Buy ? -1 : 1; // direction that moves away from the market

    // Distance from the OPPOSITE touch, in ticks, geometrically distributed
    // from 1 (the most aggressive price that does not lock the book). Placing
    // relative to the other side is what keeps the market stable: when the
    // spread opens up, the likeliest prices fall inside it and close it
    // again, and no single level accumulates unbounded size.
    std::int64_t k = 1;
    while (k < static_cast<std::int64_t>(config_.max_depth_ticks) && rng_.below(100) < config_.depth_decay_pct) {
        ++k;
    }

    std::int64_t price;
    if (opp != nullptr) {
        price = static_cast<std::int64_t>(opp->price) + away * k * tick;
    } else if (own != nullptr) {
        price = static_cast<std::int64_t>(own->price) + away * (k - 1) * tick;
    } else {
        price = static_cast<std::int64_t>(config_.initial_mid) + away * k * tick;
    }
    if (price < tick || price > 4'000'000'000LL) {
        return 0; // out of range: caller skips this event
    }
    return static_cast<std::uint32_t>(price);
}

void Generator::do_add(std::vector<std::byte>& out, std::uint16_t locate)
{
    const Side side = rng_.below(2) == 0 ? Side::Buy : Side::Sell;
    const std::uint32_t price = pick_price(locate, side);
    if (price == 0) {
        return;
    }
    emit_add(out, locate, side, pick_shares(), price);
}

std::uint64_t Generator::pick_live(std::uint16_t locate)
{
    std::vector<std::uint64_t>& refs = live_[locate];
    for (int attempt = 0; attempt < 32 && !refs.empty(); ++attempt) {
        const std::size_t pos = rng_.below(static_cast<std::uint32_t>(refs.size()));
        const std::uint64_t ref = refs[pos];
        // Every pick removes the entry: callers either delete the order or
        // re-register it. Stale entries (orders that were fully executed)
        // are dropped here as they are found.
        refs[pos] = refs.back();
        refs.pop_back();
        if (builder_.find(ref) != nullptr) {
            return ref;
        }
    }
    return 0;
}

bool Generator::do_delete(std::vector<std::byte>& out, std::uint16_t locate)
{
    const std::uint64_t ref = pick_live(locate);
    if (ref == 0) {
        return false;
    }
    OrderDelete m;
    m.h = make_header(locate, now_);
    m.order_ref = ref;
    encode(out, m);
    builder_.remove(ref);
    ++emitted_;
    return true;
}

bool Generator::do_cancel(std::vector<std::byte>& out, std::uint16_t locate)
{
    const std::uint64_t ref = pick_live(locate);
    if (ref == 0) {
        return false;
    }
    live_[locate].push_back(ref); // a partial cancel leaves the order live
    const std::uint32_t qty = builder_.find(ref)->qty;
    if (qty < 2) {
        return false;
    }
    OrderCancel m;
    m.h = make_header(locate, now_);
    m.order_ref = ref;
    m.cancelled_shares = rng_.between(1, qty - 1);
    encode(out, m);
    builder_.cancel(ref, m.cancelled_shares);
    ++emitted_;
    return true;
}

bool Generator::do_replace(std::vector<std::byte>& out, std::uint16_t locate)
{
    const std::uint64_t ref = pick_live(locate);
    if (ref == 0) {
        return false;
    }
    const Side side = builder_.find(ref)->side;
    const std::uint32_t price = pick_price(locate, side);
    if (price == 0) {
        live_[locate].push_back(ref);
        return false;
    }
    OrderReplace m;
    m.h = make_header(locate, now_);
    m.original_ref = ref;
    m.new_ref = next_ref_++;
    m.shares = pick_shares();
    m.price = price;
    encode(out, m);
    builder_.replace(m.original_ref, m.new_ref, m.shares, m.price);
    live_[locate].push_back(m.new_ref);
    remember(locate, m.new_ref);
    ++emitted_;
    return true;
}

bool Generator::do_execute(std::vector<std::byte>& out, std::uint16_t locate)
{
    const OrderBook& book = builder_.book(locate);
    Side side = rng_.below(2) == 0 ? Side::Buy : Side::Sell; // side of the resting orders that get hit
    if (book.best(side) == nullptr) {
        side = opposite(side);
        if (book.best(side) == nullptr) {
            return false;
        }
    }

    // One aggressor may sweep several resting orders; all resulting messages
    // carry the same timestamp, as on a real feed.
    // Occasionally: an order displayed here but ranked one tick better trades
    // at that better price, out of queue order.
    if (rng_.below(12) == 0 && do_ranked_execute(out, locate, side)) {
        return true;
    }

    std::uint32_t remaining = pick_shares();
    bool any = false;
    for (int fills = 0; fills < 3 && remaining > 0; ++fills) {
        const Level* level = book.best(side);
        if (level == nullptr) {
            break;
        }
        const std::uint32_t idx = level->head;
        const std::uint64_t ref = ref_of_node_[idx];
        const OrderNode& node = builder_.pool()[idx];
        const std::uint32_t shares = std::min(remaining, node.qty);

        if (rng_.below(16) == 0) {
            OrderExecutedWithPrice m;
            m.h = make_header(locate, now_);
            m.order_ref = ref;
            m.executed_shares = shares;
            m.match_number = next_match_++;
            m.printable = 'Y';
            m.execution_price = node.price;
            encode(out, m);
        } else {
            OrderExecuted m;
            m.h = make_header(locate, now_);
            m.order_ref = ref;
            m.executed_shares = shares;
            m.match_number = next_match_++;
            encode(out, m);
        }
        builder_.execute(ref, shares);
        remaining -= shares;
        ++emitted_;
        any = true;
    }
    return any;
}

bool Generator::do_ranked_execute(std::vector<std::byte>& out, std::uint16_t locate, Side side)
{
    const OrderBook& book = builder_.book(locate);
    const Level* level = book.best(side);
    const Level* opp = book.best(opposite(side));
    if (level == nullptr || opp == nullptr) {
        return false;
    }
    // One tick more aggressive than displayed, and still inside the spread.
    const auto tick = static_cast<std::int64_t>(config_.tick);
    const std::int64_t ranked =
        side == Side::Buy ? static_cast<std::int64_t>(level->price) + tick : static_cast<std::int64_t>(level->price) - tick;
    const bool inside = side == Side::Buy ? ranked < static_cast<std::int64_t>(opp->price)
                                          : ranked > static_cast<std::int64_t>(opp->price);
    if (!inside) {
        return false;
    }

    // Some order in the queue, usually not the first.
    std::uint32_t idx = level->head;
    for (std::uint32_t steps = rng_.below(5); steps > 0 && builder_.pool()[idx].next != kNullIndex; --steps) {
        idx = builder_.pool()[idx].next;
    }
    const std::uint64_t ref = ref_of_node_[idx];
    const std::uint32_t qty = builder_.pool()[idx].qty;

    OrderExecutedWithPrice m;
    m.h = make_header(locate, now_);
    m.order_ref = ref;
    m.executed_shares = std::min(pick_shares(), qty);
    m.match_number = next_match_++;
    m.printable = 'Y';
    m.execution_price = static_cast<std::uint32_t>(ranked);
    encode(out, m);
    builder_.execute(ref, m.executed_shares);
    ++emitted_;
    return true;
}

void Generator::do_hidden_trade(std::vector<std::byte>& out, std::uint16_t locate)
{
    const OrderBook& book = builder_.book(locate);
    const Side side = rng_.below(2) == 0 ? Side::Buy : Side::Sell;
    const Level* level = book.best(side);

    Trade m;
    m.h = make_header(locate, now_);
    m.order_ref = 0;
    m.side = side;
    m.shares = pick_shares();
    m.stock = make_symbol(locate);
    m.price = level != nullptr ? level->price : config_.initial_mid;
    m.match_number = next_match_++;
    encode(out, m);
    ++emitted_;
}

std::vector<std::byte> generate(const GeneratorConfig& config)
{
    Generator generator(config);
    std::vector<std::byte> out;
    out.reserve(static_cast<std::size_t>(config.order_messages) * 36);
    while (generator.next(out, 1'000'000)) {
    }
    return out;
}

} // namespace hftsim::itch
