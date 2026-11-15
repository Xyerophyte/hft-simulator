// Simulator tests. Each scenario is a hand-written sequence of market events
// with a scripted strategy, small enough to work out the right answer on
// paper. Prices are in 1/10,000 dollar with a tick of 100 (one cent);
// timestamps are small integers (nanoseconds) for readability.

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hftsim/itch/messages.hpp"
#include "hftsim/sim/simulator.hpp"

using namespace hftsim;
using Catch::Approx;

namespace {

constexpr std::uint16_t kLoc = 1;

/// Strategy that runs scripted actions: each fires on the first book update
/// at or after its time.
struct Probe final : Strategy {
    struct Step {
        Timestamp at;
        std::function<void(TradingApi&)> action;
        bool done = false;
    };

    [[nodiscard]] std::string name() const override { return "probe"; }

    void at(Timestamp ts, std::function<void(TradingApi&)> action) { steps.push_back({ts, std::move(action)}); }

    void on_start(TradingApi&) override { started = true; }
    void on_end(TradingApi&) override { ended = true; }
    void on_fill(TradingApi&, const Fill& f) override { fills.push_back(f); }
    void on_book_update(TradingApi& api) override
    {
        ++updates;
        for (Step& step : steps) {
            if (!step.done && api.now() >= step.at) {
                step.done = true;
                step.action(api);
            }
        }
    }

    std::vector<Step> steps;
    std::vector<Fill> fills;
    int updates = 0;
    bool started = false;
    bool ended = false;
};

SimConfig test_config()
{
    SimConfig c;
    c.locate = kLoc;
    c.tick = 100;
    c.order_latency_ns = 10;
    c.cancel_latency_ns = 10;
    c.maker_fee_per_share = -0.002;
    c.taker_fee_per_share = 0.003;
    c.trading_start = 1;
    c.trading_end = 1'000'000;
    c.markout_horizons_ns = {1'000, 5'000};
    c.snapshot_interval_ns = 0;
    return c;
}

/// Feeds hand-built ITCH messages into a simulator.
struct Feed {
    Simulator& sim;
    std::uint16_t locate = kLoc;

    [[nodiscard]] itch::Header header(Timestamp ts) const
    {
        itch::Header h;
        h.locate = locate;
        h.timestamp = ts;
        return h;
    }
    void add(Timestamp ts, std::uint64_t ref, Side side, std::uint32_t shares, std::uint32_t price)
    {
        itch::AddOrder m;
        m.h = header(ts);
        m.order_ref = ref;
        m.side = side;
        m.shares = shares;
        m.price = price;
        sim.on(m);
    }
    void exec(Timestamp ts, std::uint64_t ref, std::uint32_t shares)
    {
        itch::OrderExecuted m;
        m.h = header(ts);
        m.order_ref = ref;
        m.executed_shares = shares;
        sim.on(m);
    }
    void exec_with_price(Timestamp ts, std::uint64_t ref, std::uint32_t shares, char printable)
    {
        itch::OrderExecutedWithPrice m;
        m.h = header(ts);
        m.order_ref = ref;
        m.executed_shares = shares;
        m.printable = printable;
        sim.on(m);
    }
    /// An execution at a price different from the order's displayed price.
    void exec_at(Timestamp ts, std::uint64_t ref, std::uint32_t shares, std::uint32_t execution_price)
    {
        itch::OrderExecutedWithPrice m;
        m.h = header(ts);
        m.order_ref = ref;
        m.executed_shares = shares;
        m.printable = 'Y';
        m.execution_price = execution_price;
        sim.on(m);
    }
    void cancel(Timestamp ts, std::uint64_t ref, std::uint32_t shares)
    {
        itch::OrderCancel m;
        m.h = header(ts);
        m.order_ref = ref;
        m.cancelled_shares = shares;
        sim.on(m);
    }
    void del(Timestamp ts, std::uint64_t ref)
    {
        itch::OrderDelete m;
        m.h = header(ts);
        m.order_ref = ref;
        sim.on(m);
    }
    void replace(Timestamp ts, std::uint64_t old_ref, std::uint64_t new_ref, std::uint32_t shares, std::uint32_t price)
    {
        itch::OrderReplace m;
        m.h = header(ts);
        m.original_ref = old_ref;
        m.new_ref = new_ref;
        m.shares = shares;
        m.price = price;
        sim.on(m);
    }
    void trading_state(Timestamp ts, char state)
    {
        itch::StockTradingAction m;
        m.h = header(ts);
        m.trading_state = state;
        sim.on(m);
    }
};

/// The accounting identity that must hold at all times, in exact integers:
/// marked-to-mid value == spread capture + inventory P&L.
void require_identity(const Simulator& sim)
{
    REQUIRE(2 * sim.cash() + sim.position() * sim.mid2() == sim.spread_capture2() + sim.inventory2());
}

} // namespace

// ---------------------------------------------------------------------------
// Queue position
// ---------------------------------------------------------------------------

TEST_CASE("sim: an order behind a queue fills only after the queue ahead has traded", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};

    std::uint64_t id = 0;
    probe.at(100, [&](TradingApi& api) { id = api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);  // 300 shares will be ahead of us
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 200, 10'000);  // arrives after us (we went live at t=110): behind

    REQUIRE(id == 1);
    const OwnOrder& order = sim.orders().at(0);
    REQUIRE(order.state == OrderState::Live);
    CHECK(order.submit_ts == 100);
    CHECK(order.live_ts == 110);
    CHECK(order.queue_ahead_at_join == 300);
    CHECK(order.queue_ahead == 300);

    feed.exec(300, 1, 100); // ahead of us trades
    CHECK(sim.orders().at(0).queue_ahead == 200);
    CHECK(sim.fills().empty());

    feed.exec(400, 1, 200); // the rest of the queue ahead trades
    CHECK(sim.orders().at(0).queue_ahead == 0);
    CHECK(sim.fills().empty());

    feed.exec(500, 3, 150); // an order BEHIND us trades: the aggressor reached us first
    REQUIRE(sim.fills().size() == 1);
    const Fill& fill = sim.fills().front();
    CHECK(fill.order_id == id);
    CHECK(fill.ts == 500);
    CHECK(fill.side == Side::Buy);
    CHECK(fill.price == 10'000);
    CHECK(fill.qty == 100);
    CHECK(fill.maker);
    CHECK(fill.position_after == 100);
    CHECK(fill.queue_ahead_at_join == 300);
    CHECK(fill.queue_time_ns == 390);
    CHECK(fill.mid2 == 20'100);

    CHECK(sim.orders().at(0).state == OrderState::Filled);
    CHECK(sim.position() == 100);
    CHECK(sim.counters().maker_fills == 1);
    CHECK(sim.counters().orders_filled == 1);
    REQUIRE(probe.fills.size() == 1); // the strategy was told
    CHECK(probe.fills.front().qty == 100);
    require_identity(sim);
}

TEST_CASE("sim: a fill records the book as it stood before the burst that caused it", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);  // ahead of us
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 200, 10'000);  // behind us
    feed.add(300, 4, Side::Sell, 150, 10'100);

    // One aggressor sweeps the bid: two messages, one timestamp. By the time
    // the second one reaches us the book shows only what is left, but nobody
    // could have acted on that. The fill must describe the book before the
    // sweep started.
    feed.exec(500, 1, 300);
    CHECK(sim.fills().empty());
    feed.exec(500, 3, 150);

    REQUIRE(sim.fills().size() == 1);
    const Fill& fill = sim.fills().front();
    CHECK(fill.before.bid == 10'000);
    CHECK(fill.before.ask == 10'100);
    CHECK(fill.before.bid_qty == 500); // real orders only: ours is not in the replayed book
    CHECK(fill.before.ask_qty == 450);
    CHECK(fill.queue_ahead_before == 300);
    CHECK(fill.queue_behind_before == 200);
    require_identity(sim);
}

TEST_CASE("sim: a fill is capped by the volume that traded behind us", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Sell, 10'100, 500); });

    feed.add(100, 1, Side::Sell, 100, 10'100);
    feed.add(100, 2, Side::Buy, 300, 10'000);
    feed.add(200, 3, Side::Sell, 400, 10'100); // behind us

    feed.exec(300, 1, 100); // clears the queue ahead
    feed.exec(400, 3, 60);  // 60 shares trade behind us
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 60);
    CHECK(sim.fills()[0].side == Side::Sell);
    CHECK(sim.orders().at(0).state == OrderState::Live); // partially filled, still working
    CHECK(sim.orders().at(0).remaining() == 440);
    CHECK(sim.position() == -60);

    feed.exec(500, 3, 340); // the rest of the order behind us
    REQUIRE(sim.fills().size() == 2);
    CHECK(sim.fills()[1].qty == 340);
    CHECK(sim.position() == -400);
    CHECK(sim.orders().at(0).remaining() == 100);
    require_identity(sim);
}

TEST_CASE("sim: cancels ahead of us shorten the queue, cancels behind do not", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 200, 10'000); // behind
    feed.add(200, 4, Side::Buy, 500, 9'900);  // different price

    REQUIRE(sim.orders().at(0).queue_ahead == 300);

    feed.cancel(300, 1, 100); // partial cancel ahead
    CHECK(sim.orders().at(0).queue_ahead == 200);

    feed.del(310, 3); // delete behind
    CHECK(sim.orders().at(0).queue_ahead == 200);

    feed.del(320, 4); // delete at another price
    CHECK(sim.orders().at(0).queue_ahead == 200);

    feed.del(330, 1); // delete the rest ahead
    CHECK(sim.orders().at(0).queue_ahead == 0);
    CHECK(sim.fills().empty()); // cancels never fill us
}

TEST_CASE("sim: a replaced order leaves the queue ahead and rejoins behind us", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 10, 9'900);
    REQUIRE(sim.orders().at(0).queue_ahead == 300);

    feed.replace(300, 1, 9, 300, 10'000); // same price, but it loses its priority
    CHECK(sim.orders().at(0).queue_ahead == 0);

    feed.exec(400, 9, 50); // so when it trades, we were ahead of it
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 50);
}

TEST_CASE("sim: executions flagged non-printable move the queue but never fill us", "[sim][queue]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 400, 10'000);

    feed.exec_with_price(300, 1, 300, 'N'); // cross execution of the order ahead
    CHECK(sim.orders().at(0).queue_ahead == 0);

    feed.exec_with_price(400, 3, 100, 'N'); // cross execution behind us: not a continuous-market trade
    CHECK(sim.fills().empty());

    feed.exec_with_price(500, 3, 100, 'Y'); // an ordinary execution reported with a price
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 100);
}

// ---------------------------------------------------------------------------
// Quotes inside the spread
// ---------------------------------------------------------------------------

TEST_CASE("sim: a trade at a worse price than ours fills us first", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); }); // inside the 10,000 / 10,300 spread

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 10, 9'000);
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    CHECK(sim.orders().at(0).queue_ahead_at_join == 0); // nobody else at our price

    feed.exec(300, 1, 40); // a seller hit the 10,000 bid: it would have hit our 10,100 first
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 40);
    CHECK(sim.fills()[0].price == 10'100); // at OUR price, not the price of the real trade
    require_identity(sim);
}

TEST_CASE("sim: a real order that crosses our quote trades with us at our price", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 10, 9'000);

    feed.add(300, 4, Side::Sell, 50, 10'200); // does not reach our bid
    CHECK(sim.fills().empty());

    feed.add(400, 5, Side::Sell, 60, 10'100); // locks our bid
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 60);
    CHECK(sim.fills()[0].price == 10'100);

    feed.add(500, 6, Side::Sell, 70, 10'050); // priced through our bid
    REQUIRE(sim.fills().size() == 2);
    CHECK(sim.fills()[1].qty == 40);          // only 40 of ours were left
    CHECK(sim.fills()[1].price == 10'100);    // we are the resting order: our price
    CHECK(sim.orders().at(0).state == OrderState::Filled);
}

TEST_CASE("sim: a replace that moves a real order across our quote fills us", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 10, 9'000);

    feed.replace(300, 2, 8, 80, 10'100); // the ask is repriced down onto our bid
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 80);
    CHECK(sim.fills()[0].price == 10'100);
}

TEST_CASE("sim: our own orders fill in price-time priority and never share the same shares", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) {
        api.submit(Side::Buy, 10'000, 100); // order 1: worse price, sent first
        api.submit(Side::Buy, 10'100, 100); // order 2: better price
    });

    feed.add(100, 1, Side::Buy, 500, 9'900);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 10, 9'000);
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    REQUIRE(sim.orders().at(1).state == OrderState::Live);

    feed.exec(300, 1, 150); // 150 shares trade below both of our bids
    REQUIRE(sim.fills().size() == 2);
    CHECK(sim.fills()[0].order_id == 2); // the better-priced bid first
    CHECK(sim.fills()[0].qty == 100);
    CHECK(sim.fills()[0].price == 10'100);
    CHECK(sim.fills()[1].order_id == 1);
    CHECK(sim.fills()[1].qty == 50);     // only what was left of the 150
    CHECK(sim.fills()[1].price == 10'000);
    CHECK(sim.position() == 150);
    require_identity(sim);
}

// ---------------------------------------------------------------------------
// Post-only, latency and cancels
// ---------------------------------------------------------------------------

TEST_CASE("sim: a post-only order that would trade on arrival is rejected", "[sim][latency]")
{
    SimConfig config = test_config();
    config.order_latency_ns = 50;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};

    SECTION("crossing at the time it was sent")
    {
        probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); });
        feed.add(100, 1, Side::Sell, 300, 10'100);
        feed.add(100, 2, Side::Buy, 300, 10'000);
        feed.add(200, 3, Side::Buy, 10, 9'000);

        CHECK(sim.orders().at(0).state == OrderState::Rejected);
        CHECK(sim.counters().rejected_would_cross == 1);
        CHECK(sim.counters().orders_live == 0);
        CHECK(sim.fills().empty());
    }
    SECTION("passive when sent, but the market moved while it was in flight")
    {
        // Sent at t=100 against a 10,000 / 10,300 market; arrives at t=150.
        probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'200, 100); });
        feed.add(100, 1, Side::Sell, 300, 10'300);
        feed.add(100, 2, Side::Buy, 300, 10'000);
        feed.add(120, 3, Side::Sell, 100, 10'200); // a seller got there first
        feed.add(200, 4, Side::Buy, 10, 9'000);

        CHECK(sim.orders().at(0).state == OrderState::Rejected);
        CHECK(sim.orders().at(0).live_ts == 150);
        CHECK(sim.counters().rejected_would_cross == 1);
        CHECK(sim.fills().empty());
    }
}

TEST_CASE("sim: an order takes effect only after its latency, and ties go to the market", "[sim][latency]")
{
    SimConfig config = test_config();
    config.order_latency_ns = 100;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); }); // due at t=200

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);

    feed.add(150, 3, Side::Buy, 10, 9'000);
    CHECK(sim.orders().at(0).state == OrderState::PendingNew); // still in flight

    // A sell arrives stamped exactly when our order is due. The market event
    // goes first: our bid is not there yet, so it does not trade with it...
    feed.add(200, 4, Side::Sell, 100, 10'100);
    CHECK(sim.orders().at(0).state == OrderState::PendingNew);
    CHECK(sim.fills().empty());

    // ...and when our bid does arrive it finds an ask at its own price.
    feed.add(300, 5, Side::Buy, 10, 9'000);
    CHECK(sim.orders().at(0).state == OrderState::Rejected);
    CHECK(sim.orders().at(0).live_ts == 200);
    CHECK(sim.counters().rejected_would_cross == 1);
    CHECK(sim.fills().empty());
}

TEST_CASE("sim: a cancel only protects the order once it has reached the exchange", "[sim][latency]")
{
    SimConfig config = test_config();
    config.cancel_latency_ns = 100;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};

    std::uint64_t id = 0;
    probe.at(100, [&](TradingApi& api) { id = api.submit(Side::Buy, 10'000, 100); });
    probe.at(500, [&](TradingApi& api) { api.cancel(id); }); // effective at t=600

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(200, 2, Side::Buy, 300, 10'000); // behind us: we are alone at the front
    feed.add(500, 3, Side::Buy, 10, 9'000);   // triggers the cancel request
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    CHECK(sim.orders().at(0).cancel_requested);

    SECTION("the trade arrives before the cancel does: we are filled anyway")
    {
        feed.exec(550, 2, 100);
        REQUIRE(sim.fills().size() == 1);
        CHECK(sim.orders().at(0).state == OrderState::Filled);

        feed.add(700, 4, Side::Buy, 10, 9'000); // the cancel now arrives, too late
        CHECK(sim.counters().late_cancels == 1);
        CHECK(sim.counters().orders_cancelled == 0);
        CHECK(sim.orders().at(0).state == OrderState::Filled);
    }
    SECTION("the cancel arrives first: no fill")
    {
        feed.exec(650, 2, 100);
        CHECK(sim.fills().empty());
        CHECK(sim.orders().at(0).state == OrderState::Cancelled);
        CHECK(sim.orders().at(0).done_ts == 600);
        CHECK(sim.counters().orders_cancelled == 1);
        CHECK(sim.counters().late_cancels == 0);
    }
}

TEST_CASE("sim: a cancel that overtakes its own order cancels it on arrival", "[sim][latency]")
{
    SimConfig config = test_config();
    config.order_latency_ns = 100;
    config.cancel_latency_ns = 10;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) {
        const std::uint64_t id = api.submit(Side::Buy, 10'000, 100); // arrives at t=200
        api.cancel(id);                                              // arrives at t=110
    });

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(100, 2, Side::Buy, 300, 10'000);
    feed.add(300, 3, Side::Buy, 10, 9'000);

    CHECK(sim.orders().at(0).state == OrderState::Cancelled);
    CHECK(sim.counters().orders_live == 0);
    CHECK(sim.counters().orders_cancelled == 1);
}

TEST_CASE("sim: self-crossing orders are rejected", "[sim]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); });
    probe.at(200, [&](TradingApi& api) { api.submit(Side::Sell, 10'100, 100); }); // would trade with our own bid

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 10, 9'000);
    feed.add(300, 4, Side::Buy, 10, 9'000);

    CHECK(sim.orders().at(0).state == OrderState::Live);
    CHECK(sim.orders().at(1).state == OrderState::Rejected);
    CHECK(sim.counters().rejected_other == 1);
    CHECK(sim.fills().empty());
}

// ---------------------------------------------------------------------------
// Immediate-or-cancel
// ---------------------------------------------------------------------------

TEST_CASE("sim: an IOC order takes displayed liquidity up to its limit and pays the taker fee", "[sim][ioc]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 500, OrderKind::ImmediateOrCancel); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(100, 3, Side::Sell, 300, 10'200);
    feed.add(200, 4, Side::Buy, 10, 9'000);

    REQUIRE(sim.fills().size() == 1);
    const Fill& fill = sim.fills()[0];
    CHECK(fill.qty == 300);       // everything at 10,100; the 10,200 level is beyond the limit
    CHECK(fill.price == 10'100);
    CHECK_FALSE(fill.maker);
    CHECK(fill.ts == 110);
    CHECK(fill.fee == Approx(300 * 0.003));

    CHECK(sim.orders().at(0).state == OrderState::Cancelled); // the unfilled 200 are cancelled
    CHECK(sim.orders().at(0).filled == 300);
    CHECK(sim.position() == 300);
    CHECK(sim.counters().taker_fills == 1);
    CHECK(sim.counters().orders_live == 0); // it never rested

    // No market impact: the replayed book still shows the liquidity we took.
    CHECK(sim.book().qty_at(Side::Sell, 10'100) == 300);
    require_identity(sim);
}

TEST_CASE("sim: an IOC order sweeps several levels and stops at an empty book", "[sim][ioc]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Sell, 9'900, 1'000, OrderKind::ImmediateOrCancel); });

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(100, 2, Side::Buy, 300, 10'000);
    feed.add(100, 3, Side::Buy, 200, 9'900);
    feed.add(100, 4, Side::Buy, 500, 9'800); // below the limit
    feed.add(200, 5, Side::Sell, 10, 11'000);

    REQUIRE(sim.fills().size() == 2);
    CHECK(sim.fills()[0].price == 10'000);
    CHECK(sim.fills()[0].qty == 300);
    CHECK(sim.fills()[1].price == 9'900);
    CHECK(sim.fills()[1].qty == 200);
    CHECK(sim.position() == -500);
    CHECK(sim.orders().at(0).state == OrderState::Cancelled);
    require_identity(sim);
}

// ---------------------------------------------------------------------------
// P&L accounting
// ---------------------------------------------------------------------------

TEST_CASE("sim: P&L splits exactly into spread capture, inventory and fees", "[sim][pnl]")
{
    SimConfig config = test_config();
    config.trading_end = 1'000;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 500, 10'000);
    feed.exec(300, 1, 300);
    feed.exec(400, 3, 100); // we buy 100 at 1.0000 while the mid is 1.0050

    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.position() == 100);
    CHECK(sim.spread_capture() == Approx(0.50)); // 100 shares * half a cent of edge
    CHECK(sim.inventory_pnl() == Approx(0.0));
    CHECK(sim.fees() == Approx(-0.20));          // maker rebate
    CHECK(sim.gross_pnl() == Approx(0.50));
    CHECK(sim.net_pnl() == Approx(0.70));
    require_identity(sim);

    // The market moves up one cent while we hold 100 shares.
    feed.del(500, 2);                           // ask gone: no two-sided market, mid is held
    CHECK(sim.inventory_pnl() == Approx(0.0));
    feed.add(510, 5, Side::Sell, 300, 10'200);  // 1.0000 / 1.0200, mid 1.0100
    CHECK(sim.inventory_pnl() == Approx(0.50));
    feed.add(520, 6, Side::Buy, 100, 10'100);   // 1.0100 / 1.0200, mid 1.0150
    CHECK(sim.inventory_pnl() == Approx(1.00));

    CHECK(sim.spread_capture() == Approx(0.50));
    CHECK(sim.gross_pnl() == Approx(1.50));
    CHECK(sim.net_pnl() == Approx(1.70));
    require_identity(sim);

    SECTION("at the end of trading the position is closed across the spread")
    {
        feed.add(1'000, 7, Side::Sell, 10, 12'000); // first message at or after trading_end

        CHECK(probe.ended);
        REQUIRE(sim.fills().size() == 2);
        const Fill& close = sim.fills()[1];
        CHECK(close.side == Side::Sell);
        CHECK(close.qty == 100);
        CHECK(close.price == 10'100); // hits the bid
        CHECK_FALSE(close.maker);
        CHECK(close.ts == 1'000);

        CHECK(sim.position() == 0);
        // Selling at the bid gives back half the spread: -0.50.
        CHECK(sim.spread_capture() == Approx(0.0));
        CHECK(sim.inventory_pnl() == Approx(1.00));
        CHECK(sim.gross_pnl() == Approx(1.00));       // bought 100 at 1.00, sold at 1.01
        CHECK(sim.fees() == Approx(-0.20 + 0.30));    // rebate on the buy, taker fee on the sell
        CHECK(sim.net_pnl() == Approx(0.90));
        require_identity(sim);

        // After the close the strategy is no longer called.
        const int updates = probe.updates;
        feed.add(1'100, 8, Side::Buy, 10, 9'000);
        CHECK(probe.updates == updates);
    }
}

TEST_CASE("sim: with flatten_at_end off the position is carried and marked to the mid", "[sim][pnl]")
{
    SimConfig config = test_config();
    config.trading_end = 1'000;
    config.flatten_at_end = false;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });
    probe.at(400, [&](TradingApi& api) { api.submit(Side::Sell, 10'100, 100); }); // will still be resting at the close

    feed.add(100, 1, Side::Buy, 10, 9'900);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(200, 3, Side::Buy, 500, 10'000);
    feed.exec(300, 3, 100);
    feed.add(400, 4, Side::Buy, 10, 9'000);
    feed.add(500, 5, Side::Buy, 10, 9'000);
    REQUIRE(sim.position() == 100);
    REQUIRE(sim.orders().at(1).state == OrderState::Live);

    feed.add(1'000, 6, Side::Buy, 10, 9'000);
    CHECK(probe.ended);
    CHECK(sim.position() == 100);                              // not closed
    CHECK(sim.fills().size() == 1);
    CHECK(sim.orders().at(1).state == OrderState::Cancelled);  // but resting orders are pulled
    require_identity(sim);
}

TEST_CASE("sim: orders that arrive after the close are rejected", "[sim]")
{
    SimConfig config = test_config();
    config.trading_end = 1'000;
    config.order_latency_ns = 500;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(900, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); }); // due at t=1,400

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'100);
    feed.add(900, 3, Side::Buy, 10, 9'000);
    feed.add(2'000, 4, Side::Buy, 10, 9'000);

    CHECK(sim.orders().at(0).state == OrderState::Rejected);
    CHECK(sim.counters().rejected_other == 1);
}

// ---------------------------------------------------------------------------
// Markouts, snapshots, session handling
// ---------------------------------------------------------------------------

TEST_CASE("sim: markouts record the mid at each horizon after a fill", "[sim][markout]")
{
    Probe probe;
    Simulator sim(test_config(), probe); // horizons: 1,000 ns and 5,000 ns
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(200, 2, Side::Buy, 500, 10'000);
    feed.exec(400, 2, 100);                    // filled at t=400, mid2 = 20,100
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].mid2 == 20'100);
    CHECK_FALSE(sim.fills()[0].has_markout[0]);
    CHECK_FALSE(sim.done());

    feed.add(900, 3, Side::Buy, 100, 10'050);  // mid2 becomes 20,150 before the first horizon
    feed.add(1'400, 4, Side::Sell, 100, 10'080); // stamped exactly at the horizon: the sample is taken first
    REQUIRE(sim.fills()[0].has_markout[0]);
    CHECK(sim.fills()[0].mid2_after[0] == 20'150);
    CHECK_FALSE(sim.fills()[0].has_markout[1]);

    SECTION("the data ends before the longer horizon")
    {
        sim.finish();
        CHECK_FALSE(sim.fills()[0].has_markout[1]);
    }
    SECTION("the data continues past the longer horizon")
    {
        feed.add(6'000, 5, Side::Buy, 10, 9'000);
        REQUIRE(sim.fills()[0].has_markout[1]);
        CHECK(sim.fills()[0].mid2_after[1] == 10'050 + 10'080);
    }
}

TEST_CASE("sim: snapshots sample the P&L series on a fixed grid", "[sim][snapshot]")
{
    SimConfig config = test_config();
    config.trading_start = 1'000;
    config.trading_end = 2'000;
    config.snapshot_interval_ns = 250;
    Probe probe;
    Simulator sim(config, probe);
    Feed feed{sim};
    probe.at(1'000, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(100, 2, Side::Buy, 10, 9'900);
    CHECK(probe.updates == 0);          // before trading_start the strategy is not called
    CHECK_FALSE(probe.started);

    feed.add(1'000, 3, Side::Buy, 10, 9'000);
    CHECK(probe.started);
    CHECK(probe.updates == 1);

    feed.add(1'100, 4, Side::Buy, 500, 10'000);
    feed.exec(1'300, 4, 100);           // fill between the 1,250 and 1,500 samples
    feed.add(2'500, 5, Side::Buy, 10, 9'000);
    sim.finish();

    const std::vector<Snapshot>& snaps = sim.snapshots();
    REQUIRE(snaps.size() == 6);         // 1000, 1250, 1500, 1750, 2000 and the final one
    CHECK(snaps[0].ts == 1'000);
    CHECK(snaps[1].ts == 1'250);
    CHECK(snaps[4].ts == 2'000);
    CHECK(snaps[1].position == 0);
    CHECK(snaps[2].position == 100);    // the fill at 1,300 shows from the 1,500 sample on
    CHECK(snaps[4].position == 100);    // sampled just before the close
    CHECK(snaps[5].position == 0);      // final snapshot: after the position was closed

    for (const Snapshot& s : snaps) {
        CHECK(2 * s.cash + s.position * s.mid2 == s.spread_capture2 + s.inventory2);
    }
}

TEST_CASE("sim: a trading halt pulls our orders and pauses the strategy", "[sim]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Sell, 300, 10'100);
    feed.add(200, 2, Side::Buy, 500, 10'000);
    REQUIRE(sim.orders().at(0).state == OrderState::Live);

    feed.trading_state(300, 'H');
    CHECK(sim.orders().at(0).state == OrderState::Cancelled);

    const int updates = probe.updates;
    feed.exec(400, 2, 100);
    CHECK(sim.fills().empty());
    CHECK(probe.updates == updates); // not called while halted

    feed.trading_state(500, 'T');
    feed.add(600, 3, Side::Buy, 10, 9'000);
    CHECK(probe.updates == updates + 1);
}

TEST_CASE("sim: messages for other securities are ignored", "[sim]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed other{sim, 2};

    other.add(100, 1, Side::Buy, 300, 10'000);
    other.add(100, 2, Side::Sell, 300, 10'100);
    other.exec(200, 1, 100);

    CHECK(sim.counters().book_messages == 0);
    CHECK(sim.book().empty());
    CHECK(probe.updates == 0);
}

TEST_CASE("sim: invalid orders are refused loudly", "[sim]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};

    bool checked = false;
    probe.at(100, [&](TradingApi& api) {
        CHECK_THROWS_AS(api.submit(Side::Buy, 10'050, 100), std::invalid_argument); // off the tick grid
        CHECK_THROWS_AS(api.submit(Side::Buy, 0, 100), std::invalid_argument);
        CHECK_THROWS_AS(api.submit(Side::Buy, -100, 100), std::invalid_argument);
        CHECK_THROWS_AS(api.submit(Side::Buy, 10'000, 0), std::invalid_argument);
        CHECK_THROWS_AS(api.submit(Side::Buy, 10'000, -5), std::invalid_argument);
        CHECK_THROWS_AS(api.cancel(42), std::out_of_range);
        CHECK_THROWS_AS(api.order(0), std::out_of_range);
        checked = true;
    });
    feed.add(100, 1, Side::Buy, 300, 10'000);

    CHECK(checked);
    CHECK(sim.orders().empty());
    CHECK(sim.counters().orders_submitted == 0);
}

TEST_CASE("sim: configuration is validated", "[sim]")
{
    Probe probe;

    SimConfig bad_tick = test_config();
    bad_tick.tick = 0;
    CHECK_THROWS_AS(Simulator(bad_tick, probe), std::invalid_argument);

    SimConfig bad_window = test_config();
    bad_window.trading_end = bad_window.trading_start;
    CHECK_THROWS_AS(Simulator(bad_window, probe), std::invalid_argument);

    SimConfig too_many = test_config();
    too_many.markout_horizons_ns = {1, 2, 3, 4, 5};
    CHECK_THROWS_AS(Simulator(too_many, probe), std::invalid_argument);

    // The traded security cannot change once messages have been processed.
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    feed.add(100, 1, Side::Buy, 300, 10'000);
    CHECK_THROWS_AS(sim.set_locate(5), std::logic_error);
}

// ---------------------------------------------------------------------------
// Executions reported with their own price
// ---------------------------------------------------------------------------
//
// Nasdaq can display an order at one price while ranking it at a more
// aggressive one. When it trades, the feed reports the execution price
// separately. Real data showed that treating such a trade as if it had
// happened at the displayed price credits fills that never would have
// occurred: it looks like an order at the back of the queue trading before
// the front. These scenarios pin the correct behaviour down.

TEST_CASE("sim: a trade at a better hidden price does not fill orders at the displayed price", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'000, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);  // ahead of us
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 200, 10'000);  // behind us, displayed at 10,000 but ranked at 10,100
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    REQUIRE(sim.orders().at(0).queue_ahead == 300);

    // The order behind us trades at 10,100. A seller who got 10,100 was not
    // necessarily willing to sell at 10,000, where we are: no fill.
    feed.exec_at(300, 3, 100, 10'100);
    CHECK(sim.fills().empty());
    CHECK(sim.orders().at(0).queue_ahead == 300); // it was behind us: our queue is untouched

    // An order AHEAD of us trading at a better price still leaves the queue.
    feed.exec_at(400, 1, 120, 10'100);
    CHECK(sim.fills().empty());
    CHECK(sim.orders().at(0).queue_ahead == 180);

    // An ordinary execution of the order behind us, at the displayed price,
    // while 180 shares are still ahead of us, cannot happen in a FIFO queue;
    // and one at the front does not fill us either.
    feed.exec(500, 1, 180);
    CHECK(sim.fills().empty());
    CHECK(sim.orders().at(0).queue_ahead == 0);

    // Now we are at the front: an execution behind us at our price fills us.
    feed.exec(600, 3, 50);
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 50);
    CHECK(sim.fills()[0].price == 10'000);
    CHECK(sim.counters().fills_out_of_queue_order == 0);
}

TEST_CASE("sim: displayed at the price of a hidden-ranked trade, we trade first", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); }); // inside the spread, alone

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(200, 3, Side::Buy, 200, 10'000); // displayed at 10,000, ranked (hidden) at 10,100
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    REQUIRE(sim.orders().at(0).queue_ahead == 0);

    // It trades at 10,100, the price we are displayed at. Displayed orders
    // have priority over hidden ones at the same price, so the seller would
    // have met us first.
    feed.exec_at(300, 3, 150, 10'100);
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].qty == 100);
    CHECK(sim.fills()[0].price == 10'100);
    CHECK(sim.counters().fills_out_of_queue_order == 0);
}

TEST_CASE("sim: a hidden-ranked trade at our price does not jump displayed orders ahead of us", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(150, [&](TradingApi& api) { api.submit(Side::Buy, 10'100, 100); });

    feed.add(100, 1, Side::Buy, 300, 10'000);
    feed.add(100, 2, Side::Sell, 300, 10'300);
    feed.add(150, 4, Side::Buy, 50, 10'100);  // a displayed order at 10,100; we join behind it
    feed.add(200, 3, Side::Buy, 200, 10'000);
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    REQUIRE(sim.orders().at(0).queue_ahead == 50);

    // By the exchange's own rules this trade should have gone to order 4
    // first. The feed says otherwise, so something is going on that we cannot
    // see; the conservative reading is that we would not have traded either.
    feed.exec_at(300, 3, 100, 10'100);
    CHECK(sim.fills().empty());
    CHECK(sim.orders().at(0).queue_ahead == 50);
}

TEST_CASE("sim: trading through is judged by the execution price, not the displayed price", "[sim][fills]")
{
    Probe probe;
    Simulator sim(test_config(), probe);
    Feed feed{sim};
    probe.at(100, [&](TradingApi& api) {
        api.submit(Side::Buy, 10'200, 100); // order 1: above the hidden-ranked price
        api.submit(Side::Buy, 10'000, 100); // order 2: at the displayed price
    });

    feed.add(100, 1, Side::Buy, 10, 9'900);
    feed.add(100, 2, Side::Sell, 300, 10'400);
    feed.add(200, 3, Side::Buy, 500, 10'000); // behind order 2; displayed at 10,000, ranked at 10,100
    REQUIRE(sim.orders().at(0).state == OrderState::Live);
    REQUIRE(sim.orders().at(1).state == OrderState::Live);

    feed.exec_at(300, 3, 250, 10'100);

    // The seller accepted 10,100, so it would have taken our 10,200 bid
    // first. Our bid at 10,000 is below where the trade happened: untouched.
    REQUIRE(sim.fills().size() == 1);
    CHECK(sim.fills()[0].order_id == 1);
    CHECK(sim.fills()[0].price == 10'200);
    CHECK(sim.fills()[0].qty == 100);
    CHECK(sim.orders().at(1).filled == 0);
    require_identity(sim);
}
