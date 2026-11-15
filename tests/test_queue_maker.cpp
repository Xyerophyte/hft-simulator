// Queue-aware market maker: its two decisions on hand-built books, then a
// whole synthetic session in which every fill is checked against the rules
// the strategy claims to follow.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/generator.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/sim/simulator.hpp"
#include "hftsim/strategy/queue_maker.hpp"

using namespace hftsim;
using Verdict = QueueMaker::Verdict;

namespace {

constexpr std::uint16_t kLoc = 1;
constexpr Price kTick = 100;

QueueMakerConfig rules()
{
    QueueMakerConfig c;
    c.quote_size = 100;
    c.max_position = 500;
    c.min_level = 300;
    c.front = 200;
    c.min_behind = 500;
    c.min_share = 0.0;
    c.keep_ticks = 2;
    c.max_spread_ticks = 1;
    return c;
}

/// Bid 100.00 and ask 100.01 with the given sizes, plus a second bid level
/// one tick lower so the bid side survives losing its best level.
BookBuilder book(std::uint32_t bid_qty, std::uint32_t ask_qty, std::uint32_t ask_price = 1'000'100)
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Buy, 1000, 999'900);
    if (bid_qty > 0) {
        b.add(kLoc, 2, Side::Buy, bid_qty, 1'000'000);
    }
    b.add(kLoc, 3, Side::Sell, ask_qty, ask_price);
    return b;
}

} // namespace

TEST_CASE("queue maker: joins only a level worth joining", "[strategy][queue_maker]")
{
    const QueueMaker qm(rules());

    CHECK(qm.should_join(book(800, 800).book(kLoc), kTick, Side::Buy, 0));
    CHECK(qm.should_join(book(800, 800).book(kLoc), kTick, Side::Sell, 0));

    // A level smaller than min_level is about to go.
    CHECK_FALSE(qm.should_join(book(200, 800).book(kLoc), kTick, Side::Buy, 0));
    CHECK(qm.should_join(book(200, 800).book(kLoc), kTick, Side::Sell, 0));

    // A spread wider than one tick.
    CHECK_FALSE(qm.should_join(book(800, 800, 1'000'200).book(kLoc), kTick, Side::Buy, 0));

    // No two-sided market.
    BookBuilder one_sided;
    one_sided.add(kLoc, 1, Side::Buy, 800, 1'000'000);
    CHECK_FALSE(qm.should_join(one_sided.book(kLoc), kTick, Side::Buy, 0));

    // At the position limit only the side that reduces the position quotes.
    CHECK_FALSE(qm.should_join(book(800, 800).book(kLoc), kTick, Side::Buy, 450));
    CHECK(qm.should_join(book(800, 800).book(kLoc), kTick, Side::Sell, 450));
    CHECK_FALSE(qm.should_join(book(800, 800).book(kLoc), kTick, Side::Sell, -450));
}

TEST_CASE("queue maker: can be restricted to the side that holds most of the size", "[strategy][queue_maker]")
{
    QueueMakerConfig c = rules();
    c.min_share = 0.6;
    const QueueMaker qm(c);

    const BookBuilder b = book(1500, 500); // the bid holds 75% of the touch
    CHECK(qm.should_join(b.book(kLoc), kTick, Side::Buy, 0));
    CHECK_FALSE(qm.should_join(b.book(kLoc), kTick, Side::Sell, 0));
}

TEST_CASE("queue maker: an order about to trade stays only with enough behind it", "[strategy][queue_maker]")
{
    const QueueMaker qm(rules());
    const BookBuilder b = book(1000, 800);
    const OrderBook& bk = b.book(kLoc);

    // Far back in the queue: nothing to decide yet.
    CHECK(qm.judge(bk, kTick, Side::Buy, 1'000'000, 900, 0) == Verdict::Keep);
    // At the front with 900 behind: a trade here leaves the level standing.
    CHECK(qm.judge(bk, kTick, Side::Buy, 1'000'000, 100, 0) == Verdict::Keep);
    // Near the front, exactly enough behind.
    CHECK(qm.judge(bk, kTick, Side::Buy, 1'000'000, 200, 0) == Verdict::Keep);

    const BookBuilder thin = book(600, 800);
    // Near the front of a level with only 400 behind: we are the end of it.
    CHECK(qm.judge(thin.book(kLoc), kTick, Side::Buy, 1'000'000, 200, 0) == Verdict::Leave);
    // The same level seen from further back is fine for now.
    CHECK(qm.judge(thin.book(kLoc), kTick, Side::Buy, 1'000'000, 500, 0) == Verdict::Keep);
}

TEST_CASE("queue maker: leaves a level that has shrunk, and never sits alone inside the spread",
          "[strategy][queue_maker]")
{
    const QueueMaker qm(rules());

    // The level we are in has fallen below min_level.
    CHECK(qm.judge(book(250, 800).book(kLoc), kTick, Side::Buy, 1'000'000, 250, 0) == Verdict::Leave);

    // Everything else at our price has gone: the displayed best bid is now a
    // tick lower and we are ahead of the whole market.
    const BookBuilder gone = book(0, 800);
    CHECK(gone.book(kLoc).best(Side::Buy)->price == 999'900);
    CHECK(qm.judge(gone.book(kLoc), kTick, Side::Buy, 1'000'000, 0, 0) == Verdict::Leave);
}

TEST_CASE("queue maker: keeps its place when the market moves away, up to a limit", "[strategy][queue_maker]")
{
    const QueueMaker qm(rules());
    const BookBuilder b = book(800, 800);
    const OrderBook& bk = b.book(kLoc);

    // Our bid rests one and two ticks below the best bid: keep the queue place.
    CHECK(qm.judge(bk, kTick, Side::Buy, 999'900, 1000, 0) == Verdict::Keep);
    CHECK(qm.judge(bk, kTick, Side::Buy, 999'800, 0, 0) == Verdict::Keep);
    // Three ticks away is too far to be worth the exposure.
    CHECK(qm.judge(bk, kTick, Side::Buy, 999'700, 0, 0) == Verdict::Leave);
    // The same for an offer above the best offer.
    CHECK(qm.judge(bk, kTick, Side::Sell, 1'000'300, 0, 0) == Verdict::Keep);
    CHECK(qm.judge(bk, kTick, Side::Sell, 1'000'400, 0, 0) == Verdict::Leave);

    // An order that would take us past the position limit goes, wherever it is.
    CHECK(qm.judge(bk, kTick, Side::Buy, 999'900, 1000, 450) == Verdict::Leave);
}

TEST_CASE("queue maker: configuration is validated", "[strategy][queue_maker]")
{
    QueueMakerConfig c = rules();
    c.quote_size = 0;
    CHECK_THROWS_AS(QueueMaker(c), std::invalid_argument);
    c = rules();
    c.max_position = 50;
    CHECK_THROWS_AS(QueueMaker(c), std::invalid_argument);
    c = rules();
    c.min_share = 1.0;
    CHECK_THROWS_AS(QueueMaker(c), std::invalid_argument);
    c = rules();
    c.max_spread_ticks = 0;
    CHECK_THROWS_AS(QueueMaker(c), std::invalid_argument);
}

TEST_CASE("queue maker end to end: every fill obeys the rules", "[strategy][queue_maker][e2e]")
{
    itch::GeneratorConfig g;
    g.seed = 77;
    g.symbols = 2;
    g.order_messages = 300'000;
    g.start = time_of_day(9, 30);
    g.end = time_of_day(9, 40);
    const std::vector<std::byte> stream = itch::generate(g);

    QueueMakerConfig rule = rules();
    rule.min_level = 200;
    rule.front = 100;
    rule.min_behind = 200;
    rule.max_spread_ticks = 3;

    SimConfig config;
    config.locate = kLoc;
    // With no latency a cancel takes effect before the next instant, so every
    // order resting at the start of an instant had just been judged "keep".
    config.order_latency_ns = 0;
    config.cancel_latency_ns = 0;
    config.trading_start = time_of_day(9, 30, 30);
    config.trading_end = time_of_day(9, 38);

    QueueMaker strategy(rule);
    Simulator sim(config, strategy);
    const itch::ParseResult r = itch::parse(std::span<const std::byte>(stream), sim);
    REQUIRE(r.consumed == stream.size());
    sim.finish();

    std::size_t maker_fills = 0;
    for (const Fill& f : sim.fills()) {
        if (!f.maker) {
            continue;
        }
        ++maker_fills;
        const Price touch = f.side == Side::Buy ? f.before.bid : f.before.ask;
        const Price behind_touch = f.side == Side::Buy ? touch - f.price : f.price - touch;

        // Never alone inside the spread, never further away than allowed.
        REQUIRE(behind_touch >= 0);
        REQUIRE(behind_touch <= rule.keep_ticks * kTick);
        if (behind_touch == 0) {
            // Part of the best level: it was big enough, and if the order was
            // about to trade it had its cushion.
            REQUIRE(f.queue_ahead_before + f.queue_behind_before >= rule.min_level);
            REQUIRE((f.queue_ahead_before > rule.front || f.queue_behind_before >= rule.min_behind));
        }
        REQUIRE(f.position_after <= rule.max_position);
        REQUIRE(f.position_after >= -rule.max_position);
    }
    CHECK(maker_fills > 20); // the rules were actually exercised

    CHECK(sim.position() == 0);
    CHECK(sim.counters().fills_out_of_queue_order == 0);
    CHECK(2 * sim.cash() + sim.position() * sim.mid2() == sim.spread_capture2() + sim.inventory2());
}
