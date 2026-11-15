// Strategy tests: the quoting rule on hand-built books, then the whole
// pipeline (generator -> parser -> simulator -> strategy -> report) on a
// synthetic feed, checking properties that must hold whatever the data.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/generator.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/sim/report.hpp"
#include "hftsim/sim/simulator.hpp"
#include "hftsim/strategy/market_maker.hpp"

using namespace hftsim;
using Catch::Approx;

namespace {

constexpr std::uint16_t kLoc = 1;
constexpr Price kTick = 100;

/// A book with one level per side.
BookBuilder make_book(std::uint32_t bid, std::uint32_t bid_qty, std::uint32_t ask, std::uint32_t ask_qty)
{
    BookBuilder b;
    if (bid_qty > 0) {
        b.add(kLoc, 1, Side::Buy, bid_qty, bid);
    }
    if (ask_qty > 0) {
        b.add(kLoc, 2, Side::Sell, ask_qty, ask);
    }
    return b;
}

MarketMakerConfig baseline()
{
    MarketMakerConfig c;
    c.quote_size = 100;
    c.max_position = 500;
    c.use_microprice = false;
    c.half_spread_ticks = 0.5;
    c.skew_ticks_per_lot = 0.0;
    c.allow_improve = false;
    return c;
}

} // namespace

TEST_CASE("market maker: no quotes without an orderly two-sided market", "[strategy]")
{
    const MarketMaker mm(baseline());

    SECTION("empty book")
    {
        const BookBuilder b;
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK_FALSE(q.bid);
        CHECK_FALSE(q.ask);
    }
    SECTION("one-sided book")
    {
        const BookBuilder b = make_book(10'000, 500, 0, 0);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK_FALSE(q.bid);
        CHECK_FALSE(q.ask);
    }
    SECTION("crossed book")
    {
        const BookBuilder b = make_book(10'100, 500, 10'000, 500);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK_FALSE(q.bid);
        CHECK_FALSE(q.ask);
    }
}

TEST_CASE("market maker: the baseline joins the best bid and offer", "[strategy]")
{
    const MarketMaker mm(baseline());

    SECTION("one-tick spread")
    {
        const BookBuilder b = make_book(10'000, 500, 10'100, 500);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid);
        CHECK(q.ask);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'100);
    }
    SECTION("wide spread: still at the touch, because improving is off")
    {
        const BookBuilder b = make_book(10'000, 500, 10'500, 500);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'500);
    }
    SECTION("unbalanced sizes do not matter when fair value is the mid")
    {
        const BookBuilder b = make_book(10'000, 5'000, 10'100, 100);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'100);
    }
}

TEST_CASE("market maker: the microprice backs the quote away from the side under pressure", "[strategy]")
{
    MarketMakerConfig config = baseline();
    config.use_microprice = true;
    const MarketMaker mm(config);

    SECTION("heavy bid, thin ask: price likely to rise, so the ask steps back")
    {
        // microprice = (10000*100 + 10100*900) / 1000 = 10090
        const BookBuilder b = make_book(10'000, 900, 10'100, 100);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000); // would like 10,040 -> rounds down to the touch
        CHECK(q.ask_price == 10'200); // 10,140 rounds up to 10,200: one tick behind the touch
    }
    SECTION("thin bid, heavy ask: the bid steps back")
    {
        // microprice = 10010
        const BookBuilder b = make_book(10'000, 100, 10'100, 900);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 9'900);
        CHECK(q.ask_price == 10'100);
    }
    SECTION("balanced book: same as the mid")
    {
        const BookBuilder b = make_book(10'000, 400, 10'100, 400);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'100);
    }
}

TEST_CASE("market maker: inventory skews both quotes towards flattening the position", "[strategy]")
{
    MarketMakerConfig config = baseline();
    config.skew_ticks_per_lot = 0.5; // half a tick per 100 shares held
    const MarketMaker mm(config);
    const BookBuilder b = make_book(10'000, 500, 10'100, 500); // mid 10,050

    SECTION("flat: at the touch")
    {
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'100);
    }
    SECTION("long 200: reservation one tick below the mid, so the bid drops a tick")
    {
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 200);
        CHECK(q.bid_price == 9'900);
        CHECK(q.ask_price == 10'100); // wants 10,000 but must not go ahead of the touch
    }
    SECTION("short 200: the ask rises a tick")
    {
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, -200);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'200);
    }
    SECTION("long 400: two ticks")
    {
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 400);
        CHECK(q.bid_price == 9'800);
        CHECK(q.ask_price == 10'100);
    }
}

TEST_CASE("market maker: a side is switched off at the position limit", "[strategy]")
{
    const MarketMaker mm(baseline()); // quote 100, limit 500
    const BookBuilder b = make_book(10'000, 500, 10'100, 500);

    CHECK(mm.desired_quotes(b.book(kLoc), kTick, 400).bid);        // 400 + 100 = 500: allowed
    CHECK_FALSE(mm.desired_quotes(b.book(kLoc), kTick, 401).bid);  // a fill would breach the limit
    CHECK_FALSE(mm.desired_quotes(b.book(kLoc), kTick, 500).bid);
    CHECK(mm.desired_quotes(b.book(kLoc), kTick, 500).ask);        // the reducing side stays on

    CHECK(mm.desired_quotes(b.book(kLoc), kTick, -400).ask);
    CHECK_FALSE(mm.desired_quotes(b.book(kLoc), kTick, -401).ask);
    CHECK(mm.desired_quotes(b.book(kLoc), kTick, -500).bid);
}

TEST_CASE("market maker: improving quotes inside a wide spread, never crossing", "[strategy]")
{
    MarketMakerConfig config = baseline();
    config.allow_improve = true;
    const MarketMaker mm(config);

    SECTION("five-tick spread: quote half a tick either side of the mid, rounded outwards")
    {
        const BookBuilder b = make_book(10'000, 500, 10'500, 500); // mid 10,250
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'200);
        CHECK(q.ask_price == 10'300);
    }
    SECTION("one-tick spread: there is no room inside, so stay at the touch")
    {
        const BookBuilder b = make_book(10'000, 500, 10'100, 500);
        const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
        CHECK(q.bid_price == 10'000);
        CHECK(q.ask_price == 10'100);
    }
    SECTION("whatever the inventory, quotes stay strictly inside the opposite touch")
    {
        MarketMakerConfig skewed = config;
        skewed.skew_ticks_per_lot = 2.0;
        skewed.max_position = 2'000;
        const MarketMaker strong(skewed);
        const BookBuilder b = make_book(10'000, 500, 10'500, 500);
        for (Qty position = -1'500; position <= 1'500; position += 100) {
            const auto q = strong.desired_quotes(b.book(kLoc), kTick, position);
            CAPTURE(position);
            CHECK(q.bid_price < 10'500);
            CHECK(q.ask_price > 10'000);
            CHECK(q.bid_price < q.ask_price);
            CHECK(q.bid_price % kTick == 0);
            CHECK(q.ask_price % kTick == 0);
        }
    }
}

TEST_CASE("market maker: a zero half-spread never produces a locked quote", "[strategy]")
{
    MarketMakerConfig config = baseline();
    config.half_spread_ticks = 0.0;
    config.allow_improve = true;
    const MarketMaker mm(config);
    const BookBuilder b = make_book(10'000, 500, 10'400, 500); // mid 10,200: exactly on a tick

    const auto q = mm.desired_quotes(b.book(kLoc), kTick, 0);
    CHECK(q.bid_price < q.ask_price);
}

TEST_CASE("market maker: configuration is validated", "[strategy]")
{
    MarketMakerConfig c = baseline();
    c.quote_size = 0;
    CHECK_THROWS_AS(MarketMaker(c), std::invalid_argument);

    c = baseline();
    c.max_position = 50; // smaller than one quote
    CHECK_THROWS_AS(MarketMaker(c), std::invalid_argument);

    c = baseline();
    c.half_spread_ticks = -1.0;
    CHECK_THROWS_AS(MarketMaker(c), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// End to end on a synthetic feed
// ---------------------------------------------------------------------------

namespace {

struct EndToEnd {
    MarketMaker strategy;
    Simulator sim;

    EndToEnd(const MarketMakerConfig& mm, const SimConfig& config, std::span<const std::byte> stream)
        : strategy(mm), sim(config, strategy)
    {
        const itch::ParseResult r = itch::parse(stream, sim);
        REQUIRE(r.consumed == stream.size());
        sim.finish();
    }
};

/// Ten busy minutes for two securities: about one message every 4 ms per
/// security, so latencies in the millisecond range span several events.
std::vector<std::byte> synthetic_stream()
{
    itch::GeneratorConfig g;
    g.seed = 2024;
    g.symbols = 2;
    g.order_messages = 300'000;
    g.start = time_of_day(9, 30);
    g.end = time_of_day(9, 40);
    return itch::generate(g);
}

SimConfig session_config(Timestamp latency_ns)
{
    SimConfig c;
    c.locate = kLoc;
    c.order_latency_ns = latency_ns;
    c.cancel_latency_ns = latency_ns;
    c.trading_start = time_of_day(9, 30, 30);
    c.trading_end = time_of_day(9, 38);
    c.snapshot_interval_ns = kNanosPerSecond;
    return c;
}

} // namespace

TEST_CASE("end to end: invariants hold for a full simulated session", "[strategy][e2e]")
{
    const std::vector<std::byte> stream = synthetic_stream();

    MarketMakerConfig mm;
    mm.quote_size = 100;
    mm.max_position = 400;

    const EndToEnd run(mm, session_config(50'000), stream);
    const Simulator& sim = run.sim;
    const SimCounters& c = sim.counters();

    // It traded.
    REQUIRE(sim.fills().size() > 100);
    CHECK(c.maker_fills > 100);
    CHECK(c.strategy_calls > 10'000);

    // Position limit: never exceeded, at any fill.
    for (const Fill& f : sim.fills()) {
        REQUIRE(f.position_after <= mm.max_position);
        REQUIRE(f.position_after >= -mm.max_position);
    }
    CHECK(sim.max_position() <= mm.max_position);
    CHECK(sim.min_position() >= -mm.max_position);

    // The session was closed out.
    CHECK(sim.position() == 0);

    // The synthetic feed is strictly first-in-first-out, so a trade behind us
    // can only happen once everything that was ahead of us has gone. If the
    // queue bookkeeping drifted, this would catch it.
    CHECK(c.fills_out_of_queue_order == 0);

    // Exact accounting identity, and the dollar figures derived from it.
    CHECK(2 * sim.cash() + sim.position() * sim.mid2() == sim.spread_capture2() + sim.inventory2());
    CHECK(sim.gross_pnl() == Approx(sim.spread_capture() + sim.inventory_pnl()).margin(1e-9));
    CHECK(sim.net_pnl() == Approx(sim.gross_pnl() - sim.fees()).margin(1e-9));
    for (const Snapshot& s : sim.snapshots()) {
        REQUIRE(2 * s.cash + s.position * s.mid2 == s.spread_capture2 + s.inventory2);
    }

    // Fills: in time order, on the tick grid, never larger than the order.
    Timestamp last_ts = 0;
    for (const Fill& f : sim.fills()) {
        REQUIRE(f.ts >= last_ts);
        last_ts = f.ts;
        REQUIRE(f.qty > 0);
        const OwnOrder& o = sim.orders().at(f.order_id - 1);
        if (f.maker) {
            REQUIRE(f.price == o.price); // resting orders trade at their own price
            REQUIRE(f.price % kTick == 0);
            REQUIRE(f.ts >= o.live_ts);
            REQUIRE(f.ts >= o.submit_ts + 50'000);
        }
    }

    // Orders: every one reached a final state, none overfilled.
    std::uint64_t filled = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t rejected = 0;
    for (const OwnOrder& o : sim.orders()) {
        REQUIRE(o.filled <= o.qty);
        REQUIRE(o.state != OrderState::PendingNew);
        REQUIRE(o.state != OrderState::Live);
        filled += o.state == OrderState::Filled ? 1 : 0;
        cancelled += o.state == OrderState::Cancelled ? 1 : 0;
        rejected += o.state == OrderState::Rejected ? 1 : 0;
        if (o.state == OrderState::Filled) {
            REQUIRE(o.filled == o.qty);
        }
    }
    CHECK(c.orders_submitted == sim.orders().size());
    CHECK(filled + cancelled + rejected == sim.orders().size());
    CHECK(filled == c.orders_filled);
    CHECK(rejected == c.rejected_would_cross + c.rejected_other);

    // Shares bought and sold reconcile with the final position.
    const Summary summary = summarize(sim);
    CHECK(summary.shares_bought - summary.shares_sold == sim.position());
    CHECK(summary.maker_shares + summary.taker_shares == summary.shares_bought + summary.shares_sold);
    CHECK(summary.net_pnl == Approx(sim.net_pnl()));
    CHECK(summary.fill_ratio > 0.0);
    CHECK(summary.fill_ratio <= 1.0);
    CHECK(summary.max_drawdown >= 0.0);
    REQUIRE(summary.markouts.size() == 3);
    CHECK(summary.markouts[0].shares > 0);

    // The book the simulator rebuilt is sound.
    CHECK(sim.book().check_invariants(sim.builder().pool()));
    CHECK(sim.builder().stats().unknown_refs == 0);
}

TEST_CASE("end to end: a run is exactly reproducible", "[strategy][e2e]")
{
    const std::vector<std::byte> stream = synthetic_stream();
    const MarketMakerConfig mm;

    const EndToEnd a(mm, session_config(50'000), stream);
    const EndToEnd b(mm, session_config(50'000), stream);

    REQUIRE(a.sim.fills().size() == b.sim.fills().size());
    for (std::size_t i = 0; i < a.sim.fills().size(); ++i) {
        const Fill& x = a.sim.fills()[i];
        const Fill& y = b.sim.fills()[i];
        REQUIRE(x.ts == y.ts);
        REQUIRE(x.price == y.price);
        REQUIRE(x.qty == y.qty);
        REQUIRE(x.side == y.side);
    }
    CHECK(a.sim.cash() == b.sim.cash());
    CHECK(a.sim.net_pnl() == b.sim.net_pnl());
}

TEST_CASE("end to end: latency changes the outcome and slower orders rest later", "[strategy][e2e]")
{
    const std::vector<std::byte> stream = synthetic_stream();
    const MarketMakerConfig mm;

    const EndToEnd fast(mm, session_config(1'000), stream);       // 1 microsecond
    const EndToEnd slow(mm, session_config(20'000'000), stream);  // 20 milliseconds

    // Same data, same strategy, different latency: different fills.
    CHECK(fast.sim.cash() != slow.sim.cash());

    // Every resting order honours its latency.
    for (const OwnOrder& o : slow.sim.orders()) {
        if (o.join_seq != 0) {
            REQUIRE(o.live_ts == o.submit_ts + 20'000'000);
        }
    }
    // The slow run cannot requote as often.
    CHECK(slow.sim.counters().orders_submitted < fast.sim.counters().orders_submitted);
}

TEST_CASE("report: files are written with the expected structure", "[report]")
{
    const std::vector<std::byte> stream = synthetic_stream();
    const EndToEnd run(MarketMakerConfig{}, session_config(50'000), stream);
    const Summary summary = summarize(run.sim);

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "hftsim_report_test";
    std::filesystem::remove_all(dir);
    write_report(run.sim, summary, dir.string(), {{"symbol", "SYN001"}, {"note", "quote \" and \\ backslash"}});

    const auto first_line = [](const std::filesystem::path& p) {
        std::ifstream in(p);
        std::string line;
        std::getline(in, line);
        return line;
    };
    const auto line_count = [](const std::filesystem::path& p) {
        std::ifstream in(p);
        std::size_t n = 0;
        for (std::string line; std::getline(in, line);) {
            ++n;
        }
        return n;
    };

    REQUIRE(std::filesystem::exists(dir / "summary.json"));
    REQUIRE(std::filesystem::exists(dir / "fills.csv"));
    REQUIRE(std::filesystem::exists(dir / "pnl.csv"));

    CHECK(first_line(dir / "fills.csv") ==
          "ts_ns,time,order_id,side,price,qty,liquidity,fee,position_after,mid,queue_time_ns,queue_ahead_at_join,"
          "bid_before,ask_before,bid_qty_before,ask_qty_before,queue_ahead_before,queue_behind_before,"
          "mid_after_1s,mid_after_10s,mid_after_60s");
    CHECK(line_count(dir / "fills.csv") == run.sim.fills().size() + 1);
    CHECK(first_line(dir / "pnl.csv") == "ts_ns,time,position,mid,net_pnl,gross_pnl,spread_capture,inventory_pnl,fees");
    CHECK(line_count(dir / "pnl.csv") == run.sim.snapshots().size() + 1);

    std::ifstream json(dir / "summary.json");
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    CHECK(text.front() == '{');
    CHECK(text.find("\"symbol\": \"SYN001\"") != std::string::npos);
    CHECK(text.find("\"note\": \"quote \\\" and \\\\ backslash\"") != std::string::npos); // escaped correctly
    CHECK(text.find("\"pnl\": {") != std::string::npos);
    CHECK(text.find("\"markouts\": [") != std::string::npos);

    std::filesystem::remove_all(dir);
}

TEST_CASE("report: format_time renders nanoseconds since midnight", "[report]")
{
    CHECK(format_time(0) == "00:00:00.000000000");
    CHECK(format_time(time_of_day(9, 30)) == "09:30:00.000000000");
    CHECK(format_time(time_of_day(15, 59, 59) + 123'456'789) == "15:59:59.123456789");
}
