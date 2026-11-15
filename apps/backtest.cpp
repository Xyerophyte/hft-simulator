// backtest: run the market-making strategy on one security of an ITCH file.
//
//   backtest FILE --symbol AAPL --out results/aapl
//   backtest FILE --symbol AAPL --out results/aapl --latency-us 0,50,500,5000
//
// Several latencies can be given at once: each gets its own simulator and
// strategy, and all of them are fed from a single pass over the file.

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/reader.hpp"
#include "hftsim/sim/report.hpp"
#include "hftsim/sim/simulator.hpp"
#include "hftsim/strategy/market_maker.hpp"
#include "hftsim/strategy/queue_maker.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;

namespace {

struct Run {
    long long latency_us = 0;
    std::unique_ptr<Strategy> strategy;
    std::unique_ptr<Simulator> sim;
};

struct Driver : itch::NullHandler {
    using itch::NullHandler::on;

    std::string symbol;
    bool found = false;
    std::uint16_t locate = 0;
    std::vector<Run>* runs = nullptr;

    void on(const itch::StockDirectory& m)
    {
        if (!found && m.stock.view() == symbol) {
            found = true;
            locate = m.h.locate;
            for (Run& run : *runs) {
                run.sim->set_locate(locate);
            }
        }
    }

    template <class M>
    void forward(const M& m)
    {
        if (!found || m.h.locate != locate) {
            return;
        }
        for (Run& run : *runs) {
            run.sim->on(m);
        }
    }

    void on(const itch::AddOrder& m) { forward(m); }
    void on(const itch::AddOrderMpid& m) { forward(m); }
    void on(const itch::OrderExecuted& m) { forward(m); }
    void on(const itch::OrderExecutedWithPrice& m) { forward(m); }
    void on(const itch::OrderCancel& m) { forward(m); }
    void on(const itch::OrderDelete& m) { forward(m); }
    void on(const itch::OrderReplace& m) { forward(m); }
    void on(const itch::StockTradingAction& m) { forward(m); }

    [[nodiscard]] bool all_done() const
    {
        if (!found) {
            return false;
        }
        for (const Run& run : *runs) {
            if (!run.sim->done()) {
                return false;
            }
        }
        return true;
    }
};

void usage()
{
    std::puts(
        "usage: backtest FILE --symbol SYM --out DIR [options]\n"
        "\n"
        "  FILE                 ITCH 5.0 binary file, or - for stdin\n"
        "  --symbol SYM         ticker to trade\n"
        "  --out DIR            directory for summary.json, fills.csv and pnl.csv\n"
        "\n"
        "strategy\n"
        "  --strategy NAME      skewed (default): microprice fair value, inventory skew\n"
        "                       baseline: always join the best bid and offer\n"
        "                       queue: baseline prices, orders kept only in a good queue position\n"
        "  --quote-size N       shares per quote (default 100)\n"
        "  --max-position N     position limit in shares (default 500)\n"
        "  --fair mid|microprice\n"
        "  --half-spread X      quote distance from the reservation price, in ticks (default 0.5)\n"
        "  --skew X             reservation shift in ticks per quote-size of inventory (default 0.25)\n"
        "  --improve            allow quoting inside the spread\n"
        "\n"
        "strategy 'queue' (joins the best prices, keeps an order only while its queue position is good)\n"
        "  --min-level N        smallest level, in shares, worth joining or staying in (default 300)\n"
        "  --front N            an order with N shares ahead or fewer is about to trade (default 200)\n"
        "  --min-behind N       shares that must be behind an order that is about to trade (default 500)\n"
        "  --min-share X        join only if our side holds this share of the touch size (default 0)\n"
        "  --keep-ticks N       keep an order the market moved away from by up to N ticks (default 2)\n"
        "  --max-spread N       join only when the spread is at most N ticks (default 1)\n"
        "\n"
        "simulation\n"
        "  --latency-us A,B,..  order and cancel latency in microseconds (default 50)\n"
        "  --maker-fee X        dollars per share, negative = rebate (default -0.0020)\n"
        "  --taker-fee X        dollars per share (default 0.0030)\n"
        "  --start HH:MM:SS     first strategy call (default 09:35:00)\n"
        "  --end HH:MM:SS       orders pulled and position closed (default 15:55:00)\n"
        "  --tick N             price increment in 1/10,000 dollar (default 100)\n"
        "  --data-note TEXT     free-text label recorded in summary.json");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help", "improve"});
        args.allow_only({"help", "symbol", "out", "strategy", "quote-size", "max-position", "fair", "half-spread",
                         "skew", "improve", "min-level", "front", "min-behind", "min-share", "keep-ticks",
                         "max-spread", "latency-us", "maker-fee", "taker-fee", "start", "end", "tick", "data-note"});
        if (args.has("help") || args.positional().size() != 1 || !args.has("symbol") || !args.has("out")) {
            usage();
            return args.has("help") ? 0 : 2;
        }
        const std::string input_path = args.positional()[0];
        const std::string out_dir = args.get("out");

        // --- strategy ------------------------------------------------------
        MarketMakerConfig mm;
        const std::string preset = args.get("strategy", "skewed");
        if (preset == "baseline") {
            mm.use_microprice = false;
            mm.skew_ticks_per_lot = 0.0;
        } else if (preset != "skewed" && preset != "queue") {
            throw std::invalid_argument("--strategy must be 'skewed', 'baseline' or 'queue'");
        }

        QueueMakerConfig qm;
        qm.quote_size = args.get_int("quote-size", qm.quote_size);
        qm.max_position = args.get_int("max-position", qm.max_position);
        qm.min_level = args.get_int("min-level", qm.min_level);
        qm.front = args.get_int("front", qm.front);
        qm.min_behind = args.get_int("min-behind", qm.min_behind);
        qm.min_share = args.get_double("min-share", qm.min_share);
        qm.keep_ticks = static_cast<int>(args.get_int("keep-ticks", qm.keep_ticks));
        qm.max_spread_ticks = static_cast<int>(args.get_int("max-spread", qm.max_spread_ticks));
        mm.quote_size = args.get_int("quote-size", mm.quote_size);
        mm.max_position = args.get_int("max-position", mm.max_position);
        mm.half_spread_ticks = args.get_double("half-spread", mm.half_spread_ticks);
        mm.skew_ticks_per_lot = args.get_double("skew", mm.skew_ticks_per_lot);
        mm.allow_improve = args.has("improve");
        if (args.has("fair")) {
            const std::string fair = args.get("fair");
            if (fair != "mid" && fair != "microprice") {
                throw std::invalid_argument("--fair must be 'mid' or 'microprice'");
            }
            mm.use_microprice = fair == "microprice";
        }

        // --- simulation ----------------------------------------------------
        SimConfig base;
        base.tick = args.get_int("tick", base.tick);
        base.maker_fee_per_share = args.get_double("maker-fee", base.maker_fee_per_share);
        base.taker_fee_per_share = args.get_double("taker-fee", base.taker_fee_per_share);
        base.trading_start = args.get_time("start", base.trading_start);
        base.trading_end = args.get_time("end", base.trading_end);

        const std::vector<long long> latencies = args.get_int_list("latency-us", {50});
        std::vector<Run> runs;
        for (const long long us : latencies) {
            if (us < 0) {
                throw std::invalid_argument("--latency-us values must not be negative");
            }
            SimConfig config = base;
            config.order_latency_ns = static_cast<Timestamp>(us) * 1000;
            config.cancel_latency_ns = config.order_latency_ns;

            Run run;
            run.latency_us = us;
            if (preset == "queue") {
                run.strategy = std::make_unique<QueueMaker>(qm);
            } else {
                run.strategy = std::make_unique<MarketMaker>(mm);
            }
            run.sim = std::make_unique<Simulator>(config, *run.strategy);
            runs.push_back(std::move(run));
        }

        // --- replay --------------------------------------------------------
        Driver driver;
        driver.symbol = args.get("symbol");
        driver.runs = &runs;

        const itch::InputFile input(input_path);
        itch::StreamReader reader(input.get());
        const itch::StreamResult result = reader.run(driver, [&] { return driver.all_done(); });

        if (!driver.found) {
            std::fprintf(stderr, "error: symbol %s is not in the file's stock directory\n", driver.symbol.c_str());
            return 1;
        }

        // --- report --------------------------------------------------------
        std::printf("%s: %llu messages read, %llu for %s\n\n", input_path.c_str(),
                    static_cast<unsigned long long>(result.parse.messages),
                    static_cast<unsigned long long>(runs.front().sim->counters().book_messages),
                    driver.symbol.c_str());

        for (Run& run : runs) {
            run.sim->finish();
            const Summary summary = summarize(*run.sim);

            const std::string dir =
                runs.size() == 1 ? out_dir : out_dir + "/latency_" + std::to_string(run.latency_us) + "us";
            RunInfo info;
            info.emplace_back("symbol", driver.symbol);
            info.emplace_back("input", input_path);
            info.emplace_back("latency_us", std::to_string(run.latency_us));
            if (args.has("data-note")) {
                info.emplace_back("data_note", args.get("data-note"));
            }
            write_report(*run.sim, summary, dir, info);

            std::printf("--- latency %lld us -> %s\n%s\n", run.latency_us, dir.c_str(),
                        format_summary(summary).c_str());
        }

        if (runs.size() > 1) {
            std::printf("%12s %12s %14s %12s %12s %10s\n", "latency_us", "net_pnl", "spread_capture", "inventory",
                        "maker_shares", "late_cxl");
            for (const Run& run : runs) {
                const Summary s = summarize(*run.sim);
                std::printf("%12lld %12.2f %14.2f %12.2f %12lld %10llu\n", run.latency_us, s.net_pnl,
                            s.spread_capture, s.inventory_pnl, static_cast<long long>(s.maker_shares),
                            static_cast<unsigned long long>(s.counters.late_cancels));
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
