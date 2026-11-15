// book_replay: rebuild one security's order book from an ITCH file.
//
// Prints top-of-book statistics for the regular session, optionally writes
// every change of the best bid/offer to a CSV, and optionally prints the
// depth of book at a chosen time. It is the tool for checking the book
// against a known reference and for eyeballing the data before a backtest.
//
//   book_replay FILE --symbol AAPL [--bbo-out bbo.csv] [--depth-at 10:00:00 --levels 5]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <string>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/reader.hpp"
#include "hftsim/sim/report.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;

namespace {

struct Bbo {
    std::uint32_t bid = 0;
    std::uint64_t bid_qty = 0;
    std::uint32_t ask = 0;
    std::uint64_t ask_qty = 0;

    friend bool operator==(const Bbo&, const Bbo&) = default;
};

struct ReplayHandler : itch::NullHandler {
    using itch::NullHandler::on;

    std::string symbol;
    bool found = false;
    std::uint16_t locate = 0;
    BookBuilder builder{std::size_t{1} << 14};

    Timestamp session_start = time_of_day(9, 30);
    Timestamp session_end = time_of_day(16, 0);
    Timestamp depth_at = 0;
    bool depth_wanted = false;
    bool depth_printed = false;
    std::size_t depth_levels = 5;

    std::ofstream* bbo_out = nullptr;

    Bbo bbo;
    Timestamp bbo_since = 0;
    std::uint64_t messages = 0;
    std::uint64_t bbo_updates = 0;

    // Time-weighted spread over the part of the session with a two-sided market.
    double spread_time_product = 0.0; ///< sum of spread (in ticks of 1/10,000 dollar) * duration (ns)
    double quoted_time = 0.0;         ///< ns
    std::uint64_t one_tick_time = 0;  ///< ns with a 100-unit (one cent) spread

    void on(const itch::StockDirectory& m)
    {
        if (!found && m.stock.view() == symbol) {
            found = true;
            locate = m.h.locate;
        }
    }

    /// Auction prints: the official opening and closing prices.
    void on(const itch::CrossTrade& m)
    {
        if (!found || m.h.locate != locate) {
            return;
        }
        if (m.cross_type == 'O') {
            open_cross = m;
            has_open_cross = true;
        } else if (m.cross_type == 'C') {
            close_cross = m;
            has_close_cross = true;
        }
    }

    itch::CrossTrade open_cross;
    itch::CrossTrade close_cross;
    bool has_open_cross = false;
    bool has_close_cross = false;

    template <class M, class Apply>
    void handle(const M& m, Apply&& apply)
    {
        if (!found || m.h.locate != locate) {
            return;
        }
        const Timestamp ts = m.h.timestamp;
        if (depth_wanted && !depth_printed && ts >= depth_at) {
            print_depth(depth_at);
            depth_printed = true;
        }
        apply();
        ++messages;
        refresh(ts);
    }

    void on(const itch::AddOrder& m)
    {
        handle(m, [&] { builder.add(locate, m.order_ref, m.side, m.shares, m.price); });
    }
    void on(const itch::AddOrderMpid& m)
    {
        handle(m, [&] { builder.add(locate, m.order_ref, m.side, m.shares, m.price); });
    }
    void on(const itch::OrderExecuted& m)
    {
        handle(m, [&] { builder.execute(m.order_ref, m.executed_shares); });
    }
    void on(const itch::OrderExecutedWithPrice& m)
    {
        handle(m, [&] { builder.execute(m.order_ref, m.executed_shares); });
    }
    void on(const itch::OrderCancel& m)
    {
        handle(m, [&] { builder.cancel(m.order_ref, m.cancelled_shares); });
    }
    void on(const itch::OrderDelete& m)
    {
        handle(m, [&] { builder.remove(m.order_ref); });
    }
    void on(const itch::OrderReplace& m)
    {
        handle(m, [&] { builder.replace(m.original_ref, m.new_ref, m.shares, m.price); });
    }

    [[nodiscard]] Bbo current() const
    {
        const OrderBook& book = builder.book(locate);
        Bbo b;
        if (const Level* bid = book.best(Side::Buy); bid != nullptr) {
            b.bid = bid->price;
            b.bid_qty = bid->qty;
        }
        if (const Level* ask = book.best(Side::Sell); ask != nullptr) {
            b.ask = ask->price;
            b.ask_qty = ask->qty;
        }
        return b;
    }

    /// Close the time interval during which `bbo` was the top of book.
    void account(Timestamp until)
    {
        const Timestamp from = std::max(bbo_since, session_start);
        const Timestamp to = std::min(until, session_end);
        if (to > from && bbo.bid != 0 && bbo.ask != 0 && bbo.ask > bbo.bid) {
            const auto duration = static_cast<double>(to - from);
            const std::uint32_t spread = bbo.ask - bbo.bid;
            spread_time_product += static_cast<double>(spread) * duration;
            quoted_time += duration;
            if (spread == 100) {
                one_tick_time += to - from;
            }
        }
    }

    void refresh(Timestamp ts)
    {
        const Bbo now = current();
        if (now == bbo) {
            return;
        }
        account(ts);
        bbo = now;
        bbo_since = ts;
        ++bbo_updates;
        if (bbo_out != nullptr) {
            *bbo_out << ts << ',' << format_time(ts) << ',' << std::fixed << std::setprecision(4)
                     << to_dollars(bbo.bid) << ',' << bbo.bid_qty << ',' << to_dollars(bbo.ask) << ',' << bbo.ask_qty
                     << '\n';
        }
    }

    void print_depth(Timestamp at) const
    {
        const OrderBook& book = builder.book(locate);
        std::printf("\ndepth of book just before %s\n", format_time(at).c_str());
        std::printf("%10s %12s   %-12s %-10s\n", "bid size", "bid", "ask", "ask size");
        for (std::size_t n = 0; n < depth_levels; ++n) {
            const Level* bid = book.level_from_best(Side::Buy, n);
            const Level* ask = book.level_from_best(Side::Sell, n);
            if (bid == nullptr && ask == nullptr) {
                break;
            }
            char left[40] = "";
            char right[40] = "";
            if (bid != nullptr) {
                std::snprintf(left, sizeof(left), "%10llu %12.4f", static_cast<unsigned long long>(bid->qty),
                              to_dollars(bid->price));
            }
            if (ask != nullptr) {
                std::snprintf(right, sizeof(right), "%-12.4f %-10llu", to_dollars(ask->price),
                              static_cast<unsigned long long>(ask->qty));
            }
            std::printf("%23s   %s\n", left, right);
        }
    }
};

void usage()
{
    std::puts("usage: book_replay FILE --symbol SYM [--bbo-out FILE.csv] [--depth-at HH:MM:SS] [--levels N]\n"
              "\n"
              "  FILE              ITCH 5.0 binary file, or - for stdin\n"
              "  --symbol SYM      ticker to rebuild\n"
              "  --bbo-out FILE    write every best bid/offer change to a CSV\n"
              "  --depth-at TIME   print the book as it stood just before TIME\n"
              "  --levels N        levels to print with --depth-at (default 5)");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help"});
        args.allow_only({"help", "symbol", "bbo-out", "depth-at", "levels"});
        if (args.has("help") || args.positional().size() != 1 || !args.has("symbol")) {
            usage();
            return args.has("help") ? 0 : 2;
        }

        ReplayHandler handler;
        handler.symbol = args.get("symbol");
        handler.depth_wanted = args.has("depth-at");
        handler.depth_at = args.get_time("depth-at", 0);
        handler.depth_levels = static_cast<std::size_t>(args.get_int("levels", 5));

        std::ofstream bbo_file;
        if (args.has("bbo-out")) {
            bbo_file.open(args.get("bbo-out"), std::ios::binary | std::ios::trunc);
            if (!bbo_file) {
                std::fprintf(stderr, "error: cannot write %s\n", args.get("bbo-out").c_str());
                return 1;
            }
            bbo_file << "ts_ns,time,bid,bid_qty,ask,ask_qty\n";
            handler.bbo_out = &bbo_file;
        }

        const itch::InputFile input(args.positional()[0]);
        itch::StreamReader reader(input.get());
        const itch::StreamResult result = reader.run(handler);
        handler.account(handler.session_end);

        if (!handler.found) {
            std::fprintf(stderr, "error: symbol %s is not in the file's stock directory\n", handler.symbol.c_str());
            return 1;
        }

        const BookBuilder::Stats& s = handler.builder.stats();
        std::printf("\n%s (stock locate %u)\n", handler.symbol.c_str(), static_cast<unsigned>(handler.locate));
        std::printf("file messages       %llu\n", static_cast<unsigned long long>(result.parse.messages));
        std::printf("order messages      %llu for this security\n", static_cast<unsigned long long>(handler.messages));
        std::printf("  adds %llu, executions %llu, cancels %llu, deletes %llu, replaces %llu\n",
                    static_cast<unsigned long long>(s.adds), static_cast<unsigned long long>(s.executions),
                    static_cast<unsigned long long>(s.cancels), static_cast<unsigned long long>(s.deletes),
                    static_cast<unsigned long long>(s.replaces));
        std::printf("anomalies           %llu unknown refs, %llu duplicates, %llu overfills\n",
                    static_cast<unsigned long long>(s.unknown_refs), static_cast<unsigned long long>(s.duplicate_refs),
                    static_cast<unsigned long long>(s.overfills));
        if (handler.has_open_cross) {
            std::printf("opening cross       %.4f, %llu shares at %s\n", to_dollars(handler.open_cross.cross_price),
                        static_cast<unsigned long long>(handler.open_cross.shares),
                        format_time(handler.open_cross.h.timestamp).c_str());
        }
        if (handler.has_close_cross) {
            std::printf("closing cross       %.4f, %llu shares at %s\n", to_dollars(handler.close_cross.cross_price),
                        static_cast<unsigned long long>(handler.close_cross.shares),
                        format_time(handler.close_cross.h.timestamp).c_str());
        }
        std::printf("top-of-book changes %llu\n", static_cast<unsigned long long>(handler.bbo_updates));
        if (handler.quoted_time > 0.0) {
            std::printf("time-weighted spread %.4f dollars over 09:30-16:00 (%.1f%% of quoted time at one cent)\n",
                        handler.spread_time_product / handler.quoted_time / static_cast<double>(kPriceScale),
                        100.0 * static_cast<double>(handler.one_tick_time) / handler.quoted_time);
        }
        const Bbo last = handler.current();
        std::printf("book at end of file  %llu x %.4f  /  %.4f x %llu, %zu orders live\n",
                    static_cast<unsigned long long>(last.bid_qty), to_dollars(last.bid), to_dollars(last.ask),
                    static_cast<unsigned long long>(last.ask_qty), handler.builder.live_orders());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
