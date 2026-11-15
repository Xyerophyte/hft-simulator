// itch_stats: read an ITCH 5.0 file, count its messages and report
// throughput. With --books it also rebuilds every security's order book,
// which is the end-to-end "parse + book update" benchmark on real data.
//
//   itch_stats FILE [--books]
//   gzip -dc FILE.gz | itch_stats - --books

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/book/itch_book_handler.hpp"
#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/reader.hpp"
#include "hftsim/sim/report.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;

namespace {

const char* type_name(char type)
{
    switch (type) {
    case 'S': return "System Event";
    case 'R': return "Stock Directory";
    case 'H': return "Stock Trading Action";
    case 'Y': return "Reg SHO Restriction";
    case 'L': return "Market Participant Position";
    case 'V': return "MWCB Decline Level";
    case 'W': return "MWCB Status";
    case 'K': return "IPO Quoting Period";
    case 'J': return "LULD Auction Collar";
    case 'h': return "Operational Halt";
    case 'A': return "Add Order";
    case 'F': return "Add Order (MPID)";
    case 'E': return "Order Executed";
    case 'C': return "Order Executed With Price";
    case 'X': return "Order Cancel";
    case 'D': return "Order Delete";
    case 'U': return "Order Replace";
    case 'P': return "Trade (non-displayed)";
    case 'Q': return "Cross Trade";
    case 'B': return "Broken Trade";
    case 'I': return "NOII";
    case 'N': return "RPII";
    case 'O': return "Direct Listing Price Discovery";
    default: return "?";
    }
}

struct StatsHandler {
    StatsHandler(BookBuilder& builder, bool apply_to_books) : handler(builder), with_books(apply_to_books) {}

    template <class M>
    void on(const M& m)
    {
        ++counts[static_cast<unsigned char>(M::kType)];
        if (first_ts == 0) {
            first_ts = m.h.timestamp;
        }
        last_ts = m.h.timestamp;
        if (with_books) {
            handler.on(m);
        }
    }

    ItchBookHandler handler;
    bool with_books;
    std::array<std::uint64_t, 256> counts{};
    Timestamp first_ts = 0;
    Timestamp last_ts = 0;
};

void usage()
{
    std::puts("usage: itch_stats FILE [--books]\n"
              "\n"
              "  FILE      ITCH 5.0 binary file, or - for stdin\n"
              "  --books   also rebuild every order book (measures parse + book update)");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help", "books"});
        args.allow_only({"help", "books"});
        if (args.has("help") || args.positional().size() != 1) {
            usage();
            return args.has("help") ? 0 : 2;
        }
        const bool with_books = args.has("books");

        BookBuilder builder; // grows on demand
        StatsHandler handler(builder, with_books);

        const itch::InputFile input(args.positional()[0]);
        itch::StreamReader reader(input.get());

        const auto t0 = std::chrono::steady_clock::now();
        const itch::StreamResult result = reader.run(handler);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::printf("%-32s %14s %8s\n", "message type", "count", "share");
        for (std::size_t c = 0; c < handler.counts.size(); ++c) {
            if (handler.counts[c] == 0) {
                continue;
            }
            std::printf("%c %-30s %14llu %7.2f%%\n", static_cast<char>(c), type_name(static_cast<char>(c)),
                        static_cast<unsigned long long>(handler.counts[c]),
                        100.0 * static_cast<double>(handler.counts[c]) / static_cast<double>(result.parse.messages));
        }
        std::printf("\nmessages        %llu\n", static_cast<unsigned long long>(result.parse.messages));
        std::printf("bytes           %llu\n", static_cast<unsigned long long>(result.bytes_read));
        std::printf("feed time span  %s -> %s\n", format_time(handler.first_ts).c_str(),
                    format_time(handler.last_ts).c_str());
        if (result.parse.unknown != 0 || result.parse.malformed != 0 || result.trailing_bytes != 0) {
            std::printf("WARNING         %llu unknown-type, %llu malformed, %zu trailing bytes\n",
                        static_cast<unsigned long long>(result.parse.unknown),
                        static_cast<unsigned long long>(result.parse.malformed), result.trailing_bytes);
        }

        std::printf("\nwall time       %.3f s  (%s, includes reading the input)\n", seconds,
                    with_books ? "parse + rebuild all books" : "parse only");
        if (seconds > 0.0) {
            std::printf("throughput      %.2f million messages/s, %.1f MB/s, %.1f ns/message\n",
                        static_cast<double>(result.parse.messages) / seconds / 1e6,
                        static_cast<double>(result.bytes_read) / seconds / 1e6,
                        seconds * 1e9 / static_cast<double>(result.parse.messages));
        }

        if (with_books) {
            const BookBuilder::Stats& s = builder.stats();
            std::printf("\nbook events     %llu adds, %llu executions, %llu cancels, %llu deletes, %llu replaces\n",
                        static_cast<unsigned long long>(s.adds), static_cast<unsigned long long>(s.executions),
                        static_cast<unsigned long long>(s.cancels), static_cast<unsigned long long>(s.deletes),
                        static_cast<unsigned long long>(s.replaces));
            std::printf("live orders     %zu at end of file, %zu at peak\n", builder.live_orders(),
                        builder.pool().high_water());
            std::printf("anomalies       %llu unknown refs, %llu duplicate refs, %llu zero-share adds, %llu overfills\n",
                        static_cast<unsigned long long>(s.unknown_refs),
                        static_cast<unsigned long long>(s.duplicate_refs),
                        static_cast<unsigned long long>(s.zero_qty_adds),
                        static_cast<unsigned long long>(s.overfills));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
