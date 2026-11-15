// bench_replay: throughput and per-message latency of the parser and the
// order book, measured on data held in memory so disk speed is excluded.
//
//   bench_replay                           synthetic feed, 5 million messages
//   bench_replay --messages 20000000       bigger synthetic feed
//   bench_replay --input FILE              the first --max-bytes of a real ITCH file
//
// Three measurements:
//   1. parse only            decode every message and touch its fields
//   2. parse + book          decode and apply to the order books of all securities
//   3. per-message latency   wall-clock time of each individual book update
//
// (3) wraps every message in two clock reads. The cost of the clock itself
// is measured and printed so the figures can be read correctly.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/book/itch_book_handler.hpp"
#include "hftsim/itch/generator.hpp"
#include "hftsim/itch/parser.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;
using Clock = std::chrono::steady_clock;

namespace {

/// Reads every field the book would need, so the decode cannot be optimised away.
struct ChecksumHandler : itch::NullHandler {
    using itch::NullHandler::on;
    void on(const itch::AddOrder& m) { sum += m.order_ref + m.shares + m.price + m.h.timestamp; }
    void on(const itch::AddOrderMpid& m) { sum += m.order_ref + m.shares + m.price + m.h.timestamp; }
    void on(const itch::OrderExecuted& m) { sum += m.order_ref + m.executed_shares + m.h.timestamp; }
    void on(const itch::OrderExecutedWithPrice& m) { sum += m.order_ref + m.executed_shares + m.h.timestamp; }
    void on(const itch::OrderCancel& m) { sum += m.order_ref + m.cancelled_shares + m.h.timestamp; }
    void on(const itch::OrderDelete& m) { sum += m.order_ref + m.h.timestamp; }
    void on(const itch::OrderReplace& m) { sum += m.original_ref + m.new_ref + m.shares + m.price; }
    std::uint64_t sum = 0;
};

double seconds_since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::vector<std::byte> load_prefix(const std::string& path, std::size_t max_bytes)
{
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<std::byte> data(max_bytes);
    const std::size_t got = std::fread(data.data(), 1, data.size(), f);
    std::fclose(f);
    data.resize(got);
    return data;
}

void report(const char* label, double seconds, std::uint64_t messages, std::size_t bytes)
{
    std::printf("%-22s %8.3f s   %7.2f M msg/s   %7.1f MB/s   %6.1f ns/msg\n", label, seconds,
                static_cast<double>(messages) / seconds / 1e6, static_cast<double>(bytes) / seconds / 1e6,
                seconds * 1e9 / static_cast<double>(messages));
}

std::uint32_t percentile(const std::vector<std::uint32_t>& sorted, double p)
{
    const auto idx = static_cast<std::size_t>(p * static_cast<double>(sorted.size() - 1));
    return sorted[idx];
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help"});
        args.allow_only({"help", "input", "max-bytes", "messages", "symbols", "seed", "repeat"});
        if (args.has("help")) {
            std::puts("usage: bench_replay [--input FILE [--max-bytes N]] [--messages N] [--symbols N] [--repeat N]");
            return 0;
        }
        const int repeat = static_cast<int>(args.get_int("repeat", 5));

        // --- data ----------------------------------------------------------
        std::vector<std::byte> data;
        if (args.has("input")) {
            const auto max_bytes = static_cast<std::size_t>(args.get_int("max-bytes", 1LL << 30));
            data = load_prefix(args.get("input"), max_bytes);
            std::printf("input: first %zu bytes of %s\n", data.size(), args.get("input").c_str());
        } else {
            itch::GeneratorConfig config;
            config.order_messages = static_cast<std::uint64_t>(args.get_int("messages", 5'000'000));
            config.symbols = static_cast<std::uint32_t>(args.get_int("symbols", 50));
            config.seed = static_cast<std::uint64_t>(args.get_int("seed", 42));
            data = itch::generate(config);
            std::printf("input: synthetic feed, %llu order messages, %u securities, %zu bytes\n",
                        static_cast<unsigned long long>(config.order_messages), config.symbols, data.size());
        }
        const std::span<const std::byte> bytes(data);

        // --- 1. parse only -------------------------------------------------
        std::uint64_t messages = 0;
        std::size_t consumed = 0;
        double best_parse = 1e300;
        std::uint64_t checksum = 0;
        for (int r = 0; r < repeat; ++r) {
            ChecksumHandler handler;
            const auto t0 = Clock::now();
            const itch::ParseResult result = itch::parse(bytes, handler);
            best_parse = std::min(best_parse, seconds_since(t0));
            messages = result.messages;
            consumed = result.consumed;
            checksum = handler.sum;
        }
        std::printf("messages: %llu in %zu bytes (checksum %016llx)\n\n", static_cast<unsigned long long>(messages),
                    consumed, static_cast<unsigned long long>(checksum));
        std::printf("best of %d runs\n", repeat);
        report("parse only", best_parse, messages, consumed);

        // --- 2. parse + book rebuild --------------------------------------
        double best_book = 1e300;
        std::size_t peak_orders = 0;
        BookBuilder::Stats stats;
        for (int r = 0; r < repeat; ++r) {
            BookBuilder builder; // grows on demand, so the table matches the data
            ItchBookHandler handler(builder);
            const auto t0 = Clock::now();
            itch::parse(bytes, handler);
            best_book = std::min(best_book, seconds_since(t0));
            peak_orders = builder.pool().high_water();
            stats = builder.stats();
        }
        report("parse + order books", best_book, messages, consumed);
        std::printf("\nbook events: %llu adds, %llu executions, %llu cancels, %llu deletes, %llu replaces; "
                    "%zu orders live at peak\n",
                    static_cast<unsigned long long>(stats.adds), static_cast<unsigned long long>(stats.executions),
                    static_cast<unsigned long long>(stats.cancels), static_cast<unsigned long long>(stats.deletes),
                    static_cast<unsigned long long>(stats.replaces), peak_orders);

        // --- 3. per-message latency ---------------------------------------
        // Cost of one pair of clock reads.
        std::vector<std::uint32_t> overhead;
        overhead.reserve(200'000);
        for (int i = 0; i < 200'000; ++i) {
            const auto a = Clock::now();
            const auto b = Clock::now();
            overhead.push_back(static_cast<std::uint32_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count()));
        }
        std::sort(overhead.begin(), overhead.end());

        std::vector<std::uint32_t> samples;
        samples.reserve(messages);
        {
            BookBuilder builder; // grows on demand, so the table matches the data
            ItchBookHandler handler(builder);
            const std::byte* p = data.data();
            const std::byte* const end = p + consumed;
            while (p < end) {
                const std::size_t length = load_be<std::uint16_t>(p);
                const auto t0 = Clock::now();
                itch::dispatch(p + itch::kLengthPrefixSize, length, handler);
                const auto t1 = Clock::now();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                samples.push_back(static_cast<std::uint32_t>(std::min<long long>(ns, 0xFFFF'FFFFLL)));
                p += itch::kLengthPrefixSize + length;
            }
        }
        std::sort(samples.begin(), samples.end());

        std::printf("\nper-message latency, parse + book update (ns), %zu samples\n", samples.size());
        std::printf("  %8s %8s %8s %8s %8s %10s\n", "p50", "p90", "p99", "p99.9", "p99.99", "max");
        std::printf("  %8u %8u %8u %8u %8u %10u\n", percentile(samples, 0.50), percentile(samples, 0.90),
                    percentile(samples, 0.99), percentile(samples, 0.999), percentile(samples, 0.9999),
                    samples.back());
        std::printf("  each sample includes the clock itself: median %u ns, p99 %u ns per pair of reads\n",
                    percentile(overhead, 0.50), percentile(overhead, 0.99));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
