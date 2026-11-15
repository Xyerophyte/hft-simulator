// itch_split: copy the messages of chosen securities out of an ITCH file, one
// output file per security.
//
//   itch_split FILE --symbols INTC,MSFT --out DIR
//   gzip -dc FILE.gz | itch_split - --symbols INTC,MSFT --out DIR
//
// A full day is several gigabytes, and a backtest of one stock reads all of it
// to use well under one percent. Each output, DIR/SYMBOL.itch, is a valid ITCH
// file holding that security's messages and the system-wide ones (stock
// locate 0) in their original order, so the other tools give the same result
// on it as on the whole day, in a fraction of the time.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "hftsim/itch/messages.hpp"
#include "hftsim/itch/reader.hpp"
#include "hftsim/itch/wire.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;

namespace {

constexpr std::size_t kFlushBytes = std::size_t{1} << 20;

struct Output {
    std::string symbol;
    std::string path;
    std::FILE* file = nullptr;
    std::vector<std::byte> buffer;
    std::uint64_t messages = 0;
    bool listed = false; ///< The symbol appeared in the stock directory.

    void flush()
    {
        if (!buffer.empty() && std::fwrite(buffer.data(), 1, buffer.size(), file) != buffer.size()) {
            throw std::runtime_error("write failed: " + path);
        }
        buffer.clear();
    }
};

struct Splitter {
    template <class M>
    void on(const M& m)
    {
        if constexpr (std::is_same_v<M, itch::StockDirectory>) {
            const std::string_view name = m.stock.view();
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                if (outputs[i].symbol == name) {
                    by_locate[m.h.locate] = static_cast<std::int32_t>(i);
                    outputs[i].listed = true;
                }
            }
        }
        if (m.h.locate == 0) {
            for (Output& out : outputs) {
                write(out, m); // system-wide: every file gets a copy
            }
            return;
        }
        const std::int32_t index = by_locate[m.h.locate];
        if (index >= 0) {
            write(outputs[static_cast<std::size_t>(index)], m);
        }
    }

    template <class M>
    static void write(Output& out, const M& m)
    {
        itch::encode(out.buffer, m);
        ++out.messages;
        if (out.buffer.size() >= kFlushBytes) {
            out.flush();
        }
    }

    std::vector<Output> outputs;
    std::vector<std::int32_t> by_locate = std::vector<std::int32_t>(65'536, -1);
};

std::vector<std::string> split_list(const std::string& text)
{
    std::vector<std::string> items;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::size_t end = comma == std::string::npos ? text.size() : comma;
        if (end > start) {
            items.push_back(text.substr(start, end - start));
        }
        start = end + 1;
    }
    return items;
}

void usage()
{
    std::puts("usage: itch_split FILE --symbols A,B,... --out DIR\n"
              "\n"
              "  FILE            ITCH 5.0 binary file, or - for stdin\n"
              "  --symbols LIST  tickers to extract, separated by commas\n"
              "  --out DIR       directory for the output files, one SYMBOL.itch each");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help"});
        args.allow_only({"help", "symbols", "out"});
        if (args.has("help") || args.positional().size() != 1 || !args.has("symbols") || !args.has("out")) {
            usage();
            return args.has("help") ? 0 : 2;
        }
        const std::string dir = args.get("out");
        std::filesystem::create_directories(dir);

        Splitter splitter;
        for (const std::string& symbol : split_list(args.get("symbols"))) {
            Output out;
            out.symbol = symbol;
            out.path = dir + "/" + symbol + ".itch";
            splitter.outputs.push_back(std::move(out));
        }
        if (splitter.outputs.empty()) {
            throw std::invalid_argument("--symbols is empty");
        }
        for (Output& out : splitter.outputs) {
            out.file = std::fopen(out.path.c_str(), "wb");
            if (out.file == nullptr) {
                throw std::runtime_error("cannot open for writing: " + out.path);
            }
        }

        const itch::InputFile input(args.positional()[0]);
        itch::StreamReader reader(input.get());
        const itch::StreamResult result = reader.run(splitter);

        int missing = 0;
        for (Output& out : splitter.outputs) {
            out.flush();
            if (std::fclose(out.file) != 0) {
                throw std::runtime_error("close failed: " + out.path);
            }
            if (!out.listed) {
                ++missing;
                std::fprintf(stderr, "warning: %s is not in the file's stock directory\n", out.symbol.c_str());
                std::filesystem::remove(out.path);
                continue;
            }
            std::printf("%-8s %12llu messages -> %s\n", out.symbol.c_str(),
                        static_cast<unsigned long long>(out.messages), out.path.c_str());
        }
        std::printf("%llu messages read\n", static_cast<unsigned long long>(result.parse.messages));
        return missing == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
