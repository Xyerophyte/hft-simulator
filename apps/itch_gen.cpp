// itch_gen: write a synthetic ITCH 5.0 file.
//
// The output has the same binary format as Nasdaq's files and is useful for
// testing and benchmarking. It is random order flow, not a market model.

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "hftsim/itch/generator.hpp"
#include "hftsim/util/args.hpp"

using namespace hftsim;

namespace {

void usage()
{
    std::puts("usage: itch_gen --out FILE [--messages N] [--symbols N] [--seed N] [--decay PCT] [--exec-weight N]\n"
              "\n"
              "  --out FILE       output file\n"
              "  --messages N     order messages to generate (default 1000000)\n"
              "  --symbols N      number of securities (default 8)\n"
              "  --seed N         random seed (default 42); the same seed always gives the same file\n"
              "  --decay PCT      book shape: chance of resting one tick deeper (default 88)\n"
              "  --exec-weight N  relative frequency of executions (default 12; adds are 50)");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Args args(argc, argv, {"help"});
        args.allow_only({"help", "out", "messages", "symbols", "seed", "decay", "exec-weight"});
        if (args.has("help") || !args.has("out")) {
            usage();
            return args.has("help") ? 0 : 2;
        }

        itch::GeneratorConfig config;
        config.order_messages = static_cast<std::uint64_t>(args.get_int("messages", 1'000'000));
        config.symbols = static_cast<std::uint32_t>(args.get_int("symbols", 8));
        config.seed = static_cast<std::uint64_t>(args.get_int("seed", 42));
        config.depth_decay_pct = static_cast<std::uint32_t>(args.get_int("decay", config.depth_decay_pct));
        config.weight_execute = static_cast<std::uint32_t>(args.get_int("exec-weight", config.weight_execute));

        const std::string path = args.get("out");
        std::FILE* out = std::fopen(path.c_str(), "wb");
        if (out == nullptr) {
            std::fprintf(stderr, "error: cannot write %s\n", path.c_str());
            return 1;
        }

        itch::Generator generator(config);
        std::vector<std::byte> buffer;
        std::uint64_t bytes = 0;
        bool more = true;
        while (more) {
            buffer.clear();
            more = generator.next(buffer, 1'000'000);
            if (std::fwrite(buffer.data(), 1, buffer.size(), out) != buffer.size()) {
                std::fprintf(stderr, "error: write failed\n");
                std::fclose(out);
                return 1;
            }
            bytes += buffer.size();
        }
        std::fclose(out);

        std::printf("wrote %s: %llu order messages, %llu bytes, %u securities, seed %llu\n", path.c_str(),
                    static_cast<unsigned long long>(generator.order_messages_emitted()),
                    static_cast<unsigned long long>(bytes), config.symbols,
                    static_cast<unsigned long long>(config.seed));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
