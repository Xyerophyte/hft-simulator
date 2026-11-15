#pragma once

// Streaming front end for the parser: reads a file (or stdin) in fixed-size
// chunks and carries any partial message over to the next chunk. Memory use
// is one buffer regardless of file size, and because it only needs a FILE*,
// compressed input works through a pipe:
//
//   gzip -dc 01302019.NASDAQ_ITCH50.gz | itch_stats -

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "hftsim/itch/parser.hpp"

namespace hftsim::itch {

struct StreamResult {
    ParseResult parse;
    std::uint64_t bytes_read = 0;
    std::size_t trailing_bytes = 0; ///< Bytes of an incomplete final message (0 for a clean file).
};

class StreamReader {
public:
    /// The buffer must be able to hold at least one maximum-size message
    /// (65,535 bytes plus the length prefix).
    static constexpr std::size_t kMinBufferSize = std::size_t{1} << 17;

    explicit StreamReader(std::FILE* file, std::size_t buffer_size = std::size_t{1} << 22)
        : file_(file), buffer_(buffer_size < kMinBufferSize ? kMinBufferSize : buffer_size)
    {
        if (file_ == nullptr) {
            throw std::invalid_argument("StreamReader: null FILE*");
        }
    }

    /// Parse the whole stream.
    template <class Handler>
    StreamResult run(Handler& handler)
    {
        return run(handler, [] { return false; });
    }

    /// Parse until end of stream or until `stop()` returns true (checked once
    /// per chunk).
    template <class Handler, class Stop>
    StreamResult run(Handler& handler, Stop&& stop)
    {
        StreamResult result;
        std::size_t carried = 0;

        for (;;) {
            const std::size_t got = std::fread(buffer_.data() + carried, 1, buffer_.size() - carried, file_);
            if (got == 0) {
                break;
            }
            result.bytes_read += got;

            const std::size_t available = carried + got;
            const ParseResult chunk = parse(std::span<const std::byte>(buffer_.data(), available), handler);
            result.parse += chunk;

            carried = available - chunk.consumed;
            if (carried > 0 && chunk.consumed > 0) {
                std::memmove(buffer_.data(), buffer_.data() + chunk.consumed, carried);
            }
            if (stop()) {
                break;
            }
        }

        if (std::ferror(file_) != 0) {
            throw std::runtime_error("StreamReader: read error");
        }
        result.trailing_bytes = carried;
        return result;
    }

private:
    std::FILE* file_;
    std::vector<std::byte> buffer_;
};

/// RAII handle for an input path; "-" means stdin.
class InputFile {
public:
    explicit InputFile(const std::string& path)
    {
        if (path == "-") {
            file_ = stdin;
            owned_ = false;
        } else {
            file_ = std::fopen(path.c_str(), "rb");
            owned_ = true;
            if (file_ == nullptr) {
                throw std::runtime_error("cannot open input file: " + path);
            }
        }
    }
    ~InputFile()
    {
        if (owned_ && file_ != nullptr) {
            std::fclose(file_);
        }
    }
    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::FILE* get() const noexcept { return file_; }

private:
    std::FILE* file_ = nullptr;
    bool owned_ = false;
};

} // namespace hftsim::itch
