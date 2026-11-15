#pragma once

// Minimal command-line parsing for the tools: "--name value", "--flag", and
// positional arguments. Unknown options are an error rather than ignored, so
// a mistyped option cannot silently run with defaults.

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hftsim/types.hpp"

namespace hftsim {

class Args {
public:
    /// `flags` lists the options that take no value.
    Args(int argc, char** argv, std::initializer_list<std::string_view> flags)
    {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg.size() > 2 && arg.compare(0, 2, "--") == 0) {
                const std::string name = arg.substr(2);
                bool is_flag = false;
                for (const std::string_view f : flags) {
                    is_flag = is_flag || f == name;
                }
                if (is_flag) {
                    options_[name] = "1";
                } else if (i + 1 < argc) {
                    options_[name] = argv[++i];
                } else {
                    throw std::invalid_argument("option --" + name + " needs a value");
                }
            } else {
                positional_.push_back(arg);
            }
        }
    }

    /// Throws if any option given on the command line is not in `known`.
    void allow_only(std::initializer_list<std::string_view> known) const
    {
        for (const auto& [name, value] : options_) {
            bool ok = false;
            for (const std::string_view k : known) {
                ok = ok || k == name;
            }
            if (!ok) {
                throw std::invalid_argument("unknown option --" + name);
            }
        }
    }

    [[nodiscard]] bool has(const std::string& name) const { return options_.count(name) != 0; }

    [[nodiscard]] std::string get(const std::string& name, const std::string& fallback = "") const
    {
        const auto it = options_.find(name);
        return it == options_.end() ? fallback : it->second;
    }

    [[nodiscard]] long long get_int(const std::string& name, long long fallback) const
    {
        const auto it = options_.find(name);
        if (it == options_.end()) {
            return fallback;
        }
        return parse_int(name, it->second);
    }

    [[nodiscard]] double get_double(const std::string& name, double fallback) const
    {
        const auto it = options_.find(name);
        if (it == options_.end()) {
            return fallback;
        }
        char* end = nullptr;
        const double v = std::strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end != '\0') {
            throw std::invalid_argument("option --" + name + " expects a number, got '" + it->second + "'");
        }
        return v;
    }

    /// Comma-separated list of integers.
    [[nodiscard]] std::vector<long long> get_int_list(const std::string& name, std::vector<long long> fallback) const
    {
        const auto it = options_.find(name);
        if (it == options_.end()) {
            return fallback;
        }
        std::vector<long long> out;
        std::size_t begin = 0;
        const std::string& s = it->second;
        while (begin <= s.size()) {
            const std::size_t comma = s.find(',', begin);
            const std::size_t end = comma == std::string::npos ? s.size() : comma;
            out.push_back(parse_int(name, s.substr(begin, end - begin)));
            begin = end + 1;
        }
        return out;
    }

    /// Time of day as "HH:MM" or "HH:MM:SS", in nanoseconds since midnight.
    [[nodiscard]] Timestamp get_time(const std::string& name, Timestamp fallback) const
    {
        const auto it = options_.find(name);
        if (it == options_.end()) {
            return fallback;
        }
        unsigned h = 0;
        unsigned m = 0;
        unsigned s = 0;
        char extra = 0;
        const int n = std::sscanf(it->second.c_str(), "%u:%u:%u%c", &h, &m, &s, &extra);
        if ((n != 2 && n != 3) || h > 23 || m > 59 || s > 59) {
            throw std::invalid_argument("option --" + name + " expects HH:MM or HH:MM:SS, got '" + it->second + "'");
        }
        return time_of_day(h, m, s);
    }

    [[nodiscard]] const std::vector<std::string>& positional() const noexcept { return positional_; }

private:
    static long long parse_int(const std::string& name, const std::string& text)
    {
        char* end = nullptr;
        const long long v = std::strtoll(text.c_str(), &end, 10);
        if (end == text.c_str() || *end != '\0') {
            throw std::invalid_argument("option --" + name + " expects an integer, got '" + text + "'");
        }
        return v;
    }

    std::map<std::string, std::string> options_;
    std::vector<std::string> positional_;
};

} // namespace hftsim
