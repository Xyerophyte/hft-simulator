#include "hftsim/sim/report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace hftsim {

namespace {

constexpr double kScale = static_cast<double>(kPriceScale);

double mid_dollars(Price mid2) noexcept
{
    return static_cast<double>(mid2) / (2.0 * kScale);
}

double snapshot_gross(const Snapshot& s) noexcept
{
    return static_cast<double>(2 * s.cash + s.position * s.mid2) / (2.0 * kScale);
}

double snapshot_net(const Snapshot& s) noexcept
{
    return snapshot_gross(s) - s.fees;
}

std::string horizon_label(Timestamp ns)
{
    if (ns % kNanosPerSecond == 0) {
        return std::to_string(ns / kNanosPerSecond) + "s";
    }
    if (ns % 1'000'000 == 0) {
        return std::to_string(ns / 1'000'000) + "ms";
    }
    return std::to_string(ns) + "ns";
}

std::string json_escape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 2);
    for (const char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                out += buf;
            } else {
                out += c;
            }
        }
    }
    return out;
}

/// Minimal JSON object writer: flat "key": value pairs with one level of nesting.
class JsonObject {
public:
    explicit JsonObject(std::ostream& os, int indent = 0) : os_(os), indent_(indent) { os_ << "{"; }

    void field(const std::string& key, const std::string& value)
    {
        begin(key);
        os_ << '"' << json_escape(value) << '"';
    }
    void field(const std::string& key, const char* value) { field(key, std::string(value)); }
    void field(const std::string& key, double value)
    {
        begin(key);
        if (std::isfinite(value)) {
            os_ << std::setprecision(10) << value;
        } else {
            os_ << "null";
        }
    }
    void field(const std::string& key, std::int64_t value)
    {
        begin(key);
        os_ << value;
    }
    void field(const std::string& key, std::uint64_t value)
    {
        begin(key);
        os_ << value;
    }
    void field(const std::string& key, bool value)
    {
        begin(key);
        os_ << (value ? "true" : "false");
    }
    /// Start a raw value (object or array) for `key`; the caller writes it.
    std::ostream& raw(const std::string& key)
    {
        begin(key);
        return os_;
    }
    void close()
    {
        os_ << '\n' << std::string(static_cast<std::size_t>(indent_), ' ') << "}";
    }
    [[nodiscard]] int child_indent() const noexcept { return indent_ + 2; }

private:
    void begin(const std::string& key)
    {
        os_ << (first_ ? "\n" : ",\n") << std::string(static_cast<std::size_t>(indent_ + 2), ' ') << '"'
            << json_escape(key) << "\": ";
        first_ = false;
    }

    std::ostream& os_;
    int indent_;
    bool first_ = true;
};

std::ofstream open_for_write(const std::filesystem::path& path)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
    return out;
}

} // namespace

std::string format_time(Timestamp ts)
{
    const Timestamp seconds = ts / kNanosPerSecond;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu.%09llu", static_cast<unsigned long long>(seconds / 3600),
                  static_cast<unsigned long long>((seconds / 60) % 60), static_cast<unsigned long long>(seconds % 60),
                  static_cast<unsigned long long>(ts % kNanosPerSecond));
    return buf;
}

Summary summarize(const Simulator& sim)
{
    Summary s;
    s.strategy = sim.strategy_name();
    s.net_pnl = sim.net_pnl();
    s.gross_pnl = sim.gross_pnl();
    s.spread_capture = sim.spread_capture();
    s.inventory_pnl = sim.inventory_pnl();
    s.fees = sim.fees();
    s.counters = sim.counters();
    s.final_position = sim.position();
    s.max_position = sim.max_position();
    s.min_position = sim.min_position();

    const std::vector<Timestamp>& horizons = sim.config().markout_horizons_ns;
    s.markouts.resize(horizons.size());
    std::vector<double> markout_sum(horizons.size(), 0.0);
    for (std::size_t h = 0; h < horizons.size(); ++h) {
        s.markouts[h].horizon_s = static_cast<double>(horizons[h]) / static_cast<double>(kNanosPerSecond);
    }

    double edge_sum = 0.0;
    double queue_ahead_sum = 0.0;
    double queue_time_sum = 0.0;
    for (const Fill& f : sim.fills()) {
        const double qty = static_cast<double>(f.qty);
        const double price = to_dollars(f.price);
        const double direction = static_cast<double>(sign(f.side));

        (f.side == Side::Buy ? s.shares_bought : s.shares_sold) += f.qty;
        (f.maker ? s.maker_shares : s.taker_shares) += f.qty;
        s.notional += qty * price;

        if (!f.maker) {
            continue;
        }
        edge_sum += qty * direction * (mid_dollars(f.mid2) - price);
        queue_ahead_sum += static_cast<double>(f.queue_ahead_at_join);
        queue_time_sum += static_cast<double>(f.queue_time_ns) / static_cast<double>(kNanosPerSecond);
        for (std::size_t h = 0; h < horizons.size(); ++h) {
            if (f.has_markout[h]) {
                markout_sum[h] += qty * direction * (mid_dollars(f.mid2_after[h]) - price);
                s.markouts[h].shares += f.qty;
            }
        }
    }
    if (s.maker_shares > 0) {
        s.edge_at_fill_per_share = edge_sum / static_cast<double>(s.maker_shares);
    }
    if (s.counters.maker_fills > 0) {
        s.avg_queue_ahead_at_join = queue_ahead_sum / static_cast<double>(s.counters.maker_fills);
        s.avg_queue_time_s = queue_time_sum / static_cast<double>(s.counters.maker_fills);
    }
    for (std::size_t h = 0; h < horizons.size(); ++h) {
        if (s.markouts[h].shares > 0) {
            s.markouts[h].per_share = markout_sum[h] / static_cast<double>(s.markouts[h].shares);
        }
    }

    std::uint64_t rested = 0;
    std::uint64_t rested_and_traded = 0;
    for (const OwnOrder& o : sim.orders()) {
        if (o.kind == OrderKind::PostOnly && o.join_seq != 0) {
            ++rested;
            if (o.filled > 0) {
                ++rested_and_traded;
            }
        }
    }
    if (rested > 0) {
        s.fill_ratio = static_cast<double>(rested_and_traded) / static_cast<double>(rested);
    }

    // Risk figures from the sampled P&L series.
    const std::vector<Snapshot>& snaps = sim.snapshots();
    if (!snaps.empty()) {
        double peak = snapshot_net(snaps.front());
        double abs_position_sum = 0.0;
        for (const Snapshot& snap : snaps) {
            const double net = snapshot_net(snap);
            peak = std::max(peak, net);
            s.max_drawdown = std::max(s.max_drawdown, peak - net);
            abs_position_sum += std::abs(static_cast<double>(snap.position));
        }
        s.avg_abs_position = abs_position_sum / static_cast<double>(snaps.size());

        // Net P&L change per whole minute of the session.
        const Timestamp minute = 60 * kNanosPerSecond;
        const Timestamp origin = snaps.front().ts;
        std::vector<double> at_minute_end; // last net P&L seen in each minute bucket
        std::size_t bucket = 0;
        double last = snapshot_net(snaps.front());
        for (const Snapshot& snap : snaps) {
            const auto b = static_cast<std::size_t>((snap.ts - origin) / minute);
            while (bucket < b) {
                at_minute_end.push_back(last);
                ++bucket;
            }
            last = snapshot_net(snap);
        }
        at_minute_end.push_back(last);

        if (at_minute_end.size() >= 2) {
            std::vector<double> changes;
            double previous = snapshot_net(snaps.front());
            for (const double value : at_minute_end) {
                changes.push_back(value - previous);
                previous = value;
            }
            double mean = 0.0;
            for (const double c : changes) {
                mean += c;
            }
            mean /= static_cast<double>(changes.size());
            double var = 0.0;
            for (const double c : changes) {
                var += (c - mean) * (c - mean);
            }
            var /= static_cast<double>(changes.size() - 1);
            s.minutes = changes.size();
            s.pnl_per_minute_mean = mean;
            s.pnl_per_minute_std = std::sqrt(var);
        }
    }
    return s;
}

std::string format_summary(const Summary& s)
{
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "strategy            " << s.strategy << '\n';
    os << "net P&L             $" << s.net_pnl << '\n';
    os << "  spread capture    $" << s.spread_capture << '\n';
    os << "  inventory         $" << s.inventory_pnl << '\n';
    os << "  fees              $" << -s.fees << "  (positive = rebates received)\n";
    os << "max drawdown        $" << s.max_drawdown << '\n';
    os << "shares traded       " << (s.shares_bought + s.shares_sold) << "  (maker " << s.maker_shares << ", taker "
       << s.taker_shares << ")\n";
    os << "position            final " << s.final_position << ", range [" << s.min_position << ", " << s.max_position
       << "]\n";
    os << "orders              sent " << s.counters.orders_submitted << ", rested " << s.counters.orders_live
       << ", filled " << s.counters.orders_filled << ", cancelled " << s.counters.orders_cancelled
       << ", rejected (would cross) " << s.counters.rejected_would_cross << ", late cancels "
       << s.counters.late_cancels << '\n';
    os << std::setprecision(1) << "fill ratio          " << 100.0 * s.fill_ratio << "% of resting orders traded\n";
    os << std::setprecision(4);
    os << "edge at fill        " << 100.0 * s.edge_at_fill_per_share << " cents/share (maker fills, vs mid)\n";
    for (const MarkoutStat& m : s.markouts) {
        os << "markout " << std::setw(6) << std::setprecision(0) << m.horizon_s << "s      " << std::setprecision(4)
           << 100.0 * m.per_share << " cents/share over " << m.shares << " shares\n";
    }
    os << std::setprecision(1) << "queue               " << s.avg_queue_ahead_at_join << " shares ahead on joining, "
       << std::setprecision(2) << s.avg_queue_time_s << " s average wait to fill\n";
    os << "queue-order check   " << s.counters.fills_out_of_queue_order << " of " << s.counters.maker_fills
       << " maker fills happened with orders still ahead of us\n";
    return os.str();
}

void write_report(const Simulator& sim, const Summary& s, const std::string& out_dir, const RunInfo& info)
{
    const std::filesystem::path dir(out_dir);
    std::filesystem::create_directories(dir);
    const SimConfig& cfg = sim.config();

    // --- summary.json --------------------------------------------------------
    {
        std::ofstream out = open_for_write(dir / "summary.json");
        JsonObject root(out);
        root.field("strategy", s.strategy);
        for (const auto& [key, value] : info) {
            root.field(key, value);
        }

        {
            JsonObject o(root.raw("config"), root.child_indent());
            o.field("locate", static_cast<std::uint64_t>(cfg.locate));
            o.field("tick", to_dollars(cfg.tick));
            o.field("order_latency_ns", static_cast<std::uint64_t>(cfg.order_latency_ns));
            o.field("cancel_latency_ns", static_cast<std::uint64_t>(cfg.cancel_latency_ns));
            o.field("maker_fee_per_share", cfg.maker_fee_per_share);
            o.field("taker_fee_per_share", cfg.taker_fee_per_share);
            o.field("trading_start", format_time(cfg.trading_start));
            o.field("trading_end", format_time(cfg.trading_end));
            o.field("flatten_at_end", cfg.flatten_at_end);
            o.close();
        }
        {
            JsonObject o(root.raw("pnl"), root.child_indent());
            o.field("net", s.net_pnl);
            o.field("gross", s.gross_pnl);
            o.field("spread_capture", s.spread_capture);
            o.field("inventory", s.inventory_pnl);
            o.field("fees", s.fees);
            o.close();
        }
        {
            JsonObject o(root.raw("activity"), root.child_indent());
            o.field("book_messages", s.counters.book_messages);
            o.field("strategy_calls", s.counters.strategy_calls);
            o.field("orders_submitted", s.counters.orders_submitted);
            o.field("orders_rested", s.counters.orders_live);
            o.field("orders_filled", s.counters.orders_filled);
            o.field("orders_cancelled", s.counters.orders_cancelled);
            o.field("rejected_would_cross", s.counters.rejected_would_cross);
            o.field("rejected_other", s.counters.rejected_other);
            o.field("late_cancels", s.counters.late_cancels);
            o.field("maker_fills", s.counters.maker_fills);
            o.field("taker_fills", s.counters.taker_fills);
            o.field("fills_out_of_queue_order", s.counters.fills_out_of_queue_order);
            o.field("shares_bought", static_cast<std::int64_t>(s.shares_bought));
            o.field("shares_sold", static_cast<std::int64_t>(s.shares_sold));
            o.field("maker_shares", static_cast<std::int64_t>(s.maker_shares));
            o.field("taker_shares", static_cast<std::int64_t>(s.taker_shares));
            o.field("notional", s.notional);
            o.field("fill_ratio", s.fill_ratio);
            o.field("final_position", static_cast<std::int64_t>(s.final_position));
            o.field("max_position", static_cast<std::int64_t>(s.max_position));
            o.field("min_position", static_cast<std::int64_t>(s.min_position));
            o.field("avg_abs_position", s.avg_abs_position);
            o.close();
        }
        {
            JsonObject o(root.raw("fill_quality"), root.child_indent());
            o.field("edge_at_fill_per_share", s.edge_at_fill_per_share);
            o.field("avg_queue_ahead_at_join", s.avg_queue_ahead_at_join);
            o.field("avg_queue_time_s", s.avg_queue_time_s);
            std::ostream& arr = o.raw("markouts");
            arr << "[";
            for (std::size_t i = 0; i < s.markouts.size(); ++i) {
                arr << (i == 0 ? "" : ", ") << "{\"horizon_s\": " << std::setprecision(10) << s.markouts[i].horizon_s
                    << ", \"shares\": " << s.markouts[i].shares << ", \"per_share\": " << s.markouts[i].per_share
                    << "}";
            }
            arr << "]";
            o.close();
        }
        {
            JsonObject o(root.raw("risk"), root.child_indent());
            o.field("max_drawdown", s.max_drawdown);
            o.field("minutes", static_cast<std::uint64_t>(s.minutes));
            o.field("pnl_per_minute_mean", s.pnl_per_minute_mean);
            o.field("pnl_per_minute_std", s.pnl_per_minute_std);
            o.close();
        }
        root.close();
        out << '\n';
    }

    // --- fills.csv -----------------------------------------------------------
    {
        std::ofstream out = open_for_write(dir / "fills.csv");
        out << "ts_ns,time,order_id,side,price,qty,liquidity,fee,position_after,mid,queue_time_ns,queue_ahead_at_join,"
               "bid_before,ask_before,bid_qty_before,ask_qty_before,queue_ahead_before,queue_behind_before";
        for (const Timestamp h : cfg.markout_horizons_ns) {
            out << ",mid_after_" << horizon_label(h);
        }
        out << '\n';
        out << std::fixed;
        for (const Fill& f : sim.fills()) {
            out << f.ts << ',' << format_time(f.ts) << ',' << f.order_id << ',' << (f.side == Side::Buy ? 'B' : 'S')
                << ',' << std::setprecision(4) << to_dollars(f.price) << ',' << f.qty << ','
                << (f.maker ? 'M' : 'T') << ',' << std::setprecision(6) << f.fee << ',' << f.position_after << ','
                << std::setprecision(5) << mid_dollars(f.mid2) << ',' << f.queue_time_ns << ','
                << f.queue_ahead_at_join << ',' << std::setprecision(4) << to_dollars(f.before.bid) << ','
                << to_dollars(f.before.ask) << ',' << f.before.bid_qty << ',' << f.before.ask_qty << ','
                << f.queue_ahead_before << ',' << f.queue_behind_before;
            for (std::size_t h = 0; h < cfg.markout_horizons_ns.size(); ++h) {
                out << ',';
                if (f.has_markout[h]) {
                    out << std::setprecision(5) << mid_dollars(f.mid2_after[h]);
                }
            }
            out << '\n';
        }
    }

    // --- pnl.csv -------------------------------------------------------------
    {
        std::ofstream out = open_for_write(dir / "pnl.csv");
        out << "ts_ns,time,position,mid,net_pnl,gross_pnl,spread_capture,inventory_pnl,fees\n";
        out << std::fixed;
        for (const Snapshot& snap : sim.snapshots()) {
            out << snap.ts << ',' << format_time(snap.ts) << ',' << snap.position << ',' << std::setprecision(5)
                << mid_dollars(snap.mid2) << ',' << std::setprecision(4) << snapshot_net(snap) << ','
                << snapshot_gross(snap) << ',' << static_cast<double>(snap.spread_capture2) / (2.0 * kScale) << ','
                << static_cast<double>(snap.inventory2) / (2.0 * kScale) << ',' << snap.fees << '\n';
        }
    }
}

} // namespace hftsim
