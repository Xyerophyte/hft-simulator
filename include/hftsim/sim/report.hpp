#pragma once

// Turns a finished Simulator run into numbers and files.
//
//   summary.json   one run's headline figures
//   fills.csv      every fill, with the mid at the fill and at each markout horizon
//   pnl.csv        the P&L time series and its decomposition

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "hftsim/sim/simulator.hpp"
#include "hftsim/types.hpp"

namespace hftsim {

struct MarkoutStat {
    double horizon_s = 0.0;
    Qty shares = 0;          ///< Maker shares that have a sample at this horizon.
    double per_share = 0.0;  ///< Dollars per share: side * (mid after horizon - fill price).
};

struct Summary {
    std::string strategy;

    // P&L, dollars. net = gross - fees; gross = spread_capture + inventory.
    double net_pnl = 0.0;
    double gross_pnl = 0.0;
    double spread_capture = 0.0; ///< Edge against the mid at the moment of each fill.
    double inventory_pnl = 0.0;  ///< Position carried through mid-price moves.
    double fees = 0.0;           ///< Negative means net rebates received.

    // Activity
    SimCounters counters;
    Qty shares_bought = 0;
    Qty shares_sold = 0;
    Qty maker_shares = 0;
    Qty taker_shares = 0;
    double notional = 0.0;       ///< Dollars traded.
    Qty final_position = 0;
    Qty max_position = 0;
    Qty min_position = 0;
    double avg_abs_position = 0.0;
    double fill_ratio = 0.0;     ///< Resting orders that traded at all / resting orders.

    // Maker fill quality
    double edge_at_fill_per_share = 0.0; ///< Dollars per share.
    std::vector<MarkoutStat> markouts;
    double avg_queue_ahead_at_join = 0.0; ///< Shares, averaged over maker fills.
    double avg_queue_time_s = 0.0;        ///< Seconds from joining the queue to the fill.

    // Risk, from the P&L time series
    double max_drawdown = 0.0;        ///< Dollars, peak to trough of net P&L.
    std::size_t minutes = 0;
    double pnl_per_minute_mean = 0.0;
    double pnl_per_minute_std = 0.0;
};

[[nodiscard]] Summary summarize(const Simulator& sim);

/// Extra key/value pairs (symbol, input file, ...) to record in summary.json.
using RunInfo = std::vector<std::pair<std::string, std::string>>;

/// Write summary.json, fills.csv and pnl.csv into `out_dir` (created if needed).
void write_report(const Simulator& sim, const Summary& summary, const std::string& out_dir, const RunInfo& info);

/// "HH:MM:SS.nnnnnnnnn"
[[nodiscard]] std::string format_time(Timestamp ts);

/// A short human-readable summary for the terminal.
[[nodiscard]] std::string format_summary(const Summary& summary);

} // namespace hftsim
