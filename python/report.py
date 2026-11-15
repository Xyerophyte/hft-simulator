#!/usr/bin/env python3
"""Turn backtest output into charts and a Markdown report.

    python3 python/report.py results/aapl
    python3 python/report.py results/aapl --out results/aapl/report --theme dark
    python3 python/report.py results/baseline results/skewed --labels baseline,skewed

Each argument is either one run directory (it holds summary.json, fills.csv and
pnl.csv) or the parent of several, as written by a latency sweep. The script
writes, into --out:

    pnl.png          P&L over the session, split into its sources, with the position
    markouts.png     edge per share at the fill and at each markout horizon
    comparison.png   net P&L of each run (only when there is more than one)
    report.md        the same numbers as tables

Chart conventions (colours, mark sizes) follow a fixed palette that has been
checked for colour-blind separation; see THEMES below.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator  # noqa: E402

# One logical pixel is 1/100 inch; figures are saved at twice that resolution.
PX = 1 / 100
SAVE_DPI = 200

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        # Categorical slots, in their fixed order (identity of unordered series).
        "categorical": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
        # One-hue ramp for ordered series (latency levels), first -> last.
        "ordinal": ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"],
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "categorical": ["#3987e5", "#d95926", "#199e70", "#c98500"],
        "ordinal": ["#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"],
    },
}

MAX_SERIES = 5  # most lines one chart will carry; the tables always list every run


# --------------------------------------------------------------------------- data


@dataclass
class Run:
    path: Path
    label: str
    summary: dict
    fills: pd.DataFrame
    pnl: pd.DataFrame

    @property
    def latency_us(self) -> int:
        return int(self.summary.get("latency_us", 0))


def format_latency(us: int) -> str:
    if us == 0:
        return "0"
    if us < 1000:
        return f"{us} µs"
    if us < 1_000_000:
        return f"{us / 1000:g} ms"
    return f"{us / 1_000_000:g} s"


def load_run(path: Path) -> Run:
    summary = json.loads((path / "summary.json").read_text())
    fills = pd.read_csv(path / "fills.csv")
    pnl = pd.read_csv(path / "pnl.csv")
    return Run(path=path, label=path.name, summary=summary, fills=fills, pnl=pnl)


def discover(paths: list[Path]) -> list[Run]:
    """Expand each argument into the run directories it denotes."""
    runs: list[Run] = []
    for path in paths:
        if (path / "summary.json").exists():
            runs.append(load_run(path))
            continue
        children = [p for p in sorted(path.iterdir()) if (p / "summary.json").exists()] if path.is_dir() else []
        if not children:
            sys.exit(f"error: {path} is not a run directory and contains none")
        runs.extend(load_run(p) for p in children)
    return runs


def is_latency_sweep(runs: list[Run]) -> bool:
    """True if the runs are the same strategy and differ only in latency."""
    if len(runs) < 2:
        return False
    same_strategy = len({r.summary["strategy"] for r in runs}) == 1
    distinct_latency = len({r.latency_us for r in runs}) == len(runs)
    return same_strategy and distinct_latency


# -------------------------------------------------------------------------- style


def new_figure(theme: dict, width_px: int, height_px: int, rows: int = 1, height_ratios=None):
    fig, axes = plt.subplots(
        rows,
        1,
        figsize=(width_px * PX, height_px * PX),
        sharex=rows > 1,
        gridspec_kw={"height_ratios": height_ratios} if height_ratios else None,
        squeeze=False,
    )
    fig.patch.set_facecolor(theme["surface"])
    axes = [ax for ax in axes[:, 0]]
    for ax in axes:
        ax.set_facecolor(theme["surface"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme["axis"])
        ax.spines["bottom"].set_linewidth(1 * PX * 72)
        ax.tick_params(axis="both", length=0, labelsize=9, labelcolor=theme["muted"], pad=6)
        # Solid hairline gridlines, horizontal only, drawn behind the data.
        ax.grid(axis="y", color=theme["grid"], linewidth=1 * PX * 72, linestyle="-")
        ax.set_axisbelow(True)
    return fig, axes


def add_title(fig, theme: dict, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=13, fontweight="bold", color=theme["ink"])
    fig.text(0.012, 0.925, subtitle, ha="left", va="top", fontsize=9, color=theme["ink2"], linespacing=1.5)


def series_colors(theme: dict, count: int, ordered: bool) -> list[str]:
    """Colours for `count` series: a one-hue ramp if they are ordered, else categorical slots."""
    if ordered:
        ramp = theme["ordinal"]
        if count == 1:
            return [ramp[len(ramp) // 2]]
        # Evenly spaced steps of the validated ramp keep it monotone with wider gaps.
        return [ramp[round(i * (len(ramp) - 1) / (count - 1))] for i in range(count)]
    return theme["categorical"][:count]


def end_dot(ax, theme: dict, x, y, color: str) -> None:
    """Marker with a ring in the surface colour so it stays legible over lines."""
    ax.plot([x], [y], marker="o", markersize=8 * PX * 72, markerfacecolor=color,
            markeredgecolor=theme["surface"], markeredgewidth=2 * PX * 72, linestyle="none", zorder=5,
            clip_on=False)


def place_labels(candidates: list[tuple[float, str]], span: float, min_gap: float = 0.07) -> list[tuple[float, str]]:
    """Keep the labels that do not collide, in priority order.

    Labels that would sit within `min_gap` of the axis span of one already
    placed are dropped rather than nudged: a nudged label detaches from its
    line. The legend and the table still carry every value.
    """
    placed: list[tuple[float, str]] = []
    for y, text in candidates:
        if all(abs(y - other) >= min_gap * span for other, _ in placed):
            placed.append((y, text))
    return placed


def dollars(value: float, _pos=None) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def clock(seconds: float, _pos=None) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600:02d}:{(seconds // 60) % 60:02d}"


def round_time_step(span_seconds: float, max_ticks: int = 8) -> int:
    """Smallest round interval, in seconds, that gives at most `max_ticks` ticks."""
    for step in (1, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200):
        if span_seconds / step <= max_ticks:
            return step
    return 14400


def clock_span(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}-minute" if seconds >= 60 else f"{seconds}-second"


def describe(run: Run) -> str:
    s = run.summary
    parts = [s.get("symbol", "?"), f"latency {format_latency(run.latency_us)}"]
    if s.get("data_note"):
        parts.append(f"data: {s['data_note']}")
    return "  ·  ".join(parts)


# ------------------------------------------------------------------------- charts


def chart_pnl(run: Run, theme: dict, out: Path) -> None:
    """Net P&L over the session with its three sources, and the position below."""
    pnl = run.pnl
    t = pnl["ts_ns"] / 1e9
    series = [
        ("Net P&L", pnl["net_pnl"]),
        ("Spread capture", pnl["spread_capture"]),
        ("Inventory", pnl["inventory_pnl"]),
        ("Rebates less fees", -pnl["fees"]),
    ]
    colors = series_colors(theme, len(series), ordered=False)

    fig, (top, bottom) = new_figure(theme, 920, 560, rows=2, height_ratios=[3.2, 1])
    add_title(fig, theme, "Where the P&L came from",
              f"{describe(run)}  ·  net = spread capture + inventory + rebates less fees")

    for (name, values), color in zip(series, colors):
        top.plot(t, values, color=color, linewidth=2 * PX * 72, solid_capstyle="round", solid_joinstyle="round",
                 label=name, zorder=3)
        end_dot(top, theme, t.iloc[-1], values.iloc[-1], color)

    top.axhline(0, color=theme["axis"], linewidth=1 * PX * 72, zorder=2)
    top.yaxis.set_major_formatter(FuncFormatter(dollars))
    top.yaxis.set_major_locator(MaxNLocator(nbins=6))
    top.margins(x=0)

    # Direct labels at the line ends, net first; colliding ones are left to the legend.
    low, high = top.get_ylim()
    labels = place_labels([(values.iloc[-1], dollars(values.iloc[-1])) for _, values in series], high - low)
    for y, text in labels:
        top.annotate(text, xy=(t.iloc[-1], y), xytext=(8, 0), textcoords="offset points", va="center", ha="left",
                     fontsize=9, color=theme["ink"], annotation_clip=False)

    legend = top.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=4, frameon=False, fontsize=9,
                        handlelength=1.6, columnspacing=1.8, borderaxespad=0)
    for text in legend.get_texts():
        text.set_color(theme["ink2"])

    top.spines["bottom"].set_visible(False)  # the panels share one time axis, drawn under the lower one

    # Position: a different unit, so its own panel rather than a second axis.
    # A market maker's position flips thousands of times a day; plotted raw it
    # is a solid band. Average it over at most 500 round-length buckets so
    # drift is visible.
    span = float(t.iloc[-1] - t.iloc[0])
    bucket = next((b for b in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if span / b <= 500), 900)
    grouped = pnl["position"].groupby(((t - t.iloc[0]) // bucket).astype(int)).mean()
    bucket_t = t.iloc[0] + (grouped.index.to_numpy() + 0.5) * bucket
    averaged = len(grouped) < len(pnl)
    bottom.fill_between(bucket_t, grouped.to_numpy(), 0, color=theme["ink2"], alpha=0.10, linewidth=0)
    bottom.plot(bucket_t, grouped.to_numpy(), color=theme["ink2"], linewidth=1.5 * PX * 72, zorder=3)
    bottom.axhline(0, color=theme["axis"], linewidth=1 * PX * 72, zorder=2)
    bottom.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    label = f"Position, {clock_span(bucket)} average (shares)" if averaged else "Position (shares)"
    bottom.text(0.0, 1.06, label, transform=bottom.transAxes, ha="left", va="bottom", fontsize=9,
                color=theme["ink2"])
    bottom.xaxis.set_major_formatter(FuncFormatter(clock))
    bottom.xaxis.set_major_locator(MultipleLocator(round_time_step(span)))
    bottom.margins(x=0)

    fig.subplots_adjust(left=0.075, right=0.925, top=0.80, bottom=0.07, hspace=0.22)
    fig.savefig(out, dpi=SAVE_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


def markout_points(run: Run) -> tuple[list[str], list[float]]:
    """Edge per share, in cents, at the fill and at each markout horizon."""
    quality = run.summary["fill_quality"]
    names = ["at the fill"]
    values = [100.0 * quality["edge_at_fill_per_share"]]
    for m in quality["markouts"]:
        if m["shares"] > 0:
            names.append(f"+{m['horizon_s']:g} s")
            values.append(100.0 * m["per_share"])
    return names, values


def chart_markouts(runs: list[Run], theme: dict, out: Path, ordered: bool) -> None:
    """How much of the edge at the fill survives as the price moves afterwards."""
    shown = runs[:MAX_SERIES]
    colors = series_colors(theme, len(shown), ordered)
    fig, (ax,) = new_figure(theme, 760, 440)

    subtitle = "Maker fills, cents per share against the mid. A falling line is adverse selection."
    if len(shown) == 1:
        subtitle += "\n" + describe(shown[0])
    add_title(fig, theme, "What a fill is worth after the price has moved", subtitle)

    names: list[str] = []
    ends: list[tuple[float, str]] = []
    every: list[float] = [0.0]
    for run, color in zip(shown, colors):
        names, values = markout_points(run)
        every += values
        xs = list(range(len(values)))
        ax.plot(xs, values, color=color, linewidth=2 * PX * 72, solid_capstyle="round", label=run.label, zorder=3)
        for x, y in zip(xs, values):
            end_dot(ax, theme, x, y, color)
        ends.append((values[-1], f"{values[-1]:.2f}¢"))
        if len(shown) == 1:
            # One series: label where it starts as well as where it ends.
            ax.annotate(f"{values[0]:.2f}¢", xy=(0, values[0]), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=9, color=theme["ink"])

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.35, len(names) - 1 + 0.35)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.2f}¢"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    lowest, highest = min(every), max(every)
    pad = 0.15 * ((highest - lowest) or 1.0)
    if lowest >= 0:
        ax.set_ylim(0, highest + pad)  # the axis line is the zero baseline
    else:
        # Values on both sides of zero: draw the baseline where zero is and
        # drop the line at the bottom edge, which would read as a second one.
        ax.set_ylim(lowest - pad, highest + pad)
        ax.axhline(0, color=theme["axis"], linewidth=1 * PX * 72, zorder=2)
        ax.spines["bottom"].set_visible(False)

    low, high = ax.get_ylim()
    for y, text in place_labels(ends, high - low):
        ax.annotate(text, xy=(len(names) - 1, y), xytext=(10, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=9, color=theme["ink"], annotation_clip=False)

    if len(shown) > 1:
        legend = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.10), ncol=len(shown), frameon=False, fontsize=9,
                           handlelength=1.6, columnspacing=1.8, borderaxespad=0,
                           title="Latency" if ordered else None, title_fontsize=9, alignment="left")
        legend.get_title().set_color(theme["ink2"])
        for text in legend.get_texts():
            text.set_color(theme["ink2"])

    top = 0.74 if len(shown) > 1 else 0.78
    fig.subplots_adjust(left=0.09, right=0.90, top=top, bottom=0.09)
    fig.savefig(out, dpi=SAVE_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


def rounded_bar(ax, x: float, height: float, width: float, color: str, radius_px: float = 4.0) -> None:
    """A column with rounded corners at its data end and a square baseline."""
    fig = ax.get_figure()
    box = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    px_x = (x1 - x0) / (box.width * fig.get_figwidth() / PX)    # data units per logical pixel
    px_y = (y1 - y0) / (box.height * fig.get_figheight() / PX)
    rx = min(radius_px * px_x, width / 2)
    ry = min(radius_px * px_y, abs(height))
    left, right = x - width / 2, x + width / 2
    tip = height
    shoulder = height - ry if height >= 0 else height + ry
    verts = [(left, 0), (left, shoulder), (left, tip), (left + rx, tip), (right - rx, tip), (right, tip),
             (right, shoulder), (right, 0), (left, 0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3,
             MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def chart_comparison(runs: list[Run], theme: dict, out: Path, ordered: bool) -> None:
    """Net P&L of each run: one series, so one colour, values on the caps."""
    values = [r.summary["pnl"]["net"] for r in runs]
    width_px = max(520, 150 + 110 * len(runs))
    fig, (ax,) = new_figure(theme, width_px, 420)
    title = "Net P&L by latency" if ordered else "Net P&L by run"
    subtitle = f"{runs[0].summary.get('symbol', '?')}  ·  same strategy and data" if ordered else "Same data"
    if runs[0].summary.get("data_note"):
        subtitle += f"  ·  data: {runs[0].summary['data_note']}"
    add_title(fig, theme, title, subtitle)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.82, bottom=0.12)

    low, high = min(values + [0.0]), max(values + [0.0])
    span = (high - low) or 1.0
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_ylim(low - (0.12 * span if low < 0 else 0), high + (0.14 * span if high > 0 else 0))
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    # Columns are capped at 24 logical pixels wide; the rest of each slot is air.
    box = ax.get_position()
    slot_px = box.width * fig.get_figwidth() / PX / len(runs)
    bar_width = min(24.0 / slot_px, 0.6)
    color = theme["categorical"][0]
    for i, value in enumerate(values):
        rounded_bar(ax, i, value, bar_width, color)
        offset = 6 if value >= 0 else -6
        ax.annotate(dollars(value), xy=(i, value), xytext=(0, offset), textcoords="offset points", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=9, color=theme["ink"])

    ax.axhline(0, color=theme["axis"], linewidth=1 * PX * 72, zorder=4)
    if low < 0:
        ax.spines["bottom"].set_visible(False)  # the zero baseline is the only axis line
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r.label for r in runs])
    if ordered:
        ax.set_xlabel("Order and cancel latency", fontsize=9, color=theme["muted"], labelpad=8)

    fig.savefig(out, dpi=SAVE_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------------- report


def money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def cents(value_dollars: float) -> str:
    return f"{100.0 * value_dollars:.3f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_markdown(runs: list[Run], out: Path, ordered: bool, charts: list[str]) -> None:
    first = runs[0].summary
    key = "Latency" if ordered else "Run"
    lines = [f"# Backtest report: {first.get('symbol', '?')}", ""]
    if first.get("data_note"):
        lines += [f"**Data: {first['data_note']}.**", ""]
    lines += [f"Strategy: `{first['strategy']}`" if ordered or len(runs) == 1 else "Strategies: see the last table.", ""]
    lines += [f"Session: {first['config']['trading_start'][:8]} to {first['config']['trading_end'][:8]}, "
              f"maker fee {first['config']['maker_fee_per_share']:+.4f} and taker fee "
              f"{first['config']['taker_fee_per_share']:+.4f} dollars per share (negative is a rebate).", ""]

    lines += ["## P&L", "", "Net = spread capture + inventory + rebates less fees.", ""]
    lines += [table(
        [key, "Net", "Spread capture", "Inventory", "Rebates less fees", "Max drawdown"],
        [[r.label, money(r.summary["pnl"]["net"]), money(r.summary["pnl"]["spread_capture"]),
          money(r.summary["pnl"]["inventory"]), money(-r.summary["pnl"]["fees"]),
          money(r.summary["risk"]["max_drawdown"])] for r in runs]), ""]

    horizons = [f"+{m['horizon_s']:g} s" for m in first["fill_quality"]["markouts"]]
    lines += ["## Fill quality", "",
              "Maker fills, cents per share, measured against the mid price at the fill and after each horizon. "
              "The drop from the first column to the later ones is adverse selection.", ""]
    lines += [table(
        [key, "At the fill"] + horizons + ["Shares ahead on joining", "Seconds to fill"],
        [[r.label, cents(r.summary["fill_quality"]["edge_at_fill_per_share"])]
         + [cents(m["per_share"]) if m["shares"] > 0 else "n/a" for m in r.summary["fill_quality"]["markouts"]]
         + [f"{r.summary['fill_quality']['avg_queue_ahead_at_join']:,.0f}",
            f"{r.summary['fill_quality']['avg_queue_time_s']:.2f}"] for r in runs]), ""]

    lines += ["## Activity", ""]
    lines += [table(
        [key, "Orders sent", "Rested", "Traded", "Fill ratio", "Rejected (would cross)", "Late cancels",
         "Maker shares", "Taker shares", "Position range"],
        [[r.label, f"{a['orders_submitted']:,}", f"{a['orders_rested']:,}", f"{a['orders_filled']:,}",
          f"{100 * a['fill_ratio']:.1f}%", f"{a['rejected_would_cross']:,}", f"{a['late_cancels']:,}",
          f"{a['maker_shares']:,}", f"{a['taker_shares']:,}", f"{a['min_position']} to {a['max_position']}"]
         for r in runs for a in [r.summary["activity"]]]), ""]

    if not ordered and len(runs) > 1:
        lines += ["## Runs", "", table(["Run", "Strategy", "Latency"],
                                       [[r.label, f"`{r.summary['strategy']}`", format_latency(r.latency_us)]
                                        for r in runs]), ""]

    lines += ["## Charts", ""] + [f"![{name}]({name})" for name in charts] + [""]
    out.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Charts and a Markdown report from backtest output.")
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, or parents of run directories")
    parser.add_argument("--out", type=Path, help="output directory (default: <first argument>/report)")
    parser.add_argument("--theme", choices=sorted(THEMES), default="light")
    parser.add_argument("--labels", help="comma-separated names for the runs, in order")
    parser.add_argument("--focus", type=int, default=0, help="index of the run shown in pnl.png (default 0)")
    args = parser.parse_args()

    runs = discover(args.runs)
    ordered = is_latency_sweep(runs)
    if ordered:
        runs.sort(key=lambda r: r.latency_us)
        for r in runs:
            r.label = format_latency(r.latency_us)
    if args.labels:
        names = args.labels.split(",")
        if len(names) != len(runs):
            sys.exit(f"error: --labels names {len(names)} runs but {len(runs)} were found")
        for r, name in zip(runs, names):
            r.label = name.strip()
    if not 0 <= args.focus < len(runs):
        sys.exit(f"error: --focus must be between 0 and {len(runs) - 1}")

    out = args.out or (args.runs[0] / "report")
    out.mkdir(parents=True, exist_ok=True)
    theme = THEMES[args.theme]
    plt.rcParams["font.family"] = "sans-serif"

    charts = ["pnl.png", "markouts.png"]
    chart_pnl(runs[args.focus], theme, out / "pnl.png")
    chart_markouts(runs, theme, out / "markouts.png", ordered)
    if len(runs) > 1:
        chart_comparison(runs, theme, out / "comparison.png", ordered)
        charts.append("comparison.png")
    write_markdown(runs, out / "report.md", ordered, charts)

    print(f"wrote {out}/report.md and {', '.join(charts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
