#!/usr/bin/env python3
"""Batch runs for the strategy research described in docs/strategy_research.md.

    research.py split DAY...                      extract the universe from a day's file
    research.py run NAME --days DAY... -- OPTIONS  backtest every stock on those days
    research.py table NAME... --days DAY...        P&L tables for earlier runs
    research.py sweep PREFIX --grid K=A,B.. -- OPTIONS   every combination of some options
    research.py fills NAME --days DAY...           what the book looked like before each fill
    research.py leadlag NAME --days DAY...         do SPY/QQQ moves before a fill mark the bad ones?
    research.py taker --days DAY...                is taking the last shares of a level worth the fee?

OPTIONS after "--" are passed to the backtest tool unchanged. Results go to
$HFTSIM_DATA_DIR/research/NAME/DAY/SYMBOL/, outside the source tree.

The stocks and the roles of the days were fixed before the work started. The
test days cannot be run by accident: they need --final.
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

# Chosen by scripts/pick_universe.sh from 30 December 2019 alone.
UNIVERSE = "AMD MU INTC CSCO XOM SBUX BAC WFC CMCSA GOLD AAL HAL".split()
DEV_DAYS = ["12302019", "10302019", "08302019"]
TEST_DAYS = ["07302019", "01302019"]

DATA = Path(os.environ.get("HFTSIM_DATA_DIR", "/data"))
BIN = Path(os.environ.get("HFTSIM_BUILD_ROOT", "/build")) / "release"
OUT = DATA / "research"
REBATE_HORIZONS = ("1s", "10s", "60s")


def split_dir(day):
    return DATA / "split" / day


def split(day):
    """Write one small ITCH file per stock of the universe for this day."""
    target = split_dir(day)
    if all((target / f"{s}.itch").exists() for s in UNIVERSE):
        return
    plain = DATA / f"{day}.NASDAQ_ITCH50"
    packed = DATA / f"{day}.NASDAQ_ITCH50.gz"
    tool = [str(BIN / "itch_split"), "-", "--symbols", ",".join(UNIVERSE), "--out", str(target)]
    if plain.exists():
        tool[1] = str(plain)
        subprocess.run(tool, check=True, stdout=subprocess.DEVNULL)
    elif packed.exists():
        gz = subprocess.Popen(["gzip", "-dc", str(packed)], stdout=subprocess.PIPE)
        subprocess.run(tool, check=True, stdin=gz.stdout, stdout=subprocess.DEVNULL)
        if gz.wait() != 0:
            raise SystemExit(f"gzip failed on {packed}")
    else:
        raise SystemExit(f"no data for {day} in {DATA}")
    print(f"split {day} -> {target}")


def run_one(name, day, symbol, options):
    out = OUT / name / day / symbol
    cmd = [str(BIN / "backtest"), str(split_dir(day) / f"{symbol}.itch"), "--symbol", symbol, "--out", str(out)]
    r = subprocess.run(cmd + list(options), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"backtest failed for {symbol} on {day}:\n{r.stderr}")


def run(name, days, options):
    for day in days:
        split(day)
    jobs = [(name, day, symbol, options) for day in days for symbol in UNIVERSE]
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(lambda job: run_one(*job), jobs))


def load(name, days):
    rows = []
    for day in days:
        for symbol in UNIVERSE:
            path = OUT / name / day / symbol / "summary.json"
            with open(path) as f:
                s = json.load(f)
            rows.append(dict(day=day, symbol=symbol, net=s["pnl"]["net"], spread=s["pnl"]["spread_capture"],
                             inventory=s["pnl"]["inventory"], rebates=-s["pnl"]["fees"],
                             shares=s["activity"]["maker_shares"] + s["activity"]["taker_shares"],
                             out_of_order=s["activity"]["fills_out_of_queue_order"]))
    return rows


def cents_per_share(net, shares):
    return 100.0 * net / shares if shares else 0.0


def table(name, days, detail=True):
    rows = load(name, days)
    print(f"\n{name}")
    header = f"  {'day':<9}{'stock':<7}{'net $':>10}{'spread':>10}{'inventory':>11}{'rebates':>9}{'shares':>10}{'c/share':>9}"
    if detail:
        print(header)
        for r in rows:
            print(f"  {r['day']:<9}{r['symbol']:<7}{r['net']:>10.0f}{r['spread']:>10.0f}{r['inventory']:>11.0f}"
                  f"{r['rebates']:>9.0f}{r['shares']:>10}{cents_per_share(r['net'], r['shares']):>9.2f}")
    print(f"  {'day':<9}{'':<7}{'net $':>10}{'spread':>10}{'inventory':>11}{'rebates':>9}{'shares':>10}{'c/share':>9}"
          f"{'stocks up':>11}")
    for day in days + ["all"]:
        sel = [r for r in rows if day == "all" or r["day"] == day]
        tot = {k: sum(r[k] for r in sel) for k in ("net", "spread", "inventory", "rebates", "shares")}
        up = sum(1 for r in sel if r["net"] > 0)
        print(f"  {day:<9}{'total':<7}{tot['net']:>10.0f}{tot['spread']:>10.0f}{tot['inventory']:>11.0f}"
              f"{tot['rebates']:>9.0f}{tot['shares']:>10}{cents_per_share(tot['net'], tot['shares']):>9.2f}"
              f"{up:>7} of {len(sel)}")
    bad = sum(r["out_of_order"] for r in rows)
    if bad:
        print(f"  WARNING: {bad} fills out of queue order")
    return rows


def fills(name, days):
    import pandas as pd

    frames = []
    for day in days:
        for symbol in UNIVERSE:
            f = pd.read_csv(OUT / name / day / symbol / "fills.csv")
            f["day"], f["symbol"] = day, symbol
            frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    f = f[(f["liquidity"] == "M") & f["mid_after_60s"].notna()].copy()
    rebate = -(f["fee"] / f["qty"])
    sign = f["side"].map({"B": 1.0, "S": -1.0})
    f["at_fill"] = 100 * (sign * (f["mid"] - f["price"]) + rebate)
    for h in REBATE_HORIZONS:
        f[h] = 100 * (sign * (f[f"mid_after_{h}"] - f["price"]) + rebate)

    buy = f["side"] == "B"
    own = f["bid_qty_before"].where(buy, f["ask_qty_before"])
    opp = f["ask_qty_before"].where(buy, f["bid_qty_before"])
    touch = f["bid_before"].where(buy, f["ask_before"])
    f["imbalance"] = own / (own + opp)  # share of the touch that is on our side
    f["at_touch"] = (f["price"] - touch).abs() < 1e-9
    f["spread_ticks"] = ((f["ask_before"] - f["bid_before"]) * 100).round()
    f["ahead"] = f["queue_ahead_before"]
    f["behind"] = f["queue_behind_before"]
    f["rel_behind"] = f["behind"] / (f["ahead"] + f["behind"]).clip(lower=1)

    def show(title, key, bins=None, labels=None):
        g = f.copy()
        g["bucket"] = pd.cut(g[key], bins=bins, labels=labels, include_lowest=True) if bins is not None else g[key]
        print(f"\n  {title}")
        print(f"    {'':<22}{'share of fills':>15}{'at fill':>9}{'1 s':>8}{'10 s':>8}{'60 s':>8}")
        total = g["qty"].sum()
        for bucket, part in g.groupby("bucket", observed=True):
            q = part["qty"].sum()
            cells = [(part[c] * part["qty"]).sum() / q for c in ("at_fill",) + REBATE_HORIZONS]
            print(f"    {str(bucket):<22}{100 * q / total:>14.1f}%" + "".join(f"{c:>+8.2f}" for c in cells))

    print(f"\n{name}: {len(f)} maker fills, {int(f['qty'].sum())} shares, days {' '.join(days)}")
    print("  value of a filled share in cents, rebate included, against the mid later on")
    show("all", "liquidity")
    show("was our price the best on its side before the fill?", "at_touch")
    show("spread before the fill, in ticks", "spread_ticks", [0, 1, 2, 100], ["1", "2", "3 or more"])
    show("share of the touch on our side (1 = all the size is with us)", "imbalance",
         [0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0])
    show("shares ahead of us before the fill", "ahead", [-1, 0, 200, 500, 1000, 2000, 1e9],
         ["0", "1-200", "201-500", "501-1000", "1001-2000", "over 2000"])
    show("shares behind us before the fill", "behind", [-1, 0, 200, 500, 1000, 2000, 1e9],
         ["0", "1-200", "201-500", "501-1000", "1001-2000", "over 2000"])
    show("share of our level that was behind us", "rel_behind", [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])

    # Two things at once, for fills where we were part of the best level.
    t = f[f["at_touch"]].copy()
    t["behind_b"] = pd.cut(t["behind"], [-1, 200, 500, 1000, 1e9], labels=["<=200", "201-500", "501-1000", ">1000"])
    t["imb_b"] = pd.cut(t["imbalance"], [0, 0.35, 0.65, 1.0], labels=["thin side", "balanced", "thick side"],
                        include_lowest=True)
    t["front"] = (t["ahead"] == 0).map({True: "front of queue", False: "not at front"})

    def grid(title, rows, value="10s"):
        print(f"\n  {title}: value after {value}, with the share of all fills in brackets")
        total = f["qty"].sum()
        cols = list(t["behind_b"].cat.categories)
        print(f"    {'shares behind us ->':<22}" + "".join(f"{c:>16}" for c in cols))
        for r, part in t.groupby(rows, observed=True):
            line = f"    {str(r):<22}"
            for c in cols:
                cell = part[part["behind_b"] == c]
                q = cell["qty"].sum()
                line += f"{(cell[value] * cell['qty']).sum() / q:>+8.2f} ({100 * q / total:4.1f}%)" if q else f"{'-':>16}"
            print(line)

    grid("our side of the book against shares behind us", "imb_b")
    grid("our place in the queue against shares behind us", "front")
    grid("our place in the queue against shares behind us", "front", value="60s")

    print("\n  by stock")
    print(f"    {'':<8}{'price':>8}{'touch size':>12}{'at fill':>9}{'1 s':>8}{'10 s':>8}{'60 s':>8}{'shares':>10}")
    for symbol, part in f.groupby("symbol"):
        q = part["qty"].sum()
        cells = [(part[c] * part["qty"]).sum() / q for c in ("at_fill",) + REBATE_HORIZONS]
        size = ((part["bid_qty_before"] + part["ask_qty_before"]) / 2).median()
        print(f"    {symbol:<8}{part['price'].median():>8.2f}{size:>12.0f}" + "".join(f"{c:>+8.2f}" for c in cells)
              + f"{int(q):>10}")
    return f


ETFS = ["SPY", "QQQ"]
WINDOWS = {"1ms": 10**6, "10ms": 10**7, "100ms": 10**8, "1s": 10**9}


def bbo_dir(day):
    return OUT / "bbo" / day


def bbo(day, symbols):
    """Top-of-book history (every change of the best bid/offer) for each symbol."""
    missing = [s for s in symbols if not (split_dir(day) / f"{s}.itch").exists()]
    if missing:
        plain = DATA / f"{day}.NASDAQ_ITCH50"
        if not plain.exists():
            raise SystemExit(f"{missing} are not split for {day} and the unpacked day file is not there")
        subprocess.run([str(BIN / "itch_split"), str(plain), "--symbols", ",".join(missing), "--out",
                        str(split_dir(day))], check=True, stdout=subprocess.DEVNULL)
    bbo_dir(day).mkdir(parents=True, exist_ok=True)
    jobs = [s for s in symbols if not (bbo_dir(day) / f"{s}.csv").exists()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(lambda s: subprocess.run(
            [str(BIN / "book_replay"), str(split_dir(day) / f"{s}.itch"), "--symbol", s, "--bbo-out",
             str(bbo_dir(day) / f"{s}.csv")], check=True, stdout=subprocess.DEVNULL), jobs))


def load_bbo(day, symbol):
    import pandas as pd

    b = pd.read_csv(bbo_dir(day) / f"{symbol}.csv", usecols=["ts_ns", "bid", "bid_qty", "ask", "ask_qty"])
    return b[(b.bid > 0) & (b.ask > b.bid)]


def asof(ts, values, when):
    """values[i] for the last ts[i] <= when (NaN before the first)."""
    import numpy as np

    idx = np.searchsorted(ts, when, side="right") - 1
    return np.where(idx >= 0, values[np.clip(idx, 0, None)], np.nan)


def leadlag(name, days, latency_ns):
    """Do moves in SPY, QQQ or the stock itself just BEFORE a fill mark the bad fills?

    Everything is measured `latency_ns` before the fill: what could still
    have been acted on.
    """
    import numpy as np
    import pandas as pd

    frames = []
    for day in days:
        bbo(day, UNIVERSE + ETFS)
        etf = {}
        for e in ETFS:
            b = load_bbo(day, e)
            etf[e] = (b.ts_ns.values, ((b.bid + b.ask) / 2).values)
        for symbol in UNIVERSE:
            f = pd.read_csv(OUT / name / day / symbol / "fills.csv")
            f = f[(f.liquidity == "M") & f.mid_after_60s.notna()].copy()
            sign = f.side.map({"B": 1.0, "S": -1.0}).values
            rebate = -(f.fee / f.qty).values
            for h in REBATE_HORIZONS:
                f[h] = 100 * (sign * (f[f"mid_after_{h}"].values - f.price.values) + rebate)
            t0 = f.ts_ns.values - latency_ns
            own = load_bbo(day, symbol)
            series = dict(etf, own=(own.ts_ns.values, ((own.bid + own.ask) / 2).values))
            for source, (ts, mid) in series.items():
                for w, ns in WINDOWS.items():
                    f[f"{source} over {w}"] = 100 * sign * (asof(ts, mid, t0) - asof(ts, mid, t0 - ns))
            frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    total = f.qty.sum()
    print(f"\n{name}, days {' '.join(days)}: {len(f)} maker fills; price moves measured up to "
          f"{latency_ns / 1000:.0f} us before each fill")
    print("  value of a filled share in cents, rebate included. 'against us' = the price moved towards our order")
    labels = ["against us, 1c or more", "against us, half a cent", "no move", "with us, half a cent",
              "with us, 1c or more"]
    for w in WINDOWS:
        for source in ETFS + ["own"]:
            v = f[f"{source} over {w}"]
            bucket = np.select([v <= -0.75, v < 0, v == 0, v < 0.75], labels[:4], labels[4])
            print(f"\n  {source} over the last {w}{'':<10}{'share of fills':>15}{'1 s':>8}{'10 s':>8}{'60 s':>8}")
            for label in labels:
                part = f[bucket == label]
                q = part.qty.sum()
                if q:
                    cells = [(part[h] * part.qty).sum() / q for h in REBATE_HORIZONS]
                    print(f"    {label:<26}{100 * q / total:>14.1f}%" + "".join(f"{c:>+8.2f}" for c in cells))


def taker(days, latency_ns, fee_cents=0.30):
    """Is it worth TAKING the last shares of a level that is about to be used up?

    Signal: the spread is one tick and one side of the touch is much smaller
    than the other. Action: trade 100 shares against the small side with an
    order that arrives `latency_ns` later and executes only if that price is
    still the best with at least 100 shares. One trade per episode: the signal
    has to switch off before it can fire again. Value: the mid later on, less
    the price paid and the take fee.
    """
    import numpy as np

    horizons = {"1s": 10**9, "10s": 10**10, "60s": 6 * 10**10}
    start, end = (9 * 3600 + 35 * 60) * 10**9, (15 * 3600 + 55 * 60) * 10**9
    data = []
    for day in days:
        bbo(day, UNIVERSE)
        for symbol in UNIVERSE:
            b = load_bbo(day, symbol)
            data.append((b.ts_ns.values, np.round(b.bid.values * 100).astype(np.int64),
                         np.round(b.ask.values * 100).astype(np.int64), b.bid_qty.values, b.ask_qty.values))
    print(f"\ntaking the small side: days {' '.join(days)}, order arrives {latency_ns / 1000:.0f} us after the signal, "
          f"fee {fee_cents}c per share")
    print(f"  {'small side at most':<22}{'signals':>9}{'filled':>9}{'1 s':>9}{'10 s':>9}{'60 s':>9}   (cents per share after the fee)")
    for ratio in (0.20, 0.10, 0.05, 0.02):
        n, sums = 0, dict.fromkeys(horizons, 0.0)
        signals = 0
        for ts, bid, ask, bid_qty, ask_qty in data:
            mid = (bid + ask) / 2.0
            usable = ((ask - bid) == 1) & (ts >= start) & (ts <= end)
            for side in (+1, -1):  # +1 buys from a thin offer, -1 sells to a thin bid
                small, big = (ask_qty, bid_qty) if side > 0 else (bid_qty, ask_qty)
                price = ask if side > 0 else bid
                cond = usable & (small >= 100) & (small <= ratio * big)
                fire = np.flatnonzero(cond & ~np.concatenate(([False], cond[:-1])))
                signals += len(fire)
                at = np.searchsorted(ts, ts[fire] + latency_ns, side="right") - 1
                ok = (price[at] == price[fire]) & (small[at] >= 100)
                fire, at = fire[ok], at[ok]
                n += len(fire)
                for h, ns in horizons.items():
                    later = np.searchsorted(ts, ts[at] + ns, side="right") - 1
                    sums[h] += (side * (mid[later] - price[fire]) - fee_cents).sum()
        print(f"  {f'{ratio:.0%} of the other side':<22}{signals:>9}{n:>9}"
              + "".join(f"{sums[h] / n:>+9.2f}" for h in horizons))


def sweep(prefix, days, base_options, grid):
    """Run every combination of the grid and print one line each, best first."""
    import itertools

    keys = list(grid)
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        options = list(base_options)
        for k, v in zip(keys, values):
            options += [f"--{k}", v]
        name = prefix + "/" + "_".join(f"{k}={v}" for k, v in zip(keys, values))
        run(name, days, options)
        rows = load(name, days)
        net = sum(r["net"] for r in rows)
        shares = sum(r["shares"] for r in rows)
        by_day = [sum(r["net"] for r in rows if r["day"] == d) for d in days]
        up = sum(1 for r in rows if r["net"] > 0)
        results.append((net, shares, by_day, up, len(rows), dict(zip(keys, values))))
    results.sort(key=lambda r: -r[0])
    print()
    print(f"{prefix}: {len(results)} settings on days {' '.join(days)}, best first")
    print("  " + "".join(f"{k:>12}" for k in keys) + f"{'net $':>10}{'shares':>10}{'c/share':>9}{'up':>9}   by day")
    for net, shares, by_day, up, n, setting in results:
        print("  " + "".join(f"{setting[k]:>12}" for k in keys)
              + f"{net:>10.0f}{shares:>10}{cents_per_share(net, shares):>9.2f}{up:>5}/{n:<3}   "
              + " ".join(f"{d:>7.0f}" for d in by_day))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split")
    s.add_argument("days", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--days", nargs="+", default=DEV_DAYS)
    r.add_argument("--final", action="store_true", help="allow the test days")
    r.add_argument("--quiet", action="store_true", help="totals only")
    t = sub.add_parser("table")
    t.add_argument("names", nargs="+")
    t.add_argument("--days", nargs="+", default=DEV_DAYS)
    t.add_argument("--quiet", action="store_true")
    w = sub.add_parser("sweep")
    w.add_argument("prefix")
    w.add_argument("--days", nargs="+", default=DEV_DAYS)
    w.add_argument("--grid", nargs="+", required=True, help="option=v1,v2,... for each swept backtest option")
    f = sub.add_parser("fills")
    f.add_argument("name")
    f.add_argument("--days", nargs="+", default=DEV_DAYS)
    for study in ("leadlag", "taker"):
        x = sub.add_parser(study)
        if study == "leadlag":
            x.add_argument("name")
        x.add_argument("--days", nargs="+", default=DEV_DAYS)
        x.add_argument("--latency-us", type=int, default=50)
    # Everything after "--" belongs to the backtest tool.
    argv = sys.argv[1:]
    options = []
    if "--" in argv:
        cut = argv.index("--")
        argv, options = argv[:cut], argv[cut + 1:]
    args = p.parse_args(argv)

    days = getattr(args, "days", [])
    if any(d in TEST_DAYS for d in days) and not getattr(args, "final", False) and args.command != "table":
        raise SystemExit("the test days are run once, with everything frozen: pass --final to 'run'")

    if args.command == "split":
        for day in args.days:
            split(day)
    elif args.command == "run":
        run(args.name, args.days, options)
        table(args.name, args.days, detail=not args.quiet)
    elif args.command == "table":
        for name in args.names:
            table(name, args.days, detail=not args.quiet)
    elif args.command == "sweep":
        grid = {}
        for item in args.grid:
            key, values = item.split("=", 1)
            grid[key] = values.split(",")
        sweep(args.prefix, args.days, options, grid)
    elif args.command == "fills":
        fills(args.name, args.days)
    elif args.command == "leadlag":
        leadlag(args.name, args.days, args.latency_us * 1000)
    elif args.command == "taker":
        taker(args.days, args.latency_us * 1000)


if __name__ == "__main__":
    sys.exit(main())
