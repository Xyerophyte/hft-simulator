#!/usr/bin/env bash
# End-to-end run on SYNTHETIC data: generate a feed, inspect it, backtest both
# strategies across several latencies, and write charts and reports.
#
# This checks that every part of the pipeline works. It says nothing about
# whether the strategy would make money: the feed is random order flow.
#
#   scripts/demo.sh            results go to results/synthetic/
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(dirname "$here")"
root="${HFTSIM_BUILD_ROOT:-/build}"
bin="$root/release"
data="${HFTSIM_DATA_DIR:-/data}"
out="$src/results/synthetic"
feed="$data/synthetic.itch"
note="synthetic random order flow"

"$here/build.sh" release >/dev/null
mkdir -p "$data"
rm -rf "$out"

echo "== generate"
"$bin/itch_gen" --out "$feed" --messages 3000000 --symbols 4 --seed 7

echo
echo "== parse and rebuild every book"
"$bin/itch_stats" "$feed" --books

echo
echo "== one security's book"
"$bin/book_replay" "$feed" --symbol SYN001 --depth-at 12:00:00 --levels 5

echo
echo "== backtest: skewed strategy, latency sweep"
"$bin/backtest" "$feed" --symbol SYN001 --out "$out/sweep" --latency-us 0,1000,20000,200000 \
    --data-note "$note" | tail -6

echo
echo "== backtest: baseline against skewed at 1 ms"
"$bin/backtest" "$feed" --symbol SYN001 --out "$out/baseline" --strategy baseline --latency-us 1000 \
    --data-note "$note" >/dev/null
"$bin/backtest" "$feed" --symbol SYN001 --out "$out/skewed" --strategy skewed --latency-us 1000 \
    --data-note "$note" >/dev/null

echo
echo "== reports"
python3 "$src/python/report.py" "$out/sweep"
python3 "$src/python/report.py" "$out/baseline" "$out/skewed" --labels "Baseline,Skewed" --out "$out/compare"
