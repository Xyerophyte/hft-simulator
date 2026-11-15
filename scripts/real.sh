#!/usr/bin/env bash
# Run the whole analysis on one day of real ITCH data.
#
#   scripts/real.sh /data/12302019.NASDAQ_ITCH50 INTC CSCO MSFT
#
# For the file: message statistics and a rebuild of every order book.
# For each symbol: top-of-book statistics, a latency sweep of the skewed
# strategy, the baseline strategy for comparison, and reports with charts.
#
# Output goes to results/<file name>/. The file may be the unpacked feed or
# the .gz as downloaded (slower: it is decompressed again on every pass).
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: scripts/real.sh FILE SYMBOL [SYMBOL...]" >&2
  exit 2
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(dirname "$here")"
bin="${HFTSIM_BUILD_ROOT:-/build}/release"
file="$1"
shift
day="$(basename "$file" .gz)"
out="$src/results/$day"
note="Nasdaq TotalView-ITCH, $day"
latencies="${HFTSIM_LATENCIES_US:-0,50,500,5000,50000}"
reference_latency="${HFTSIM_REFERENCE_LATENCY_US:-50}"

"$here/build.sh" release >/dev/null
mkdir -p "$out"

# Run a tool with the feed as its first argument, decompressing if needed.
feed() {
  local tool="$1"
  shift
  if [[ "$file" == *.gz ]]; then
    gzip -dc "$file" | "$bin/$tool" - "$@"
  else
    "$bin/$tool" "$file" "$@"
  fi
}

echo "== $day: every message, every book"
feed itch_stats --books --top 25 | tee "$out/itch_stats.txt"

for symbol in "$@"; do
  dir="$out/$symbol"
  mkdir -p "$dir"

  echo
  echo "== $symbol: order book"
  feed book_replay --symbol "$symbol" --depth-at 12:00:00 --levels 5 | tee "$dir/book.txt"

  echo
  echo "== $symbol: skewed strategy, latency sweep"
  feed backtest --symbol "$symbol" --out "$dir/sweep" --latency-us "$latencies" --data-note "$note" | tail -8

  echo
  echo "== $symbol: baseline strategy at $reference_latency us"
  feed backtest --symbol "$symbol" --out "$dir/baseline" --strategy baseline --latency-us "$reference_latency" \
      --data-note "$note" | tail -16

  python3 "$src/python/report.py" "$dir/sweep"
  python3 "$src/python/report.py" "$dir/baseline" "$dir/sweep/latency_${reference_latency}us" \
      --labels "Baseline,Skewed" --out "$dir/compare"
done
