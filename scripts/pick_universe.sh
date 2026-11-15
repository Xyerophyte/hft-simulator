#!/usr/bin/env bash
# Choose the stocks for the strategy research from ONE day's file, by the rule
# in docs/strategy_research.md:
#
#   among the TOP most active securities, keep those that are not
#   exchange-traded products, trade above $5, and spent at least MIN_PCT of
#   quoted time at a one-cent spread; print the KEEP most active of those.
#
# "Not an exchange-traded product" is read from the stock directory: the ETP
# flag must not be Y, and the issue classification must not be Q, which is how
# the feed lists exchange-traded notes such as VXX that the flag misses. The
# price is the best bid at noon; the closing cross would not do, because
# stocks listed on other exchanges have none on Nasdaq.
#
#   scripts/pick_universe.sh /data/12302019.NASDAQ_ITCH50
#
# As a side effect the candidates are split into one small file each under
# $HFTSIM_DATA_DIR/split/DAY/, which later steps reuse.
set -euo pipefail

file="${1:?usage: pick_universe.sh FILE}"
top="${TOP:-80}"
keep="${KEEP:-12}"
min_pct="${MIN_PCT:-90}"
min_price="${MIN_PRICE:-5}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin="${HFTSIM_BUILD_ROOT:-/build}/release"
data="${HFTSIM_DATA_DIR:-/data}"
day="$(basename "$file")"
day="${day%%.*}"
split="$data/split/$day"

"$here/build.sh" release >/dev/null

# Run a tool on the day's file, through gzip if it is compressed.
on_file() {
  local tool="$1"; shift
  case "$file" in
    *.gz) gzip -dc "$file" | "$bin/$tool" - "$@" ;;
    *) "$bin/$tool" "$file" "$@" ;;
  esac
}

# Most active securities that are not exchange-traded products, in order.
candidates="$(on_file itch_stats --top "$top" |
  awk '/^most active securities/ {on = 1; getline; next}
       on && NF >= 6 && $5 != "Y" && substr($6, 1, 1) != "Q" {print $1}')"
list="$(echo "$candidates" | paste -sd, -)"
on_file itch_split --symbols "$list" --out "$split" >/dev/null

printf '%-8s %10s %12s  %s\n' symbol noon_bid one_cent_pct verdict
chosen=()
for symbol in $candidates; do
  stats="$("$bin/book_replay" "$split/$symbol.itch" --symbol "$symbol" --depth-at 12:00:00 --levels 1)"
  price="$(echo "$stats" | awk '/bid size/ {getline; print $2; exit}')"
  pct="$(echo "$stats" | awk -F'[(%]' '/^time-weighted spread/ {print $2}')"
  verdict="$(awk -v c="${price:-0}" -v p="${pct:-0}" -v mc="$min_price" -v mp="$min_pct" \
    'BEGIN {print (c > mc && p >= mp) ? "keep" : "drop"}')"
  if [ "$verdict" = keep ] && [ "${#chosen[@]}" -lt "$keep" ]; then
    chosen+=("$symbol")
    verdict="CHOSEN"
  fi
  printf '%-8s %10s %12s  %s\n' "$symbol" "${price:--}" "${pct:--}" "$verdict"
done

echo
echo "universe: ${chosen[*]}"
