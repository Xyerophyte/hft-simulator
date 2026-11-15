#!/usr/bin/env bash
# Compare prefetch settings on real data without being fooled by a noisy
# machine.
#
#   scripts/sweep_prefetch.sh /data/12302019.NASDAQ_ITCH50
#
# A laptop's speed drifts by 10 to 20 percent over a few minutes as it heats
# up and changes frequency, which is more than the differences being
# measured. So the settings are run round-robin, several rounds, and the best
# time of each setting is reported: every setting gets a turn in every phase
# of the drift, and the minimum is the run least disturbed by it.
set -euo pipefail

file="${1:?usage: scripts/sweep_prefetch.sh FILE}"
bin="${HFTSIM_BUILD_ROOT:-/build}/release/bench/bench_replay"
rounds="${HFTSIM_SWEEP_ROUNDS:-4}"
bytes="${HFTSIM_SWEEP_BYTES:-2147483648}"
core="${HFTSIM_SWEEP_CORE:-2}"

settings=(
  "--far 0 --near 0"
  "--far 16 --near 0"
  "--far 4 --near 1"
  "--far 8 --near 2"
  "--far 12 --near 4"
  "--far 16 --near 4"
  "--far 16 --near 8"
  "--far 24 --near 6"
  "--far 32 --near 8"
  "--far 64 --near 16"
)

declare -A best
for ((round = 1; round <= rounds; round++)); do
  for setting in "${settings[@]}"; do
    # shellcheck disable=SC2086
    ns="$(taskset -c "$core" "$bin" --input "$file" --max-bytes "$bytes" --repeat 1 --prefetch-only $setting \
          | awk '/with prefetch/ {print $(NF-1)}')"
    if [ -z "${best[$setting]:-}" ] || awk -v a="$ns" -v b="${best[$setting]}" 'BEGIN {exit !(a < b)}'; then
      best[$setting]="$ns"
    fi
    echo "round $round  $setting  $ns ns/msg"
  done
done

echo
echo "best of $rounds rounds, first $bytes bytes, ns per message (parse + book update)"
for setting in "${settings[@]}"; do
  printf '  %-34s %s\n' "$setting" "${best[$setting]}"
done
