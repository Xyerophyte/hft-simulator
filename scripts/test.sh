#!/usr/bin/env bash
# Build and run the unit tests.
#
#   scripts/test.sh             Release build
#   scripts/test.sh asan        under AddressSanitizer + UndefinedBehaviorSanitizer
#   scripts/test.sh all         Release, Debug and sanitizer builds in turn
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="${HFTSIM_BUILD_ROOT:-/build}"
config="${1:-release}"

# The optimised book rebuild relies on software prefetches, and a prefetch is
# exactly the kind of code an optimiser may decide does nothing and delete
# (it has happened here; see include/hftsim/util/prefetch.hpp). The program
# would still be correct, only slower, so no ordinary test can notice. This
# one looks for the instruction itself in the release binary.
check_prefetch() {
  local binary="$root/release/itch_stats"
  if ! command -v objdump >/dev/null 2>&1; then
    echo "--- prefetch check skipped: objdump not available"
    return 0
  fi
  case "$(uname -m)" in
    x86_64 | amd64) ;;
    *) echo "--- prefetch check skipped: not x86-64"; return 0 ;;
  esac
  local count
  count="$(objdump -d "$binary" | grep -c -E '\bprefetch' || true)"
  if [ "$count" -eq 0 ]; then
    echo "--- prefetch check FAILED: $binary contains no prefetch instruction" >&2
    return 1
  fi
  echo "--- prefetch check passed: $count prefetch instructions in itch_stats"
}

run() {
  "$here/build.sh" "$1"
  echo "--- tests: $1"
  "$root/$1/tests/hftsim_tests"
  if [ "$1" = "release" ]; then
    check_prefetch
  fi
}

if [ "$config" = "all" ]; then
  for c in release debug asan; do run "$c"; done
else
  run "$config"
fi
