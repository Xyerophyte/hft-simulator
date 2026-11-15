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

run() {
  "$here/build.sh" "$1"
  echo "--- tests: $1"
  "$root/$1/tests/hftsim_tests"
}

if [ "$config" = "all" ]; then
  for c in release debug asan; do run "$c"; done
else
  run "$config"
fi
