#!/usr/bin/env bash
# Configure and build inside the dev container.
#
#   scripts/build.sh            Release (optimised, -march=native)
#   scripts/build.sh debug      Debug (assertions on)
#   scripts/build.sh asan       Debug + AddressSanitizer + UndefinedBehaviorSanitizer
#
# Build trees go to $HFTSIM_BUILD_ROOT (default /build, a Docker volume), one
# directory per configuration, so nothing is written into the source tree.
set -euo pipefail

config="${1:-release}"
root="${HFTSIM_BUILD_ROOT:-/build}"
src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$config" in
  release) args=(-DCMAKE_BUILD_TYPE=Release) ;;
  debug)   args=(-DCMAKE_BUILD_TYPE=Debug) ;;
  asan)    args=(-DCMAKE_BUILD_TYPE=Debug -DHFTSIM_SANITIZE=address,undefined) ;;
  *) echo "unknown configuration '$config' (use release, debug or asan)" >&2; exit 2 ;;
esac

cmake -S "$src" -B "$root/$config" -G Ninja "${args[@]}"
cmake --build "$root/$config"
echo "built: $root/$config"
