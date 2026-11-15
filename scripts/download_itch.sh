#!/usr/bin/env bash
# Download one day of Nasdaq TotalView-ITCH 5.0 sample data and verify it.
#
#   scripts/download_itch.sh                              12302019 (3.5 GB compressed)
#   scripts/download_itch.sh 01302019.NASDAQ_ITCH50       another day
#   scripts/download_itch.sh 12302019.NASDAQ_ITCH50 --unpack
#
# Nasdaq publishes these files at https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/ .
# They are large: 3.5 to 5.6 GB compressed, roughly 2.7 times that unpacked.
# The file goes to $HFTSIM_DATA_DIR (default /data, a Docker volume), not into
# the source tree. An interrupted download resumes where it stopped.
#
# The tools read the compressed file through a pipe, so unpacking is optional:
#   gzip -dc /data/12302019.NASDAQ_ITCH50.gz | /build/release/itch_stats - --books
# --unpack trades disk space for not paying the decompression on every run.
set -euo pipefail

name="${1:-12302019.NASDAQ_ITCH50}"
unpack="${2:-}"
base="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
data="${HFTSIM_DATA_DIR:-/data}"

mkdir -p "$data"
cd "$data"

echo "downloading $name.gz to $data"
curl --fail --location --retry 5 --continue-at - --output "$name.gz" "$base/$name.gz"
curl --fail --location --silent --output "$name.gz.md5sum" "$base/$name.gz.md5sum"

expected="$(awk '{print $1}' "$name.gz.md5sum")"
actual="$(md5sum "$name.gz" | awk '{print $1}')"
if [ "$expected" != "$actual" ]; then
  echo "checksum mismatch for $name.gz: expected $expected, got $actual" >&2
  exit 1
fi
echo "checksum ok: $actual"

if [ "$unpack" = "--unpack" ]; then
  echo "unpacking to $data/$name"
  gzip -dc "$name.gz" > "$name"
fi
ls -l "$data"
