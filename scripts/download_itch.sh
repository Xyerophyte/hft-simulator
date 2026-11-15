#!/usr/bin/env bash
# Download one day of Nasdaq TotalView-ITCH 5.0 sample data and verify it.
#
#   scripts/download_itch.sh                                   12302019, one connection
#   scripts/download_itch.sh 01302019.NASDAQ_ITCH50            another day
#   scripts/download_itch.sh 12302019.NASDAQ_ITCH50 --connections 12 --unpack
#
# Nasdaq publishes these files at https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/ .
# They are large: 3.5 to 5.6 GB compressed, roughly 2.7 times that unpacked.
# The file goes to $HFTSIM_DATA_DIR (default /data, a Docker volume), not into
# the source tree.
#
# --connections N   The server limits the speed of each connection (about
#                   0.5 MB/s when this was written), so the file is fetched as
#                   N byte ranges in parallel and joined afterwards.
# --unpack          Also write the uncompressed file. The tools can read the
#                   compressed one through a pipe
#                     gzip -dc /data/NAME.gz | /build/release/itch_stats - --books
#                   so this only trades disk space for decompression time.
#
# The download is resumable: run the same command again, with the same
# --connections, and it continues from what is already on disk. The file's
# integrity is checked at the end.
set -euo pipefail

name="12302019.NASDAQ_ITCH50"
connections=1
unpack=no
while [ $# -gt 0 ]; do
  case "$1" in
    --connections) connections="$2"; shift 2 ;;
    --unpack) unpack=yes; shift ;;
    --*) echo "unknown option $1" >&2; exit 2 ;;
    *) name="$1"; shift ;;
  esac
done

base="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
url="$base/$name.gz"
data="${HFTSIM_DATA_DIR:-/data}"
mkdir -p "$data"
cd "$data"

size_of() { if [ -f "$1" ]; then stat -c %s "$1"; else echo 0; fi; }

total="$(curl --fail --silent --head --location "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')"
if [ -z "$total" ]; then
  echo "could not read the size of $url" >&2
  exit 1
fi
echo "downloading $name.gz ($total bytes) to $data over $connections connection(s)"

# Fetch bytes [start, end] into `part`, appending to whatever is already there.
fetch_range() {
  local part="$1" start="$2" end="$3"
  local want=$((end - start + 1))
  while :; do
    local have
    have="$(size_of "$part")"
    if [ "$have" -ge "$want" ]; then
      break
    fi
    curl --fail --silent --location --range "$((start + have))-$end" "$url" >> "$part" || sleep 3
  done
}

if [ "$(size_of "$name.gz")" -ne "$total" ]; then
  chunk=$(((total + connections - 1) / connections))

  # A partial file from an earlier single-connection run becomes the start of
  # the first range, so what was already downloaded is not fetched twice.
  if [ -f "$name.gz" ] && [ ! -f "$name.gz.part0" ]; then
    head -c "$chunk" "$name.gz" > "$name.gz.part0"
  fi
  rm -f "$name.gz"

  pids=()
  for ((i = 0; i < connections; i++)); do
    start=$((i * chunk))
    end=$((start + chunk - 1))
    if [ "$end" -ge "$total" ]; then end=$((total - 1)); fi
    fetch_range "$name.gz.part$i" "$start" "$end" &
    pids+=($!)
  done

  # Progress, one line every 30 seconds.
  (
    while :; do
      sleep 30
      got=0
      for ((i = 0; i < connections; i++)); do got=$((got + $(size_of "$name.gz.part$i"))); done
      echo "  $((got / 1000000)) of $((total / 1000000)) MB"
    done
  ) &
  reporter=$!

  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  kill "$reporter" 2>/dev/null || true
  if [ "$status" -ne 0 ]; then
    echo "a range failed; run the same command again to resume" >&2
    exit 1
  fi

  for ((i = 0; i < connections; i++)); do cat "$name.gz.part$i"; done > "$name.gz.joining"
  mv "$name.gz.joining" "$name.gz"
  for ((i = 0; i < connections; i++)); do rm -f "$name.gz.part$i"; done
fi

# Verify. Nasdaq lists an .md5sum next to each file, but its server answered
# 404 for those when this was written, so the published MD5 is used when it
# can be fetched and gzip's own integrity check otherwise. A gzip stream ends
# with the CRC-32 and length of the uncompressed data, so decompressing it
# without error proves every byte of every range arrived and was joined in
# the right order.
if curl --fail --silent --location --output "$name.gz.md5sum" "$base/$name.gz.md5sum"; then
  expected="$(awk '{print $1}' "$name.gz.md5sum")"
  actual="$(md5sum "$name.gz" | awk '{print $1}')"
  if [ "$expected" != "$actual" ]; then
    echo "MD5 mismatch for $name.gz: expected $expected, got $actual; delete it and download again" >&2
    exit 1
  fi
  echo "MD5 matches the published value: $actual"
else
  rm -f "$name.gz.md5sum"
  echo "published MD5 not available; relying on the gzip integrity check"
fi

if [ "$unpack" = yes ]; then
  echo "unpacking to $data/$name (this also verifies the file)"
  if ! gzip -dc "$name.gz" > "$name.unpacking"; then
    rm -f "$name.unpacking"
    echo "$name.gz is corrupt; delete it and download again" >&2
    exit 1
  fi
  mv "$name.unpacking" "$name"
else
  echo "verifying $name.gz"
  if ! gzip -t "$name.gz"; then
    echo "$name.gz is corrupt; delete it and download again" >&2
    exit 1
  fi
fi
echo "integrity check passed"
ls -l "$data"
