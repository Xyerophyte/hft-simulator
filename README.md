# hftsim

An order-by-order limit order book and market-making backtester for Nasdaq TotalView-ITCH 5.0, in C++20.

It reads Nasdaq's binary feed, rebuilds every order book with each order's exact place in its queue, and replays one security against a market-making strategy. Fills are decided by queue position, not by price touching, and orders take effect only after a configurable latency. Every result is split into the spread earned, the inventory gain or loss, and fees.

> **Status.** The code is complete and tested. The results below are from a **synthetic feed** that exists to exercise the machinery; it is random order flow and says nothing about whether the strategy makes money. Results on real Nasdaq data have not been produced yet.

## What is in here

| Part | What it does |
| --- | --- |
| ITCH parser | Decodes all 23 message types. Each message's layout is declared once and used for decoding, encoding and a compile-time size check. |
| Order book | Full depth for every security, FIFO queues at every price, built on a pooled order store and a purpose-built hash index. |
| Simulator | Event-driven replay with exact queue position, latency on orders and cancels, post-only and immediate-or-cancel orders, maker and taker fees. |
| Strategy | An inventory-aware market maker (microprice fair value, inventory skew) and a naive baseline to compare it with. |
| Analysis | P&L decomposition, markouts at 1, 10 and 60 seconds, queue statistics, latency sweeps; charts and a Markdown report. |
| Tests | 98 test cases, including differential tests against reference implementations. Run in Release, in Debug and under sanitizers. |

[DESIGN.md](DESIGN.md) explains how each part works, why it is built that way, and what the simulation gets wrong.

## Quick start

Everything runs in a Linux container, so the only requirement is Docker.

Build the toolchain image (once):

```bash
docker compose build
```

Build the project and run the tests:

```bash
docker compose run --rm dev scripts/test.sh
```

Run the whole pipeline on synthetic data (generate, parse, rebuild books, backtest, report):

```bash
docker compose run --rm dev scripts/demo.sh
```

The demo writes charts and reports to `results/synthetic/`.

To run the tests in every configuration (Release, Debug, and Debug with AddressSanitizer and UndefinedBehaviorSanitizer):

```bash
docker compose run --rm dev scripts/test.sh all
```

Build trees live in a Docker volume mounted at `/build`, and market data in one mounted at `/data`, so neither ends up in the source folder.

## Running on real Nasdaq data

Nasdaq publishes sample days of the full feed at <https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/>. They are 3.5 to 5.6 GB each, compressed.

Download one day into the data volume and verify its checksum:

```bash
docker compose run --rm dev scripts/download_itch.sh 12302019.NASDAQ_ITCH50
```

Count the messages and rebuild every book (the compressed file is read through a pipe):

```bash
docker compose run --rm dev bash -c "gzip -dc /data/12302019.NASDAQ_ITCH50.gz | /build/release/itch_stats - --books"
```

Backtest one security across several latencies, then build the report:

```bash
docker compose run --rm dev bash -c "gzip -dc /data/12302019.NASDAQ_ITCH50.gz | /build/release/backtest - --symbol AAPL --out results/aapl --latency-us 0,50,500,5000"
```

```bash
docker compose run --rm dev python3 python/report.py results/aapl
```

## Tools

All tools print their options with `--help`.

| Tool | Purpose |
| --- | --- |
| `itch_stats FILE [--books]` | Message counts by type and parsing throughput; with `--books`, rebuilds every order book and reports anomalies. |
| `book_replay FILE --symbol SYM` | Rebuilds one security's book: top-of-book statistics, optional CSV of every best bid/offer change, optional depth snapshot at a given time. |
| `backtest FILE --symbol SYM --out DIR` | Runs the strategy. Writes `summary.json`, `fills.csv` and `pnl.csv`. Several latencies can be swept in one pass over the file. |
| `itch_gen --out FILE` | Writes a synthetic ITCH file, reproducible from a seed. |
| `bench_replay` | Throughput and per-message latency of the parser and book, on data held in memory. |
| `bench_micro` | Micro-benchmarks of the hash index and the price ladder against their standard-library alternatives. |
| `python/report.py DIR...` | Charts and a Markdown report from one or more runs. |

`FILE` may be `-` to read from standard input.

## How fills are decided

A backtester that fills a passive order whenever the price touches it will report profits that do not exist. This one tracks the queue.

Because ITCH reports every individual order, each real order has a known arrival sequence. When a simulated order joins the book it records where it stands, and from then on:

- a real order **ahead** of it trading or cancelling only shortens the queue;
- a real order **behind** it trading means the aggressor would have reached it first, so it fills;
- a trade at a **worse price** means the aggressor traded through it, so it fills;
- a real order **arriving across** it would have traded with it, so it fills.

Orders and cancels take effect one latency after the decision. In that time a post-only order can become unplaceable and a cancel can arrive after the fill it was meant to prevent.

Full detail, and the list of simplifications with the direction each one biases the results, is in [DESIGN.md](DESIGN.md).

## Results

### Performance

Measured in the container on an Intel Core Ultra 7 155H laptop, GCC 13, `-O3 -march=native`, one core, on a synthetic feed of 5 million messages that fits in cache. A real feed, with millions of orders live at once, will be slower.

| Measurement | Result |
| --- | --- |
| Parse only | 10 ns per message (98 million messages per second) |
| Parse and rebuild every book | 46 ns per message (22 million messages per second) |
| Per-message latency, parse and book update | p50 63 ns, p99 211 ns, p99.9 362 ns |
| Order index against `std::unordered_map`, one million live orders | 101 ns against 878 ns per look up, erase and insert |

### Strategy

Not yet available on real data. On the synthetic feed the pipeline behaves as expected: the baseline strategy loses part of its edge within a second of each fill and gives back money through inventory, the microprice strategy does not, and net P&L falls as latency rises. Those are checks that the measurements work, not findings about markets.

## Limitations

- **No market impact.** The replayed market does not react to the simulated orders.
- **One venue.** Only Nasdaq's book is modelled; US equities trade on many exchanges.
- **One day, one security at a time.** A single-day result is an anecdote, not evidence.
- **Flat fees**, no hidden liquidity, instant order acknowledgements.

## Layout

```
include/hftsim/   library headers: itch/ (parser), book/ (order book), sim/ (simulator), strategy/
src/              library sources
apps/             command-line tools
tests/            unit, differential and end-to-end tests (Catch2)
bench/            benchmarks
python/           report.py: charts and Markdown report
scripts/          build, test, demo and data download
```

## Licence

MIT. See [LICENSE](LICENSE).
